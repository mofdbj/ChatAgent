"""Agent 执行器 —— 基于 LangGraph create_react_agent + AsyncSqliteSaver

Agent 在首次请求时惰性初始化(aiosqlite 连接为异步)。
"""

from __future__ import annotations

import asyncio
import aiosqlite
from pathlib import Path
from typing import Any, AsyncGenerator, TYPE_CHECKING

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import create_react_agent
from loguru import logger

from backend.domain.agent.loop import LoopOutcome

if TYPE_CHECKING:
    from backend.infrastructure.llm.client import LLMClient
    from langchain_core.tools import BaseTool


class ToolLoopRunner:
    """基于 LangGraph create_agent 的 Agent 执行器"""

    def __init__(
        self,
        *,
        llm: "LLMClient",
        tools: list["BaseTool"],
        db_path: Path,
    ) -> None:
        """初始化 Agent 执行器, 首次请求时惰性编译 LangGraph 图

        Args:
            llm: LLM 客户端
            tools: 可用工具列表
            db_path: SQLite checkpoint 数据库路径
        """
        self._llm = llm
        self._tools = tools
        self._db_path = db_path
        self._agent = None
        self._init_lock = asyncio.Lock()

    async def _ensure_agent(self):
        """惰性初始化: 创建 aiosqlite 连接 + 编译 Agent 图"""
        if self._agent is not None:
            return
        async with self._init_lock:
            if self._agent is not None:
                return
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self._db_path))
            checkpointer = AsyncSqliteSaver(conn)
            self._agent = create_react_agent(
                model=self._llm.chat_openai,
                tools=self._tools,
                checkpointer=checkpointer,
            )
            tool_names = [t.name for t in self._tools]
            logger.info(f"Agent 图已编译 | count={len(tool_names)}, tools={tool_names}")

    # =========================================================================
    # 非流式
    # =========================================================================

    async def run(
        self,
        *,
        system_prompt: str,
        user_text: str,
        session_id: str = "",
    ) -> LoopOutcome:
        """执行 Agent 并返回结果

        Args:
            system_prompt: system 提示词
            user_text: 用户消息
            session_id: 会话 ID(用于 SqliteSaver thread_id)

        Returns:
            LoopOutcome 含最终文本
        """
        await self._ensure_agent()
        if not self._llm.configured:
            return LoopOutcome(final_text=user_text, failure_kind="no_llm")

        try:
            result = await self._agent.ainvoke(
                input={
                    "messages": [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=user_text),
                    ]
                },
                config={"configurable": {"thread_id": session_id}},
            )

            messages = result.get("messages", [])
            final_text = messages[-1].content if messages else ""
            if isinstance(final_text, list):
                final_text = " ".join(str(p) for p in final_text)

            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            return LoopOutcome(
                final_text=str(final_text),
                tool_call_count=len(tool_msgs),
                invoked_tool_names=tuple(m.name for m in tool_msgs if hasattr(m, "name")),
            )
        except Exception as exc:
            logger.error(f"Agent 执行失败: {exc}")
            return LoopOutcome(
                final_text=f"抱歉，Agent 执行出错: {exc}",
                failure_kind="agent_error",
            )

    # =========================================================================
    # 流式
    # =========================================================================

    async def run_stream(
        self,
        *,
        system_prompt: str,
        user_text: str,
        session_id: str = "",
    ) -> AsyncGenerator[dict[str, Any], None]:
        """流式执行 Agent，逐 token 产出事件

        Args:
            system_prompt: system 提示词
            user_text: 用户消息
            session_id: 会话 ID

        Yields:
            流式事件: {"type": "answer"|"tool_call"|"tool"|"round_start"|"done", ...}
        """
        await self._ensure_agent()
        if not self._llm.configured:
            yield {"type": "answer", "content": user_text}
            yield {"type": "done"}
            return

        try:
            round_count = 1
            after_tool_calls = False
            yield {"type": "round_start", "round_count": round_count}

            # 累加 AIMessageChunk 逐步还原完整工具调用参数
            acc_chunk = None
            last_args: dict[str, dict] = {}

            async for chunk, _ in self._agent.astream(
                input={
                    "messages": [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=user_text),
                    ]
                },
                config={"configurable": {"thread_id": session_id}},
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk):
                    # 新轮次检测
                    if after_tool_calls and (chunk.content or chunk.tool_call_chunks):
                        round_count += 1
                        after_tool_calls = False
                        acc_chunk = None
                        last_args.clear()
                        yield {"type": "round_start", "round_count": round_count}

                    # 工具调用
                    if chunk.tool_call_chunks:
                        if acc_chunk is None:
                            acc_chunk = chunk
                        else:
                            acc_chunk += chunk

                        for tc in acc_chunk.tool_calls or []:
                            tc_id = tc["id"]
                            tc_args = tc["args"]
                            if tc_id not in last_args or tc_args != last_args[tc_id]:
                                last_args[tc_id] = tc_args
                                yield {
                                    "type": "tool_call",
                                    "id": tc_id,
                                    "name": tc["name"],
                                    "args": tc_args,
                                    "round_count": round_count,
                                }

                    # 文本内容
                    if chunk.content:
                        content = chunk.content
                        if isinstance(content, str) and content:
                            yield {
                                "type": "answer",
                                "content": content,
                                "round_count": round_count,
                            }

                elif isinstance(chunk, ToolMessage):
                    yield {
                        "type": "tool",
                        "id": chunk.tool_call_id,
                        "name": chunk.name,
                        "result": chunk.content,
                        "round_count": round_count,
                    }
                    after_tool_calls = True

            yield {"type": "done"}

        except Exception as exc:
            logger.error(f"Agent 流式执行失败: {exc}")
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done"}
