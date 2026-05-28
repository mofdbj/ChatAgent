"""AgentLoop —— 薄编排器

TurnPreparer → LangGraph Agent → 回复。

user_id 与 session_id 分离:
  - user_id: 持久用户标识, 跨 session 记忆索引
  - session_id: 单次对话标识, LangGraph checkpoint thread_id
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncGenerator, Optional, TYPE_CHECKING

from langchain_core.tools import BaseTool
from loguru import logger

if TYPE_CHECKING:
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.skills.loader import SkillLoader
    from backend.gateways.messages import DeliveryTarget, IncomingMessage, OutgoingMessage
    from backend.infrastructure.llm.client import LLMClient
    from backend.infrastructure.llm.router import RouterLLM


@dataclass(slots=True)
class LoopOutcome:
    """一次工具使用循环的结果"""

    final_text: Optional[str] = None
    tool_call_count: int = 0
    invoked_tool_names: tuple[str, ...] = ()
    failure_kind: Optional[str] = None

    def to_message(self, reply_target: "DeliveryTarget") -> Optional["OutgoingMessage"]:
        """将结果转换为 OutgoingMessage"""
        from backend.gateways.messages import OutgoingMessage

        if self.final_text is not None:
            return OutgoingMessage(target=reply_target, text=self.final_text)
        return None


class AgentLoop:
    """协调一次对话回合：入站消息 → LangGraph Agent → 回复"""

    def __init__(
        self,
        *,
        llm: "LLMClient",
        tools: list[BaseTool],
        skill_loader: "SkillLoader",
        memory_manager: "MemoryManager",
        data_dir: Path,
        router_llm: Optional["RouterLLM"] = None,
    ) -> None:
        """初始化 Agent 循环编排器

        Args:
            llm: LLM 客户端（Pro 模型，用于 Agent 执行）
            tools: 可用工具列表
            skill_loader: 技能加载器
            memory_manager: 记忆管理器
            data_dir: 数据目录, 用于存放 checkpoint 数据库
            router_llm: Flash LLM 路由器
        """
        self._llm = llm
        self._tools = tools
        self._memory = memory_manager

        from backend.domain.routing.pipeline import MessageRouter
        self._router = MessageRouter(
            skill_loader=skill_loader,
            memory_manager=memory_manager,
            router_llm=router_llm,
        )

        from backend.domain.agent.executor import ToolLoopRunner
        checkpoint_db = data_dir / "checkpoints.db"
        self._executor = ToolLoopRunner(llm=llm, tools=tools, db_path=checkpoint_db)

        from backend.domain.agent.preparer import TurnPreparer
        self._preparer = TurnPreparer(
            memory=memory_manager,
            skill_loader=skill_loader,
            router=self._router,
        )

    # =========================================================================
    # 非流式
    # =========================================================================

    async def run_turn(self, message: "IncomingMessage") -> Optional["OutgoingMessage"]:
        """处理一条入站消息并返回回复"""
        turn_started = time.perf_counter()

        if message.reply_target is None:
            return None

        text = message.text or ""
        if not text:
            return None

        user_id = message.user_id or "anonymous"
        session_id = message.raw.get("session_id", "default")
        thread_id = f"{user_id}:{session_id}"

        logger.info(f"agent turn: user={user_id} session={session_id} text={text[:200]!r}")

        prepared = await self._preparer.prepare(message, text, thread_id, user_id)
        if prepared.early_reply is not None:
            return prepared.early_reply

        outcome = await self._executor.run(
            system_prompt=prepared.system_prompt,
            user_text=prepared.user_text,
            session_id=thread_id,
        )

        elapsed = time.perf_counter() - turn_started
        logger.info(f"agent turn done: tools={outcome.tool_call_count} elapsed={elapsed:.2f}s")

        return outcome.to_message(prepared.reply_target)

    # =========================================================================
    # 流式
    # =========================================================================

    async def run_turn_stream(
        self, message: "IncomingMessage"
    ) -> AsyncGenerator[dict[str, Any], None]:
        """流式处理入站消息，逐 token 产出事件"""
        if message.reply_target is None:
            yield {"type": "error", "message": "no reply target"}
            return

        text = message.text or ""
        if not text:
            yield {"type": "error", "message": "empty text"}
            return

        user_id = message.user_id or "anonymous"
        session_id = message.raw.get("session_id", "default")
        thread_id = f"{user_id}:{session_id}"

        logger.info(f"agent turn (stream): user={user_id} session={session_id} text={text[:200]!r}")

        prepared = await self._preparer.prepare(message, text, thread_id, user_id)
        if prepared.early_reply is not None:
            yield {"type": "answer", "content": prepared.early_reply.text}
            yield {"type": "done"}
            return

        async for event in self._executor.run_stream(
            system_prompt=prepared.system_prompt,
            user_text=prepared.user_text,
            session_id=thread_id,
        ):
            yield event
