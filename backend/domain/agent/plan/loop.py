"""PlanAgentLoop —— Plan-Execute-Replan 编排器

TurnPreparer → LangGraph StateGraph (plan → execute → replan) → 回复。

与 AgentLoop 共享 TurnPreparer / MessageRouter / LoopOutcome，
仅在执行策略上不同：本类使用先规划后执行的 StateGraph 替代 ReAct 循环。
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Annotated, Any, AsyncGenerator, Optional, TypedDict, TYPE_CHECKING

import aiosqlite
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from loguru import logger

from backend.domain.agent.loop import LoopOutcome

if TYPE_CHECKING:
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.skills.loader import SkillLoader
    from backend.gateways.messages import IncomingMessage, OutgoingMessage
    from backend.infrastructure.llm.client import LLMClient
    from backend.infrastructure.llm.router import RouterLLM
    from langchain_core.tools import BaseTool


# =========================================================================
# Plan Agent 状态定义
# =========================================================================


class PlanAgentState(TypedDict):
    """Plan-Execute-Replan Agent 的状态

    使用 TypedDict 确保 LangGraph StateGraph 正确合并节点间的状态更新。
    messages 使用 add_messages reducer（追加而非覆盖）。
    """

    messages: Annotated[list[BaseMessage], add_messages]
    plan: list[str]
    current_step: int
    execution_results: list[str]
    final_answer: str
    step_rounds: list[dict]
    replan_result: str
    replan_count: int


# =========================================================================
# PlanGraphRunner —— 惰性编译 StateGraph + AsyncSqliteSaver
# =========================================================================


class _PlanGraphRunner:
    """Plan-Execute-Replan 图的惰性执行器

    参考 ToolLoopRunner 的模式：asyncio.Lock 双重检查锁、
    AsyncSqliteSaver 持久化、首次请求时编译。
    """

    def __init__(
        self,
        *,
        llm: "LLMClient",
        tools: list["BaseTool"],
        db_path: Path,
    ) -> None:
        """初始化执行器, 首次请求时惰性编译 LangGraph 图

        Args:
            llm: LLM 客户端
            tools: 可用工具列表
            db_path: SQLite checkpoint 数据库路径
        """
        self._llm = llm
        self._tools = tools
        self._db_path = db_path
        self._graph = None
        self._init_lock = asyncio.Lock()

    # =========================================================================
    # 惰性初始化
    # =========================================================================

    async def _ensure_graph(self):
        """惰性初始化：创建 aiosqlite 连接 + 编译 StateGraph"""
        if self._graph is not None:
            return
        async with self._init_lock:
            if self._graph is not None:
                return

            from backend.domain.agent.plan.nodes import (
                plan_node,
                execute_node,
                replan_node,
            )

            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self._db_path))
            checkpointer = AsyncSqliteSaver(conn)

            model = self._llm.chat_openai
            tools = self._tools

            # 构建节点闭包：捕获 model / tools 供节点函数使用
            async def _plan(state: PlanAgentState) -> dict:
                return await plan_node(state, model)

            async def _execute(state: PlanAgentState) -> dict:
                return await execute_node(state, model, tools)

            async def _replan(state: PlanAgentState) -> dict:
                return await replan_node(state, model)

            workflow = StateGraph(PlanAgentState)

            workflow.add_node("plan", _plan)
            workflow.add_node("execute", _execute)
            workflow.add_node("replan", _replan)

            workflow.add_edge(START, "plan")
            workflow.add_edge("plan", "execute")
            workflow.add_edge("execute", "replan")

            workflow.add_conditional_edges(
                "replan",
                self._should_continue,
                {"execute": "execute", "end": END},
            )

            self._graph = workflow.compile(checkpointer=checkpointer)
            logger.info(
                f"PlanAgent 图已编译 | tools={[t.name for t in tools]}"
            )

    @staticmethod
    def _should_continue(state: PlanAgentState) -> str:
        """条件判断：是否继续执行或结束"""
        if state.get("final_answer"):
            logger.info("PlanAgent 条件判断 | 已有最终答案，结束执行")
            return "end"

        current = state.get("current_step", 0)
        plan = state.get("plan", [])

        if current >= len(plan):
            logger.info("PlanAgent 条件判断 | 所有步骤完成，结束执行")
            return "end"

        logger.info(
            f"PlanAgent 条件判断 | 继续执行步骤 [{current + 1}/{len(plan)}]"
        )
        return "execute"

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
        """执行 Plan-Execute-Replan 循环并返回结果

        Args:
            system_prompt: system 提示词（由 TurnPreparer 拼装）
            user_text: 用户消息
            session_id: 会话 ID（用于 checkpoint thread_id）

        Returns:
            LoopOutcome 含最终文本
        """
        await self._ensure_graph()
        if not self._llm.configured:
            return LoopOutcome(final_text=user_text, failure_kind="no_llm")

        try:
            input_state = {
                "messages": [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_text),
                ],
            }
            config = {"configurable": {"thread_id": session_id}}

            result = await self._graph.ainvoke(input=input_state, config=config)
            final_answer = result.get("final_answer", "")

            if final_answer:
                return LoopOutcome(final_text=str(final_answer))

            return LoopOutcome(
                final_text="任务执行完成，但未能生成最终答案。",
                failure_kind="no_final_answer",
            )

        except Exception as exc:
            logger.error(f"PlanAgent 执行失败: {exc}")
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
        """流式执行 Plan-Execute-Replan 循环

        事件协议（前端 node-card 渲染）：
          node_start / execute_round_start / answer / tool_call / tool / done / error
        """
        await self._ensure_graph()
        if not self._llm.configured:
            yield {"type": "answer", "content": user_text}
            yield {"type": "done"}
            return

        try:
            input_state = {
                "messages": [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_text),
                ],
            }
            config = {"configurable": {"thread_id": session_id}}

            async for event in self._graph.astream(input_state, config=config):
                for node_name, node_output in event.items():
                    node_output = node_output or {}

                    if node_name == "plan":
                        plan = node_output.get("plan", [])
                        plan_text = "\n".join(
                            f"步骤 {i + 1}: {s}" for i, s in enumerate(plan)
                        )
                        yield {
                            "type": "node_start",
                            "node": "plan",
                            "label": f"📋 制定计划（共 {len(plan)} 步）",
                        }
                        if plan_text:
                            yield {"type": "answer", "content": plan_text + "\n"}

                    elif node_name == "execute":
                        plan = node_output.get("plan", [])
                        current = node_output.get("current_step", 0)
                        step_label = (
                            f"步骤 {current}/{len(plan)}: {plan[current - 1][:40]}"
                            if plan and current > 0
                            else "🔧 执行步骤"
                        )
                        yield {
                            "type": "node_start",
                            "node": "execute",
                            "label": step_label,
                        }

                        step_rounds = node_output.get("step_rounds", [])
                        for r_idx, rd in enumerate(step_rounds):
                            yield {
                                "type": "execute_round_start",
                                "round_num": r_idx + 1,
                            }
                            thinking = rd.get("thinking", "")
                            if thinking:
                                yield {
                                    "type": "answer",
                                    "content": thinking,
                                    "round_count": r_idx + 1,
                                }
                            for tc in rd.get("tool_calls", []):
                                yield {
                                    "type": "tool_call",
                                    "id": tc["id"],
                                    "name": tc["name"],
                                    "args": tc["args"],
                                    "round_count": r_idx + 1,
                                }
                                yield {
                                    "type": "tool",
                                    "id": tc["id"],
                                    "name": tc["name"],
                                    "result": tc["result"],
                                    "round_count": r_idx + 1,
                                }

                    elif node_name == "replan":
                        replan_result = node_output.get("replan_result", "")
                        final_answer = node_output.get("final_answer", "")

                        if final_answer:
                            yield {
                                "type": "node_start",
                                "node": "replan",
                                "label": "✅ 最终答案",
                            }
                            yield {"type": "answer", "content": final_answer}
                        elif replan_result:
                            yield {
                                "type": "node_start",
                                "node": "replan",
                                "label": "🔄 评估与重规划",
                            }
                            yield {"type": "answer", "content": replan_result + "\n"}

            yield {"type": "done"}

        except Exception as exc:
            logger.error(f"PlanAgent 流式执行失败: {exc}")
            yield {"type": "error", "message": str(exc)}
            yield {"type": "done"}


# =========================================================================
# PlanAgentLoop —— 薄编排器
# =========================================================================


class PlanAgentLoop:
    """Plan-Execute-Replan Agent —— 与 AgentLoop 相同接口，不同执行策略

    协调一次对话回合：入站消息 → TurnPreparer → StateGraph → 回复。

    与 AgentLoop 的差异：
      - AgentLoop: create_react_agent（单图内 ReAct 循环）
      - PlanAgentLoop: plan → execute → replan（显式规划 + 分步执行）
    """

    def __init__(
        self,
        *,
        llm: "LLMClient",
        tools: list["BaseTool"],
        skill_loader: "SkillLoader",
        memory_manager: "MemoryManager",
        data_dir: Path,
        router_llm: Optional["RouterLLM"] = None,
    ) -> None:
        """初始化 Plan-Execute-Replan 编排器

        Args:
            llm: LLM 客户端（Pro 模型）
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

        checkpoint_db = data_dir / "plan_checkpoints.db"
        self._executor = _PlanGraphRunner(
            llm=llm, tools=tools, db_path=checkpoint_db
        )

        from backend.domain.agent.preparer import TurnPreparer

        self._preparer = TurnPreparer(
            memory=memory_manager,
            skill_loader=skill_loader,
            router=self._router,
        )

    # =========================================================================
    # 非流式
    # =========================================================================

    async def run_turn(
        self, message: "IncomingMessage"
    ) -> Optional["OutgoingMessage"]:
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

        logger.info(
            f"plan agent turn: user={user_id} session={session_id} text={text[:200]!r}"
        )

        prepared = await self._preparer.prepare(message, text, thread_id, user_id)
        if prepared.early_reply is not None:
            return prepared.early_reply

        outcome = await self._executor.run(
            system_prompt=prepared.system_prompt,
            user_text=prepared.user_text,
            session_id=thread_id,
        )

        elapsed = time.perf_counter() - turn_started
        logger.info(
            f"plan agent turn done: elapsed={elapsed:.2f}s"
        )

        return outcome.to_message(prepared.reply_target)

    # =========================================================================
    # 流式
    # =========================================================================

    async def run_turn_stream(
        self, message: "IncomingMessage"
    ) -> AsyncGenerator[dict[str, Any], None]:
        """流式处理入站消息"""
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

        logger.info(
            f"plan agent turn (stream): user={user_id} session={session_id} text={text[:200]!r}"
        )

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
