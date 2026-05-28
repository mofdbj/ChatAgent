"""MessageRouter —— 路由的统一入口

Stage 按注册顺序评估。第一个返回 is_terminal=True 的 Stage 短路管线。
Stage 也可以在不短路的情况下丰富决策。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from loguru import logger

from backend.domain.routing.decision import RouteDecision
from backend.domain.routing.stages.base import RouteContext, RouteStage
from backend.domain.routing.stages.default import DefaultStage
from backend.domain.routing.stages.command import CommandStage

from backend.domain.routing.stages.llm_router import LLMRouterStage
from backend.domain.routing.stages.skill import SkillTriggerStage

if TYPE_CHECKING:
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.skills.loader import SkillLoader
    from backend.gateways.messages import IncomingMessage
    from backend.infrastructure.llm.router import RouterLLM


class MessageRouter:
    """有序的路由 Stage 管线

    用法::

        router = MessageRouter(skill_loader=..., memory_manager=..., ...)
        decision = await router.route(message, session_id)
    """

    def __init__(
        self,
        *,
        skill_loader: Optional["SkillLoader"] = None,
        memory_manager: Optional["MemoryManager"] = None,
        router_llm: Optional["RouterLLM"] = None,
    ) -> None:
        """初始化消息路由管线, 按优先级组装所有 Stage

        Args:
            skill_loader: 技能加载器, 用于技能匹配阶段
            memory_manager: 记忆管理器, 用于继承上次技能
            router_llm: Flash LLM 路由器, 用于 LLM 意图分类
        """
        # Stage 按优先级排列 —— 第一个终止匹配获胜
        self._stages: list[RouteStage] = [
            CommandStage(),
            SkillTriggerStage(skill_loader=skill_loader, memory_manager=memory_manager),

            LLMRouterStage(router_llm=router_llm, skill_loader=skill_loader),
            DefaultStage(),
        ]

    async def route(
        self, message: "IncomingMessage", session_id: str
    ) -> RouteDecision:
        """运行管线并返回最终决策

        Args:
            message: 入站消息
            session_id: 会话 ID

        Returns:
            累积的 RouteDecision
        """
        ctx = RouteContext(
            text=message.text or "",
            session_id=session_id,
            platform=message.platform,
            user_id=message.user_id,
        )
        decision = RouteDecision.default()

        for stage in self._stages:
            try:
                result = await stage.evaluate(ctx, decision)
            except Exception as exc:
                logger.warning(f"路由 Stage '{stage.name}' 异常: {exc}")
                continue

            # 将非 None 值合并到累积器
            decision = self._merge(decision, result)

            if decision.is_terminal:
                logger.info(
                    f"路由: '{stage.name}' 终止决策 | skill={decision.skill_id} mode={decision.mode_id}"
                )
                break

        return decision

    # =========================================================================
    # 扩展 API —— 调用方可注册自定义 Stage
    # =========================================================================

    def prepend_stage(self, stage: RouteStage) -> None:
        """在管线最前面插入 Stage"""
        self._stages.insert(0, stage)

    def append_stage(self, stage: RouteStage) -> None:
        """在管线末尾追加 Stage"""
        self._stages.append(stage)

    # =========================================================================
    # 内部
    # =========================================================================

    @staticmethod
    def _merge(current: RouteDecision, incoming: RouteDecision) -> RouteDecision:
        """将 incoming 合并到 current，保留 current 的非 None 值"""
        return RouteDecision(
            skill_id=incoming.skill_id or current.skill_id,
            skill_manifest=incoming.skill_manifest or current.skill_manifest,
            skill_source=incoming.skill_id and incoming.skill_source or current.skill_source,
            mode_id=incoming.mode_id or current.mode_id,
            routing_hint=(current.routing_hint + "\n" + incoming.routing_hint).strip(),
            should_ack_first=current.should_ack_first or incoming.should_ack_first,
            is_terminal=current.is_terminal or incoming.is_terminal,
            source=f"{current.source} -> {incoming.source}" if incoming.source != "default" else current.source,
            confidence=max(current.confidence, incoming.confidence),
        )
