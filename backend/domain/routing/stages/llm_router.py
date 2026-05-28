"""LLM 路由阶段 —— 使用 Flash-LLM 分类用户意图"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from loguru import logger

from backend.domain.routing.decision import RouteDecision
from backend.domain.routing.stages.base import RouteContext, RouteStage

if TYPE_CHECKING:
    from backend.domain.skills.loader import SkillLoader
    from backend.infrastructure.llm.router import RouterLLM


class LLMRouterStage(RouteStage):
    """用 Flash-LLM 分类用户消息，作为最后的智能路由尝试

    Fail-soft：LLM 失败时返回空决策，不阻塞管线。
    """

    def __init__(
        self,
        *,
        router_llm: Optional["RouterLLM"] = None,
        skill_loader: Optional["SkillLoader"] = None,
    ) -> None:
        """初始化 LLM 路由阶段"""
        self._router_llm = router_llm
        self._skill_loader = skill_loader

    @property
    def name(self) -> str:
        """Stage 名称"""
        return "llm_router"

    async def evaluate(
        self, ctx: RouteContext, current: RouteDecision
    ) -> RouteDecision:
        """使用 Flash-LLM 分类用户意图, 推荐匹配技能

        Fail-soft: LLM 失败时返回空决策, 不阻塞管线.

        Args:
            ctx: 路由上下文, 包含用户文本
            current: 当前管线中已积累的路由决策

        Returns:
            若 LLM 成功匹配技能则返回带 skill_id 的 RouteDecision, 否则返回 default
        """
        # 如果前面已经决定了技能，不需要 LLM 路由
        if current.skill_id:
            return RouteDecision.default()

        if self._router_llm is None:
            return RouteDecision.default()

        # 收集可用的技能目录
        skills = []
        if self._skill_loader is not None:
            skills = self._skill_loader.list()

        try:
            result = await self._router_llm.route(
                ctx.text,
                skills=skills,
                modes=[],
            )
        except Exception as exc:
            logger.warning(f"LLM 路由失败（降级放行）: {exc}")
            return RouteDecision.default()

        if result.recommended_skill and self._skill_loader is not None:
            manifest = self._skill_loader.get(result.recommended_skill)
            if manifest is not None:
                logger.info(
                    f"[路由] LLM 推荐技能: {result.recommended_skill} (confidence={result.confidence:.2f})"
                )
                return RouteDecision(
                    skill_id=result.recommended_skill,
                    skill_manifest=manifest,
                    skill_source="llm",
                    confidence=result.confidence,
                )

        return RouteDecision.default()
