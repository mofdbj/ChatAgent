"""兜底阶段 —— 管线末尾的万能捕获

永远返回非终止的"无特殊路由"决策。
"""

from __future__ import annotations

from backend.domain.routing.decision import RouteDecision
from backend.domain.routing.stages.base import RouteContext, RouteStage


class DefaultStage(RouteStage):
    """管线末端 —— 无特殊路由，Agent 使用基础 system prompt"""

    @property
    def name(self) -> str:
        """Stage 名称"""
        return "default"

    async def evaluate(
        self, ctx: RouteContext, current: RouteDecision
    ) -> RouteDecision:
        """兜底阶段, 返回无特殊路由决策

        Args:
            ctx: 路由上下文
            current: 当前管线中已积累的路由决策

        Returns:
            始终返回 source="default" 的 RouteDecision
        """
        return RouteDecision(source="default")
