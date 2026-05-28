"""命令拦截阶段 —— 拦截以 "/" 开头的消息"""

from __future__ import annotations

from backend.domain.routing.decision import RouteDecision
from backend.domain.routing.stages.base import RouteContext, RouteStage


class CommandStage(RouteStage):
    """消息以 '/' 开头 → 标记为命令并短路管线

    此类命令由 Agent 的通用推理能力处理, 无需特定技能路由。
    """

    @property
    def name(self) -> str:
        """Stage 名称"""
        return "command"

    async def evaluate(
        self, ctx: RouteContext, current: RouteDecision
    ) -> RouteDecision:
        """拦截以 '/' 开头的消息, 将其视为命令路由

        Args:
            ctx: 路由上下文, 包含用户文本
            current: 当前管线中已积累的路由决策

        Returns:
            若消息以 '/' 开头则返回 terminal RouteDecision, 否则返回 default
        """
        text = ctx.text.strip()
        if text.startswith("/"):
            return RouteDecision.terminal(
                skill_id="command",
                skill_source="command",
                routing_hint=f"[命令] {text}",
            )
        return RouteDecision.default()
