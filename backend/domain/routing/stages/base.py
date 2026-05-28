"""RouteStage —— 路由管线 Stage 抽象基类"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from backend.domain.routing.decision import RouteDecision


@dataclass(slots=True)
class RouteContext:
    """传递给每个 Stage 的不可变上下文"""

    text: str
    session_id: str
    platform: str
    user_id: str


class RouteStage(abc.ABC):
    """路由管线中的一个决策步骤

    子类覆盖 evaluate()，返回 RouteDecision。
    设置 is_terminal=True 可短路后续 Stage。
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """人类可读名称（用于日志/调试）"""
        ...

    @abc.abstractmethod
    async def evaluate(
        self,
        ctx: RouteContext,
        current: "RouteDecision",
    ) -> "RouteDecision":
        """评估此阶段

        Args:
            ctx: 消息上下文
            current: 前面 Stage 累积的决策

        Returns:
            要合并到累积器的 RouteDecision
        """
        ...
