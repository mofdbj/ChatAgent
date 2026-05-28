"""RouteDecision —— 路由管线的统一输出"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(slots=True)
class RouteDecision:
    """路由管线对入站消息的决策结果

    由每个 Stage 逐步累积。第一个设置 is_terminal=True 的 Stage 会短路后续阶段。
    """

    # —— 技能路由 ——
    skill_id: Optional[str] = None
    skill_manifest: Optional[dict[str, Any]] = None
    skill_source: str = "none"  # "trigger" | "llm" | "domain" | "command"

    # —— 模式路由 ——
    mode_id: Optional[str] = None

    # —— 注入 system prompt 的路由提示 ——
    routing_hint: str = ""

    # —— 是否需要先确认（定时任务消息） ——
    should_ack_first: bool = False

    # —— 终止标记 ——
    is_terminal: bool = False

    # —— 调试元数据 ——
    source: str = "default"
    confidence: float = 0.0

    @classmethod
    def default(cls) -> "RouteDecision":
        """返回默认（无特殊路由）决策"""
        return cls(source="default")

    @classmethod
    def terminal(cls, **kwargs) -> "RouteDecision":
        """返回终止决策（短路后续 Stage）"""
        return cls(is_terminal=True, **kwargs)
