"""技能触发阶段 —— 将用户消息与已注册技能的关键词匹配"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from loguru import logger

from backend.domain.routing.decision import RouteDecision
from backend.domain.routing.stages.base import RouteContext, RouteStage

if TYPE_CHECKING:
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.skills.loader import SkillLoader

# MCP 管理意图标记 —— 绕过一般技能路由
_MCP_MANAGE_MARKERS = ("mcp", "mcp server")

# 定时任务标记 —— 微信平台"先确认"
_ACK_FIRST_MARKERS = ("daily", "weekly", "report")


class SkillTriggerStage(RouteStage):
    """将用户消息与技能触发模式匹配

    匹配成功时加载技能清单并设为终止 —— 不再运行后续 Stage。
    """

    def __init__(
        self,
        *,
        skill_loader: Optional["SkillLoader"] = None,
        memory_manager: Optional["MemoryManager"] = None,
    ) -> None:
        """初始化技能触发阶段"""
        self._skill_loader = skill_loader
        self._memory = memory_manager

    @property
    def name(self) -> str:
        """Stage 名称"""
        return "skill_trigger"

    async def evaluate(
        self, ctx: RouteContext, current: RouteDecision
    ) -> RouteDecision:
        """将用户消息与已注册技能的触发词进行匹配

        匹配成功时加载技能清单并设为终止决策, 不再运行后续 Stage.
        MCP 管理意图和定时任务标记会被特殊处理.

        Args:
            ctx: 路由上下文, 包含用户文本和平台信息
            current: 当前管线中已积累的路由决策

        Returns:
            匹配成功返回 terminal RouteDecision, 否则返回 default
        """
        if self._skill_loader is None:
            return RouteDecision.default()

        text_lower = ctx.text.lower()

        # MCP 管理意图不参与技能路由
        if any(marker in text_lower for marker in _MCP_MANAGE_MARKERS):
            logger.info("[路由] MCP 管理意图，绕过技能触发")
            return RouteDecision.default()

        # 定时任务标记
        should_ack = ctx.platform == "weixin" and any(
            marker in text_lower for marker in _ACK_FIRST_MARKERS
        )

        # 遍历技能的触发词
        for manifest in self._skill_loader.list():
            if self._matches_trigger(text_lower, manifest):
                skill_id = manifest.get("id", "")
                logger.info(f"[路由] 技能 '{skill_id}' 触发")
                return RouteDecision.terminal(
                    skill_id=skill_id,
                    skill_manifest=manifest,
                    skill_source="trigger",
                    should_ack_first=should_ack,
                )

        # 无触发词命中时，尝试复用上一轮的技能（跨轮延续）
        if self._memory is not None:
            hint_skill_id = self._memory.latest_skill_hint(ctx.session_id)
            if hint_skill_id and self._skill_loader is not None:
                manifest = self._skill_loader.get(hint_skill_id)
                if manifest is not None:
                    logger.info(f"[路由] 复用上一轮技能: {hint_skill_id}")
                    return RouteDecision(
                        skill_id=hint_skill_id,
                        skill_manifest=manifest,
                        skill_source="trigger",
                        should_ack_first=should_ack,
                        # 非终端：后续 LLM 路由可覆盖此决策
                    )

        return RouteDecision(should_ack_first=should_ack)

    def _matches_trigger(self, text: str, manifest: dict) -> bool:
        """检查文本是否匹配技能清单中的触发词"""
        triggers = manifest.get("triggers", [])
        if isinstance(triggers, str):
            triggers = [triggers]
        return any(t.lower() in text for t in triggers)
