"""TurnPreparer —— 从原始 IncomingMessage 组装 PreparedTurn

职责：
  1. 意图路由分类
  2. 技能匹配 + system prompt 拼接
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.routing.decision import RouteDecision
    from backend.domain.routing.pipeline import MessageRouter
    from backend.domain.skills.loader import SkillLoader
    from backend.gateways.messages import DeliveryTarget, IncomingMessage, OutgoingMessage


@dataclass(slots=True)
class PreparedTurn:
    """工具循环消费的完整回合数据"""

    user_text: str
    session_id: str
    platform: str
    user_id: str
    reply_target: "DeliveryTarget"
    system_prompt: str = ""
    routed_skill_id: Optional[str] = None
    early_reply: Optional["OutgoingMessage"] = None


class TurnPreparer:
    """从原始消息构建 PreparedTurn"""

    def __init__(
        self,
        *,
        memory: "MemoryManager",
        skill_loader: "SkillLoader",
        router: "MessageRouter",
    ) -> None:
        """初始化回合准备器"""
        self._memory = memory
        self._skill_loader = skill_loader
        self._router = router

    async def prepare(
        self,
        message: "IncomingMessage",
        text: str,
        session_id: str,
        user_id: str = "anonymous",
    ) -> PreparedTurn:
        """组装回合数据，提前退出时返回 early_reply

        Args:
            message: 入站消息
            text: 消息文本
            session_id: 会话 ID(LangGraph thread_id)
            user_id: 用户 ID(跨 session 持久标识)

        Returns:
            PreparedTurn 实例
        """
        # 1. 路由意图分类
        decision = await self._router.route(message, session_id)

        # 2. 记录本轮激活的技能（跨轮复用）
        if decision.skill_id:
            self._memory.set_latest_skill_hint(session_id, decision.skill_id)

        # 3. 构建 system prompt(含用户级记忆)
        system_prompt = self._build_system_prompt(decision, session_id, user_id)

        return PreparedTurn(
            user_text=text,
            session_id=session_id,
            platform=message.platform,
            user_id=message.user_id,
            reply_target=message.reply_target,
            system_prompt=system_prompt,
            routed_skill_id=decision.skill_id,
        )

    # =========================================================================
    # 内部步骤
    # =========================================================================

    def _build_system_prompt(
        self, decision: "RouteDecision", session_id: str, user_id: str = "anonymous"
    ) -> str:
        """拼接基础 prompt + 技能指令 + 用户级记忆快照 + 路由提示"""
        parts: list[str] = [self._base_system_prompt()]

        # 注入技能指令
        if decision.skill_id and decision.skill_manifest:
            skill_name = decision.skill_manifest.get("name", decision.skill_id)
            parts.append(f"\n## 已激活技能: {skill_name}")
            body = decision.skill_manifest.get("body", "")
            if body:
                parts.append(body)
            system_prompt = decision.skill_manifest.get("system_prompt", "")
            if system_prompt:
                parts.append(f"**指令:** {system_prompt}")

        # 注入用户级记忆快照(按 user_id 过滤)
        mem_block = self._memory.build_system_prompt_block(user_id)
        if mem_block:
            parts.append(f"\n<memory-context>\n{mem_block}\n</memory-context>")

        # 注入路由提示（来自 Flash LLM 或领域规则）
        if decision.routing_hint:
            parts.append(f"\n{decision.routing_hint}")

        return "\n".join(parts)

    def _base_system_prompt(self) -> str:
        """返回基础 system prompt"""
        return (
            "你是 ChatAgent，一个专业、准确、简洁的 AI 助手。"
            "你可以使用工具来搜索网页、读取文件、管理知识库等。"
        )
