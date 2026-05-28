"""Flash-LLM 意图路由（LangChain 版本）

使用廉价快速模型在 Pro 模型之前分类用户意图。
Fail-soft：错误返回空决策，不阻塞管线。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import HumanMessage
from loguru import logger


@dataclass(slots=True)
class RouterDecision:
    """Flash 模型对用户消息的分类结果"""

    recommended_skill: Optional[str] = None
    recommended_mode: Optional[str] = None
    confidence: float = 0.0
    source: str = "empty"


def empty_decision(reason: str = "disabled") -> RouterDecision:
    """返回空决策（路由不可用时使用）"""
    return RouterDecision(source=reason)


class RouterLLM:
    """Flash 路由 —— 在 Pro 模型之前分类用户意图"""

    def __init__(self, *, chat_openai, router_model: str, timeout: float = 5.0) -> None:
        """初始化 Flash 路由 LLM

        Args:
            chat_openai: ChatOpenAI 实例, 用于调用快速分类模型
            router_model: 路由模型名称
            timeout: 请求超时时间(秒), 默认 5.0
        """
        self._llm = chat_openai
        self._model = router_model
        self._timeout = timeout

    async def route(
        self,
        user_text: str,
        *,
        skills: list | None = None,
        modes: list | None = None,
    ) -> RouterDecision:
        """分类用户消息，失败时返回空决策"""
        skills = skills or []
        modes = modes or []

        if not skills and not modes:
            return empty_decision("no_catalog")

        prompt = self._build_prompt(user_text, skills, modes)
        try:
            resp = await self._llm.ainvoke([HumanMessage(content=prompt)])
            return self._parse(resp.content)
        except Exception as exc:
            logger.warning(f"路由 LLM 失败（降级放行）: {exc}")
            return empty_decision("error")

    def _build_prompt(self, text: str, skills: list, modes: list) -> str:
        """构建分类 prompt

        兼容两种 skills 格式:
          - SkillLoader.list() 返回 list[dict]  (键: "id", "description", "name")
          - 其他调用方可能传入对象类型
        """
        lines = [
            "Classify this user message. Return JSON:",
            '  {"skill_id": "..." or null, "mode_id": "..." or null, "confidence": 0.0-1.0}',
            "",
            "Available skills:",
        ]

        def _extract_id(item) -> str:
            if isinstance(item, dict):
                return item.get("id", "") or item.get("name", "")
            return getattr(item, "skill_id", "") or getattr(item, "id", "") or getattr(item, "name", "")

        def _extract_desc(item) -> str:
            if isinstance(item, dict):
                return item.get("description", "")
            return getattr(item, "description", "")

        for s in skills:
            sid = _extract_id(s)
            desc = _extract_desc(s)
            lines.append(f"  - {sid}: {desc}")
        lines.append("")
        lines.append("Available modes:")
        for m in modes:
            mid = _extract_id(m)
            desc = _extract_desc(m)
            lines.append(f"  - {mid}: {desc}")
        lines.append("")
        lines.append(f"User message: {text}")
        return "\n".join(lines)

    def _parse(self, content: str) -> RouterDecision:
        """解析 LLM 返回的 JSON 分类结果"""
        try:
            data = json.loads(content)
            return RouterDecision(
                recommended_skill=data.get("skill_id"),
                recommended_mode=data.get("mode_id"),
                confidence=float(data.get("confidence", 0)),
                source="llm",
            )
        except Exception:
            return empty_decision("parse_error")
