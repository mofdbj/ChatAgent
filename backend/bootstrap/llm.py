"""构建 LLM 客户端"""

from __future__ import annotations

from loguru import logger

from backend.core.config import Settings
from backend.infrastructure.llm.client import LLMClient


def build_llm(settings: Settings) -> LLMClient:
    """构建主 LLM 客户端"""
    client = LLMClient(settings.llm)
    logger.info(
        f"LLM 客户端已构建 | model={settings.llm.model_name}, base_url={settings.llm.base_url}"
    )
    return client

