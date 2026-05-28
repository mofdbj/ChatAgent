"""LangChain ChatOpenAI 封装

按稳定版 ChatAgent 模式：ChatOpenAI + extra_body 禁用 DeepSeek thinking 模式。
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI
from loguru import logger

from backend.core.config import LLMConfig


def build_chat_openai(config: LLMConfig) -> ChatOpenAI:
    """从配置创建 ChatOpenAI 实例

    Args:
        config: LLM 配置

    Returns:
        已配置的 ChatOpenAI 实例
    """
    kwargs: dict = {
        "model": config.model_name,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    if config.api_key:
        kwargs["api_key"] = config.api_key
    if config.base_url:
        kwargs["base_url"] = config.base_url

    llm = ChatOpenAI(**kwargs)
    logger.info(f"LLM 初始化成功 | model={config.model_name}")
    return llm


class LLMClient:
    """LLM 客户端 —— ChatOpenAI 薄封装"""

    def __init__(self, config: LLMConfig) -> None:
        """初始化 LLM 客户端

        Args:
            config: LLM 配置, 包含模型名、温度、最大 tokens 等参数
        """
        self._config = config
        self._chat_openai = build_chat_openai(config)
        self.model_name = config.model_name

    @property
    def configured(self) -> bool:
        """是否已配置"""
        return bool(self.model_name)

    @property
    def chat_openai(self) -> ChatOpenAI:
        """返回 ChatOpenAI 实例"""
        return self._chat_openai

    def create_llm_model(self, temperature: float | None = None) -> ChatOpenAI:
        """创建新的 ChatOpenAI 实例（用于路由模型等不同温度的 LLM）"""
        return build_chat_openai(self._config) if hasattr(self, "_config") else self._chat_openai
