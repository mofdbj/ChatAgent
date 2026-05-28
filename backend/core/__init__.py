"""基石层 —— 零业务逻辑，仅依赖 pydantic 和 loguru

提供配置、DI 容器、异常层级、日志四个基础设施。
"""

from backend.core.config import Settings, get_settings
from backend.core.errors import (
    ChatAgentError,
    ConfigurationError,
    ToolExecutionError,
    LLMError,
    GatewayError,
    CircuitBreakerOpenError,
)
from backend.core.logging import configure_logging

__all__ = [
    "Settings",
    "get_settings",
    "ChatAgentError",
    "ConfigurationError",
    "ToolExecutionError",
    "LLMError",
    "GatewayError",
    "CircuitBreakerOpenError",
    "configure_logging",
]
