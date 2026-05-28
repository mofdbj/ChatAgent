"""ChatAgent 统一异常层级"""

from __future__ import annotations


class ChatAgentError(Exception):
    """ChatAgent 异常树的根节点"""


class ConfigurationError(ChatAgentError):
    """必需的配置项缺失或无效"""


class ToolExecutionError(ChatAgentError):
    """工具执行失败（包装原始异常）"""

    def __init__(self, tool_name: str, detail: str) -> None:
        """初始化工具执行异常"""
        super().__init__(f"[{tool_name}] {detail}")
        self.tool_name = tool_name


class LLMError(ChatAgentError):
    """LLM 提供商返回错误或超时"""


class GatewayError(ChatAgentError):
    """消息网关启动、停止或发送失败"""


class CircuitBreakerOpenError(ChatAgentError):
    """MCP 服务器熔断器已断开，请求被拒绝"""
