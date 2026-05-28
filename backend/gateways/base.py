"""抽象网关接口 —— 所有通道适配器继承此类

适配器不直接访问 AgentLoop。入站消息通过注入的 handler 传递；
出站消息通过 send() 从分发器到达。

具体的通道适配器（如 Webhook / WeChat / 企业微信等）应放置在
gateways/adapters/ 目录中并继承 MessageGateway 基类。
"""

from __future__ import annotations

import abc
from typing import Awaitable, Callable

from backend.gateways.messages import IncomingMessage, OutgoingMessage

AgentHandler = Callable[[IncomingMessage], Awaitable[None]]


class MessageGateway(abc.ABC):
    """所有通道适配器的基类"""

    platform: str = "base"
    kind: str = "base"

    def __init__(self, handler: AgentHandler) -> None:
        """初始化消息网关适配器

        Args:
            handler: Agent 消息处理回调, 入站消息通过此回调传递给 Agent
        """
        self._handler = handler

    @abc.abstractmethod
    async def start(self) -> None:
        """启动适配器（轮询、WebSocket、webhook 注册等）"""

    @abc.abstractmethod
    async def stop(self) -> None:
        """停止适配器，释放资源"""

    @abc.abstractmethod
    async def send(self, message: OutgoingMessage) -> None:
        """通过此通道投递消息"""

    async def emit(self, message: IncomingMessage) -> None:
        """适配器调用此方法将入站消息交给 Agent"""
        await self._handler(message)

    def is_configured(self) -> bool:
        """返回 True 表示适配器有所需凭据"""
        return True
