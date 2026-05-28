"""GatewayManager —— 通道适配器的注册 + 分发中心"""

from __future__ import annotations

import asyncio

from loguru import logger

from backend.gateways.base import AgentHandler, MessageGateway
from backend.gateways.messages import IncomingMessage, OutgoingMessage


class GatewayManager:
    """拥有所有通道适配器，路由消息，执行每用户并发控制"""

    def __init__(
        self,
        agent_handler: AgentHandler,
        *,
        per_user_concurrency: int = 3,
    ) -> None:
        """初始化网关管理器

        Args:
            agent_handler: Agent 消息处理回调
            per_user_concurrency: 每用户最大并发消息数, 默认 3
        """
        self._agent_handler = agent_handler
        self._gateways: dict[str, MessageGateway] = {}
        self._started: bool = False
        self._per_user_concurrency = max(1, int(per_user_concurrency))
        self._user_semaphores: dict[str, asyncio.Semaphore] = {}
        self._creation_lock = asyncio.Lock()

    # =========================================================================
    # 注册
    # =========================================================================

    def register(self, gateway: MessageGateway) -> None:
        """注册一个通道适配器"""
        if gateway.platform in self._gateways:
            raise ValueError(f"网关已注册: {gateway.platform}")
        self._gateways[gateway.platform] = gateway
        logger.info(f"网关已注册: {gateway.platform}")

    def get(self, platform: str) -> MessageGateway | None:
        """按平台名获取网关"""
        return self._gateways.get(platform)

    @property
    def platforms(self) -> tuple[str, ...]:
        """所有已注册的平台名"""
        return tuple(self._gateways.keys())

    # =========================================================================
    # 生命周期
    # =========================================================================

    async def start(self) -> None:
        """启动所有已注册的网关"""
        if self._started:
            return
        if not self._gateways:
            logger.info("无注册网关 —— 无头模式")
            self._started = True
            return
        await asyncio.gather(*(gw.start() for gw in self._gateways.values()))
        self._started = True
        logger.info(f"网关管理器已启动: {list(self._gateways)}")

    async def stop(self) -> None:
        """停止所有网关"""
        if not self._started:
            return
        results = await asyncio.gather(
            *(gw.stop() for gw in self._gateways.values()), return_exceptions=True,
        )
        for platform, result in zip(self._gateways.keys(), results):
            if isinstance(result, Exception):
                logger.warning(f"网关 '{platform}' 停止异常: {result}")
        self._started = False

    # =========================================================================
    # 分发
    # =========================================================================

    async def handle_incoming(self, message: IncomingMessage) -> None:
        """适配器入口 —— 执行每用户并发限制"""
        sem = await self._get_semaphore(message)
        async with sem:
            await self._agent_handler(message)

    async def dispatch(self, message: OutgoingMessage) -> None:
        """通过合适的网关投递消息"""
        gw = self._gateways.get(message.target.platform)
        if gw is None:
            logger.warning(f"平台 '{message.target.platform}' 无网关 —— 丢弃消息")
            return
        await gw.send(message)

    # =========================================================================
    # 内部
    # =========================================================================

    async def _get_semaphore(self, message: IncomingMessage) -> asyncio.Semaphore:
        """获取用户的信号量（按需创建）"""
        key = f"{message.platform}:{message.user_id or '_anonymous_'}"
        sem = self._user_semaphores.get(key)
        if sem is not None:
            return sem
        async with self._creation_lock:
            sem = self._user_semaphores.get(key)
            if sem is None:
                sem = asyncio.Semaphore(self._per_user_concurrency)
                self._user_semaphores[key] = sem
        return sem
