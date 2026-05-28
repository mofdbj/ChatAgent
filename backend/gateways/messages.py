"""所有网关使用的归一化消息类型"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass(slots=True)
class DeliveryTarget:
    """出站消息的投递目标"""

    platform: str
    target_type: str  # "user" | "group" | "channel"
    target_id: str
    display_name: str = ""

    def describe(self) -> str:
        """返回投递目标的人类可读描述"""
        return f"{self.platform}:{self.target_type}:{self.target_id}"


@dataclass(slots=True)
class IncomingMessage:
    """Agent 从任何通道收到的消息"""

    platform: str
    channel_id: str
    user_id: str
    message_id: str
    text: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    reply_target: Optional[DeliveryTarget] = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class OutgoingMessage:
    """Agent 要发送到通道的消息"""

    target: DeliveryTarget
    text: str = ""
    reply_to_message_id: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)
