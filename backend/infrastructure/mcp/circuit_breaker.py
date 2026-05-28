"""MCP 服务连接熔断器

简单的三态熔断器：
  - closed（闭合）：正常状态，请求放行
  - open（断开）：连续失败 N 次后断开，拒绝请求
  - half_open（半开）：冷却时间到后允许一次试探请求
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

from loguru import logger


class CircuitState(str, Enum):
    """熔断器状态枚举

    CLOSED: 正常状态, 请求放行
    OPEN: 连续失败后断开, 拒绝请求
    HALF_OPEN: 冷却时间到后允许一次试探请求
    """
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(slots=True)
class CircuitBreaker:
    """MCP 服务器连接熔断器 —— 零外部依赖"""

    name: str
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0

    _state: CircuitState = CircuitState.CLOSED
    _failure_count: int = 0
    _last_failure_time: float = 0.0
    _last_success_time: float = 0.0

    @property
    def state(self) -> CircuitState:
        """当前状态（含自动状态迁移）"""
        self._maybe_transition()
        return self._state

    @property
    def is_open(self) -> bool:
        """是否处于断开状态"""
        return self.state is CircuitState.OPEN

    def _maybe_transition(self) -> None:
        """从 open → half_open 的自动迁移"""
        if self._state is CircuitState.OPEN:
            if time.monotonic() - self._last_failure_time >= self.cooldown_seconds:
                logger.info(f"熔断器 '{self.name}' 冷却完成，进入半开状态")
                self._state = CircuitState.HALF_OPEN

    def record_success(self) -> None:
        """记录一次成功"""
        self._failure_count = 0
        self._last_success_time = time.monotonic()
        if self._state is CircuitState.HALF_OPEN:
            logger.info(f"熔断器 '{self.name}' 半开试探成功，恢复闭合")
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """记录一次失败"""
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._state is CircuitState.HALF_OPEN:
            logger.warning(f"熔断器 '{self.name}' 半开试探失败，重新断开")
            self._state = CircuitState.OPEN
        elif self._failure_count >= self.failure_threshold:
            logger.error(
                f"熔断器 '{self.name}' 连续失败 {self._failure_count} 次，断开连接 | 冷却 {int(self.cooldown_seconds)} 秒"
            )
            self._state = CircuitState.OPEN

    def allow_request(self) -> bool:
        """当前是否允许通过请求"""
        return self.state is not CircuitState.OPEN

    def summary(self) -> dict:
        """返回熔断器状态摘要"""
        cooldown_remaining = 0.0
        if self._state is CircuitState.OPEN:
            cooldown_remaining = max(
                0.0,
                self.cooldown_seconds - (time.monotonic() - self._last_failure_time),
            )
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "cooldown_remaining": round(cooldown_remaining, 1),
        }
