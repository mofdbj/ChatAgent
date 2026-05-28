"""构建 MCP 子系统"""

from __future__ import annotations

from typing import Optional
from loguru import logger

from backend.core.config import Settings
from backend.infrastructure.mcp.manager import MCPManager, build_mcp_manager


async def build_mcp_subsystem(settings: Settings) -> Optional[MCPManager]:
    """构建 MCP 管理器并启动连接（禁用或配置缺失时返回 None）"""
    manager = await build_mcp_manager(settings)
    if manager is None:
        logger.info("MCP: 已禁用或无可用配置")
    else:
        logger.info("MCP 子系统就绪")
    return manager
