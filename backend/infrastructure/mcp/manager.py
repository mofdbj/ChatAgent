"""MCP 客户端管理器 —— 管理多个 MCP 服务器的连接生命周期与工具发现"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool as MCPToolDef

from backend.core.config import Settings
from backend.infrastructure.mcp.connection import MCPServerConfig, load_mcp_config
from backend.infrastructure.mcp.circuit_breaker import CircuitBreaker


class MCPManager:
    """MCP 客户端管理器 —— 管理多服务器连接、工具发现与熔断器保护"""

    def __init__(self, config_path: Path) -> None:
        """初始化 MCP 客户端管理器

        Args:
            config_path: MCP 配置文件路径 (.mcp.json)
        """
        self._config_path = config_path
        self._configs: list[MCPServerConfig] = []
        self._exit_stack: AsyncExitStack | None = None
        self._sessions: dict[str, ClientSession] = {}
        self._tools: list[tuple[str, MCPToolDef, ClientSession]] = []
        self._breakers: dict[str, CircuitBreaker] = {}
        self._initialized: bool = False
        self._lock = asyncio.Lock()

    # =========================================================================
    # 属性
    # =========================================================================

    @property
    def tools(self) -> list[tuple[str, MCPToolDef, ClientSession]]:
        """已发现的 MCP 工具列表，每项为 (server_name, tool_def, session)"""
        return list(self._tools)

    @property
    def is_initialized(self) -> bool:
        """是否已完成初始化"""
        return self._initialized

    @property
    def breaker_status(self) -> dict[str, dict]:
        """所有熔断器的状态摘要"""
        return {name: b.summary() for name, b in self._breakers.items()}

    # =========================================================================
    # 生命周期
    # =========================================================================

    async def start(self, config_path: Path | None = None) -> None:
        """启动时连接所有配置的 MCP 服务器并发现工具

        Args:
            config_path: 可选覆盖配置文件路径
        """
        async with self._lock:
            if self._initialized:
                return

            self._configs = load_mcp_config(config_path or self._config_path)
            if not self._configs:
                logger.info("未配置 MCP 服务器，跳过初始化")
                self._initialized = True
                return

            self._exit_stack = AsyncExitStack()

            for config in self._configs:
                try:
                    session = await self._connect_server(config)
                    self._sessions[config.name] = session
                    server_tools = await self._discover_tools(config.name, session)
                    for tool_def in server_tools:
                        self._tools.append((config.name, tool_def, session))
                    logger.info(
                        f"MCP 服务器已连接 | server={config.name}, tools={len(server_tools)}"
                    )
                except Exception as e:
                    logger.error(f"连接 MCP 服务器失败 | server={config.name}: {e}")

            self._initialized = True
            logger.info(
                f"MCP 初始化完成 | servers={len(self._sessions)}, total_tools={len(self._tools)}"
            )

    async def stop(self) -> None:
        """关闭所有 MCP 连接并释放资源"""
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
                logger.info(f"MCP 关闭完成 | closed {len(self._sessions)} sessions")
            except Exception as e:
                logger.error(f"MCP 关闭出错: {e}")
            finally:
                self._exit_stack = None
                self._sessions.clear()
                self._tools.clear()
                self._initialized = False

    # =========================================================================
    # 工具查询
    # =========================================================================

    def list_tools(self) -> list[tuple[str, MCPToolDef, ClientSession]]:
        """列出所有已发现的 MCP 工具"""
        return list(self._tools)

    def get_session(self, server_name: str) -> ClientSession | None:
        """按服务器名获取 session"""
        return self._sessions.get(server_name)

    # =========================================================================
    # 内部方法
    # =========================================================================

    async def _connect_server(self, config: MCPServerConfig) -> ClientSession:
        """与单个 MCP 服务器建立 stdio 连接（含熔断器保护）"""
        breaker = self._breakers.setdefault(config.name, CircuitBreaker(name=config.name))

        if not breaker.allow_request():
            raise RuntimeError(
                f"MCP 服务器 '{config.name}' 熔断器已断开，"
                f"剩余冷却 {breaker.summary()['cooldown_remaining']} 秒"
            )

        try:
            server_params = StdioServerParameters(
                command=config.command,
                args=config.args,
                env=config.env if config.env else None,
            )

            transport = await self._exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            read_stream, write_stream = transport

            session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )

            await session.initialize()
            breaker.record_success()
            logger.debug(f"MCP 会话已初始化 | server={config.name}")
            return session
        except Exception:
            breaker.record_failure()
            raise

    async def _discover_tools(
        self, server_name: str, session: ClientSession
    ) -> list[MCPToolDef]:
        """列出服务器工具"""
        response = await session.list_tools()
        tools: list[MCPToolDef] = []
        for tool_def in response.tools:
            tools.append(tool_def)
            logger.debug(f"发现 MCP 工具 | server={server_name}, tool={tool_def.name}")
        return tools


async def build_mcp_manager(settings: Settings) -> MCPManager | None:
    """工厂函数：构建 MCP 管理器并启动连接

    Args:
        settings: 应用配置

    Returns:
        MCPManager 实例，MCP 禁用或配置缺失时返回 None
    """
    if not settings.mcp.enabled:
        return None

    config_path = Path(settings.mcp.config_path)
    if not config_path.exists():
        logger.info(f"MCP: 未找到配置文件 {config_path} —— 跳过")
        return None

    manager = MCPManager(config_path)
    await manager.start()
    return manager
