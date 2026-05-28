"""MCP 服务器配置加载器

读取 .mcp.json 中的 MCP 服务器配置，并解析环境变量占位符。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class MCPServerConfig:
    """单个 MCP 服务器的启动配置"""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


def _resolve_env_vars(env_dict: dict[str, str]) -> dict[str, str]:
    """替换环境变量占位符 ${VAR} 和 $VAR"""

    def replacer(match: re.Match) -> str:
        var_name = match.group(1) or match.group(2)
        return os.environ.get(var_name, "")

    resolved: dict[str, str] = {}
    for key, value in env_dict.items():
        resolved[key] = re.sub(
            r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
            replacer,
            value,
        )
    return resolved


def load_mcp_config(config_path: Path | None = None) -> list[MCPServerConfig]:
    """加载 .mcp.json 中的 MCP 服务器配置

    Args:
        config_path: 配置文件路径，为 None 时查找项目根目录的 .mcp.json

    Returns:
        MCP 服务器配置列表
    """
    if config_path is None:
        config_path = Path(".mcp.json")

    if not config_path.exists():
        logger.info(f"未找到 MCP 配置文件 | path={config_path}，跳过加载")
        return []

    try:
        with open(config_path, encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error(f"读取 MCP 配置文件失败: {e}")
        return []

    servers = raw.get("mcpServers", {})
    if not servers:
        logger.info("MCP 配置文件中未定义 mcpServers")
        return []

    configs: list[MCPServerConfig] = []
    for name, server_def in servers.items():
        if not isinstance(server_def, dict):
            logger.warning(f"跳过无效的 MCP 服务器配置: {name}")
            continue
        command = server_def.get("command", "")
        if not command:
            logger.warning(f"跳过 MCP 服务器 {name}: 未指定 command")
            continue

        configs.append(MCPServerConfig(
            name=name,
            command=command,
            args=server_def.get("args", []),
            env=_resolve_env_vars(server_def.get("env", {})),
        ))

    logger.info(f"已加载 {len(configs)} 个 MCP 服务器配置 | path={config_path}")
    return configs
