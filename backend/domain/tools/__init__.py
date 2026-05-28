"""Agent 工具 —— 内置工具自动发现 + MCP 工具注册

自动发现 builtin/ 子包中所有 @tool 装饰器修饰的工具实例。
MCP 工具通过 add_mcp_tools() 注册到全局工具列表。
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from pathlib import Path

from langchain_core.tools import BaseTool
from loguru import logger


def _discover_builtin_tools() -> list[BaseTool]:
    """自动发现 builtin/ 子包中的 BaseTool 实例

    递归扫描 builtin/ 目录下的所有 Python 模块，
    收集用 @tool 装饰器修饰的函数（即 BaseTool 实例）。
    """
    from backend.domain.tools import builtin as _builtin_pkg

    collected: list[BaseTool] = []
    builtin_path = str(Path(_builtin_pkg.__path__[0]))

    for _, module_name, ispkg in pkgutil.iter_modules([builtin_path]):
        if module_name.startswith("_"):
            continue
        try:
            full_name = f"backend.domain.tools.builtin.{module_name}"
            module = importlib.import_module(full_name)
            for _, obj in inspect.getmembers(module):
                if isinstance(obj, BaseTool):
                    collected.append(obj)
        except Exception:
            pass

    return collected


# 自动发现所有内置工具
tools: list[BaseTool] = _discover_builtin_tools()
logger.info(f"已发现 {len(tools)} 个内置工具")


def add_mcp_tools(mcp_tools: list[BaseTool]) -> None:
    """注册 MCP 发现的工具到全局列表

    通过双下划线前缀识别并替换旧的 MCP 工具。
    """
    kept = [t for t in tools if "__" not in t.name]
    tools.clear()
    tools.extend(kept)
    tools.extend(mcp_tools)
    logger.info(f"已注册 {len(mcp_tools)} 个 MCP 工具 | 工具总数: {len(tools)}")


__all__ = ["tools", "add_mcp_tools"]
