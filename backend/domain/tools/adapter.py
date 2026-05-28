"""MCP 工具 → LangChain StructuredTool 适配器

按稳定版 ChatAgent 模式：动态生成 Pydantic 模型作为 args_schema。
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.tools import StructuredTool
from loguru import logger
from mcp.client.session import ClientSession
from mcp.types import Tool
from pydantic import BaseModel, create_model


def _json_schema_to_pydantic(
    tool_name: str,
    input_schema: dict[str, Any],
) -> type[BaseModel]:
    """将 JSON Schema 转为动态 Pydantic 模型"""
    type_map: dict[str, tuple[type, Any]] = {
        "string": (str, ...),
        "number": (float, ...),
        "integer": (int, ...),
        "boolean": (bool, ...),
        "array": (list, ...),
        "object": (dict, ...),
    }

    properties = input_schema.get("properties", {})
    required: set[str] = set(input_schema.get("required", []))

    if not properties:
        return create_model(f"{tool_name}_Input", __base__=BaseModel)

    fields: dict[str, tuple[type, Any]] = {}
    for prop_name, prop_schema in properties.items():
        json_type = prop_schema.get("type", "string")
        field_type, default = type_map.get(json_type, (str, ...))
        if prop_name not in required:
            fields[prop_name] = (field_type | None, None)
        else:
            fields[prop_name] = (field_type, ...)

    return create_model(f"{tool_name}_Input", __base__=BaseModel, **fields)


def create_mcp_tool(
    server_name: str,
    tool_def: Tool,
    session: ClientSession,
) -> StructuredTool:
    """将 MCP 工具定义封装为 LangChain StructuredTool

    Args:
        server_name: MCP 服务器名称
        tool_def: MCP 工具定义
        session: 活跃的 MCP ClientSession

    Returns:
        LangChain StructuredTool 实例
    """
    tool_name = f"{server_name}__{tool_def.name}"
    description = tool_def.description or f"MCP tool: {tool_def.name}"
    full_description = f"[MCP Server: {server_name}] {description}"

    try:
        args_schema = _json_schema_to_pydantic(tool_name, tool_def.inputSchema)
    except Exception as e:
        logger.warning(f"创建 MCP 工具 schema 失败 | tool={tool_name}: {e}，使用空 schema")
        args_schema = create_model(f"{tool_name}_Input", __base__=BaseModel)

    async def _arun(**kwargs: Any) -> str:
        """通过 MCP session 异步调用工具"""
        call_args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            logger.debug(
                f"MCP 工具调用 | server={server_name}, tool={tool_def.name}"
            )
            result = await session.call_tool(tool_def.name, arguments=call_args)

            texts: list[str] = []
            for content_item in result.content:
                if hasattr(content_item, "text"):
                    texts.append(content_item.text)
                else:
                    texts.append(str(content_item))
            return "\n".join(texts) if texts else str(result)
        except Exception as e:
            logger.error(
                f"MCP 工具调用失败 | server={server_name}, tool={tool_def.name}: {e}"
            )
            return f"调用 MCP 工具 '{tool_def.name}' 出错: {e}"

    def _run(**kwargs: Any) -> str:
        """同步封装"""
        call_args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, _arun(**call_args))
                    return future.result(timeout=60)
            return loop.run_until_complete(_arun(**call_args))
        except RuntimeError:
            return asyncio.run(_arun(**call_args))

    return StructuredTool(
        name=tool_name,
        description=full_description,
        args_schema=args_schema,
        func=_run,
        coroutine=_arun,
    )
