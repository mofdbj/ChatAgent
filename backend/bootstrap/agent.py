"""Agent 工厂函数 —— ReAct + Plan-Execute-Replan"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, TYPE_CHECKING

from langchain_core.tools import BaseTool
from loguru import logger

from backend.domain.agent.loop import AgentLoop

if TYPE_CHECKING:
    from backend.domain.agent.plan.loop import PlanAgentLoop
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.skills.loader import SkillLoader
    from backend.infrastructure.llm.client import LLMClient
    from backend.infrastructure.llm.router import RouterLLM


def build_agent(
    *,
    llm: "LLMClient",
    tools: list[BaseTool],
    skill_loader: "SkillLoader",
    memory_manager: "MemoryManager",
    data_dir: Path,
    router_llm: Optional["RouterLLM"] = None,
) -> AgentLoop:
    """构建 ReAct AgentLoop

    Args:
        llm: LLM 客户端（Pro 模型）
        tools: 可用工具列表
        skill_loader: 技能加载器
        memory_manager: 记忆管理器
        data_dir: 数据目录, 存放 checkpoint 数据库
        router_llm: Flash LLM 意图路由器

    Returns:
        已配置的 AgentLoop 实例
    """
    logger.info(f"Agent 已构建 | tools={len(tools)}")
    return AgentLoop(
        llm=llm,
        tools=tools,
        skill_loader=skill_loader,
        memory_manager=memory_manager,
        data_dir=data_dir,
        router_llm=router_llm,
    )


def build_plan_agent(
    *,
    llm: "LLMClient",
    tools: list[BaseTool],
    skill_loader: "SkillLoader",
    memory_manager: "MemoryManager",
    data_dir: Path,
    router_llm: Optional["RouterLLM"] = None,
) -> "PlanAgentLoop":
    """构建 PlanAgentLoop（Plan-Execute-Replan 模式）

    与 build_agent 共享相同的依赖项，仅执行策略不同：
    ReAct Agent 使用单图内工具调用循环，Plan Agent 先规划后分步执行。

    Args:
        llm: LLM 客户端（Pro 模型）
        tools: 可用工具列表
        skill_loader: 技能加载器
        memory_manager: 记忆管理器
        data_dir: 数据目录, 存放 checkpoint 数据库
        router_llm: Flash LLM 意图路由器

    Returns:
        已配置的 PlanAgentLoop 实例
    """
    from backend.domain.agent.plan.loop import PlanAgentLoop

    logger.info(f"PlanAgent 已构建 | tools={len(tools)}")
    return PlanAgentLoop(
        llm=llm,
        tools=tools,
        skill_loader=skill_loader,
        memory_manager=memory_manager,
        data_dir=data_dir,
        router_llm=router_llm,
    )
