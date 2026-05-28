"""依赖注入容器 —— AppContainer

所有长生命周期服务由一个 @dataclass + @cached_property 管理。
app.py 只有约 50 行，因为所有装配复杂度都在这里。

设计规则：
  1. 零业务逻辑 —— 属性全部委托给 bootstrap/ 的工厂函数
  2. 线性依赖顺序 —— 每个属性只读取声明在它之上的属性
  3. 懒加载 —— 首次访问时才构建，测试可在构建前替换任意属性
  4. Fail-soft —— MCP 等可选服务失败不崩溃
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Optional

from loguru import logger

from backend.core.config import Settings

if TYPE_CHECKING:
    from backend.domain.agent.loop import AgentLoop
    from backend.domain.agent.plan.loop import PlanAgentLoop
    from backend.domain.memory.manager import MemoryManager
    from backend.domain.memory.store import MemoryStore
    from backend.domain.skills.loader import SkillLoader
    from backend.gateways.manager import GatewayManager
    from backend.infrastructure.embedding.huggingface import HuggingFaceEmbedding
    from backend.infrastructure.llm.client import LLMClient
    from backend.infrastructure.llm.router import RouterLLM
    from backend.infrastructure.mcp.manager import MCPManager
    from backend.infrastructure.milvus.store import MilvusStore
    from backend.infrastructure.splitter.splitter import Splitter


@dataclass
class AppContainer:
    """拥有应用中所有长生命周期服务"""

    settings: Settings

    # 内部状态
    _started: bool = field(default=False, init=False)
    _background_tasks: set[asyncio.Task] = field(default_factory=set, init=False)

    # =========================================================================
    # Layer 1 — 基础设施（不依赖任何领域服务）
    # =========================================================================

    @cached_property
    def llm(self) -> "LLMClient":
        """主 LLM 客户端"""
        from backend.bootstrap.llm import build_llm

        return build_llm(self.settings)

    @cached_property
    def splitter(self) -> "Splitter":
        """文档分割器"""
        from backend.infrastructure.splitter.splitter import Splitter

        return Splitter(self.settings.splitter)

    @cached_property
    def embedding(self) -> "HuggingFaceEmbedding":
        """本地 HuggingFace Embedding 服务"""
        from backend.infrastructure.embedding.huggingface import HuggingFaceEmbedding

        return HuggingFaceEmbedding(self.settings.embeddings)

    @cached_property
    def milvus_store(self) -> Optional["MilvusStore"]:
        """Milvus 向量存储（依赖 embedding）

        连接失败时返回 None，知识库功能自动降级，不阻塞应用启动。
        """
        from backend.infrastructure.milvus.store import MilvusStore

        try:
            store = MilvusStore(self.settings.milvus, embedding_fn=self.embedding)
            store.connect()
            return store
        except Exception as exc:
            logger.warning(f"Milvus 不可用，知识库功能已禁用: {exc}")
            return None

    @cached_property
    def mcp_manager(self) -> Optional["MCPManager"]:
        """MCP 多服务器管理器

        MCP 需要异步初始化, 因此实际实例在 start() 中异步构建,
        存储在 self._mcp_manager 中。本属性始终返回 None,
        仅用于类型标注占位。外部代码应通过 app.state.container
        的 _mcp_manager 属性访问已初始化的实例。
        """
        return None

    # =========================================================================
    # Layer 2 — 领域服务
    # =========================================================================

    @cached_property
    def skill_loader(self) -> "SkillLoader":
        """技能文件系统加载器"""
        from backend.bootstrap.skills import build_skill_subsystem

        return build_skill_subsystem(self.settings)

    @cached_property
    def memory_store(self) -> "MemoryStore":
        """SQLite 记忆持久化存储"""
        from backend.bootstrap.memory import build_memory_subsystem

        store, manager = build_memory_subsystem(self.settings)
        self._memory_manager = manager
        return store

    @cached_property
    def memory_manager(self) -> "MemoryManager":
        """记忆管理器门面"""
        if not hasattr(self, "_memory_manager"):
            _ = self.memory_store
        return self._memory_manager

    @cached_property
    def router_llm(self) -> Optional["RouterLLM"]:
        """Flash LLM 意图路由（双模型架构：router → pro）

        使用廉价快速的 Flash 模型在 Pro 模型之前分类用户意图。
        router_model 未配置时自动回退到 model_name。
        """
        from backend.core.config import LLMConfig
        from backend.infrastructure.llm.client import build_chat_openai
        from backend.infrastructure.llm.router import RouterLLM

        router_model = self.settings.llm.router_model or self.settings.llm.model_name
        router_config = LLMConfig(
            model_name=router_model,
            base_url=self.settings.llm.base_url,
            api_key=self.settings.llm.api_key,
            temperature=0.0,
            max_tokens=256,
            timeout_seconds=self.settings.llm.timeout_seconds,
        )
        chat = build_chat_openai(router_config)
        logger.info(
            f"LLM 路由已启用 | router={router_model}, pro={self.settings.llm.model_name}"
        )
        return RouterLLM(chat_openai=chat, router_model=router_model)

    # =========================================================================
    # Layer 3 — Agent
    # =========================================================================

    @cached_property
    def agent(self) -> "AgentLoop":
        """主 Agent 编排器（含工具发现）"""
        from backend.domain.tools import tools as _tools
        from backend.bootstrap.agent import build_agent

        return build_agent(
            llm=self.llm,
            tools=_tools,
            skill_loader=self.skill_loader,
            memory_manager=self.memory_manager,
            data_dir=self.settings.data_dir,
            router_llm=self.router_llm,
        )

    @cached_property
    def plan_agent(self) -> "PlanAgentLoop":
        """Plan-Execute-Replan Agent 编排器（复杂多步任务）

        与 agent 属性共享相同的 llm / tools / skill_loader 等依赖，
        仅执行策略不同：先规划再分步执行，适合需要多步推理的复杂问题。
        """
        from backend.domain.tools import tools as _tools
        from backend.bootstrap.agent import build_plan_agent

        return build_plan_agent(
            llm=self.llm,
            tools=_tools,
            skill_loader=self.skill_loader,
            memory_manager=self.memory_manager,
            data_dir=self.settings.data_dir,
            router_llm=self.router_llm,
        )

    # =========================================================================
    # Layer 4 — 消息网关
    # =========================================================================

    @cached_property
    def gateway_manager(self) -> "GatewayManager":
        """消息网关管理器（注册 + 分发 + 每用户并发控制）"""
        from backend.gateways.manager import GatewayManager

        return GatewayManager(
            agent_handler=self.agent.run_turn,
            per_user_concurrency=self.settings.gateway.per_user_concurrency,
        )

    # =========================================================================
    # 生命周期
    # =========================================================================

    async def start(self) -> None:
        """启动所有子系统：MCP 连接 → 网关"""
        if self._started:
            return

        self.settings.ensure_directories()

        # MCP 需要异步初始化
        from backend.bootstrap.mcp import build_mcp_subsystem

        mcp = await build_mcp_subsystem(self.settings)
        if mcp is not None:
            self._register_mcp_tools(mcp)

        # 将 Milvus 注入到知识库检索工具（连接不可用时跳过）
        if self.milvus_store is not None:
            from backend.domain.tools.builtin import knowledge
            knowledge.inject_store(self.milvus_store)

        # 启动网关（webhook 等适配器）
        await self.gateway_manager.start()

        self._started = True
        logger.info("容器启动完成")

    async def stop(self) -> None:
        """优雅关闭：取消后台任务 → 关闭网关 → 断开 Milvus → 断开 MCP"""
        if not self._started:
            return

        # 取消所有后台任务
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()

        # 关闭网关
        await self.gateway_manager.stop()

        # 关闭 Milvus 连接（仅在已加载且连接成功时）
        store = self.__dict__.get("milvus_store")
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                logger.warning(f"关闭 Milvus 连接异常: {exc}")

        # 关闭 MCP 连接
        if hasattr(self, "_mcp_manager") and self._mcp_manager is not None:
            await self._mcp_manager.stop()

        self._started = False
        logger.info("容器已停止")

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------

    def _register_mcp_tools(self, mcp_manager) -> None:
        """将 MCP 管理器连接的工具注册到全局工具列表"""
        from backend.domain.tools.adapter import create_mcp_tool
        from backend.domain.tools import add_mcp_tools

        self._mcp_manager = mcp_manager

        mcp_tools = []
        for server_name, tool_def, session in mcp_manager.list_tools():
            try:
                mcp_tools.append(create_mcp_tool(server_name, tool_def, session))
            except Exception as exc:
                logger.warning(f"创建 MCP 工具失败 | {tool_def.name}: {exc}")

        add_mcp_tools(mcp_tools)

    def _create_task(self, coro) -> None:
        """创建后台任务并追踪其生命周期"""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
