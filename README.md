# ChatAgent

基于 **LangGraph + LangChain** 的智能对话助手，支持 **ReAct Agent** 与 **Plan-Execute-Replan** 双模式、多通道消息分发、MCP 工具协议、本地知识库检索（Milvus）与可插拔技能系统。

---

## 演示

### 🎬 流式对话与工具调用（ReAct 模式）

![ReAct 流式对话](docs/assets/demo-react.gif)

*旅行规划技能被关键词触发后，Agent 自动调用搜索工具获取信息，实时流式输出结果。*

---

### 📋 Plan-Execute-Replan 多步推理

**Plan 阶段 — 制定计划**

![plan](docs/assets/demo-plan-node.png)

**Execute 阶段 — 分步执行**

![execute](docs/assets/demo-execute-node.png)

**Replan 阶段 — 评估 & 生成答案**

![replan](docs/assets/demo-replan-node.png)

*Plan 模式将复杂问题分解为 3 个阶段：**Plan** 生成分步计划 → **Execute** 逐步执行（含多轮工具调用）→ **Replan** 评估结果并生成最终答案。*

---

### 📚 知识库检索

**文件上传 & 向量化入库**

![upload](docs/assets/demo-upload.png)

**对话中触发语义检索**

![retrieve](docs/assets/demo-knowledge-retrieval.png)

*上传 Markdown/文本文档后，Agent 自动分割 → 向量化 → 存入 Milvus。对话时通过 `retrieve_knowledge` 工具语义检索相关片段。*

---

### 🔧 技能系统

![skills](docs/assets/demo-skills.png)

*将 `SKILL.md` 放入 `skills/<name>/` 目录即生效：YAML frontmatter 定义触发词与行为指令，Markdown body 作为领域知识注入 system prompt。*

---

## 快速启动

### 1. 环境准备

```bash
# Python 3.12+
uv sync

# 启动 Milvus 向量库（可选，知识库功能需要 Docker）
make up
# 或: docker-compose up -d

# Milvus 管理面板: http://localhost:8000 (Attu)
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env，至少填入 LLM__API_KEY
```

```bash
cp .mcp.json.example .mcp.json
# 编辑 .mcp.json 配置 MCP 工具服务器（可选）
```

### 3. 启动

```bash
uvicorn backend.app:app --reload --port 8020
```

打开 http://localhost:8020

### 4. 创建技能

```bash
mkdir -p skills/my-skill
# 创建 skills/my-skill/SKILL.md (参考 skills/travel-planner/SKILL.md)
```

---

## 目录

- [ChatAgent](#chatagent)
  - [演示](#演示)
    - [🎬 流式对话与工具调用（ReAct 模式）](#-流式对话与工具调用react-模式)
    - [📋 Plan-Execute-Replan 多步推理](#-plan-execute-replan-多步推理)
    - [📚 知识库检索](#-知识库检索)
    - [🔧 技能系统](#-技能系统)
  - [快速启动](#快速启动)
    - [1. 环境准备](#1-环境准备)
    - [2. 配置](#2-配置)
    - [3. 启动](#3-启动)
    - [4. 创建技能](#4-创建技能)
  - [目录](#目录)
  - [项目结构](#项目结构)
  - [分层设计](#分层设计)
  - [初始化流程](#初始化流程)
  - [消息处理流程](#消息处理流程)
    - [完整请求链路](#完整请求链路)
    - [SSE 流式事件协议](#sse-流式事件协议)
  - [核心子系统](#核心子系统)
    - [1. Agent 执行引擎](#1-agent-执行引擎)
    - [2. 消息路由管线](#2-消息路由管线)
    - [3. 技能系统](#3-技能系统)
    - [4. 记忆系统](#4-记忆系统)
    - [5. 工具系统与 MCP 集成](#5-工具系统与-mcp-集成)
    - [6. 知识库 (Milvus)](#6-知识库-milvus)
    - [7. 消息网关（未实现）](#7-消息网关未实现)
    - [8. 双模型架构](#8-双模型架构)
  - [API 文档](#api-文档)
    - [Chat API 请求体](#chat-api-请求体)

---

## 项目结构

```
ChatAgent/
├── backend/
│   ├── app.py                   # FastAPI 应用入口（~50 行，保持简洁）
│   │
│   ├── api/                     # HTTP API 路由层
│   │   ├── chat.py              #   对话接口 (POST /api/chat, /api/chat/stream)
│   │   ├── files.py             #   文件上传/列表/删除 (知识库管理)
│   │   ├── skills.py            #   技能列表查询
│   │   └── health.py            #   健康检查
│   │
│   ├── bootstrap/               # 工厂函数层 (装配子系统)
│   │   ├── agent.py             #   build_agent() / build_plan_agent()
│   │   ├── llm.py               #   build_llm()
│   │   ├── mcp.py               #   build_mcp_subsystem()
│   │   ├── memory.py            #   build_memory_subsystem()
│   │   └── skills.py            #   build_skill_subsystem()
│   │
│   ├── core/                    # 核心基础设施
│   │   ├── config.py            #   全局配置 (pydantic-settings，环境变量注入)
│   │   ├── container.py         #   依赖注入容器 (AppContainer)
│   │   ├── errors.py            #   统一异常层级
│   │   └── logging.py           #   loguru 日志配置
│   │
│   ├── domain/                  # 领域层 (纯业务逻辑，零 I/O)
│   │   ├── agent/               #   Agent 编排引擎
│   │   │   ├── loop.py          #     AgentLoop — 薄编排器（入 → Agent → 出）
│   │   │   ├── preparer.py      #     TurnPreparer — 路由 + system prompt 拼装
│   │   │   ├── executor.py      #     ToolLoopRunner — LangGraph create_react_agent
│   │   │   └── plan/            #     Plan-Execute-Replan Agent
│   │   │       ├── loop.py      #       PlanAgentLoop + _PlanGraphRunner
│   │   │       └── nodes.py     #       plan / execute / replan 三节点实现
│   │   │
│   │   ├── memory/              #   长期记忆子系统
│   │   │   ├── manager.py       #     MemoryManager — prompt 装配 + 注入消毒
│   │   │   └── store.py         #     MemoryStore — CRUD 原语 (SQLite)
│   │   │
│   │   ├── routing/             #   消息路由管线
│   │   │   ├── pipeline.py      #     MessageRouter — 有序 Stage 管线
│   │   │   ├── decision.py      #     RouteDecision — 路由决策数据结构
│   │   │   └── stages/          #     路由阶段
│   │   │       ├── base.py      #       RouteStage 抽象基类 + RouteContext
│   │   │       ├── command.py   #       CommandStage — '/' 命令拦截
│   │   │       ├── skill.py     #       SkillTriggerStage — 触发词匹配
│   │   │       ├── llm_router.py#       LLMRouterStage — Flash LLM 意图分类
│   │   │       └── default.py   #       DefaultStage — 兜底（无特殊路由）
│   │   │
│   │   ├── skills/              #   技能系统
│   │   │   └── loader.py        #     SkillLoader — 文件系统解析 SKILL.md
│   │   │
│   │   └── tools/               #   工具系统
│   │       ├── __init__.py      #     内置工具自动发现 + MCP 工具注册
│   │       ├── adapter.py       #     MCP Tool → LangChain StructuredTool 适配器
│   │       └── builtin/         #     内置工具
│   │           ├── time.py      #       get_current_time — 时区时间查询
│   │           └── knowledge.py #       retrieve_knowledge — Milvus 语义检索
│   │
│   ├── gateways/                # 消息网关抽象 (多通道接入)
│   │   ├── base.py              #   MessageGateway 抽象基类
│   │   ├── manager.py           #   GatewayManager — 注册 + 分发 + 并发控制
│   │   ├── messages.py          #   归一化消息类型 (Incoming/OutgoingMessage)
│   │   └── adapters/            #   具体的通道适配器 (Webhook / WeChat 等)
│   │
│   └── infrastructure/          # 基础设施层 (技术实现)
│       ├── llm/                 #   LLM 客户端
│       │   ├── client.py        #     LLMClient — ChatOpenAI 封装
│       │   └── router.py        #     RouterLLM — Flash 意图路由
│       ├── mcp/                 #   MCP 协议集成
│       │   ├── manager.py       #     MCPManager — 多服务器连接与工具发现
│       │   ├── connection.py    #     MCPServerConfig — .mcp.json 加载
│       │   └── circuit_breaker.py #  三态熔断器 (closed/open/half_open)
│       ├── milvus/              #   Milvus 向量存储
│       │   └── store.py         #     MilvusStore — pymilvus 原生 API
│       ├── embedding/           #   本地 Embedding
│       │   └── huggingface.py   #     HuggingFaceEmbedding (sentence-transformers)
│       ├── splitter/            #   文档分割
│       │   └── splitter.py      #     Splitter (Markdown + 纯文本智能分割)
│       └── storage/             #   SQLite 连接
│           └── sqlite.py        #     SQLiteStore — 线程安全封装
│
├── frontend/
│   └── index.html               # SPA 前端 (原生 HTML/CSS/JS, SSE 流式渲染)
│
├── skills/                      # 技能定义目录
│   └── travel-planner/          #   示例技能: 旅行规划
│       └── SKILL.md             #     技能清单 (YAML frontmatter + Markdown)
│
├── data/                        # 运行时数据 (自动生成)
│   ├── memory.db                #   长期记忆 SQLite 数据库
│   ├── checkpoints.db           #   ReAct Agent LangGraph 检查点
│   └── plan_checkpoints.db      #   Plan Agent LangGraph 检查点
│
├── docker-compose.yml           # Milvus + etcd + minio + Attu
├── pyproject.toml               # Python 项目配置 (uv)
├── Makefile                     # Docker 快捷命令
├── .env.example                 # 环境变量模板
└── .mcp.json.example            # MCP 服务器配置模板
```

---

## 分层设计

核心分为三层，依赖方向严格从上到下：

```
┌─────────────────────────────────────────────────────────┐
│  API 层 (api/)                                          │
│  FastAPI 路由处理器，将 HTTP 请求转换为领域调用            │
│  通过 request.app.state.container 访问服务               │
├─────────────────────────────────────────────────────────┤
│  Domain 层 (domain/)                                    │
│  纯业务逻辑，不依赖框架细节                               │
│  Agent 编排 / 路由管线 / 记忆 / 技能 / 工具               │
├─────────────────────────────────────────────────────────┤
│  Infrastructure 层 (infrastructure/)                    │
│  技术实现：LLM / MCP / Milvus / Embedding / SQLite       │
│  以及通道适配器 (gateways/adapters/)                     │
└─────────────────────────────────────────────────────────┘
```

---

## 初始化流程

应用从启动到就绪的完整生命周期：

```
uvicorn backend.app:app
  │
  ├─ 1. create_app() 被调用
  │     ├─ get_settings()          → 加载 .env 配置（懒加载 + 缓存）
  │     ├─ configure_logging()     → 设置 loguru 输出（控制台 + 文件）
  │     ├─ settings.ensure_directories() → 创建 skills/ data/ logs/ 目录
  │     └─ AppContainer(settings)  → 创建容器（此时所有属性未构建）
  │
  ├─ 2. lifespan 进入
  │     └─ await container.start()
  │         ├─ settings.ensure_directories()
  │         │
  │         ├─ [async] build_mcp_subsystem()
  │         │   ├─ 读取 .mcp.json → 解析 MCPServerConfig 列表
  │         │   ├─ 逐个连接 MCP 服务器 (stdio + 熔断器保护)
  │         │   ├─ 列出每个服务器的工具
  │         │   └─ 注册 MCP 工具到全局 tools 列表
  │         │
  │         ├─ [sync] 注入 MilvusStore 到知识库工具
  │         │   └─ knowledge.inject_store(milvus_store)
  │         │
  │         └─ await gateway_manager.start()
  │             └─ 启动所有已注册的消息通道适配器
  │
  ├─ 3. app.state.container = container → 暴露给 API 处理器
  │
  └─ 4. 首次 API 请求触发懒加载:
        ├─ container.agent       → build_agent()       (首次访问时)
        ├─ container.plan_agent  → build_plan_agent()  (首次访问时)
        ├─ container.skill_loader → 扫描 skills/ 目录  (首次访问时)
        └─ container.memory_store → 打开 memory.db     (首次访问时)

关闭时:
  await container.stop()
    ├─ 取消所有后台任务
    ├─ await gateway_manager.stop()  → 关闭所有通道
    ├─ milvus_store.close()          → 断开 Milvus 连接
    └─ await mcp_manager.stop()      → 关闭 MCP sessions
```

---

## 消息处理流程

### 完整请求链路

```
HTTP POST /api/chat/stream { user_id, session_id, question, mode }
  │
  ├─ 1. API 层 (api/chat.py)
  │     ├─ 根据 mode 选择 agent: container.agent (react) 或 container.plan_agent (plan)
  │     └─ 构建 IncomingMessage (platform="webhook", reply_target=...)
  │
  ├─ 2. AgentLoop.run_turn_stream(message)
  │     │
  │     ├─ 2a. TurnPreparer.prepare(message, text, thread_id, user_id)
  │     │     │
  │     │     ├─ MessageRouter.route(message, session_id)  ←── 路由管线
  │     │     │   │
  │     │     │   ├─ Stage 1: CommandStage
  │     │     │   │   消息以 "/" 开头? → terminal (skill_id="command", 短路)
  │     │     │   │
  │     │     │   ├─ Stage 2: SkillTriggerStage
  │     │     │   │   遍历所有技能触发词 → 匹配成功? → terminal (skill_id=xxx)
  │     │     │   │   (MCP 管理意图直接绕过; 微信平台定时任务加 ack_first)
  │     │     │   │
  │     │     │   ├─ Stage 3: LLMRouterStage
  │     │     │   │   Flash LLM 分类意图 → 推荐技能 → 加载清单
  │     │     │   │   (前面已决定技能? 跳过; LLM 失败? 降级放行)
  │     │     │   │
  │     │     │   └─ Stage 4: DefaultStage (兜底)
  │     │     │       返回 source="default"，不做特殊路由
  │     │     │
  │     │     └─ 返回 RouteDecision { skill_id, skill_manifest, routing_hint, ... }
  │     │     │
  │     │     ├─ _build_system_prompt()
  │     │     │   ├─ 基础 system prompt (中文助手描述)
  │     │     │   ├─ + 技能 system_prompt + body (如有匹配)
  │     │     │   ├─ + <memory-context> 块 (按 user_id 过滤)
  │     │     │   └─ + routing_hint (命令提示 / Flash 路由建议)
  │     │     │
  │     │     └─ 返回 PreparedTurn { system_prompt, user_text, ... }
  │     │
  │     └─ 2b. ToolLoopRunner.run_stream(system_prompt, user_text, thread_id)
  │           │
  │           ├─ 惰性初始化: aiosqlite → AsyncSqliteSaver → create_react_agent
  │           ├─ agent.astream({ messages: [SystemMessage, HumanMessage] })
  │           └─ 产出 SSE 事件流:
  │               round_start → answer/tool_call → tool → round_start → ... → done
  │
  └─ 3. StreamingResponse → 前端 SSE 渲染
```

### SSE 流式事件协议

**ReAct 模式事件**：
```json
{"type": "round_start", "round_count": 1}
{"type": "answer",    "content": "我来帮你...", "round_count": 1}
{"type": "tool_call", "id": "call_1", "name": "web_search", "args": {...}, "round_count": 1}
{"type": "tool", "id": "call_1", "name": "web_search", "result": "...", "round_count": 1}
{"type": "done"}
```

**Plan 模式事件**：
```json
{"type": "node_start", "node": "plan",    "label": "📋 制定计划（共 3 步）"}
{"type": "node_start", "node": "execute", "label": "步骤 1/3: 检索相关文档"}
{"type": "execute_round_start", "round_num": 1}
{"type": "tool_call", ...}
{"type": "tool", ...}
{"type": "node_start", "node": "replan", "label": "✅ 最终答案"}
{"type": "answer", "content": "根据分析..."}
{"type": "done"}
```

---

## 核心子系统

### 1. Agent 执行引擎

**AgentLoop** (`domain/agent/loop.py`) 是主编排器，职责是：
- 接收 `IncomingMessage`，委托 `TurnPreparer` 构建 `PreparedTurn`
- 委托 `ToolLoopRunner` 执行 LangGraph Agent
- 返回 `OutgoingMessage`

**ToolLoopRunner** (`domain/agent/executor.py`):
- 惰性初始化：首次请求时才 `aiosqlite.connect()` + `create_react_agent()`
- 双重检查锁 (`asyncio.Lock`) 防止并发初始化
- 支持流式 (`astream`) 和非流式 (`ainvoke`) 两种模式
- 使用 `AsyncSqliteSaver` 持久化对话历史（按 `thread_id` 分区）

**TurnPreparer** (`domain/agent/preparer.py`):
- 调用 `MessageRouter.route()` 获取路由决策
- 拼接多层 system prompt：基础 + 技能指令 + 记忆快照 + 路由提示

### 2. 消息路由管线

采用 **责任链模式**，Stage 按优先级依次评估：

| 优先级 | Stage | 触发条件 | 是否短路 |
|--------|-------|---------|---------|
| 1 | `CommandStage` | 消息以 `/` 开头 | 是 |
| 2 | `SkillTriggerStage` | 触发词匹配（本地关键词） | 是 |
| 3 | `LLMRouterStage` | Flash LLM 意图分类 | 否 |
| 4 | `DefaultStage` | 永远匹配（兜底） | 否 |

路由决策累积：后面的 Stage 可以在前面决策的基础上丰富 `RouteDecision`。第一个设置 `is_terminal=True` 的 Stage 会短路后续所有阶段。

### 3. 技能系统

技能定义在 `skills/<skill-name>/SKILL.md`：

```markdown
---
name: my-skill                    # 技能唯一标识
description: 技能描述              # 描述（用于 LLM 路由分类）
system_prompt: 你是...            # 行为指令（注入 system prompt）
triggers:                         # 触发词列表
  - 关键词1
  - 关键词2
---
```

**SkillLoader** (`domain/skills/loader.py`):
- 扫描 `skills/` 目录下所有子目录
- 解析 `SKILL.md` 的 YAML frontmatter + Markdown body
- 可选加载 `tools.py` 中的 `BaseTool` 实例
- 支持热加载：重新调用 `discover()` 即可

### 4. 记忆系统

提供 **跨 session 的长期记忆**，按 `user_id` 隔离：

**MemoryStore** (`domain/memory/store.py`):
- SQLite 持久化，三种类型：
  - `user_fact` — 用户告诉 Agent 的信息
  - `agent_note` — Agent 在对话中学到的
  - `control_axiom` — 操作员设定的行为规则（置顶）
- 置顶条目优先，然后按时间倒序

**MemoryManager** (`domain/memory/manager.py`):
- `build_system_prompt_block(user_id)` — 生成 `<memory-context>` XML 块注入 system prompt
- `sanitize(text)` — 清洗用户输入中的 `<memory-context>` 标签（防注入攻击）
- `latest_skill_hint(session_id)` — 记忆上一轮激活的技能（跨轮复用）

### 5. 工具系统与 MCP 集成

**工具自动发现** (`domain/tools/__init__.py`):
- 导入时自动扫描 `builtin/` 下所有 `BaseTool` 实例
- `add_mcp_tools()` — 运行时注册 MCP 工具（双下划线前缀命名：`server__tool`）

**MCP 工具适配器** (`domain/tools/adapter.py`):
- 将 MCP `Tool` 定义转为 LangChain `StructuredTool`
- 动态生成 Pydantic `args_schema`（从 JSON Schema）
- 同步/异步双封装

**MCP 管理器** (`infrastructure/mcp/manager.py`):
- 从 `.mcp.json` 加载多服务器配置
- 每个服务器通过 stdio 子进程连接
- `list_tools()` — 发现所有服务器的工具
- 三态熔断器保护（`closed` → `open` → `half_open` → `closed`）

### 6. 知识库 (Milvus)

**MilvusStore** (`infrastructure/milvus/store.py`):
- 使用 pymilvus 原生 API（放弃 LangChain ORM）
- schema: `id (VARCHAR) / vector (FLOAT_VECTOR) / content (VARCHAR)` + 动态字段
- IVF_FLAT 索引 + L2 距离度量
- 支持按 `_source` 字段删除（文件删除时同步清理向量）

**文档入库流程**：
```
文件上传 → UTF-8 解码 → Splitter.split() → HuggingFaceEmbedding.embed_documents()
  → MilvusStore.add_documents() → 返回 chunk_count
```

**Splitter** (`infrastructure/splitter/splitter.py`):
- `.md` 文件：先按 h1/h2 标题切分 → 递归字符切分至目标大小
- 纯文本：递归字符切分
- 过小分片自动合并

### 7. 消息网关（未实现）

抽象了消息通道的概念，支持多平台接入：

**MessageGateway** (`gateways/base.py`):
- 抽象基类，定义 `start() / stop() / send() / emit()` 接口
- `emit()` → 调用注入的 `AgentHandler` 将入站消息交给 Agent

**GatewayManager** (`gateways/manager.py`):
- 注册/管理多个通道适配器
- 每用户并发控制（默认 3，按 `platform:user_id` 分 Semaphore）
- `handle_incoming()` — 入站入口（受 Semaphore 保护）
- `dispatch()` — 出站分发（按 platform 查找网关）

**归一化消息类型** (`gateways/messages.py`):
- `IncomingMessage` — platform / user_id / text / reply_target / raw
- `OutgoingMessage` — target / text / reply_to_message_id
- `DeliveryTarget` — platform / target_type / target_id

### 8. 双模型架构

使用 **Router + Pro** 双 LLM 模型：

| 模型 | 用途 | 配置 |
|------|------|------|
| Router (Flash) | 意图分类、技能推荐 | temperature=0.0, max_tokens=256 |
| Pro (主模型) | Agent 推理、工具调用、文本生成 | temperature=0.7, max_tokens=4096 |

- 如果未配置 `LLM__ROUTER_MODEL`，自动回退到 `LLM__MODEL_NAME`
- Flash 路由支持 fail-soft（错误降级放行）
- 通过 `extra_body: {"thinking": {"type": "disabled"}}` 禁用 DeepSeek thinking 模式


---

## API 文档

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | 前端 SPA 页面 |
| `GET` | `/api/health` | 服务健康检查 |
| `POST` | `/api/chat` | 非流式对话 |
| `POST` | `/api/chat/stream` | 流式对话 (SSE) |
| `GET` | `/api/skills` | 已加载技能列表 |
| `POST` | `/api/upload` | 上传文件到知识库 |
| `GET` | `/api/files` | 已上传文件列表 |
| `DELETE` | `/api/file/{filename}` | 删除文件及向量数据 |

### Chat API 请求体

```json
{
  "user_id": "user-abc",
  "session_id": "session-xyz",
  "question": "帮我制定一个杭州3日游计划",
  "mode": "react"
}
```

| 字段 | 必填 | 说明 |
|------|------|------|
| `user_id` | 否 | 用户持久标识（默认 `anonymous`），用于跨 session 记忆 |
| `session_id` | 是 | 会话 ID，用于多轮对话上下文 |
| `question` | 是 | 用户问题 |
| `mode` | 否 | Agent 模式：`react`(默认) 或 `plan` |

---