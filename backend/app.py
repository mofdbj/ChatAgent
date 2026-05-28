"""ChatAgent —— FastAPI 应用入口

把所有子系统的装配复杂度交给 core/container.py，本文件刻意保持简洁：

  1. 创建容器
  2. 创建 FastAPI 应用
  3. 挂载 API 路由
  4. 在 lifespan 中启动/停止容器

新增子系统？加到容器里，不在这里。
新增 API 路由？在 api/ 中创建路由模块，在这里挂载。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.api import chat, files, health, skills
from backend.core.config import get_settings
from backend.core.container import AppContainer
from backend.core.logging import configure_logging


def create_app() -> FastAPI:
    """构建并返回已配置的 FastAPI 应用"""
    settings = get_settings()
    configure_logging(level="INFO", log_dir=settings.log_dir)
    settings.ensure_directories()

    container = AppContainer(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """启动时初始化所有服务，关闭时优雅释放"""
        await container.start()
        # 将容器暴露给 API 处理器: request.app.state.container
        app.state.container = container
        yield
        await container.stop()

    app = FastAPI(
        title="ChatAgent",
        version="2.0.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # 中间件
    # ------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # API 路由 —— 新增路由在此挂载
    # ------------------------------------------------------------------
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(skills.router)
    app.include_router(files.router)

    # 前端页面
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    index_path = frontend_dir / "index.html"

    @app.get("/")
    async def serve_frontend():
        """提供前端 SPA 页面"""
        if index_path.exists():
            return FileResponse(str(index_path))
        return JSONResponse({"detail": "Frontend not found"}, status_code=404)

    return app


# ==========================================================================
# Uvicorn 入口: uvicorn backend.app:app --reload
# ==========================================================================
app = create_app()
