"""对话接口 —— 非流式 + 流式 (SSE)"""

from __future__ import annotations

import asyncio
import json
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    """聊天请求体"""

    user_id: str = Field(default="anonymous", description="用户 ID(持久标识)")
    session_id: str = Field(..., description="会话 ID")
    question: str = Field(..., description="用户问题")
    mode: str = Field(default="react", description="Agent 模式: react | plan")


def _build_message(user_id: str, session_id: str, question: str):
    """构建 IncomingMessage —— 技能由服务端路由管线自动注入"""
    from backend.gateways.messages import IncomingMessage, DeliveryTarget

    return IncomingMessage(
        platform="webhook",
        channel_id="",
        user_id=user_id,
        message_id="",
        text=question,
        reply_target=DeliveryTarget(
            platform="webhook", target_type="user", target_id=user_id,
        ),
        raw={"session_id": session_id},
    )


def _select_agent(container, mode: str):
    """根据 mode 选择 Agent：react（默认）或 plan"""
    if mode == "plan":
        return container.plan_agent
    return container.agent


# =========================================================================
# 非流式
# =========================================================================


@router.post("/api/chat")
async def chat(request: ChatRequest, req: Request) -> dict:
    """非流式对话"""
    agent = _select_agent(req.app.state.container, request.mode)
    message = _build_message(request.user_id, request.session_id, request.question)

    try:
        outcome = await agent.run_turn(message)
        return {"answer": outcome.text if outcome else ""}
    except Exception as e:
        logger.error(f"对话异常 | {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 流式
# =========================================================================


@router.post("/api/chat/stream")
async def chat_stream(request: ChatRequest, req: Request):
    """流式对话 (SSE)，支持客户端断开时自动取消"""

    async def event_generator():
        agent = _select_agent(req.app.state.container, request.mode)
        message = _build_message(request.user_id, request.session_id, request.question)

        async def stream_events():
            async for event in agent.run_turn_stream(message):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        gen = stream_events()
        try:
            async for chunk in gen:
                yield chunk
                if await req.is_disconnected():
                    logger.info(f"客户端断开连接 | session={request.session_id}")
                    break
        except asyncio.CancelledError:
            logger.info(f"流式响应被取消 | session={request.session_id}")

    return StreamingResponse(event_generator(), media_type="text/event-stream")
