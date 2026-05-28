"""健康检查接口"""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/api/health")
async def health_check() -> dict:
    """返回服务健康状态"""
    return {"status": "ok"}
