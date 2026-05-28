"""技能查询接口"""

from fastapi import APIRouter, Request

router = APIRouter(tags=["skills"])


@router.get("/api/skills")
async def list_skills(request: Request) -> dict:
    """获取所有已加载的技能列表"""
    container = request.app.state.container
    loader = container.skill_loader

    skills = loader.list()
    return {
        "skills": [
            {
                "name": s.get("name", s.get("id", "")),
                "description": s.get("description", ""),
                "triggers": s.get("triggers", []),
            }
            for s in skills
        ]
    }
