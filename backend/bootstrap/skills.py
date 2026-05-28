"""构建技能子系统"""

from __future__ import annotations

from loguru import logger

from backend.core.config import Settings
from backend.domain.skills.loader import SkillLoader


def build_skill_subsystem(settings: Settings) -> SkillLoader:
    """构建技能加载器"""
    skills_dir = settings.skills_dir
    skills_dir.mkdir(parents=True, exist_ok=True)

    loader = SkillLoader(skills_dir)
    loader.discover()
    logger.info(f"技能子系统已构建 | count={loader.count}")
    return loader
