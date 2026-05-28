"""技能文件系统加载器

从 skills/ 目录解析 SKILL.md 的 YAML frontmatter + tools.py，
并进行安全检查。
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


class SkillLoader:
    """从文件系统加载和管理技能"""

    def __init__(self, skills_dir: Path) -> None:
        """初始化技能文件系统加载器"""
        self._skills_dir = Path(skills_dir)
        self._skills: dict[str, dict[str, Any]] = {}

    # =========================================================================
    # 公共接口
    # =========================================================================

    def discover(self) -> int:
        """扫描技能目录并加载所有技能，返回加载数量"""
        self._skills_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for skill_dir in self._skills_dir.iterdir():
            if not skill_dir.is_dir():
                continue
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                continue
            try:
                manifest = self._load_skill(skill_dir, skill_md)
                self._skills[manifest["id"]] = manifest
                count += 1
                logger.info(f"技能已加载: {manifest.get('name', manifest['id'])}")
            except Exception as e:
                logger.error(f"加载技能失败 | dir={skill_dir.name}: {e}")
        return count

    def list(self) -> list[dict[str, Any]]:
        """列出所有已加载的技能清单"""
        return list(self._skills.values())

    def get(self, skill_id: str) -> dict[str, Any] | None:
        """按 ID 获取单个技能清单"""
        return self._skills.get(skill_id)

    @property
    def count(self) -> int:
        """已加载的技能数量"""
        return len(self._skills)

    # =========================================================================
    # 内部
    # =========================================================================

    def _load_skill(self, skill_dir: Path, skill_md: Path) -> dict[str, Any]:
        """从目录加载单个技能"""
        content = skill_md.read_text(encoding="utf-8")
        meta = self._parse_skill_md(content)

        skill_id = meta.get("name") or skill_dir.name
        if not meta.get("name"):
            logger.warning(f"SKILL.md 未定义 name，使用目录名: {skill_dir.name}")

        # 读取 tools.py 并加载工具实例
        tools = self._load_tools(skill_dir)

        return {
            "id": skill_id,
            "name": meta.get("name", skill_id),
            "description": meta.get("description", ""),
            "system_prompt": meta.get("system_prompt", ""),
            "body": meta.get("body", ""),
            "triggers": meta.get("triggers", []),
            "tools": tools,
        }

    def _parse_skill_md(self, content: str) -> dict[str, Any]:
        """解析 SKILL.md 的 YAML frontmatter 和 markdown body

        Returns:
            {"name": ..., "description": ..., "system_prompt": ..., "triggers": ..., "body": ...}
        """
        frontmatter: dict = {}
        body = content.strip()

        lines = content.split("\n")
        if lines and lines[0].strip() == "---":
            end_idx = None
            for i in range(1, len(lines)):
                if lines[i].strip() == "---":
                    end_idx = i
                    break
            if end_idx is not None:
                frontmatter_text = "\n".join(lines[1:end_idx])
                frontmatter = yaml.safe_load(frontmatter_text) or {}
                body = "\n".join(lines[end_idx + 1:]).strip()

        return {
            "name": frontmatter.get("name", ""),
            "description": frontmatter.get("description", ""),
            "system_prompt": frontmatter.get("system_prompt", ""),
            "triggers": frontmatter.get("triggers", []),
            "body": body,
        }

    def _load_tools(self, skill_dir: Path) -> list[Any]:
        """从 tools.py 加载 Tool 实例"""
        tools_py = skill_dir / "tools.py"
        if not tools_py.exists():
            return []

        spec = importlib.util.spec_from_file_location(
            f"skills.{skill_dir.name}.tools",
            str(tools_py),
        )
        if spec is None or spec.loader is None:
            return []

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        from langchain_core.tools import BaseTool

        tools: list[Any] = []
        for _, obj in inspect.getmembers(module):
            if isinstance(obj, BaseTool):
                tools.append(obj)
        return tools
