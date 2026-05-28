"""构建记忆子系统"""

from __future__ import annotations

from loguru import logger

from backend.core.config import Settings
from backend.domain.memory.manager import MemoryManager
from backend.domain.memory.store import MemoryStore
from backend.infrastructure.storage.sqlite import SQLiteStore


def build_memory_subsystem(
    settings: Settings,
) -> tuple[MemoryStore, MemoryManager]:
    """构建记忆存储和管理器

    Returns:
        (MemoryStore, MemoryManager) 元组
    """
    db_path = settings.data_dir / "memory.db"
    db = SQLiteStore(db_path)
    store = MemoryStore(db)
    manager = MemoryManager(store=store)
    logger.info(f"记忆子系统已构建 | db_path={db_path}")
    return store, manager
