"""SQLite 持久化记忆存储

支持三种记忆条目类型（由 kind 字段区分）：
  - user_fact: 用户告诉 Agent 的关于自己的信息
  - agent_note: Agent 在对话中学到的信息
  - control_axiom: 操作者设置的行为规则（置顶，始终可见）

以 user_id 为顶层命名空间, 实现跨 session 长期记忆。

注意: 记忆的写入由上层业务逻辑通过 MemoryManager 门面控制;
本 Store 仅提供基础的 CRUD 原语。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from backend.infrastructure.storage.sqlite import SQLiteStore

KIND_USER_FACT = "user_fact"
KIND_AGENT_NOTE = "agent_note"
KIND_CONTROL_AXIOM = "control_axiom"


@dataclass(slots=True)
class MemoryEntry:
    """一条记忆条目"""

    key: str
    content: str
    kind: str = KIND_AGENT_NOTE
    user_id: str = "anonymous"
    pinned: bool = False
    created_at: float = 0.0


class MemoryStore:
    """SQLite 持久化记忆存储"""

    def __init__(self, db: "SQLiteStore") -> None:
        """初始化记忆存储

        Args:
            db: SQLiteStore 连接管理器实例
        """
        self._db = db
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS memories (
                key TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'agent_note',
                user_id TEXT NOT NULL DEFAULT 'anonymous',
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            )"""
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_user_id ON memories(user_id)"
        )
        self._db.commit()

    def put(self, entry: MemoryEntry) -> None:
        """写入或更新一条记忆"""
        self._db.execute(
            "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?)",
            (
                entry.key,
                entry.content,
                entry.kind,
                entry.user_id,
                int(entry.pinned),
                entry.created_at or time.time(),
            ),
        )
        self._db.commit()

    def get(self, key: str) -> Optional[MemoryEntry]:
        """按 key 读取记忆"""
        row = self._db.execute(
            "SELECT * FROM memories WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return MemoryEntry(
            key=row[0], content=row[1], kind=row[2],
            user_id=row[3], pinned=bool(row[4]), created_at=row[5],
        )

    def list_recent(self, limit: int = 20) -> list[MemoryEntry]:
        """列出最近的记忆（置顶优先）"""
        rows = self._db.execute(
            "SELECT * FROM memories ORDER BY pinned DESC, created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            MemoryEntry(
                key=r[0], content=r[1], kind=r[2],
                user_id=r[3], pinned=bool(r[4]), created_at=r[5],
            )
            for r in rows
        ]

    def list_by_user(self, user_id: str, limit: int = 20) -> list[MemoryEntry]:
        """列出指定用户的最近记忆（置顶优先）"""
        rows = self._db.execute(
            "SELECT * FROM memories WHERE user_id = ? ORDER BY pinned DESC, created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [
            MemoryEntry(
                key=r[0], content=r[1], kind=r[2],
                user_id=r[3], pinned=bool(r[4]), created_at=r[5],
            )
            for r in rows
        ]

    def delete(self, key: str) -> bool:
        """删除一条记忆"""
        cur = self._db.execute("DELETE FROM memories WHERE key = ?", (key,))
        self._db.commit()
        return cur.rowcount > 0
