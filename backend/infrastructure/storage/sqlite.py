"""SQLite 连接管理器 —— 线程安全的薄封装

为项目中所有 SQLite 持久化需求提供统一的连接管理：
  - 自动创建父目录
  - check_same_thread=False 以兼容 FastAPI 异步环境
  - 提供常用的 execute / fetchone / fetchall / commit / close 方法
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from loguru import logger


class SQLiteStore:
    """SQLite 数据库连接管理器

    封装 sqlite3 连接生命周期，为上层领域服务提供一致的数据库访问接口。
    线程安全模式（check_same_thread=False）确保在 FastAPI 异步上下文中正常工作。

    用法::

        db = SQLiteStore(Path("data/app.db"))
        db.execute("CREATE TABLE IF NOT EXISTS ...")
        db.commit()
        row = db.fetchone("SELECT * FROM t WHERE id = ?", (1,))
        db.close()
    """

    def __init__(self, db_path: Path) -> None:
        """初始化 SQLite 连接并确保数据库文件目录存在

        Args:
            db_path: SQLite 数据库文件路径
        """
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        logger.debug(f"SQLite 连接已建立 | path={db_path}")

    # =========================================================================
    # 查询接口
    # =========================================================================

    def execute(self, sql: str, params: tuple | None = None) -> sqlite3.Cursor:
        """执行 SQL 语句并返回游标

        Args:
            sql: SQL 语句, 支持 ? 占位符
            params: 绑定参数元组

        Returns:
            sqlite3.Cursor 实例, 可用于 fetchone / fetchall 或获取 rowcount
        """
        if params is None:
            return self._conn.execute(sql)
        return self._conn.execute(sql, params)

    def fetchone(self, sql: str, params: tuple | None = None) -> tuple | None:
        """执行查询并返回第一行结果

        Args:
            sql: 查询 SQL 语句
            params: 绑定参数元组

        Returns:
            结果行元组, 无结果时返回 None
        """
        cur = self.execute(sql, params)
        return cur.fetchone()

    def fetchall(self, sql: str, params: tuple | None = None) -> list[tuple]:
        """执行查询并返回所有结果行

        Args:
            sql: 查询 SQL 语句
            params: 绑定参数元组

        Returns:
            结果行元组列表
        """
        cur = self.execute(sql, params)
        return cur.fetchall()

    # =========================================================================
    # 生命周期
    # =========================================================================

    def commit(self) -> None:
        """提交当前事务"""
        self._conn.commit()

    def close(self) -> None:
        """关闭数据库连接"""
        try:
            self._conn.close()
            logger.debug(f"SQLite 连接已关闭 | path={self._path}")
        except Exception as exc:
            logger.warning(f"关闭 SQLite 连接异常 | path={self._path}: {exc}")

    # =========================================================================
    # 属性
    # =========================================================================

    @property
    def path(self) -> Path:
        """数据库文件路径"""
        return self._path
