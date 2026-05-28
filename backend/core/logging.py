"""基于 loguru 的日志配置"""

from __future__ import annotations

import sys
from loguru import logger
from pathlib import Path


def configure_logging(*, level: str = "INFO", log_dir: Path | None = None) -> None:
    """配置全局日志

    Args:
        level: 控制台日志级别，默认 INFO
        log_dir: 文件日志目录，为 None 时不写文件
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_dir / "chatagent_{time:YYYY-MM-DD}.log",
            level="DEBUG",
            rotation="10 MB",
            retention="7 days",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
                "{name}:{function}:{line} | {message}"
            ),
        )
