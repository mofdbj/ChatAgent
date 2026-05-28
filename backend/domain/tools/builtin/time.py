"""时间查询工具"""

from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from loguru import logger


@tool
def get_current_time(timezone: str) -> str:
    """获取当前时间

    当用户询问"现在几点"、"今天星期几"、"今天日期"等当前时间相关问题时使用此工具。

    Args:
        timezone: 时区标识符，如 Asia/Shanghai、UTC、America/New_York
    """
    try:
        tz = ZoneInfo(timezone)
        now = datetime.now(tz)
        return now.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        logger.error(f"获取当前时间失败 | {e}")
        return f"时区错误: {e}"
