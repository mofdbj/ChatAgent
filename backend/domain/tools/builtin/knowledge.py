"""知识库检索工具 —— 对接 Milvus 向量存储进行语义搜索"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.tools import tool
from loguru import logger

if TYPE_CHECKING:
    from backend.infrastructure.milvus.store import MilvusStore

# 由容器在启动时通过 inject_store() 注入
_store: "MilvusStore | None" = None


def inject_store(store: "MilvusStore") -> None:
    """注入 MilvusStore 实例（由 AppContainer.start() 调用）

    Args:
        store: 已连接的 MilvusStore 实例
    """
    global _store
    _store = store
    logger.debug("知识库检索工具已接入 Milvus")


@tool
def retrieve_knowledge(query: str) -> str:
    """从知识库中检索与查询语义相关的文档内容

    当用户询问"知识库中有没有"、"查一下文档"、"搜索相关资料"、
    "之前上传的文件里有没有提到"等需要检索已上传文档的问题时使用此工具。

    Args:
        query: 自然语言查询文本

    Returns:
        格式化的检索结果，包含相关文档片段及其来源
    """
    global _store

    if _store is None:
        return "知识库未配置或尚未就绪，请检查 Milvus 连接"

    try:
        docs = _store.similarity_search(query)
    except Exception as exc:
        logger.error(f"知识库检索失败 | query={query[:100]}: {exc}")
        return f"知识库检索出错: {exc}"

    if not docs:
        return "未找到相关文档内容"

    # 格式化结果
    lines: list[str] = [f"共检索到 {len(docs)} 条相关文档：\n"]
    for i, doc in enumerate(docs, 1):
        source = doc.get("metadata", {}).get("_file_name", "未知来源")
        score = doc.get("score", 0.0)
        content = doc.get("content", "").strip()
        # 截断过长内容
        if len(content) > 500:
            content = content[:500] + "..."
        lines.append(
            f"---\n" f"[{i}] 来源: {source} | 相关度: {score:.4f}\n" f"{content}\n"
        )

    return "\n".join(lines)
