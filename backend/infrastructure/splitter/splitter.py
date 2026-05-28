"""文档分割服务 —— 基于 LangChain 分割器，支持 Markdown 和纯文本

职责：
  1. Markdown 文档：按标题层级切分后递归切至目标大小
  2. 纯文本文档：递归字符切分
  3. 过小分片自动合并，避免无意义短片段
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from loguru import logger

from backend.core.config import SplitterConfig


class Splitter:
    """文档分割器 —— 按文件类型智能选择分割策略

    支持两种文件类型：
      - .md: 先按 h1/h2 标题切分，再递归字符切分
      - 其他纯文本: 递归字符切分
    过小的分片会自动合并到前一个分片中。
    """

    def __init__(self, config: SplitterConfig) -> None:
        """初始化文档分割器

        Args:
            config: 分割器配置, 包含分片大小、重叠量等参数
        """
        self._chunk_min_size = config.chunk_min_size
        self._chunk_max_size = config.chunk_max_size
        self._chunk_overlap = config.chunk_overlap

        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2")],
            strip_headers=False,
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_max_size,
            chunk_overlap=self._chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    # =========================================================================
    # 公共接口
    # =========================================================================

    def split(self, content: str, file_path: str = "") -> list[Document]:
        """根据文件扩展名智能选择分割策略

        Args:
            content: 文档文本内容
            file_path: 源文件路径, 用于判断文件类型和填充元数据

        Returns:
            文档分片列表, 每个分片附带 _source / _extension / _file_name 元数据
        """
        if not content or not content.strip():
            logger.warning(f"文档内容为空 | file_path={file_path}")
            return []

        if file_path.endswith(".md"):
            return self._split_markdown(content, file_path)
        return self._split_text(content, file_path)

    # =========================================================================
    # 内部分割方法
    # =========================================================================

    def _split_markdown(self, content: str, file_path: str) -> list[Document]:
        """分割 Markdown 文档：先按标题切分，再递归切至目标大小

        Args:
            content: Markdown 文档内容
            file_path: 源文件路径

        Returns:
            附带元数据的文档分片列表
        """
        md_docs = self._markdown_splitter.split_text(content)
        docs = self._text_splitter.split_documents(md_docs)
        merged = self._merge_small_chunks(docs)

        file_name = Path(file_path).name
        for doc in merged:
            doc.metadata["_source"] = file_path
            doc.metadata["_extension"] = ".md"
            doc.metadata["_file_name"] = file_name

        logger.debug(
            f"Markdown 分割完成 | file={file_name}, chunks={len(merged)}"
        )
        return merged

    def _split_text(self, content: str, file_path: str) -> list[Document]:
        """分割纯文本文档

        Args:
            content: 文本内容
            file_path: 源文件路径

        Returns:
            附带元数据的文档分片列表
        """
        file_name = Path(file_path).name
        docs = self._text_splitter.create_documents(
            texts=[content],
            metadatas=[{
                "_source": file_path,
                "_extension": Path(file_path).suffix,
                "_file_name": file_name,
            }],
        )

        logger.debug(
            f"文本分割完成 | file={file_name}, chunks={len(docs)}"
        )
        return docs

    def _merge_small_chunks(self, documents: list[Document]) -> list[Document]:
        """合并过小的分片，避免产生无意义的短片段

        Args:
            documents: 待合并的分片列表

        Returns:
            合并后的分片列表
        """
        if not documents:
            return []

        merged: list[Document] = []
        current: Document | None = None

        for doc in documents:
            if current is None:
                current = doc
            elif (
                len(doc.page_content) < self._chunk_min_size
                and len(current.page_content) < self._chunk_max_size
            ):
                current.page_content += "\n\n" + doc.page_content
            else:
                merged.append(current)
                current = doc

        if current is not None:
            merged.append(current)

        return merged
