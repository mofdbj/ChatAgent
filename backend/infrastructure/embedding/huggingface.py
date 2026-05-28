"""本地 HuggingFace Embedding 服务"""

from __future__ import annotations

from typing import List

from loguru import logger
from sentence_transformers import SentenceTransformer

from backend.core.config import EmbeddingsConfig


class HuggingFaceEmbedding:
    """本地 HuggingFace Embedding 模型封装"""

    def __init__(self, config: EmbeddingsConfig) -> None:
        """初始化 HuggingFace Embedding 模型"""
        self.model_name = config.model_name
        self.device = config.device
        self.batch_size = config.batch_size
        self.normalize = config.normalize

        try:
            logger.info(f"加载 Embedding 模型 | model={self.model_name}")
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            logger.info(
                f"Embedding 模型加载完成 | model={self.model_name}, device={self.device}, dim={self._model.get_embedding_dimension()}"
            )
        except Exception as e:
            logger.error(f"Embedding 模型加载失败 | {e}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量将文本转化为向量

        Args:
            texts: 待编码的文本列表

        Returns:
            每个文本对应的向量列表
        """
        if not texts:
            return []
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """将单个查询文本转化为向量

        Args:
            text: 待编码的查询文本

        Returns:
            该文本对应的向量
        """
        embedding = self._model.encode(
            text,
            normalize_embeddings=self.normalize,
        )
        return embedding.tolist()

    @property
    def dimension(self) -> int:
        """向量维度"""
        return self._model.get_embedding_dimension()
