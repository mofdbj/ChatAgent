"""Milvus 3.x 向量存储 —— 基于 pymilvus 原生 API

放弃 LangChain ORM 风格（langchain_milvus.Milvus），直接使用 pymilvus 的
MilvusClient + Collection API 完成连接、建表、索引、插入、检索、删除。
"""

from __future__ import annotations

import time
import uuid
from typing import List, Optional

from loguru import logger
from pymilvus import (
    MilvusClient,
    Collection,
    DataType,
    FieldSchema,
    CollectionSchema,
    MilvusException,
    connections,
    utility,
)
from pymilvus.client.types import LoadState

from backend.core.config import MilvusConfig


class MilvusStore:
    """Milvus 向量存储 —— pymilvus 原生 API 封装

    每个文档存储为一行，字段：id (主键) / vector (嵌入向量) / content (原文)
    启用 dynamic_field 以支持额外的元数据字段（如 _source, _file_name 等）。
    """

    def __init__(self, config: MilvusConfig, embedding_fn=None) -> None:
        """初始化 Milvus 向量存储

        Args:
            config: Milvus 连接与索引配置
            embedding_fn: 嵌入函数, 用于将文本转换为向量, 为 None 时无法入库
        """
        self.host = config.host
        self.port = config.port
        self.timeout = config.timeout_seconds
        self.collection_name = config.collection_name
        self.id_max_length = config.id_max_length
        self.vector_dim = config.vector_dim
        self.content_max_length = config.content_max_length
        self.num_shards = config.num_shards
        self.index_nlist = config.index_nlist
        self.top_k = config.top_k

        self._embeddings = embedding_fn
        self._client: MilvusClient | None = None
        self._collection: Collection | None = None
        self._connected = False

    # =========================================================================
    # 连接管理
    # =========================================================================

    def connect(self) -> MilvusClient:
        """连接到 Milvus 服务器并自动初始化 Collection

        Returns:
            MilvusClient 实例
        """
        if self._connected and self._client is not None:
            return self._client

        try:
            uri = f"http://{self.host}:{self.port}"
            logger.info(f"连接 Milvus | uri={uri}")

            # 建立连接 (ORM 风格连接用于 Collection schema 管理)
            connections.connect(
                alias="default",
                host=self.host,
                port=str(self.port),
                timeout=self.timeout,
            )
            # MilvusClient 用于高层操作 (insert/search/delete)
            self._client = MilvusClient(uri=uri, timeout=self.timeout)

            logger.info(f"Milvus 连接成功 | uri={uri}")

            # 确保 Collection 存在并已加载
            if not self._collection_exists():
                self._create_collection()
            else:
                logger.debug(f"Collection 已存在 | name={self.collection_name}")
                self._collection = Collection(self.collection_name)
                self._check_vector_dim()
                self._check_dynamic_field()

            self._load_collection()
            self._connected = True

            return self._client

        except MilvusException as e:
            logger.error(f"Milvus 连接失败 | {e}")
            raise

    def close(self) -> None:
        """断开 Milvus 连接并释放 Collection 内存"""
        collection = self._collection
        self._collection = None
        self._client = None

        errors: list[str] = []
        try:
            if collection is not None:
                collection.release()
        except Exception as e:
            errors.append(f"释放 Collection 失败: {e}")

        try:
            if connections.has_connection("default"):
                connections.disconnect("default")
        except Exception as e:
            errors.append(f"断开连接失败: {e}")

        if errors:
            logger.error(f"关闭 Milvus 时出错 | errors={' ; '.join(errors)}")
        else:
            logger.info(f"Milvus 连接已关闭 | collection={self.collection_name}")

        self._connected = False

    def check_health(self) -> bool:
        """健康检查

        Returns:
            True 表示连接正常
        """
        try:
            if self._client is None:
                return False
            connections.list_connections()
            return True
        except Exception as e:
            logger.error(f"Milvus 健康检查失败 | {e}")
            return False

    # =========================================================================
    # 文档操作
    # =========================================================================

    def add_documents(
        self, texts: list[str], metadatas: list[dict] | None = None
    ) -> list[str]:
        """批量添加文档到 Milvus 向量库

        Args:
            texts: 文本内容列表
            metadatas: 每个文本对应的元数据字典列表

        Returns:
            插入的文档 ID 列表
        """
        if self._client is None or self._embeddings is None:
            raise RuntimeError("Milvus 未连接或 Embedding 未配置")

        if not texts:
            return []

        # 生成向量
        start_time = time.time()
        vectors = self._embeddings.embed_documents(texts)
        elapsed = time.time() - start_time
        logger.debug(f"向量编码完成 | count={len(texts)}, elapsed={elapsed:.3f}s")

        # 构造数据行
        ids = [str(uuid.uuid4()) for _ in texts]
        data: list[dict] = []
        for i, text in enumerate(texts):
            row = {
                "id": ids[i],
                "vector": vectors[i],
                "content": text[:self.content_max_length],
            }
            # 附加元数据到 dynamic field
            if metadatas and i < len(metadatas):
                meta = metadatas[i]
                if isinstance(meta, dict):
                    for k, v in meta.items():
                        if not k.startswith("_"):
                            row[k] = v
                    # _source 用于按来源删除
                    if "_source" in meta:
                        row["_source"] = meta["_source"]
            data.append(row)

        try:
            result = self._client.insert(
                collection_name=self.collection_name,
                data=data,
            )
            insert_count = result.get("insert_count", 0)
            logger.debug(
                f"文档批量入库完成 | count={len(texts)}, insert_count={insert_count}"
            )
            return ids
        except Exception as e:
            logger.error(f"文档入库失败 | {e}")
            raise

    def similarity_search(
        self, query: str, k: int | None = None
    ) -> list[dict]:
        """相似度检索

        Args:
            query: 查询文本
            k: 返回结果数，不指定时使用配置默认值

        Returns:
            相关文档列表，每项为 {"id": ..., "content": ..., "score": ..., ...metadata}
        """
        if self._client is None or self._embeddings is None:
            return []

        k = k or self.top_k
        try:
            query_vector = self._embeddings.embed_query(query)

            results = self._client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=k,
                output_fields=["*"],
            )

            if not results or not results[0]:
                return []

            docs: list[dict] = []
            for hit in results[0]:
                entity = hit.get("entity", {}) or {}
                docs.append({
                    "id": hit.get("id", ""),
                    "score": hit.get("distance", 0.0),
                    "content": entity.get("content", ""),
                    "metadata": {
                        k: v for k, v in entity.items()
                        if k not in ("id", "vector", "content")
                    },
                })
            return docs

        except Exception as e:
            logger.warning(f"相似度检索失败 | {e}")
            return []

    def delete_by_source(self, file_path: str) -> int:
        """删除指定来源文件的所有文档

        Args:
            file_path: 文件路径（匹配 _source 字段）

        Returns:
            删除的文档数量
        """
        if self._client is None:
            return 0

        try:
            # 转义特殊字符防止注入
            escaped = file_path.replace("\\", "\\\\").replace('"', '\\"')
            expr = f'_source == "{escaped}"'
            result = self._client.delete(
                collection_name=self.collection_name,
                filter=expr,
            )
            delete_count = result.get("delete_count", 0) if isinstance(result, dict) else 0
            logger.debug(f"已删除向量数据 | source={file_path}, count={delete_count}")
            return delete_count
        except Exception as e:
            logger.warning(f"删除向量数据失败 | source={file_path}: {e}")
            return 0

    # =========================================================================
    # 内部方法 —— Collection 管理
    # =========================================================================

    def _collection_exists(self) -> bool:
        """判断 Collection 是否已存在"""
        return bool(utility.has_collection(self.collection_name))

    def _check_vector_dim(self) -> None:
        """检查向量维度是否与配置一致，不一致则重建"""
        if self._collection is None:
            return
        for field in self._collection.schema.fields:
            if field.name == "vector":
                current_dim = field.params.get("dim")
                if current_dim and current_dim != self.vector_dim:
                    logger.warning(
                        f"向量维度不匹配，重建 Collection | current={current_dim}, config={self.vector_dim}"
                    )
                    utility.drop_collection(self.collection_name)
                    self._create_collection()

    def _check_dynamic_field(self) -> None:
        """检查动态字段是否启用"""
        if self._collection is None:
            return
        if not self._collection.schema.enable_dynamic_field:
            logger.warning("动态字段未启用，重建 Collection")
            utility.drop_collection(self.collection_name)
            self._create_collection()

    def _create_collection(self) -> None:
        """创建 Collection 并建立索引"""
        try:
            logger.debug(f"创建 Collection | name={self.collection_name}")

            fields = [
                FieldSchema(
                    name="id",
                    dtype=DataType.VARCHAR,
                    max_length=self.id_max_length,
                    is_primary=True,
                ),
                FieldSchema(
                    name="vector",
                    dtype=DataType.FLOAT_VECTOR,
                    dim=self.vector_dim,
                ),
                FieldSchema(
                    name="content",
                    dtype=DataType.VARCHAR,
                    max_length=self.content_max_length,
                ),
            ]
            schema = CollectionSchema(
                fields=fields,
                description="ChatAgent Knowledge Base",
                enable_dynamic_field=True,
            )
            self._collection = Collection(
                name=self.collection_name,
                schema=schema,
                num_shards=self.num_shards,
            )

            logger.debug(f"Collection 创建成功 | name={self.collection_name}")
        except Exception as e:
            logger.error(f"创建 Collection 失败 | {e}")
            raise

        self._create_index()

    def _create_index(self) -> None:
        """为 vector 字段创建 IVF_FLAT 索引"""
        if self._collection is None:
            return

        try:
            logger.debug(f"为 vector 字段创建索引 | type=IVF_FLAT, nlist={self.index_nlist}")

            self._collection.create_index(
                field_name="vector",
                index_params={
                    "metric_type": "L2",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": self.index_nlist},
                },
            )
            logger.debug("索引创建成功")
        except Exception as e:
            logger.error(f"创建索引失败 | {e}")
            raise

    def _load_collection(self) -> None:
        """将 Collection 加载到内存"""
        if self._collection is None:
            self._collection = Collection(self.collection_name)

        load_state = utility.load_state(self.collection_name)
        if load_state == LoadState.NotLoad:
            logger.debug(f"加载 Collection 到内存 | name={self.collection_name}")
            self._collection.load()
        elif load_state == LoadState.Loaded:
            logger.debug(f"Collection 已在内存中 | name={self.collection_name}")
        else:
            raise RuntimeError(f"Collection 状态异常: {load_state}")
