"""应用全局配置 —— 通过环境变量 / .env 文件注入

所有其他模块通过 get_settings() 获取配置，不直接读 os.environ
配置按子系统组织为嵌套模型，环境变量使用 __ 分隔符 (如 LLM__MODEL_NAME)
"""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerConfig(BaseModel):
    """HTTP 服务配置"""

    host: str = "0.0.0.0"
    port: int = 8020
    allowed_origins: list[str] = ["*"]


class LLMConfig(BaseModel):
    """LLM 大模型配置"""

    model_name: str = "deepseek-v4-flash"
    base_url: str = "https://api.deepseek.com"
    api_key: str = ""
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout_seconds: int = 120

    router_model: str = "deepseek-v4-flash"
    # 若 router_model 为空，回退到 model_name；路由始终启用


class EmbeddingsConfig(BaseModel):
    """本地 HuggingFace Embeddings 配置"""

    model_name: str = "BAAI/bge-small-zh-v1.5"
    device: str = "cpu"
    batch_size: int = 32
    normalize: bool = True


class MilvusConfig(BaseModel):
    """Milvus 向量库配置"""

    host: str = "localhost"
    port: int = 19530
    timeout_seconds: int = 10
    collection_name: str = "knowledge_base"
    id_max_length: int = 100
    vector_dim: int = 512
    content_max_length: int = 8000
    num_shards: int = 2
    index_nlist: int = 128
    top_k: int = 3


class SplitterConfig(BaseModel):
    """文档分割器配置"""

    chunk_min_size: int = 300
    chunk_max_size: int = 500
    chunk_overlap: int = 50


class FileConfig(BaseModel):
    """文件上传配置"""

    upload_dir: str = "./uploads"
    allowed_extensions: list[str] = ["txt", "md", "pdf"]
    max_file_size: int = 10 * 1024 * 1024  # 10MB


class MCPConfig(BaseModel):
    """MCP 客户端配置"""

    config_path: str = ".mcp.json"
    enabled: bool = True


class GatewayConfig(BaseModel):
    """消息网关参数"""

    per_user_concurrency: int = 3


class Settings(BaseSettings):
    """应用全局配置单例"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )

    # 应用基础配置
    app_name: str = "ChatAgent"
    skills_dir: Path = Path("skills")
    data_dir: Path = Path("data")
    log_dir: Path = Path("logs")

    # 子系统配置
    server: ServerConfig = ServerConfig()
    llm: LLMConfig = LLMConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    milvus: MilvusConfig = MilvusConfig()
    splitter: SplitterConfig = SplitterConfig()
    file: FileConfig = FileConfig()
    mcp: MCPConfig = MCPConfig()
    gateway: GatewayConfig = GatewayConfig()

    def ensure_directories(self) -> None:
        """确保技能目录、数据目录、日志目录存在"""
        for d in [self.skills_dir, self.data_dir, self.log_dir]:
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取全局配置单例（懒加载 + 缓存）"""
    return Settings()
