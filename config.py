"""Configuration management for BigDoc RAG system."""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class QdrantConfig(BaseSettings):
    """Qdrant vector database configuration."""

    host: str = Field(default="localhost", description="Qdrant server host")
    port: int = Field(default=6333, description="Qdrant server port")
    collection_name: str = Field(
        default="bigdoc", description="Default collection name"
    )
    prefer_grpc: bool = Field(default=False, description="Use gRPC instead of REST")
    api_key: str | None = Field(default=None, description="Qdrant cloud API key")
    url: str | None = Field(default=None, description="Qdrant cloud URL")

    model_config = SettingsConfigDict(env_prefix="QDRANT_", env_file=".env")

    @property
    def location(self) -> str:
        """Get Qdrant connection location."""
        if self.url:
            return self.url
        return f"{self.host}:{self.port}"


class EmbeddingConfig(BaseSettings):
    """Embedding model configuration."""

    model_name: str = Field(
        default="BAAI/bge-large-zh-v1.5",
        description="Embedding model name",
    )
    device: str = Field(default="cpu", description="Device to run model on")
    batch_size: int = Field(default=32, description="Batch size for encoding")
    normalize_embeddings: bool = Field(
        default=True, description="Normalize embeddings"
    )
    max_length: int = Field(default=512, description="Maximum sequence length")

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", env_file=".env")

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        """Validate device value."""
        valid_devices = ["cpu", "cuda", "mps"]
        if v not in valid_devices:
            raise ValueError(
                f"Invalid device '{v}'. Must be one of {valid_devices}"
            )
        return v


class RerankerConfig(BaseSettings):
    """Reranker model configuration."""

    model_name: str = Field(
        default="BAAI/bge-reranker-large",
        description="Reranker model name",
    )
    device: str = Field(default="cpu", description="Device to run model on")
    top_k: int = Field(default=5, description="Number of documents to keep after reranking")
    batch_size: int = Field(default=32, description="Batch size for reranking")

    model_config = SettingsConfigDict(env_prefix="RERANKER_", env_file=".env")


class LLMConfig(BaseSettings):
    """Large Language Model configuration."""

    model_name: str = Field(default="gpt-4o", description="LLM model name")
    api_base: str | None = Field(
        default=None, description="Custom API base URL (for compatible APIs)"
    )
    api_key: str = Field(default="", description="API key for LLM service")
    temperature: float = Field(default=0.1, description="Sampling temperature")
    max_tokens: int = Field(default=2048, description="Maximum tokens to generate")
    timeout: float = Field(default=60.0, description="Request timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum retries on failure")

    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env")

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        """Validate temperature is in valid range."""
        if not 0 <= v <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        return v

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        """Ensure API key is provided."""
        if not v or v.isspace():
            raise ValueError(
                "LLM_API_KEY is required. Set it in environment or .env file"
            )
        return v


class ChunkingConfig(BaseSettings):
    """Document chunking configuration."""

    chunk_size: int = Field(default=512, description="Target chunk size in tokens")
    chunk_overlap: int = Field(default=50, description="Overlap between chunks")
    min_chunk_size: int = Field(
        default=100, description="Minimum chunk size in tokens"
    )
    max_chunk_size: int = Field(
        default=1024, description="Maximum chunk size in tokens"
    )
    parent_chunk_size: int = Field(
        default=2048, description="Parent chunk size for hierarchical chunking"
    )

    model_config = SettingsConfigDict(env_prefix="CHUNKING_", env_file=".env")

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info) -> int:
        """Validate overlap is reasonable relative to chunk size."""
        if "chunk_size" in info.data and v >= info.data["chunk_size"]:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v


class RetrievalConfig(BaseSettings):
    """Retrieval configuration."""

    top_k_dense: int = Field(
        default=20, description="Top-K for dense vector retrieval"
    )
    top_k_sparse: int = Field(
        default=10, description="Top-K for sparse (BM25) retrieval"
    )
    top_k_final: int = Field(
        default=5, description="Final number of documents after reranking"
    )
    dense_weight: float = Field(
        default=0.7, description="Weight for dense retrieval scores"
    )
    sparse_weight: float = Field(
        default=0.3, description="Weight for sparse retrieval scores"
    )
    enable_bm25: bool = Field(default=True, description="Enable BM25 retrieval")
    enable_hyde: bool = Field(default=False, description="Enable Hypothetical Document Embeddings")

    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_", env_file=".env")

    @field_validator("dense_weight", "sparse_weight")
    @classmethod
    def validate_weights(cls, v: float) -> float:
        """Validate weight is between 0 and 1."""
        if not 0 <= v <= 1:
            raise ValueError("Weights must be between 0 and 1")
        return v


class GenerationConfig(BaseSettings):
    """Text generation configuration."""

    max_context_tokens: int = Field(
        default=4000, description="Maximum context tokens for LLM"
    )
    system_prompt: str = Field(
        default=(
            "你是一个专业的文档助手。请根据提供的文档内容回答用户问题。"
            "只使用文档中的信息，不要编造内容。"
            "如果文档中没有相关信息，请明确说明。"
            "在回答中引用具体的章节或段落来源。"
        ),
        description="System prompt for LLM",
    )
    response_format: Literal["text", "markdown"] = Field(
        default="markdown", description="Response format"
    )
    include_citations: bool = Field(
        default=True, description="Include source citations in response"
    )

    model_config = SettingsConfigDict(env_prefix="GENERATION_", env_file=".env")


class CacheConfig(BaseSettings):
    """Cache configuration."""

    enabled: bool = Field(default=True, description="Enable caching")
    backend: Literal["memory", "redis"] = Field(
        default="memory", description="Cache backend"
    )
    ttl: int = Field(default=3600, description="Cache TTL in seconds")
    redis_url: str | None = Field(default=None, description="Redis connection URL")

    model_config = SettingsConfigDict(env_prefix="CACHE_", env_file=".env")


class LoggingConfig(BaseSettings):
    """Logging configuration."""

    level: str = Field(default="INFO", description="Logging level")
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format",
    )
    file: str | None = Field(default=None, description="Log file path")

    model_config = SettingsConfigDict(env_prefix="LOG_", env_file=".env")


class Config(BaseSettings):
    """Main configuration class aggregating all sub-configurations."""

    model_config = SettingsConfigDict(env_file=".env")

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_env(cls) -> "Config":
        """
        Load configuration from environment variables.

        Returns:
            Config: Fully initialized configuration object.

        Raises:
            ValueError: If required configuration is missing or invalid.
        """
        try:
            return cls()
        except Exception as e:
            raise ValueError(f"Failed to load configuration: {e}") from e

    def validate_for_mode(self, mode: Literal["offline", "online"]) -> None:
        """
        Validate configuration for a specific mode.

        Args:
            mode: Either 'offline' (indexing) or 'online' (querying).

        Raises:
            ValueError: If required configuration for the mode is missing.
        """
        if mode == "offline":
            # Indexing requires embedding and vector store
            if not self.embedding.model_name:
                raise ValueError("Embedding model name required for offline mode")
            if not self.qdrant.location:
                raise ValueError("Qdrant location required for offline mode")
        elif mode == "online":
            # Querying requires LLM and retrieval
            if not self.llm.api_key:
                raise ValueError("LLM API key required for online mode")
            if not self.reranker.model_name:
                raise ValueError("Reranker model name required for online mode")


@lru_cache
def get_config() -> Config:
    """
    Get cached configuration instance.

    Returns:
        Config: Singleton configuration object.
    """
    return Config.from_env()
