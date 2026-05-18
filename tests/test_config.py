"""Unit tests for configuration module."""

import os
from pathlib import Path
from typing import Generator

import pytest

from config import (
    CacheConfig,
    ChunkingConfig,
    Config,
    EmbeddingConfig,
    GenerationConfig,
    LLMConfig,
    LoggingConfig,
    QdrantConfig,
    RetrievalConfig,
    RerankerConfig,
    get_config,
)


@pytest.fixture
def temp_env_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Create a temporary .env file for testing."""
    env_file = tmp_path / ".env"
    env_content = """
LLM_API_KEY=test_key_123
QDRANT_HOST=localhost
QDRANT_PORT=6333
EMBEDDING_MODEL_NAME=BAAI/bge-large-zh-v1.5
RERANKER_MODEL_NAME=BAAI/bge-reranker-large
"""
    env_file.write_text(env_content)
    yield env_file
    env_file.unlink()


@pytest.fixture
def clean_env() -> Generator[None, None, None]:
    """Clean environment before and after tests."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


class TestQdrantConfig:
    """Tests for QdrantConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = QdrantConfig()
        assert config.host == "localhost"
        assert config.port == 6333
        assert config.collection_name == "bigdoc"
        assert config.prefer_grpc is False
        assert config.api_key is None

    def test_location_property(self, clean_env) -> None:
        """Test location property."""
        config = QdrantConfig()
        assert config.location == "localhost:6333"

    def test_location_with_url(self, clean_env) -> None:
        """Test location property with cloud URL."""
        config = QdrantConfig(url="https://cloud.qdrant.io")
        assert config.location == "https://cloud.qdrant.io"


class TestEmbeddingConfig:
    """Tests for EmbeddingConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = EmbeddingConfig()
        assert config.model_name == "BAAI/bge-large-zh-v1.5"
        assert config.device == "cpu"
        assert config.batch_size == 32
        assert config.normalize_embeddings is True

    def test_valid_device(self, clean_env) -> None:
        """Test valid device values."""
        config = EmbeddingConfig(device="cuda")
        assert config.device == "cuda"

    def test_invalid_device(self, clean_env) -> None:
        """Test invalid device raises error."""
        with pytest.raises(ValueError, match="Invalid device"):
            EmbeddingConfig(device="invalid")


class TestRerankerConfig:
    """Tests for RerankerConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = RerankerConfig()
        assert config.model_name == "BAAI/bge-reranker-large"
        assert config.device == "cpu"
        assert config.top_k == 5


class TestLLMConfig:
    """Tests for LLMConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = LLMConfig()
        assert config.model_name == "gpt-4o"
        assert config.api_key == "test_key"
        assert config.temperature == 0.1
        assert config.max_tokens == 2048

    def test_missing_api_key_raises_error(self, clean_env) -> None:
        """Test that missing API key raises error."""
        os.environ["LLM_API_KEY"] = ""
        with pytest.raises(ValueError, match="LLM_API_KEY is required"):
            LLMConfig()

    def test_invalid_temperature(self, clean_env) -> None:
        """Test invalid temperature raises error."""
        os.environ["LLM_API_KEY"] = "test_key"
        with pytest.raises(ValueError, match="Temperature must be between 0 and 2"):
            LLMConfig(temperature=3.0)


class TestChunkingConfig:
    """Tests for ChunkingConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = ChunkingConfig()
        assert config.chunk_size == 512
        assert config.chunk_overlap == 50
        assert config.min_chunk_size == 100
        assert config.max_chunk_size == 1024
        assert config.parent_chunk_size == 2048

    def test_overlap_larger_than_chunk_size(self, clean_env) -> None:
        """Test that overlap larger than chunk size raises error."""
        with pytest.raises(ValueError, match="chunk_overlap must be less than"):
            ChunkingConfig(chunk_size=100, chunk_overlap=150)


class TestRetrievalConfig:
    """Tests for RetrievalConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = RetrievalConfig()
        assert config.top_k_dense == 20
        assert config.top_k_sparse == 10
        assert config.top_k_final == 5
        assert config.dense_weight == 0.7
        assert config.sparse_weight == 0.3
        assert config.enable_bm25 is True

    def test_invalid_weight(self, clean_env) -> None:
        """Test invalid weight raises error."""
        with pytest.raises(ValueError, match="Weights must be between 0 and 1"):
            RetrievalConfig(dense_weight=1.5)


class TestGenerationConfig:
    """Tests for GenerationConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = GenerationConfig()
        assert config.max_context_tokens == 4000
        assert config.response_format == "markdown"
        assert config.include_citations is True
        assert len(config.system_prompt) > 0


class TestCacheConfig:
    """Tests for CacheConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = CacheConfig()
        assert config.enabled is True
        assert config.backend == "memory"
        assert config.ttl == 3600


class TestLoggingConfig:
    """Tests for LoggingConfig."""

    def test_default_values(self, clean_env) -> None:
        """Test default configuration values."""
        config = LoggingConfig()
        assert config.level == "INFO"
        assert "%(asctime)s" in config.format


class TestConfig:
    """Tests for main Config class."""

    def test_from_env_with_required_vars(self, clean_env) -> None:
        """Test loading config from environment."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = Config.from_env()
        assert isinstance(config, Config)
        assert config.llm.api_key == "test_key"

    def test_from_env_missing_api_key(self, clean_env) -> None:
        """Test that missing API key raises error."""
        with pytest.raises(ValueError, match="Failed to load configuration"):
            Config.from_env()

    def test_sub_configs_initialized(self, clean_env) -> None:
        """Test that all sub-configs are properly initialized."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = Config.from_env()
        assert isinstance(config.qdrant, QdrantConfig)
        assert isinstance(config.embedding, EmbeddingConfig)
        assert isinstance(config.reranker, RerankerConfig)
        assert isinstance(config.llm, LLMConfig)
        assert isinstance(config.chunking, ChunkingConfig)
        assert isinstance(config.retrieval, RetrievalConfig)
        assert isinstance(config.generation, GenerationConfig)
        assert isinstance(config.cache, CacheConfig)
        assert isinstance(config.logging, LoggingConfig)

    def test_validate_for_offline_mode(self, clean_env) -> None:
        """Test validation for offline mode."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = Config.from_env()
        config.validate_for_mode("offline")  # Should not raise

    def test_validate_for_offline_mode_missing_embedding(self, clean_env) -> None:
        """Test offline validation fails without embedding model."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = Config.from_env()
        config.embedding.model_name = ""
        with pytest.raises(ValueError, match="Embedding model name required"):
            config.validate_for_mode("offline")

    def test_validate_for_online_mode(self, clean_env) -> None:
        """Test validation for online mode."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = Config.from_env()
        config.validate_for_mode("online")  # Should not raise

    def test_validate_for_online_mode_missing_api_key(self, clean_env) -> None:
        """Test online validation fails without API key."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = Config.from_env()
        config.llm.api_key = ""
        with pytest.raises(ValueError, match="LLM API key required"):
            config.validate_for_mode("online")


class TestGetConfig:
    """Tests for get_config function."""

    def test_returns_cached_instance(self, clean_env) -> None:
        """Test that get_config returns cached instance."""
        os.environ["LLM_API_KEY"] = "test_key"
        config1 = get_config()
        config2 = get_config()
        assert config1 is config2

    def test_reset_cache_for_new_test(self, clean_env) -> None:
        """Test cache isolation between tests."""
        os.environ["LLM_API_KEY"] = "test_key"
        config = get_config()
        assert isinstance(config, Config)
