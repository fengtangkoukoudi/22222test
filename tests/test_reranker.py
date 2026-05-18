"""Tests for Reranker module."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from models import DocumentChunk, ChunkMetadata
from retriever import Reranker


@pytest.fixture
def mock_reranker_model():
    """Create a mock reranker model."""
    mock_model = MagicMock()
    mock_model.compute_score.return_value = [0.85, 0.82, 0.78, 0.75, 0.70, 0.68, 0.65]
    return mock_model


@pytest.fixture
def sample_chunks():
    """Create sample chunks with different sections for testing."""
    return [
        DocumentChunk(
            text="系统架构采用微服务设计模式。",
            metadata=ChunkMetadata(
                chunk_id="chunk_001",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="微服务架构提高了系统的可扩展性和可维护性。",
            metadata=ChunkMetadata(
                chunk_id="chunk_002",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="1.1 服务发现",
            metadata=ChunkMetadata(
                chunk_id="chunk_003",
                page_num=2,
                section_path="1.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="服务发现机制允许服务动态注册和查找。",
            metadata=ChunkMetadata(
                chunk_id="chunk_004",
                page_num=2,
                section_path="1.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="2. 数据处理流程",
            metadata=ChunkMetadata(
                chunk_id="chunk_005",
                page_num=3,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="数据处理包括清洗、转换和加载三个步骤。",
            metadata=ChunkMetadata(
                chunk_id="chunk_006",
                page_num=3,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="数据清洗使用正则表达式去除无效字符。",
            metadata=ChunkMetadata(
                chunk_id="chunk_007",
                page_num=4,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
    ]


@pytest.fixture
def sample_chunks_same_section():
    """Create sample chunks all from the same section."""
    return [
        DocumentChunk(
            text=f"这是第 {i} 段关于系统架构的说明。",
            metadata=ChunkMetadata(
                chunk_id=f"chunk_{i:03d}",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        )
        for i in range(1, 8)
    ]


class TestReranker:
    """Test cases for Reranker class."""

    def test_initialization_default_model(self):
        """Test reranker initialization with default model."""
        reranker = Reranker()

        assert reranker.model_name == "BAAI/bge-reranker-large"
        assert reranker._model is None
        assert reranker._diversity_penalty == 0.05
        assert reranker._same_chapter_threshold == 2

    def test_initialization_custom_model(self):
        """Test reranker initialization with custom model."""
        reranker = Reranker("BAAI/bge-reranker-base")

        assert reranker.model_name == "BAAI/bge-reranker-base"

    def test_model_loading(self, mock_reranker_model):
        """Test lazy loading of reranker model."""
        reranker = Reranker()

        with pytest.raises(ImportError):
            reranker._load_model()

    def test_rerank_empty_chunks(self):
        """Test reranking with empty chunk list."""
        reranker = Reranker()
        result = reranker.rerank("测试查询", [], 5)

        assert result == []

    def test_rerank_zero_top_n(self):
        """Test reranking with top_n=0."""
        reranker = Reranker()
        chunks = [
            DocumentChunk(
                text="测试内容",
                metadata=ChunkMetadata(
                    chunk_id="test_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]
        result = reranker.rerank("测试查询", chunks, 0)

        assert result == []

    def test_rerank_top_n_larger_than_chunks(self):
        """Test reranking when top_n > len(chunks)."""
        reranker = Reranker()
        chunks = [
            DocumentChunk(
                text="测试内容",
                metadata=ChunkMetadata(
                    chunk_id="test_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]
        result = reranker.rerank("测试查询", chunks, 10)

        assert len(result) == 1
        assert result[0] == chunks[0]

    def test_rerank_basic(self, sample_chunks, mock_reranker_model):
        """Test basic reranking functionality."""
        reranker = Reranker()
        reranker._model = mock_reranker_model

        result = reranker.rerank("系统架构设计", sample_chunks, top_n=3)

        assert len(result) == 3
        assert result[0].metadata.chunk_id == "chunk_001"
        assert result[1].metadata.chunk_id == "chunk_002"
        assert result[2].metadata.chunk_id == "chunk_003"

    def test_diversity_mechanism_same_section(self, sample_chunks_same_section, mock_reranker_model):
        """Test diversity mechanism with chunks from same section."""
        mock_reranker_model.compute_score.return_value = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]

        reranker = Reranker()
        reranker._model = mock_reranker_model
        reranker.set_diversity_params(penalty=0.1, threshold=2)

        result = reranker.rerank("系统架构", sample_chunks_same_section, top_n=5)

        assert len(result) == 5

        section_ids = [r.metadata.chunk_id for r in result]

        assert len(section_ids) == len(set(section_ids))

    def test_diversity_mechanism_mixed_sections(self, sample_chunks, mock_reranker_model):
        """Test diversity mechanism with mixed sections."""
        mock_reranker_model.compute_score.return_value = [0.9, 0.88, 0.85, 0.83, 0.8, 0.78, 0.75]

        reranker = Reranker()
        reranker._model = mock_reranker_model
        reranker.set_diversity_params(penalty=0.15, threshold=1)

        result = reranker.rerank("系统设计", sample_chunks, top_n=5)

        assert len(result) == 5

        section_paths = [r.metadata.section_path for r in result]
        unique_sections = len(set(section_paths))

        assert unique_sections >= 2

    def test_compute_scores_single_score(self, sample_chunks, mock_reranker_model):
        """Test _compute_scores when model returns single score."""
        mock_reranker_model.compute_score.return_value = 0.85

        reranker = Reranker()
        reranker._model = mock_reranker_model

        scores = reranker._compute_scores("测试查询", sample_chunks[:1])

        assert isinstance(scores, list)
        assert len(scores) == 1
        assert scores[0] == 0.85

    def test_compute_scores_list(self, sample_chunks, mock_reranker_model):
        """Test _compute_scores when model returns list of scores."""
        expected_scores = [0.85, 0.82, 0.78, 0.75, 0.70, 0.68, 0.65]
        mock_reranker_model.compute_score.return_value = expected_scores

        reranker = Reranker()
        reranker._model = mock_reranker_model

        scores = reranker._compute_scores("测试查询", sample_chunks)

        assert scores == expected_scores

    def test_apply_diversity_penalty(self):
        """Test _apply_diversity_penalty method."""
        reranker = Reranker()

        chunks = [
            DocumentChunk(
                text=f"内容 {i}",
                metadata=ChunkMetadata(
                    chunk_id=f"chunk_{i}",
                    page_num=1,
                    section_path="1" if i < 3 else "2",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
            for i in range(5)
        ]

        scores = [0.9, 0.85, 0.8, 0.75, 0.7]

        adjusted_scores = reranker._apply_diversity_penalty(chunks, scores)

        assert len(adjusted_scores) == len(scores)
        assert adjusted_scores[0] <= scores[0]
        assert adjusted_scores[1] <= scores[1]

    def test_set_diversity_params_valid(self):
        """Test set_diversity_params with valid parameters."""
        reranker = Reranker()

        reranker.set_diversity_params(penalty=0.1, threshold=3)

        assert reranker._diversity_penalty == 0.1
        assert reranker._same_chapter_threshold == 3

    def test_set_diversity_params_invalid_penalty(self):
        """Test set_diversity_params with invalid penalty."""
        reranker = Reranker()

        with pytest.raises(ValueError, match="Penalty must be between 0 and 0.5"):
            reranker.set_diversity_params(penalty=0.6, threshold=2)

    def test_set_diversity_params_invalid_threshold(self):
        """Test set_diversity_params with invalid threshold."""
        reranker = Reranker()

        with pytest.raises(ValueError, match="Threshold must be at least 1"):
            reranker.set_diversity_params(penalty=0.1, threshold=0)

    def test_set_diversity_params_boundary_values(self):
        """Test set_diversity_params with boundary values."""
        reranker = Reranker()

        reranker.set_diversity_params(penalty=0.0, threshold=1)
        assert reranker._diversity_penalty == 0.0
        assert reranker._same_chapter_threshold == 1

        reranker.set_diversity_params(penalty=0.5, threshold=100)
        assert reranker._diversity_penalty == 0.5
        assert reranker._same_chapter_threshold == 100

    def test_missing_flagembedding(self):
        """Test error handling when FlagEmbedding is not installed."""
        reranker = Reranker()

        with pytest.raises(ImportError, match="FlagEmbedding is not installed"):
            reranker._load_model()

    def test_rerank_preserves_chunk_order_for_equal_scores(self, sample_chunks, mock_reranker_model):
        """Test that reranking preserves original order for equal scores."""
        equal_scores = [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]
        mock_reranker_model.compute_score.return_value = equal_scores

        reranker = Reranker()
        reranker._model = mock_reranker_model
        result = reranker.rerank("测试查询", sample_chunks, top_n=5)

        assert len(result) == 5

        for i in range(min(5, len(result))):
            assert result[i].metadata.chunk_id == sample_chunks[i].metadata.chunk_id
