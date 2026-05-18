"""Tests for SummaryIndexer module."""

import sys
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
import pytest

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Mock external dependencies before importing
sys.modules['qdrant_client'] = MagicMock()
sys.modules['qdrant_client.models'] = MagicMock()

from models import DocumentChunk, ChunkMetadata

# Import SummaryIndexer directly without triggering __init__.py
import importlib.util
spec = importlib.util.spec_from_file_location(
    "summary_indexer",
    project_root / "indexer" / "summary_indexer.py"
)
summary_module = importlib.util.module_from_spec(spec)
sys.modules['summary_indexer'] = summary_module
spec.loader.exec_module(summary_module)
SummaryIndexer = summary_module.SummaryIndexer


class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, summary_response: str = None, questions_response: str = None):
        self.summary_response = summary_response or "这是一个关于系统架构的简要说明，介绍了分层设计的概念。"
        self.questions_response = questions_response or """1. 系统采用什么架构设计？
2. 分层架构包含哪些层次？
3. 各层的主要功能是什么？"""

    def complete(self, prompt: str) -> str:
        if "摘要" in prompt or "summary" in prompt.lower():
            return self.summary_response
        elif "问题" in prompt or "question" in prompt.lower():
            return self.questions_response
        return "Default response"


class MockEmbedModel:
    """Mock embedding model for testing."""

    def __init__(self, embedding_dim: int = 768):
        self.embedding_dim = embedding_dim
        self.call_count = 0
        self.texts = []

    def get_text_embedding(self, text: str) -> list:
        self.call_count += 1
        self.texts.append(text)
        hash_val = hash(text) % 1000
        return [float((hash_val + i) % 100) / 100 for i in range(self.embedding_dim)]


def create_mock_qdrant_client():
    """Create a mock Qdrant client."""
    mock_client = Mock()
    mock_client.get_collections = Mock(return_value=Mock(collections=[]))
    mock_client.create_collection = Mock()
    mock_client.upsert = Mock()
    mock_client.search = Mock(return_value=[])
    mock_client.get_collection = Mock(return_value=Mock(
        points_count=8,
        config=Mock(params=Mock(vectors=Mock(size=768)))
    ))
    return mock_client


class TestSummaryIndexer:
    """Test cases for SummaryIndexer class."""

    @pytest.fixture
    def mock_llm(self):
        """Create mock LLM client."""
        return MockLLMClient()

    @pytest.fixture
    def mock_embed(self):
        """Create mock embedding model."""
        return MockEmbedModel()

    @pytest.fixture
    def sample_parent_chunks(self):
        """Create sample parent chunks for testing."""
        return [
            DocumentChunk(
                text="第一章 系统概述\n\n系统采用分层架构设计，旨在提供高可用性和可扩展性。"
                "整体架构分为三层：表示层、业务层和数据层。每层职责明确，相互独立，"
                "通过标准接口进行通信，降低了系统耦合度。",
                metadata=ChunkMetadata(
                    chunk_id="parent_1_abc123",
                    page_num=1,
                    section_path="1",
                    content_type="parent_section",
                    parent_chunk_id=None
                )
            ),
            DocumentChunk(
                text="第二章 核心功能\n\n系统提供文档管理、智能检索和知识问答三大核心功能。"
                "文档管理支持多种格式上传和版本控制；智能检索基于语义理解，"
                "能够准确匹配用户查询意图；知识问答利用大语言模型生成自然语言回答。",
                metadata=ChunkMetadata(
                    chunk_id="parent_2_def456",
                    page_num=5,
                    section_path="2",
                    content_type="parent_section",
                    parent_chunk_id=None
                )
            ),
        ]

    def test_init(self, mock_llm, mock_embed):
        """Test SummaryIndexer initialization."""
        indexer = SummaryIndexer(mock_llm, mock_embed)

        assert indexer.llm_client == mock_llm
        assert indexer.embed_model == mock_embed
        assert indexer.qdrant_client is None
        assert indexer._collection_name == "summary"

    def test_generate_summary(self, mock_llm, mock_embed):
        """Test summary generation."""
        indexer = SummaryIndexer(mock_llm, mock_embed)

        chunk_text = "这是一个测试文本，用于验证摘要生成功能。系统应该能够提取关键信息。"

        summary = indexer.generate_summary(chunk_text)

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert summary == mock_llm.summary_response

    def test_generate_hypothetical_questions(self, mock_llm, mock_embed):
        """Test hypothetical questions generation."""
        indexer = SummaryIndexer(mock_llm, mock_embed)

        chunk_text = "系统采用微服务架构，包含用户服务、订单服务和支付服务。"

        questions = indexer.generate_hypothetical_questions(chunk_text)

        assert isinstance(questions, list)
        assert len(questions) == 3
        assert all(isinstance(q, str) for q in questions)
        assert all(len(q) > 0 for q in questions)

    def test_generate_hypothetical_questions_with_fallback(self, mock_embed):
        """Test questions generation falls back to default questions."""
        mock_llm = MockLLMClient(questions_response="")
        indexer = SummaryIndexer(mock_llm, mock_embed)

        chunk_text = "系统采用微服务架构。"

        questions = indexer.generate_hypothetical_questions(chunk_text)

        assert isinstance(questions, list)
        assert len(questions) == 3

    @patch('summary_indexer.QdrantClient')
    def test_build_indices_success(self, mock_qdrant_cls, mock_llm, mock_embed, sample_parent_chunks):
        """Test building indices with valid chunks."""
        mock_qdrant = create_mock_qdrant_client()
        mock_qdrant_cls.return_value = mock_qdrant

        indexer = SummaryIndexer(mock_llm, mock_embed)

        indexer.build_indices(sample_parent_chunks)

        assert indexer.qdrant_client is not None
        # 1 call for collection check + 2 summaries + 6 questions = 9 calls
        assert mock_embed.call_count == 9
        assert mock_qdrant.create_collection.called
        assert mock_qdrant.upsert.called

    @patch('summary_indexer.QdrantClient')
    def test_build_indices_empty_chunks(self, mock_qdrant_cls, mock_llm, mock_embed):
        """Test building indices with empty chunk list raises error."""
        mock_qdrant = create_mock_qdrant_client()
        mock_qdrant_cls.return_value = mock_qdrant

        indexer = SummaryIndexer(mock_llm, mock_embed)

        with pytest.raises(ValueError, match="Cannot build index from empty chunks list"):
            indexer.build_indices([])

    @patch('summary_indexer.QdrantClient')
    def test_search_without_index(self, mock_qdrant_cls, mock_llm, mock_embed):
        """Test search raises error when index not built."""
        mock_qdrant = create_mock_qdrant_client()
        mock_qdrant_cls.return_value = mock_qdrant

        indexer = SummaryIndexer(mock_llm, mock_embed)

        with pytest.raises(ValueError, match="Qdrant client not initialized"):
            indexer.search("系统架构")

    @patch('summary_indexer.QdrantClient')
    def test_search_with_index(self, mock_qdrant_cls, mock_llm, mock_embed, sample_parent_chunks):
        """Test search functionality after building index."""
        mock_qdrant = create_mock_qdrant_client()
        mock_qdrant.search.return_value = [
            Mock(payload={"text": "摘要内容", "type": "summary", "parent_chunk_id": "parent_1_abc123",
                         "section_path": "1", "page_num": 1}, score=0.95)
        ]
        mock_qdrant_cls.return_value = mock_qdrant

        indexer = SummaryIndexer(mock_llm, mock_embed)

        indexer.build_indices(sample_parent_chunks)

        results = indexer.search("系统架构", top_k=3)

        assert isinstance(results, list)
        assert len(results) <= 3
        for result in results:
            assert "text" in result
            assert "type" in result
            assert "parent_chunk_id" in result
            assert "score" in result

    def test_get_index_stats_before_build(self, mock_llm, mock_embed):
        """Test getting stats before building index."""
        indexer = SummaryIndexer(mock_llm, mock_embed)

        stats = indexer.get_index_stats()

        assert stats["collection_name"] == "summary"
        assert stats["is_initialized"] is False
        assert stats["total_points"] == 0

    @patch('summary_indexer.QdrantClient')
    def test_get_index_stats_after_build(self, mock_qdrant_cls, mock_llm, mock_embed, sample_parent_chunks):
        """Test getting stats after building index."""
        mock_qdrant = create_mock_qdrant_client()
        mock_qdrant_cls.return_value = mock_qdrant

        indexer = SummaryIndexer(mock_llm, mock_embed)

        indexer.build_indices(sample_parent_chunks)

        stats = indexer.get_index_stats()

        assert stats["is_initialized"] is True
        assert stats["total_points"] == 8
        assert stats["vector_size"] == mock_embed.embedding_dim

    def test_custom_llm_responses(self, mock_embed, sample_parent_chunks):
        """Test with custom LLM responses."""
        custom_summary = "自定义摘要内容"
        custom_questions = "问题1\n问题2\n问题3"
        mock_llm = MockLLMClient(summary_response=custom_summary, questions_response=custom_questions)

        indexer = SummaryIndexer(mock_llm, mock_embed)

        summary = indexer.generate_summary(sample_parent_chunks[0].text)
        questions = indexer.generate_hypothetical_questions(sample_parent_chunks[0].text)

        assert summary == custom_summary
        assert len(questions) == 3
