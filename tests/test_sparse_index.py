"""Tests for SparseIndex module."""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
import numpy as np
from models import DocumentChunk, ChunkMetadata
from indexer.sparse_index import SparseIndex


class TestSparseIndex:
    """Test cases for SparseIndex class."""

    @pytest.fixture
    def sample_chunks(self):
        """Create sample document chunks for testing."""
        return [
            DocumentChunk(
                text="机器学习是人工智能的一个重要分支。机器学习算法可以从数据中学习。",
                metadata=ChunkMetadata(
                    chunk_id="chunk_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
            DocumentChunk(
                text="深度学习使用神经网络进行特征提取和模式识别。",
                metadata=ChunkMetadata(
                    chunk_id="chunk_002",
                    page_num=1,
                    section_path="1.1",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
            DocumentChunk(
                text="自然语言处理是机器学习在文本领域的应用。",
                metadata=ChunkMetadata(
                    chunk_id="chunk_003",
                    page_num=2,
                    section_path="1.2",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
            DocumentChunk(
                text="计算机视觉技术可以识别图像中的物体和场景。",
                metadata=ChunkMetadata(
                    chunk_id="chunk_004",
                    page_num=3,
                    section_path="2",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
            DocumentChunk(
                text="强化学习是机器学习的一种，通过奖励机制训练智能体。",
                metadata=ChunkMetadata(
                    chunk_id="chunk_005",
                    page_num=4,
                    section_path="3",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
        ]

    @pytest.fixture
    def index(self, sample_chunks):
        """Create a SparseIndex instance with sample chunks."""
        idx = SparseIndex()
        idx.build_index(sample_chunks)
        return idx

    def test_initialization(self):
        """Test SparseIndex initialization with default parameters."""
        idx = SparseIndex()
        
        assert idx.k1 == 1.5
        assert idx.b == 0.75
        assert idx.epsilon == 0.25
        assert idx.bm25 is None
        assert idx._is_built is False

    def test_initialization_custom_params(self):
        """Test SparseIndex initialization with custom parameters."""
        idx = SparseIndex(k1=2.0, b=0.5, epsilon=0.3)
        
        assert idx.k1 == 2.0
        assert idx.b == 0.5
        assert idx.epsilon == 0.3

    def test_build_index_with_chunks(self, sample_chunks):
        """Test building index with document chunks."""
        idx = SparseIndex()
        idx.build_index(sample_chunks)
        
        assert idx._is_built is True
        assert len(idx.chunks) == 5
        assert len(idx.tokenized_docs) == 5
        assert idx.bm25 is not None

    def test_build_index_empty_list(self):
        """Test building index with empty chunks list raises error."""
        idx = SparseIndex()
        
        with pytest.raises(ValueError, match="Cannot build index from empty chunks list"):
            idx.build_index([])

    def test_build_index_tokenization(self, sample_chunks):
        """Test that Chinese text is properly tokenized during index building."""
        idx = SparseIndex()
        idx.build_index(sample_chunks)
        
        # Check that tokenization produces lists
        assert all(isinstance(doc, list) for doc in idx.tokenized_docs)
        
        # Check that tokens are strings
        for doc in idx.tokenized_docs:
            assert all(isinstance(token, str) for token in doc)

    def test_search_basic(self, index):
        """Test basic search functionality."""
        results = index.search("机器学习", top_k=3)
        
        assert isinstance(results, list)
        assert len(results) <= 3
        assert all(isinstance(result, tuple) for result in results)
        assert all(len(result) == 2 for result in results)
        
        # Check first element is DocumentChunk, second is float score
        chunk, score = results[0]
        assert isinstance(chunk, DocumentChunk)
        assert isinstance(score, float)
        assert score > 0

    def test_search_query_relevance(self, index):
        """Test that search returns relevant results for Chinese queries."""
        # Search for machine learning related content
        results = index.search("机器学习算法", top_k=2)
        
        # The first result should contain machine learning terms
        top_chunk = results[0][0]
        assert "机器学习" in top_chunk.text

    def test_search_top_k_limit(self, index):
        """Test that search respects top_k parameter."""
        results_5 = index.search("学习", top_k=5)
        results_2 = index.search("学习", top_k=2)
        
        assert len(results_5) <= 5
        assert len(results_2) <= 2

    def test_search_score_ordering(self, index):
        """Test that search results are ordered by score (descending)."""
        results = index.search("学习", top_k=5)
        
        if len(results) > 1:
            scores = [score for _, score in results]
            # Check that scores are in descending order
            assert scores == sorted(scores, reverse=True)

    def test_search_invalid_top_k(self, index):
        """Test search with invalid top_k values."""
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            index.search("test", top_k=0)
        
        with pytest.raises(ValueError, match="top_k must be a positive integer"):
            index.search("test", top_k=-1)

    def test_search_without_building_index(self):
        """Test that search raises error when index is not built."""
        idx = SparseIndex()
        
        with pytest.raises(ValueError, match="Index has not been built"):
            idx.search("query", top_k=5)

    def test_search_zero_results(self):
        """Test search with query that matches no documents."""
        idx = SparseIndex()
        chunks = [
            DocumentChunk(
                text="关于python编程的内容",
                metadata=ChunkMetadata(
                    chunk_id="chunk_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]
        idx.build_index(chunks)
        
        # Search for completely unrelated terms
        results = idx.search("量子物理相对论", top_k=5)
        
        # Should return empty list or only low-score results
        assert len(results) == 0

    def test_search_exact_match(self, index):
        """Test search with exact text match."""
        # Use exact text from one of the chunks
        query = "深度学习使用神经网络"
        results = index.search(query, top_k=1)
        
        assert len(results) > 0
        top_chunk = results[0][0]
        assert "深度学习" in top_chunk.text or "神经网络" in top_chunk.text

    def test_search_multiple_terms(self, index):
        """Test search with multiple query terms."""
        results = index.search("机器学习 深度学习", top_k=5)
        
        assert len(results) > 0
        # Results should contain at least one of the terms
        has_ml_or_dl = any(
            "机器学习" in result[0].text or "深度学习" in result[0].text
            for result in results
        )
        assert has_ml_or_dl

    def test_get_index_stats_before_build(self):
        """Test getting stats before building index."""
        idx = SparseIndex()
        stats = idx.get_index_stats()
        
        assert stats["is_built"] is False
        assert stats["num_documents"] == 0
        assert stats["total_tokens"] == 0
        assert stats["avg_doc_length"] == 0.0

    def test_get_index_stats_after_build(self, index):
        """Test getting stats after building index."""
        stats = index.get_index_stats()
        
        assert stats["is_built"] is True
        assert stats["num_documents"] == 5
        assert stats["total_tokens"] > 0
        assert stats["avg_doc_length"] > 0

    def test_get_index_stats_token_count(self, sample_chunks):
        """Test that index stats accurately count tokens."""
        idx = SparseIndex()
        idx.build_index(sample_chunks)
        
        stats = idx.get_index_stats()
        
        # Total tokens should be sum of all tokenized documents
        expected_total = sum(len(doc) for doc in idx.tokenized_docs)
        assert stats["total_tokens"] == expected_total

    def test_get_index_stats_avg_length(self, sample_chunks):
        """Test that index stats calculate average document length correctly."""
        idx = SparseIndex()
        idx.build_index(sample_chunks)
        
        stats = idx.get_index_stats()
        
        expected_avg = stats["total_tokens"] / len(sample_chunks)
        assert abs(stats["avg_doc_length"] - expected_avg) < 0.01

    def test_tokenize_chinese(self):
        """Test Chinese tokenization."""
        idx = SparseIndex()
        text = "机器学习是人工智能的重要分支"
        tokens = idx._tokenize_chinese(text)
        
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(token, str) for token in tokens)
        # jieba should split the text into meaningful words
        assert any("机器学习" in token or "人工智能" in token for token in tokens)

    def test_tokenize_chinese_mixed_content(self):
        """Test tokenization with mixed Chinese and English content."""
        idx = SparseIndex()
        text = "深度学习 Deep Learning 是AI的重要部分"
        tokens = idx._tokenize_chinese(text)
        
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        # Should handle both Chinese and English
        assert "Deep" in tokens or "Learning" in tokens or "AI" in tokens

    def test_search_case_insensitivity(self):
        """Test that search is case insensitive for English terms."""
        idx = SparseIndex()
        chunks = [
            DocumentChunk(
                text="Python is a programming language. Python is widely used.",
                metadata=ChunkMetadata(
                    chunk_id="chunk_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]
        idx.build_index(chunks)
        
        # Search with different cases
        results_lower = idx.search("python", top_k=1)
        results_upper = idx.search("PYTHON", top_k=1)
        results_mixed = idx.search("Python", top_k=1)
        
        # All should return the same result
        assert len(results_lower) > 0
        assert len(results_upper) > 0
        assert len(results_mixed) > 0

    def test_search_with_special_characters(self):
        """Test search with special characters in query."""
        idx = SparseIndex()
        chunks = [
            DocumentChunk(
                text="C++和Java都是编程语言，Python也是！",
                metadata=ChunkMetadata(
                    chunk_id="chunk_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]
        idx.build_index(chunks)
        
        results = idx.search("Python！", top_k=1)
        
        # Should still find results despite special characters
        assert len(results) > 0

    def test_multiple_searches_same_index(self, index):
        """Test performing multiple searches on the same index."""
        results1 = index.search("机器学习", top_k=2)
        results2 = index.search("深度学习", top_k=2)
        results3 = index.search("视觉", top_k=2)
        
        # All searches should return results
        assert len(results1) > 0
        assert len(results2) > 0
        assert len(results3) > 0

    def test_rebuild_index(self, sample_chunks):
        """Test rebuilding the index with different chunks."""
        idx = SparseIndex()
        
        # Build first index
        idx.build_index(sample_chunks[:3])
        stats1 = idx.get_index_stats()
        
        # Rebuild with different chunks
        idx.build_index(sample_chunks)
        stats2 = idx.get_index_stats()
        
        # Stats should be different after rebuild
        assert stats2["num_documents"] > stats1["num_documents"]

    def test_search_returns_chunk_objects(self, index):
        """Test that search returns proper DocumentChunk objects with metadata."""
        results = index.search("学习", top_k=1)
        
        if len(results) > 0:
            chunk, _ = results[0]
            assert isinstance(chunk, DocumentChunk)
            assert hasattr(chunk, "text")
            assert hasattr(chunk, "metadata")
            assert isinstance(chunk.metadata, ChunkMetadata)
            assert chunk.metadata.chunk_id is not None
            assert chunk.metadata.page_num > 0
            assert chunk.metadata.section_path is not None

    def test_search_with_single_document(self):
        """Test search behavior with only one document in index."""
        idx = SparseIndex()
        chunks = [
            DocumentChunk(
                text="唯一的文档内容关于人工智能",
                metadata=ChunkMetadata(
                    chunk_id="single_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]
        idx.build_index(chunks)
        
        results = idx.search("人工智能", top_k=5)
        
        # Should return the single document
        assert len(results) == 1
        assert results[0][0].metadata.chunk_id == "single_001"
