"""Tests for HierarchicalChunker module."""

import sys
from pathlib import Path
from unittest.mock import Mock
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from models import DocumentChunk, ChunkMetadata
from chunker import HierarchicalChunker


class MockChunkingConfig:
    """Mock chunking configuration for testing."""
    def __init__(self, chunk_size=200, chunk_overlap=50, min_chunk_size=50,
                 max_chunk_size=500, parent_chunk_size=1000):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.parent_chunk_size = parent_chunk_size


class MockConfig:
    """Mock configuration for testing."""
    def __init__(self, chunking_config=None):
        self.chunking = chunking_config or MockChunkingConfig()


@pytest.fixture
def config():
    """Create test configuration."""
    return MockConfig(MockChunkingConfig(
        chunk_size=200,
        chunk_overlap=50,
        min_chunk_size=50,
        max_chunk_size=500,
        parent_chunk_size=1000
    ))


@pytest.fixture
def sample_chunks_nested_sections():
    """Create sample chunks with nested section hierarchy."""
    return [
        DocumentChunk(
            text="第一章 系统概述",
            metadata=ChunkMetadata(
                chunk_id="chunk_001",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="系统采用分层架构设计。",
            metadata=ChunkMetadata(
                chunk_id="chunk_002",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="1.1 架构设计",
            metadata=ChunkMetadata(
                chunk_id="chunk_003",
                page_num=2,
                section_path="1.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="架构分为三层：表示层、业务层和数据层。",
            metadata=ChunkMetadata(
                chunk_id="chunk_004",
                page_num=2,
                section_path="1.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="1.1.1 表示层",
            metadata=ChunkMetadata(
                chunk_id="chunk_005",
                page_num=3,
                section_path="1.1.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="表示层负责用户交互和界面展示。",
            metadata=ChunkMetadata(
                chunk_id="chunk_006",
                page_num=3,
                section_path="1.1.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="1.1.2 业务层",
            metadata=ChunkMetadata(
                chunk_id="chunk_007",
                page_num=4,
                section_path="1.1.2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="业务层处理核心业务逻辑和数据验证。",
            metadata=ChunkMetadata(
                chunk_id="chunk_008",
                page_num=4,
                section_path="1.1.2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
    ]


@pytest.fixture
def sample_chunks_cross_page_table():
    """Create sample chunks with cross-page table."""
    return [
        DocumentChunk(
            text="2. 性能测试结果",
            metadata=ChunkMetadata(
                chunk_id="chunk_101",
                page_num=5,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="下表展示了系统的性能指标：",
            metadata=ChunkMetadata(
                chunk_id="chunk_102",
                page_num=5,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="| 指标 | 数值 | 单位 |\n|-----|------|------|\n| 吞吐量 | 1000 | req/s |",
            metadata=ChunkMetadata(
                chunk_id="chunk_103",
                page_num=5,
                section_path="2",
                content_type="table",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="| 延迟 | 50 | ms |\n| 并发数 | 500 | 个 |",
            metadata=ChunkMetadata(
                chunk_id="chunk_104",
                page_num=6,
                section_path="2",
                content_type="table",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="系统在高并发场景下表现稳定。",
            metadata=ChunkMetadata(
                chunk_id="chunk_105",
                page_num=6,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
    ]


@pytest.fixture
def sample_chunks_long_text():
    """Create sample chunks with long text requiring multiple child chunks."""
    long_text = "这是一个很长的段落。" * 100  # Create long text
    return [
        DocumentChunk(
            text="3. 详细说明",
            metadata=ChunkMetadata(
                chunk_id="chunk_201",
                page_num=7,
                section_path="3",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text=long_text,
            metadata=ChunkMetadata(
                chunk_id="chunk_202",
                page_num=7,
                section_path="3",
                content_type="text",
                parent_chunk_id=None
            )
        ),
    ]


class TestHierarchicalChunker:
    """Test cases for HierarchicalChunker class."""

    def test_initialization(self, config):
        """Test chunker initialization with config."""
        chunker = HierarchicalChunker(config)

        assert chunker.config == config
        assert chunker.chunk_size == config.chunking.chunk_size
        assert chunker.overlap == config.chunking.chunk_overlap

    def test_chunk_returns_two_lists(self, config, sample_chunks_nested_sections):
        """Test that chunk method returns tuple of two lists."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_nested_sections)

        assert isinstance(parents, list)
        assert isinstance(children, list)
        assert len(parents) > 0
        assert len(children) > 0

    def test_parent_chunks_per_section(self, config, sample_chunks_nested_sections):
        """Test that one parent chunk is created per section."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_nested_sections)

        # Should have parent chunks for sections: 1, 1.1, 1.1.1, 1.1.2
        section_paths = {p.metadata.section_path for p in parents}
        expected_sections = {"1", "1.1", "1.1.1", "1.1.2"}

        assert section_paths == expected_sections
        assert len(parents) == 4

    def test_parent_chunk_content_type(self, config, sample_chunks_nested_sections):
        """Test that parent chunks have correct content_type."""
        chunker = HierarchicalChunker(config)
        parents, _ = chunker.chunk(sample_chunks_nested_sections)

        for parent in parents:
            assert parent.metadata.content_type == "parent_section"
            assert parent.metadata.parent_chunk_id is None

    def test_parent_chunk_contains_all_text(self, config, sample_chunks_nested_sections):
        """Test that parent chunk contains concatenated text from all chunks."""
        chunker = HierarchicalChunker(config)
        parents, _ = chunker.chunk(sample_chunks_nested_sections)

        # Find parent for section "1.1.1"
        parent_1_1_1 = next(
            p for p in parents if p.metadata.section_path == "1.1.1"
        )

        # Should contain text from both chunks in section 1.1.1
        assert "表示层" in parent_1_1_1.text
        assert "表示层负责用户交互和界面展示" in parent_1_1_1.text

    def test_child_chunks_reference_parent(self, config, sample_chunks_nested_sections):
        """Test that child chunks have parent_chunk_id pointing to parent."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_nested_sections)

        parent_ids = {p.metadata.chunk_id for p in parents}

        for child in children:
            assert child.metadata.parent_chunk_id in parent_ids
            assert child.metadata.content_type == "text"

    def test_child_chunk_size_limit(self, config, sample_chunks_long_text):
        """Test that child chunks respect chunk_size limit."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_long_text)

        # Find parent for section "3"
        parent_3 = next(p for p in parents if p.metadata.section_path == "3")

        # Check that all child chunks are within size limit
        for child in children:
            if child.metadata.parent_chunk_id == parent_3.metadata.chunk_id:
                assert len(child.text) <= config.chunking.chunk_size

    def test_child_chunks_with_overlap(self, config, sample_chunks_long_text):
        """Test that child chunks have overlap between them."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_long_text)

        # Find children for section "3"
        parent_3 = next(p for p in parents if p.metadata.section_path == "3")
        section_children = [
            c for c in children
            if c.metadata.parent_chunk_id == parent_3.metadata.chunk_id
        ]

        if len(section_children) > 1:
            # Check that consecutive chunks have overlap
            for i in range(len(section_children) - 1):
                chunk1_end = section_children[i].text[-50:]
                chunk2_start = section_children[i + 1].text[:50]
                # Should have some overlap
                combined = chunk1_end + chunk2_start
                assert len(combined) < len(chunk1_end) + len(chunk2_start)

    def test_cross_page_table_grouping(self, config, sample_chunks_cross_page_table):
        """Test that chunks from cross-page table are grouped in same section."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_cross_page_table)

        # Should have one parent for section "2" containing all table parts
        parent_2 = next(p for p in parents if p.metadata.section_path == "2")

        # Should contain both parts of the table
        assert "吞吐量" in parent_2.text
        assert "延迟" in parent_2.text
        assert "并发数" in parent_2.text

    def test_nested_sections_hierarchy(self, config, sample_chunks_nested_sections):
        """Test handling of nested section hierarchy."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_nested_sections)

        # Check that section paths are preserved correctly
        for parent in parents:
            assert "." in parent.metadata.section_path or parent.metadata.section_path.isdigit()
            assert parent.metadata.section_path in ["1", "1.1", "1.1.1", "1.1.2"]

    def test_empty_chunks_list(self, config):
        """Test handling of empty chunks list."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk([])

        assert parents == []
        assert children == []

    def test_single_chunk(self, config):
        """Test handling of single chunk."""
        single_chunk = [
            DocumentChunk(
                text="Single chunk content",
                metadata=ChunkMetadata(
                    chunk_id="single_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
        ]

        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(single_chunk)

        assert len(parents) == 1
        assert len(children) == 1
        assert parents[0].text == "Single chunk content"
        assert children[0].text == "Single chunk content"
        assert children[0].metadata.parent_chunk_id == parents[0].metadata.chunk_id

    def test_chunk_metadata_preservation(self, config, sample_chunks_cross_page_table):
        """Test that page numbers and section paths are preserved."""
        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(sample_chunks_cross_page_table)

        # Parent chunk should have page number from first chunk in section
        parent_2 = next(p for p in parents if p.metadata.section_path == "2")
        assert parent_2.metadata.page_num == 5  # First chunk in section 2

        # Child chunks should have same page number as parent
        section_children = [
            c for c in children
            if c.metadata.parent_chunk_id == parent_2.metadata.chunk_id
        ]

        for child in section_children:
            assert child.metadata.page_num == 5
            assert child.metadata.section_path == "2"

    def test_multiple_sections_same_page(self, config):
        """Test handling multiple sections on the same page."""
        chunks = [
            DocumentChunk(
                text="Section 1 content",
                metadata=ChunkMetadata(
                    chunk_id="same_001",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
            DocumentChunk(
                text="Section 2 content",
                metadata=ChunkMetadata(
                    chunk_id="same_002",
                    page_num=1,
                    section_path="2",
                    content_type="text",
                    parent_chunk_id=None
                )
            ),
        ]

        chunker = HierarchicalChunker(config)
        parents, children = chunker.chunk(chunks)

        assert len(parents) == 2
        section_paths = {p.metadata.section_path for p in parents}
        assert section_paths == {"1", "2"}

    def test_chunk_order_preservation(self, config, sample_chunks_nested_sections):
        """Test that chunks maintain their order within sections."""
        chunker = HierarchicalChunker(config)
        parents, _ = chunker.chunk(sample_chunks_nested_sections)

        # Find parent for section "1"
        parent_1 = next(p for p in parents if p.metadata.section_path == "1")

        # Should contain text in original order
        lines = parent_1.text.split("\n\n")
        assert "第一章 系统概述" in lines[0] or "系统采用分层架构设计" in lines[0]
