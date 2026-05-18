"""Tests for ContextAssembler module."""

import pytest
from unittest.mock import Mock

from models import DocumentChunk, ChunkMetadata
from generator import ContextAssembler


class MockTokenCounter:
    """Mock token counter for testing."""

    def __init__(self):
        self.counts = {}

    def set_count(self, text: str, count: int):
        """Set a specific token count for a text."""
        self.counts[text] = count

    def count(self, text: str) -> int:
        """Return mock token count."""
        # Simple heuristic: 1 token per 2 characters for testing
        return self.counts.get(text, len(text) // 2)

    def count_chunks(self, chunks) -> int:
        """Count tokens for chunks."""
        return sum(self.count(chunk.text) for chunk in chunks)


@pytest.fixture
def token_counter():
    """Create a mock token counter."""
    return MockTokenCounter()


@pytest.fixture
def sample_chunks():
    """Create sample chunks with different sections for testing."""
    return [
        DocumentChunk(
            text="3.2.1 数据流设计",
            metadata=ChunkMetadata(
                chunk_id="001",
                page_num=1,
                section_path="3.2.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="数据流设计采用管道模式，确保数据在各层之间有序流动。",
            metadata=ChunkMetadata(
                chunk_id="002",
                page_num=1,
                section_path="3.2.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="7.1 故障处理",
            metadata=ChunkMetadata(
                chunk_id="003",
                page_num=2,
                section_path="7.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="系统采用自动重试机制处理临时故障，最多重试3次。",
            metadata=ChunkMetadata(
                chunk_id="004",
                page_num=2,
                section_path="7.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="故障超过阈值时触发告警通知运维人员。",
            metadata=ChunkMetadata(
                chunk_id="005",
                page_num=2,
                section_path="7.1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
    ]


@pytest.fixture
def sample_chunks_with_tables():
    """Create sample chunks including table chunks."""
    return [
        DocumentChunk(
            text="2 性能指标",
            metadata=ChunkMetadata(
                chunk_id="101",
                page_num=3,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="系统性能如下表所示：",
            metadata=ChunkMetadata(
                chunk_id="102",
                page_num=3,
                section_path="2",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="| 指标 | 数值 |\n|-----|------|\n| QPS | 1000 |",
            metadata=ChunkMetadata(
                chunk_id="103",
                page_num=3,
                section_path="2",
                content_type="table",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="1 系统概述",
            metadata=ChunkMetadata(
                chunk_id="104",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
        DocumentChunk(
            text="系统采用分布式架构设计。",
            metadata=ChunkMetadata(
                chunk_id="105",
                page_num=1,
                section_path="1",
                content_type="text",
                parent_chunk_id=None
            )
        ),
    ]


class TestContextAssembler:
    """Tests for ContextAssembler class."""

    def test_init(self, token_counter):
        """Test ContextAssembler initialization."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        assert assembler.max_tokens == 1000
        assert assembler.token_counter == token_counter

    def test_assemble_basic(self, token_counter, sample_chunks):
        """Test basic assembly with multiple sections."""
        assembler = ContextAssembler(max_tokens=500, token_counter=token_counter)

        result = assembler.assemble(sample_chunks)

        assert isinstance(result, str)
        assert len(result) > 0
        assert "3.2.1" in result or "数据流设计" in result
        assert "7.1" in result or "故障处理" in result
        assert "[片段" in result

    def test_assemble_section_grouping(self, token_counter, sample_chunks):
        """Test that chunks are grouped by section."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        result = assembler.assemble(sample_chunks)

        # Check that sections are separated
        sections = result.split("【")
        assert len(sections) >= 2  # At least 2 sections

    def test_assemble_with_chunk_ids(self, token_counter, sample_chunks):
        """Test that chunk IDs are included in output."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        result = assembler.assemble(sample_chunks)

        assert "[片段001]" in result
        assert "[片段002]" in result
        assert "[片段003]" in result

    def test_assemble_empty_list(self, token_counter):
        """Test assembly with empty chunk list."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        result = assembler.assemble([])

        assert result == ""

    def test_assemble_token_limit(self, token_counter, sample_chunks):
        """Test that assembly respects token limit."""
        # Set very low token limit
        assembler = ContextAssembler(max_tokens=50, token_counter=token_counter)

        result = assembler.assemble(sample_chunks)

        # Result should be shorter than full content
        assert len(result) > 0
        # Should not include all chunks due to token limit
        assert not all(f"[片段{cid:03d}]" in result for cid in range(1, 6))

    def test_assemble_preserves_tables(self, token_counter, sample_chunks_with_tables):
        """Test that table chunks are preserved in their sections."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        result = assembler.assemble(sample_chunks_with_tables)

        assert "2" in result or "性能指标" in result
        assert "|" in result  # Table markdown
        assert "QPS" in result  # Table content

    def test_assemble_single_section(self, token_counter):
        """Test assembly with chunks from single section."""
        chunks = [
            DocumentChunk(
                text=f"这是第 {i} 段内容。",
                metadata=ChunkMetadata(
                    chunk_id=f"{i:03d}",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
            for i in range(1, 6)
        ]

        assembler = ContextAssembler(max_tokens=500, token_counter=token_counter)
        result = assembler.assemble(chunks)

        assert "1" in result
        assert "[片段001]" in result
        assert "[片段005]" in result

    def test_assemble_maintains_order(self, token_counter, sample_chunks):
        """Test that chunks maintain their order within sections."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        result = assembler.assemble(sample_chunks)

        # Find positions of chunk IDs
        pos_001 = result.find("[片段001]")
        pos_002 = result.find("[片段002]")
        pos_003 = result.find("[片段003]")

        # Within same section, order should be maintained
        assert pos_001 < pos_002  # Both in section 3.2.1
        # pos_003 might be in different section, so order relative to 002 depends on section order

    def test_group_by_section(self, token_counter, sample_chunks):
        """Test _group_by_section method."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        sections = assembler._group_by_section(sample_chunks)

        assert "3.2.1" in sections
        assert "7.1" in sections
        assert len(sections["3.2.1"]) == 2
        assert len(sections["7.1"]) == 3

    def test_extract_section_titles(self, token_counter, sample_chunks):
        """Test _extract_section_titles method."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        sections = assembler._group_by_section(sample_chunks)
        titles = assembler._extract_section_titles(sections)

        assert "3.2.1" in titles
        assert "7.1" in titles
        # Should extract "3.2.1 数据流设计" as title for section 3.2.1
        assert "数据流设计" in titles["3.2.1"]

    def test_is_likely_title(self, token_counter):
        """Test _is_likely_title method."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        # Starts with number pattern
        assert assembler._is_likely_title("3.2.1 数据流设计")

        # Starts with chapter keyword
        assert assembler._is_likely_title("第一章 系统概述")

        # Short text without period
        assert assembler._is_likely_title("系统架构设计")

        # Long sentence ending with period (not a title)
        assert not assembler._is_likely_title("这是一个很长的句子，它不应该是标题。")

    def test_build_partial_section(self, token_counter):
        """Test _build_partial_section with token limit."""
        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)

        chunks = [
            DocumentChunk(
                text=f"这是第 {i} 段内容。" * 10,
                metadata=ChunkMetadata(
                    chunk_id=f"{i:03d}",
                    page_num=1,
                    section_path="1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
            for i in range(1, 6)
        ]

        # Build partial section with limited tokens
        partial = assembler._build_partial_section(
            "1", "测试章节", chunks, remaining_tokens=100
        )

        assert "【测试章节】" in partial
        # Should not include all chunks due to token limit

    def test_multiple_chunks_same_section(self, token_counter):
        """Test assembly with multiple chunks from same section."""
        chunks = [
            DocumentChunk(
                text=f"段落 {i} 的内容。",
                metadata=ChunkMetadata(
                    chunk_id=f"chunk_{i}",
                    page_num=1,
                    section_path="1.1",
                    content_type="text",
                    parent_chunk_id=None
                )
            )
            for i in range(1, 11)
        ]

        assembler = ContextAssembler(max_tokens=1000, token_counter=token_counter)
        result = assembler.assemble(chunks)

        assert "1.1" in result
        # Should include multiple chunks
        assert result.count("[片段") >= 5
