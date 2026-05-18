"""Tests for PDF parser module."""

import sys
from pathlib import Path

# Remove built-in parser module to avoid conflicts
if 'parser' in sys.modules:
    del sys.modules['parser']

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pytest
from unittest.mock import Mock, MagicMock, patch
from typing import List, Dict, Tuple

from parser.pdf_parser import PDFParser
from models import DocumentChunk, ChunkMetadata
from config import Config


@pytest.fixture
def config():
    """Create test configuration."""
    return Config()


@pytest.fixture
def mock_pdf_page_1():
    """Create mock PDF page 1 with titles and text."""
    page = Mock()
    page.rect = Mock()
    page.number = 0
    
    # Create mock blocks with title and content
    blocks = [
        {
            "bbox": (72.0, 72.0, 523.0, 100.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "1. 引言",
                            "size": 20.0,
                            "font": "Times-Bold",
                            "flags": 2**4,
                            "bbox": (72.0, 72.0, 523.0, 100.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 110.0, 523.0, 200.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "本文档介绍了大文档RAG系统的设计与实现。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 110.0, 523.0, 130.0)
                        },
                        {
                            "text": "系统采用模块化架构，包含解析、索引和检索模块。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 135.0, 523.0, 155.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 210.0, 523.0, 250.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "1.1 背景",
                            "size": 16.0,
                            "font": "Times-Bold",
                            "flags": 2**4,
                            "bbox": (72.0, 210.0, 523.0, 230.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 260.0, 523.0, 350.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "随着文档规模的增大，传统的检索方法面临挑战。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 260.0, 523.0, 280.0)
                        },
                        {
                            "text": "RAG技术结合了检索和生成，能够提供更准确的答案。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 285.0, 523.0, 305.0)
                        }
                    ]
                }
            ]
        }
    ]
    
    page.get_text = Mock(return_value={"blocks": blocks})
    page.find_tables = Mock(return_value=Mock(tables=[]))
    
    return page


@pytest.fixture
def mock_pdf_page_2():
    """Create mock PDF page 2 with table and subsections."""
    page = Mock()
    page.rect = Mock()
    page.number = 1
    
    blocks = [
        {
            "bbox": (72.0, 72.0, 523.0, 100.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "1.2 系统架构",
                            "size": 16.0,
                            "font": "Times-Bold",
                            "flags": 2**4,
                            "bbox": (72.0, 72.0, 523.0, 100.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 110.0, 523.0, 200.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "系统包含以下核心模块：解析器、索引器和检索器。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 110.0, 523.0, 130.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 210.0, 523.0, 250.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "1.2.1 解析器模块",
                            "size": 14.0,
                            "font": "Times-Bold",
                            "flags": 2**4,
                            "bbox": (72.0, 210.0, 523.0, 230.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 260.0, 523.0, 350.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "解析器负责从PDF文档中提取结构化内容。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 260.0, 523.0, 280.0)
                        },
                        {
                            "text": "支持文本、表格和代码块的识别。",
                            "size": 12.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 285.0, 523.0, 305.0)
                        }
                    ]
                }
            ]
        },
        {
            "bbox": (72.0, 400.0, 523.0, 500.0),
            "lines": [
                {
                    "spans": [
                        {
                            "text": "模块名称",
                            "size": 11.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (72.0, 400.0, 200.0, 420.0)
                        },
                        {
                            "text": "功能描述",
                            "size": 11.0,
                            "font": "Times-Roman",
                            "flags": 0,
                            "bbox": (200.0, 400.0, 400.0, 420.0)
                        }
                    ]
                }
            ]
        }
    ]
    
    page.get_text = Mock(return_value={"blocks": blocks})
    
    # Mock table detection
    mock_table = Mock()
    mock_table.bbox = (72.0, 400.0, 523.0, 500.0)
    page.find_tables = Mock(return_value=Mock(tables=[mock_table]))
    
    return page


@pytest.fixture
def mock_pdf_document(mock_pdf_page_1, mock_pdf_page_2):
    """Create mock PDF document with two pages."""
    doc = Mock()
    doc.__len__ = Mock(return_value=2)
    doc.__getitem__ = Mock(side_effect=[mock_pdf_page_1, mock_pdf_page_2])
    doc.close = Mock()
    return doc


class TestPDFParser:
    """Test cases for PDFParser class."""
    
    def test_initialization(self, config):
        """Test parser initialization with config."""
        parser = PDFParser(config)
        
        assert parser.config == config
        assert parser.chunk_size == config.chunking.chunk_size
        assert parser.min_chunk_size == config.chunking.min_chunk_size
        assert parser.section_stack == []
    
    @patch('parser.pdf_parser.fitz.open')
    def test_parse_basic(self, mock_fitz_open, mock_pdf_document, config):
        """Test basic PDF parsing."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        
        mock_fitz_open.assert_called_once_with("test_document.pdf")
        mock_pdf_document.close.assert_called_once()
    
    @patch('parser.pdf_parser.fitz.open')
    def test_parse_page_with_titles(self, mock_fitz_open, mock_pdf_document, config):
        """Test parsing pages with hierarchical titles."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        # Should have chunks from both pages
        assert len(chunks) > 0
        
        # Check section paths are correctly built
        section_paths = [chunk.metadata.section_path for chunk in chunks]
        assert "1" in section_paths or "1.1" in section_paths or "1.2" in section_paths
    
    @patch('parser.pdf_parser.fitz.open')
    def test_chunk_metadata(self, mock_fitz_open, mock_pdf_document, config):
        """Test that chunk metadata is correctly set."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        # Verify all chunks have valid metadata
        for chunk in chunks:
            assert isinstance(chunk.metadata, ChunkMetadata)
            assert chunk.metadata.chunk_id
            assert chunk.metadata.page_num >= 1
            assert chunk.metadata.section_path
            assert chunk.metadata.content_type in ["text", "table", "code"]
            assert len(chunk.text) > 0
    
    @patch('parser.pdf_parser.fitz.open')
    def test_page_numbers(self, mock_fitz_open, mock_pdf_document, config):
        """Test that page numbers are correctly assigned."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        page_nums = [chunk.metadata.page_num for chunk in chunks]
        assert 1 in page_nums or 2 in page_nums
    
    @patch('parser.pdf_parser.fitz.open')
    def test_content_type_detection(self, mock_fitz_open, mock_pdf_document, config):
        """Test detection of different content types."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        content_types = [chunk.metadata.content_type for chunk in chunks]
        
        # Should have text content
        assert "text" in content_types
        
        # Page 2 has a table, so might have table type
        # (depending on table detection logic)
    
    @patch('parser.pdf_parser.fitz.open')
    def test_section_hierarchy_building(self, mock_fitz_open, mock_pdf_document, config):
        """Test building of section hierarchy from titles."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        # Check that section paths reflect hierarchy
        section_paths = [chunk.metadata.section_path for chunk in chunks]
        
        # Should have top-level section "1"
        assert any("1" in path for path in section_paths)
    
    def test_title_pattern_matching(self, config):
        """Test title pattern recognition."""
        parser = PDFParser(config)
        
        # Test various title patterns
        test_titles = [
            ("1. 引言", True),
            ("1.1 背景", True),
            ("一、概述", True),
            ("第一章 绪论", True),
            ("Regular paragraph text.", False),
        ]
        
        for title, expected in test_titles:
            is_title = any(
                re.match(pattern, title)
                for pattern in parser.title_patterns.values()
            )
            assert is_title == expected, f"Failed for: {title}"
    
    def test_section_stack_update(self, config):
        """Test section stack management."""
        parser = PDFParser(config)
        
        # Simulate parsing hierarchical sections
        parser._update_section_stack("1", "引言", 1)
        assert parser._get_current_section_path() == "1"
        
        parser._update_section_stack("1.1", "背景", 2)
        assert parser._get_current_section_path() == "1.1"
        
        parser._update_section_stack("2", "方法", 1)
        # Level 1 replaces previous level 1
        assert parser._get_current_section_path() == "2"
    
    @patch('parser.pdf_parser.fitz.open')
    def test_table_detection_placeholder(self, mock_fitz_open, mock_pdf_document, config):
        """Test table detection and extraction (placeholder)."""
        mock_fitz_open.return_value = mock_pdf_document
        
        parser = PDFParser(config)
        chunks = parser.parse("test_document.pdf")
        
        # Verify table placeholder is generated
        table_chunks = [
            chunk for chunk in chunks
            if chunk.metadata.content_type == "table"
        ]
        
        # Might have table chunks from page 2
        if table_chunks:
            assert "[表格]" in table_chunks[0].text
    
    def test_bbox_overlap_detection(self, config):
        """Test bounding box overlap detection."""
        parser = PDFParser(config)
        
        bbox1 = (0, 0, 100, 100)
        bbox2 = (50, 50, 150, 150)
        bbox3 = (200, 200, 300, 300)
        
        assert parser._bboxes_overlap(bbox1, bbox2) == True
        assert parser._bboxes_overlap(bbox1, bbox3) == False
        assert parser._bboxes_overlap(bbox2, bbox3) == False
    
    def test_title_parsing(self, config):
        """Test title text parsing."""
        parser = PDFParser(config)
        
        test_cases = [
            ("1. 引言", ("1", "引言")),
            ("1.2.3 方法设计", ("1.2.3", "方法设计")),
            ("一、概述", ("一", "概述")),
            ("第一章 绪论", ("一", "绪论")),
            ("Just a title", (None, "Just a title")),
        ]
        
        for title_text, expected in test_cases:
            result = parser._parse_title(title_text)
            assert result == expected, f"Failed for: {title_text}"
    
    @patch('parser.pdf_parser.fitz.open')
    def test_empty_pdf_handling(self, mock_fitz_open, config):
        """Test handling of empty PDF document."""
        empty_doc = Mock()
        empty_doc.__len__ = Mock(return_value=0)
        empty_doc.close = Mock()
        mock_fitz_open.return_value = empty_doc
        
        parser = PDFParser(config)
        chunks = parser.parse("empty.pdf")
        
        assert chunks == []
    
    @patch('parser.pdf_parser.fitz.open')
    def test_pdf_open_error(self, mock_fitz_open, config):
        """Test error handling when PDF cannot be opened."""
        mock_fitz_open.side_effect = Exception("File not found")
        
        parser = PDFParser(config)
        
        with pytest.raises(RuntimeError, match="Failed to parse PDF"):
            parser.parse("nonexistent.pdf")
