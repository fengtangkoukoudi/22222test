"""Tests for TableExtractor class."""

import sys
from pathlib import Path
import importlib.util

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Remove built-in parser module to avoid conflicts
if 'parser' in sys.modules:
    del sys.modules['parser']

# Import our parser package explicitly
spec = importlib.util.spec_from_file_location(
    "parser.table_extractor",
    str(project_root / "parser" / "table_extractor.py")
)
table_extractor = importlib.util.module_from_spec(spec)
sys.modules['parser.table_extractor'] = table_extractor
sys.modules['parser'] = importlib.util.module_from_spec(
    importlib.util.spec_from_file_location(
        "parser",
        str(project_root / "parser" / "__init__.py")
    )
)

spec.loader.exec_module(table_extractor)

import pytest
from unittest.mock import Mock, MagicMock

TableExtractor = table_extractor.TableExtractor


@pytest.fixture
def mock_table_2x3():
    """Create a mock 2x3 table."""
    table = Mock()
    table.extract = Mock(return_value=[
        ["列1", "列2", "列3"],
        ["数据1", "数据2", "数据3"]
    ])
    return table


@pytest.fixture
def mock_table_with_special_chars():
    """Create a mock table with special characters."""
    table = Mock()
    table.extract = Mock(return_value=[
        ["|特殊|", "换行\n测试"],
        ["|值1|", "值2"]
    ])
    return table


@pytest.fixture
def mock_table_empty():
    """Create a mock empty table."""
    table = Mock()
    table.extract = Mock(return_value=[])
    return table


@pytest.fixture
def mock_table_with_empty_cells():
    """Create a mock table with varying row lengths."""
    table = Mock()
    table.extract = Mock(return_value=[
        ["标题1", "标题2", "标题3"],
        ["数据1", "数据2"],
        ["数据3"]
    ])
    return table


@pytest.fixture
def mock_page_with_tables(mock_table_2x3, mock_table_with_special_chars):
    """Create a mock PDF page with two tables."""
    page = Mock()
    
    table_finder = Mock()
    table_finder.tables = [mock_table_2x3, mock_table_with_special_chars]
    
    page.find_tables = Mock(return_value=table_finder)
    
    return page


@pytest.fixture
def mock_page_no_tables():
    """Create a mock PDF page with no tables."""
    page = Mock()
    
    table_finder = Mock()
    table_finder.tables = []
    
    page.find_tables = Mock(return_value=table_finder)
    
    return page


@pytest.fixture
def mock_page_find_tables_error():
    """Create a mock PDF page where find_tables raises an error."""
    page = Mock()
    page.find_tables = Mock(side_effect=Exception("Find tables error"))
    return page


class TestTableExtractor:
    """Test cases for TableExtractor class."""

    def test_extract_tables_returns_list(self, mock_page_with_tables):
        """Test that extract_tables returns a list."""
        result = TableExtractor.extract_tables(mock_page_with_tables)
        
        assert isinstance(result, list)

    def test_extract_tables_with_tables(self, mock_page_with_tables):
        """Test extracting tables from a page with tables."""
        result = TableExtractor.extract_tables(mock_page_with_tables)
        
        assert len(result) == 2

    def test_extract_tables_no_tables(self, mock_page_no_tables):
        """Test extracting tables from a page with no tables."""
        result = TableExtractor.extract_tables(mock_page_no_tables)
        
        assert result == []

    def test_extract_tables_find_tables_error(self, mock_page_find_tables_error):
        """Test handling of find_tables error."""
        result = TableExtractor.extract_tables(mock_page_find_tables_error)
        
        assert result == []

    def test_table_to_markdown_format(self, mock_table_2x3):
        """Test Markdown format of converted table."""
        result = TableExtractor._table_to_markdown(mock_table_2x3, 1)
        
        assert "**表 1**" in result
        assert "| 列1 | 列2 | 列3 |" in result
        assert "|---|---|---|" in result
        assert "| 数据1 | 数据2 | 数据3 |" in result

    def test_table_to_markdown_table_number(self, mock_table_2x3):
        """Test that table number is included."""
        result1 = TableExtractor._table_to_markdown(mock_table_2x3, 1)
        result2 = TableExtractor._table_to_markdown(mock_table_2x3, 5)
        
        assert "**表 1**" in result1
        assert "**表 5**" in result2
        assert "**表 2**" not in result1

    def test_table_to_markdown_special_chars(self, mock_table_with_special_chars):
        """Test handling of special characters in cells."""
        result = TableExtractor._table_to_markdown(mock_table_with_special_chars, 1)
        
        assert "\\|" in result
        assert " " in result
        assert "\n" not in result

    def test_table_to_markdown_empty_table(self, mock_table_empty):
        """Test handling of empty table."""
        result = TableExtractor._table_to_markdown(mock_table_empty, 1)
        
        assert "**表 1**" in result
        assert "[空表格]" in result

    def test_table_to_markdown_empty_cells(self, mock_table_with_empty_cells):
        """Test handling of tables with empty cells."""
        result = TableExtractor._table_to_markdown(mock_table_with_empty_cells, 1)
        
        assert "**表 1**" in result
        assert "| 标题1 | 标题2 | 标题3 |" in result
        assert "|---|---|---|" in result
        assert "| 数据1 | 数据2 | |" in result
        assert "| 数据3 | | |" in result

    def test_extract_tables_calls_find_tables(self, mock_page_with_tables):
        """Test that find_tables is called."""
        TableExtractor.extract_tables(mock_page_with_tables)
        
        mock_page_with_tables.find_tables.assert_called_once()

    def test_extract_tables_table_numbering(self, mock_page_with_tables):
        """Test that tables are numbered sequentially."""
        result = TableExtractor.extract_tables(mock_page_with_tables)
        
        assert "**表 1**" in result[0]
        assert "**表 2**" in result[1]

    def test_extract_tables_preserves_table_number(self, mock_page_with_tables):
        """Test that table numbers are preserved in output."""
        result = TableExtractor.extract_tables(mock_page_with_tables)
        
        for idx, table in enumerate(result, start=1):
            assert f"**表 {idx}**" in table

    def test_extract_tables_multiple_tables_same_structure(self):
        """Test extracting multiple tables with same structure."""
        page = Mock()
        
        table1 = Mock()
        table1.extract = Mock(return_value=[
            ["A", "B"],
            ["1", "2"]
        ])
        
        table2 = Mock()
        table2.extract = Mock(return_value=[
            ["C", "D"],
            ["3", "4"]
        ])
        
        table_finder = Mock()
        table_finder.tables = [table1, table2]
        page.find_tables = Mock(return_value=table_finder)
        
        result = TableExtractor.extract_tables(page)
        
        assert len(result) == 2
        assert "**表 1**" in result[0]
        assert "**表 2**" in result[1]
        assert "| A | B |" in result[0]
        assert "| C | D |" in result[1]

    def test_extract_tables_with_multiline_cells():
        """Test handling of cells with multiline text."""
        page = Mock()
        
        table = Mock()
        table.extract = Mock(return_value=[
            ["标题"],
            ["第一行\n第二行\n第三行"]
        ])
        
        table_finder = Mock()
        table_finder.tables = [table]
        page.find_tables = Mock(return_value=table_finder)
        
        result = TableExtractor.extract_tables(page)
        
        assert len(result) == 1
        assert "第一行 第二行 第三行" in result[0]
        assert "\n" not in result[0].split("第一行")[1].split("第三行")[0]

    def test_extract_tables_numeric_values():
        """Test handling of numeric values in table cells."""
        page = Mock()
        
        table = Mock()
        table.extract = Mock(return_value=[
            ["项目", "数值", "百分比"],
            ["A", "100", "50.5%"],
            ["B", "200", "75.3%"]
        ])
        
        table_finder = Mock()
        table_finder.tables = [table]
        page.find_tables = Mock(return_value=table_finder)
        
        result = TableExtractor.extract_tables(page)
        
        assert len(result) == 1
        assert "| 项目 | 数值 | 百分比 |" in result[0]
        assert "| A | 100 | 50.5% |" in result[0]

    def test_table_to_markdown_static_method(self, mock_table_2x3):
        """Test that _table_to_markdown is a static method."""
        assert callable(TableExtractor._table_to_markdown)

    def test_extract_tables_static_method(self, mock_page_with_tables):
        """Test that extract_tables is a static method."""
        assert callable(TableExtractor.extract_tables)

    def test_extract_tables_with_none_extract():
        """Test handling when table.extract returns None."""
        page = Mock()
        
        table = Mock()
        table.extract = Mock(return_value=None)
        
        table_finder = Mock()
        table_finder.tables = [table]
        page.find_tables = Mock(return_value=table_finder)
        
        result = TableExtractor.extract_tables(page)
        
        assert len(result) == 1
        assert "[空表格]" in result[0]
