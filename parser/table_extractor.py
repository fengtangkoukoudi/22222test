"""Table extractor for converting PDF tables to Markdown format."""

from typing import List
import fitz


class TableExtractor:
    """Extractor for converting PDF tables to Markdown format."""

    @staticmethod
    def extract_tables(page: fitz.Page) -> List[str]:
        """
        Extract tables from a PDF page and convert to Markdown format.

        Args:
            page: PyMuPDF Page object to extract tables from.

        Returns:
            List of Markdown-formatted table strings. Returns empty list
            if no tables are found.

        Example:
            >>> doc = fitz.open("document.pdf")
            >>> page = doc[0]
            >>> tables = TableExtractor.extract_tables(page)
            >>> for table in tables:
            ...     print(table)
        """
        markdown_tables = []

        try:
            table_finder = page.find_tables()
            
            if not table_finder.tables:
                return []
            
            for table_num, table in enumerate(table_finder.tables, start=1):
                markdown_table = TableExtractor._table_to_markdown(
                    table, 
                    table_num
                )
                markdown_tables.append(markdown_table)
                
        except Exception:
            return []

        return markdown_tables

    @staticmethod
    def _table_to_markdown(table: fitz.Table, table_num: int) -> str:
        """
        Convert a PyMuPDF Table object to Markdown format.

        Args:
            table: PyMuPDF Table object.
            table_num: Table number for identification.

        Returns:
            Markdown-formatted table string.
        """
        if not table.extract():
            return f"**表 {table_num}**\n\n[空表格]\n"

        rows = table.extract()
        
        if not rows or len(rows) == 0:
            return f"**表 {table_num}**\n\n[空表格]\n"

        markdown_lines = [f"**表 {table_num}**\n"]
        
        num_cols = max(len(row) for row in rows) if rows else 0
        
        if num_cols == 0:
            return f"**表 {table_num}**\n\n[空表格]\n"

        for row_idx, row in enumerate(rows):
            row_cells = []
            
            for col_idx in range(num_cols):
                if col_idx < len(row):
                    cell_text = str(row[col_idx]).strip()
                    cell_text = cell_text.replace("|", "\\|")
                    cell_text = cell_text.replace("\n", " ")
                else:
                    cell_text = ""
                
                row_cells.append(cell_text)
            
            markdown_lines.append("| " + " | ".join(row_cells) + " |")
            
            if row_idx == 0:
                separator = "| " + " | ".join(["---"] * num_cols) + " |"
                markdown_lines.append(separator)

        return "\n".join(markdown_lines)
