"""PDF parser for extracting structured content from PDF documents."""

import re
import uuid
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

import fitz
from unstructured.partition.auto import partition
from unstructured.documents.elements import Table, ElementType

from models import DocumentChunk, ChunkMetadata
from config import Config


class PDFParser:
    """Parser for extracting structured content from PDF documents."""

    def __init__(self, config: Config):
        """
        Initialize PDF parser with configuration.

        Args:
            config: Configuration object containing parser settings.
        """
        self.config = config
        self.chunk_size = config.chunking.chunk_size
        self.min_chunk_size = config.chunking.min_chunk_size
        
        # Title detection patterns
        self.title_patterns = {
            'chinese_num': r'^[一二三四五六七八九十]+[、\.]\s*',
            'arabic_num': r'^\d+(\.\d+)*[、\.]\s*',
            'chapter': r'^第[一二三四五六七八九十]+[章节篇]\s*\S+',
        }
        
        # Track section hierarchy across pages
        self.section_stack: List[Dict[str, Any]] = []
        
    def parse(self, pdf_path: str) -> List[DocumentChunk]:
        """
        Parse PDF document and extract structured chunks.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List of DocumentChunk objects containing extracted content.
        """
        self.section_stack = []
        chunks = []
        
        try:
            # Open PDF document
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract content from this page
                page_chunks = self._parse_page(page, page_num + 1)
                chunks.extend(page_chunks)
                
            doc.close()
            
        except Exception as e:
            raise RuntimeError(f"Failed to parse PDF {pdf_path}: {e}") from e
        
        return chunks
    
    def _parse_page(self, page: fitz.Page, page_num: int) -> List[DocumentChunk]:
        """
        Parse a single page and extract chunks.

        Args:
            page: PyMuPDF page object.
            page_num: Page number (1-indexed).

        Returns:
            List of DocumentChunk objects from this page.
        """
        chunks = []
        
        # Use unstructured for multi-column layout detection
        try:
            unstructured_elements = self._parse_with_unstructured(page)
        except Exception as e:
            # Fallback to basic extraction if unstructured fails
            unstructured_elements = []
        
        # Extract basic text and layout info using PyMuPDF
        blocks = page.get_text("dict")["blocks"]
        
        # Identify titles and build section hierarchy
        titles = self._identify_titles(blocks)
        
        # Detect tables on the page
        table_regions = self._detect_tables(page)
        
        # Process content by type
        current_section_path = self._get_current_section_path()
        chunk_counter = 0
        
        for block in blocks:
            if "lines" not in block:
                continue
                
            block_text = self._extract_block_text(block)
            if not block_text or len(block_text.strip()) < self.min_chunk_size:
                continue
            
            # Check if this block is a title
            is_title, title_level = self._is_title_block(block, titles)
            
            if is_title:
                # Update section path
                section_num, section_title = self._parse_title(block_text)
                if section_num:
                    self._update_section_stack(section_num, section_title, title_level)
                    current_section_path = self._get_current_section_path()
                continue
            
            # Check if block is in a table region
            block_bbox = block.get("bbox", (0, 0, 0, 0))
            is_table = self._is_in_table_region(block_bbox, table_regions)
            
            if is_table:
                # Extract table structure
                table_content = self._extract_table_content(page, block_bbox)
                content_type = "table"
            else:
                # Regular text content
                table_content = None
                content_type = "text"
            
            # Create chunk
            chunk_id = f"p{page_num}_chunk{chunk_counter}"
            
            metadata = ChunkMetadata(
                chunk_id=chunk_id,
                page_num=page_num,
                section_path=current_section_path,
                content_type=content_type,
                parent_chunk_id=None
            )
            
            # Use table description if available
            text_content = table_content if table_content else block_text
            
            chunk = DocumentChunk(
                text=text_content,
                metadata=metadata
            )
            
            chunks.append(chunk)
            chunk_counter += 1
        
        # Also process unstructured elements for complex layouts
        for element in unstructured_elements:
            if isinstance(element, Table):
                # Process table from unstructured
                table_text = self._format_unstructured_table(element)
                
                chunk_id = f"p{page_num}_table_{uuid.uuid4().hex[:8]}"
                
                metadata = ChunkMetadata(
                    chunk_id=chunk_id,
                    page_num=page_num,
                    section_path=current_section_path,
                    content_type="table",
                    parent_chunk_id=None
                )
                
                chunk = DocumentChunk(
                    text=table_text,
                    metadata=metadata
                )
                
                chunks.append(chunk)
        
        return chunks
    
    def _parse_with_unstructured(self, page: fitz.Page) -> List:
        """
        Parse page using unstructured library for complex layouts.

        Args:
            page: PyMuPDF page object.

        Returns:
            List of unstructured document elements.
        """
        try:
            # This would typically work on a file path
            # For now, return empty list as placeholder
            # In production, you'd extract page as image or use pdf_file_path
            return []
        except Exception:
            return []
    
    def _identify_titles(self, blocks: List[Dict]) -> List[Dict]:
        """
        Identify potential title blocks by analyzing font properties.

        Args:
            blocks: List of text blocks from PyMuPDF.

        Returns:
            List of identified title blocks with level information.
        """
        titles = []
        
        for block in blocks:
            if "lines" not in block:
                continue
            
            for line in block["lines"]:
                for span in line["spans"]:
                    text = span.get("text", "").strip()
                    if not text:
                        continue
                    
                    # Check font properties
                    font_size = span.get("size", 12)
                    is_bold = "bold" in span.get("font", "").lower()
                    flags = span.get("flags", 0)
                    
                    # Check if matches title patterns
                    is_title = False
                    level = 3
                    
                    for pattern in self.title_patterns.values():
                        if re.match(pattern, text):
                            is_title = True
                            break
                    
                    # Large font or bold text might be a title
                    if font_size > 14 or (flags & 2**4) or is_bold:
                        is_title = True
                        if font_size > 18:
                            level = 1
                        elif font_size > 16:
                            level = 2
                    
                    if is_title and len(text) < 100:
                        titles.append({
                            "text": text,
                            "level": level,
                            "font_size": font_size,
                            "bbox": span.get("bbox", (0, 0, 0, 0))
                        })
        
        return titles
    
    def _is_title_block(self, block: Dict, titles: List[Dict]) -> Tuple[bool, int]:
        """
        Check if a block is a title.

        Args:
            block: Text block from PyMuPDF.
            titles: List of identified titles.

        Returns:
            Tuple of (is_title, title_level).
        """
        block_text = self._extract_block_text(block).strip()
        
        for title in titles:
            if title["text"] in block_text:
                return True, title["level"]
        
        return False, 0
    
    def _parse_title(self, title_text: str) -> Tuple[Optional[str], str]:
        """
        Parse title text to extract section number and title.

        Args:
            title_text: Title text string.

        Returns:
            Tuple of (section_number, title).
        """
        # Try to match numbered section patterns
        patterns = [
            r'^(\d+(\.\d+)*)[、\.]\s*(.+)$',
            r'^([一二三四五六七八九十]+)[、\.]\s*(.+)$',
            r'^第([一二三四五六七八九十]+)[章节篇]\s*(.+)$',
        ]
        
        for pattern in patterns:
            match = re.match(pattern, title_text)
            if match:
                num = match.group(1)
                title = match.group(3).strip()
                return num, title
        
        return None, title_text
    
    def _update_section_stack(self, section_num: str, title: str, level: int) -> None:
        """
        Update section stack based on new title.

        Args:
            section_num: Section number (e.g., "1.2").
            title: Section title.
            level: Title level (1, 2, 3...).
        """
        # Remove sections at or below this level
        self.section_stack = [s for s in self.section_stack if s["level"] < level]
        
        # Add new section
        self.section_stack.append({
            "num": section_num,
            "title": title,
            "level": level
        })
    
    def _get_current_section_path(self) -> str:
        """
        Get current section path as dotted notation.

        Returns:
            Section path string (e.g., "1.2.3").
        """
        if not self.section_stack:
            return "0"
        
        return ".".join(s["num"] for s in self.section_stack if s["num"])
    
    def _detect_tables(self, page: fitz.Page) -> List[Tuple[float, float, float, float]]:
        """
        Detect table regions on a page.

        Args:
            page: PyMuPDF page object.

        Returns:
            List of bounding boxes for detected tables.
        """
        tables = []
        
        try:
            # Use find_tables method (available in newer PyMuPDF versions)
            table_finder = page.find_tables()
            tables = [table.bbox for table in table_finder.tables]
        except Exception:
            # Fallback: look for horizontal and vertical lines
            # This is a simplified approach
            pass
        
        return tables
    
    def _is_in_table_region(
        self,
        bbox: Tuple[float, float, float, float],
        table_regions: List[Tuple[float, float, float, float]]
    ) -> bool:
        """
        Check if a bounding box is within any table region.

        Args:
            bbox: Bounding box to check.
            table_regions: List of table bounding boxes.

        Returns:
            True if bbox overlaps with a table region.
        """
        for table_bbox in table_regions:
            if self._bboxes_overlap(bbox, table_bbox):
                return True
        return False
    
    def _bboxes_overlap(
        self,
        bbox1: Tuple[float, float, float, float],
        bbox2: Tuple[float, float, float, float]
    ) -> bool:
        """
        Check if two bounding boxes overlap.

        Args:
            bbox1: First bounding box (x0, y0, x1, y1).
            bbox2: Second bounding box.

        Returns:
            True if boxes overlap.
        """
        return not (bbox1[2] < bbox2[0] or bbox1[0] > bbox2[2] or
                   bbox1[3] < bbox2[1] or bbox1[1] > bbox2[3])
    
    def _extract_block_text(self, block: Dict) -> str:
        """
        Extract text from a block.

        Args:
            block: Text block from PyMuPDF.

        Returns:
            Extracted text string.
        """
        lines = []
        for line in block.get("lines", []):
            line_text = ""
            for span in line.get("spans", []):
                line_text += span.get("text", "")
            lines.append(line_text)
        
        return "\n".join(lines).strip()
    
    def _extract_table_content(
        self,
        page: fitz.Page,
        bbox: Tuple[float, float, float, float]
    ) -> Optional[str]:
        """
        Extract structured content from a table.

        Args:
            page: PyMuPDF page object.
            bbox: Table bounding box.

        Returns:
            Structured table description or None.
        """
        try:
            # Use table_extractor placeholder
            table_info = self._table_extractor_placeholder(page, bbox)
            return table_info
        except Exception:
            return None
    
    def _table_extractor_placeholder(
        self,
        page: fitz.Page,
        bbox: Tuple[float, float, float, float]
    ) -> str:
        """
        Placeholder for table extraction logic.
        
        This method will be implemented later to properly extract
        table structure and convert to structured text description.

        Args:
            page: PyMuPDF page object.
            bbox: Table bounding box.

        Returns:
            Table description string.
        """
        # Placeholder implementation
        # In production, this would:
        # 1. Extract table cells using OCR or PDF structure
        # 2. Identify rows and columns
        # 3. Generate structured description
        
        table_num = f"表{bbox[0]}-{bbox[1]}"
        return f"[表格] {table_num}：表格区域位于页面坐标 ({bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f})，包含表格数据"
    
    def _format_unstructured_table(self, table: Table) -> str:
        """
        Format unstructured table element as text.

        Args:
            table: Unstructured Table element.

        Returns:
            Formatted table text.
        """
        try:
            # Get table HTML representation if available
            html_text = str(table.metadata.html_text if hasattr(table.metadata, 'html_text') else "")
            
            if html_text:
                return f"[表格数据]\n{html_text}"
            
            # Fallback: extract text content
            return f"[表格数据]\n{table.text}"
            
        except Exception:
            return f"[表格数据]\n{table.text}"
