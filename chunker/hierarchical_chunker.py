"""Hierarchical chunker for creating parent-child document relationships."""

import uuid
from typing import List, Tuple, Dict, Any
from collections import defaultdict

from models import DocumentChunk, ChunkMetadata


class HierarchicalChunker:
    """Hierarchical chunker that creates parent-child relationships between chunks."""

    def __init__(self, config: Any):
        """
        Initialize hierarchical chunker with configuration.

        Args:
            config: Configuration object containing chunking settings.
        """
        self.config = config
        self.chunk_size = config.chunking.chunk_size
        self.overlap = config.chunking.chunk_overlap

    def chunk(
        self, chunks: List[DocumentChunk]
    ) -> Tuple[List[DocumentChunk], List[DocumentChunk]]:
        """
        Create hierarchical parent-child chunks from input chunks.

        Args:
            chunks: List of DocumentChunk objects to process.

        Returns:
            Tuple of (parent_chunks, child_chunks) where:
                - parent_chunks: One parent chunk per section containing full context
                - child_chunks: Smaller chunks split from parent chunks with overlap
        """
        # Group chunks by section_path
        sections = self._group_by_section(chunks)

        # Create parent and child chunks
        parent_chunks = []
        child_chunks = []

        for section_path, section_chunks in sections.items():
            # Sort chunks by page_num and chunk_id to maintain order
            sorted_chunks = sorted(
                section_chunks,
                key=lambda c: (c.metadata.page_num, c.metadata.chunk_id)
            )

            # Create parent chunk by concatenating all text in section
            parent_chunk = self._create_parent_chunk(
                section_path, sorted_chunks
            )
            parent_chunks.append(parent_chunk)

            # Create child chunks by splitting parent chunk
            section_child_chunks = self._create_child_chunks(
                parent_chunk, section_path
            )
            child_chunks.extend(section_child_chunks)

        return parent_chunks, child_chunks

    def _group_by_section(
        self, chunks: List[DocumentChunk]
    ) -> Dict[str, List[DocumentChunk]]:
        """
        Group chunks by their section_path.

        Args:
            chunks: List of DocumentChunk objects.

        Returns:
            Dictionary mapping section_path to list of chunks in that section.
        """
        sections = defaultdict(list)
        for chunk in chunks:
            sections[chunk.metadata.section_path].append(chunk)
        return sections

    def _create_parent_chunk(
        self,
        section_path: str,
        chunks: List[DocumentChunk]
    ) -> DocumentChunk:
        """
        Create a parent chunk containing all text from a section.

        Args:
            section_path: The section path identifier.
            chunks: List of chunks in this section.

        Returns:
            DocumentChunk representing the parent section.
        """
        # Concatenate all text with newlines
        full_text = "\n\n".join(chunk.text for chunk in chunks)

        # Determine representative page number (first chunk's page)
        page_num = chunks[0].metadata.page_num if chunks else 1

        # Create parent chunk metadata
        parent_metadata = ChunkMetadata(
            chunk_id=f"parent_{section_path}_{uuid.uuid4().hex[:8]}",
            page_num=page_num,
            section_path=section_path,
            content_type="parent_section",
            parent_chunk_id=None
        )

        return DocumentChunk(
            text=full_text,
            metadata=parent_metadata
        )

    def _create_child_chunks(
        self,
        parent_chunk: DocumentChunk,
        section_path: str
    ) -> List[DocumentChunk]:
        """
        Create child chunks by splitting parent chunk with overlap.

        Args:
            parent_chunk: The parent DocumentChunk to split.
            section_path: The section path identifier.

        Returns:
            List of child DocumentChunk objects.
        """
        child_chunks = []
        text = parent_chunk.text

        # Split text into smaller chunks with overlap
        text_chunks = self._split_text_with_overlap(text)

        # Create child chunk objects
        for idx, text_chunk in enumerate(text_chunks):
            child_metadata = ChunkMetadata(
                chunk_id=f"child_{section_path}_{idx}_{uuid.uuid4().hex[:8]}",
                page_num=parent_chunk.metadata.page_num,
                section_path=section_path,
                content_type="text",
                parent_chunk_id=parent_chunk.metadata.chunk_id
            )

            child_chunk = DocumentChunk(
                text=text_chunk,
                metadata=child_metadata
            )

            child_chunks.append(child_chunk)

        return child_chunks

    def _split_text_with_overlap(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap.

        Args:
            text: Input text to split.

        Returns:
            List of text chunks with overlap.
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            # Calculate end position
            end = start + self.chunk_size

            # Adjust end to not exceed text length
            if end > text_length:
                end = text_length

            # Extract chunk
            chunk = text[start:end]
            chunks.append(chunk)

            # Calculate next start position with overlap
            start = end - self.overlap

            # Ensure we make progress
            if start >= end:
                start = end

            # Avoid infinite loop with very small chunks
            if start >= text_length:
                break

        return chunks
