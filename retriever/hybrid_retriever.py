"""Hybrid retriever combining dense, sparse, and summary-based retrieval."""

import asyncio
from typing import List, Optional, Dict, Any
from collections import defaultdict

from models import DocumentChunk
from indexer.vector_store import VectorStore
from indexer.sparse_index import SparseIndex
from indexer.summary_indexer import SummaryIndexer


class HybridRetriever:
    """Hybrid retriever combining vector, BM25, and summary-based retrieval methods."""

    def __init__(
        self,
        vector_store: VectorStore,
        sparse_index: SparseIndex,
        summary_indexer: SummaryIndexer,
        embed_model: Any,
        config: Any,
    ):
        """
        Initialize hybrid retriever with multiple retrieval backends.

        Args:
            vector_store: Vector store for dense retrieval.
            sparse_index: BM25 sparse index for keyword retrieval.
            summary_indexer: Summary index for summary/question-based retrieval.
            embed_model: Embedding model for encoding queries.
            config: Configuration object with retrieval settings.
        """
        self.vector_store = vector_store
        self.sparse_index = sparse_index
        self.summary_indexer = summary_indexer
        self.embed_model = embed_model
        self.config = config

        self.dense_weight = getattr(config.retrieval, "dense_weight", 0.7)
        self.sparse_weight = getattr(config.retrieval, "sparse_weight", 0.3)

    async def retrieve(
        self,
        queries: List[str],
        top_k: int,
        chapter_filter: Optional[str] = None,
    ) -> List[DocumentChunk]:
        """
        Retrieve relevant chunks using hybrid retrieval approach.

        For each query, this method performs:
        1. Dense vector retrieval (child chunks)
        2. Summary/hypothetical question retrieval (summary collection)
        3. BM25 sparse retrieval

        Results are merged, deduplicated by chunk_id, and top scores are retained.

        Args:
            queries: List of query strings to search for.
            top_k: Number of top results to return per query.
            chapter_filter: Optional section path prefix filter.
                Only chunks with section_path starting with this value will be kept.

        Returns:
            List of unique DocumentChunk objects ranked by combined scores,
            maximum top_k * 3 chunks.
        """
        if not queries:
            return []

        retrieval_tasks = []

        for query in queries:
            task = self._retrieve_single_query(query, top_k, chapter_filter)
            retrieval_tasks.append(task)

        all_results = await asyncio.gather(*retrieval_tasks, return_exceptions=True)

        chunk_scores = defaultdict(float)
        chunk_map = {}

        for result in all_results:
            if isinstance(result, Exception):
                continue

            for chunk, score in result:
                chunk_id = chunk.metadata.chunk_id

                if chunk_id not in chunk_map:
                    chunk_map[chunk_id] = chunk
                    chunk_scores[chunk_id] = score
                else:
                    if score > chunk_scores[chunk_id]:
                        chunk_scores[chunk_id] = score

        sorted_chunks = sorted(
            chunk_map.items(),
            key=lambda x: chunk_scores[x[0]],
            reverse=True,
        )

        max_results = top_k * 3
        final_chunks = [chunk for chunk_id, chunk in sorted_chunks[:max_results]]

        return final_chunks

    async def _retrieve_single_query(
        self,
        query: str,
        top_k: int,
        chapter_filter: Optional[str] = None,
    ) -> List[tuple[DocumentChunk, float]]:
        """
        Perform hybrid retrieval for a single query.

        Args:
            query: Query string.
            top_k: Number of results to retrieve per method.
            chapter_filter: Optional section path prefix filter.

        Returns:
            List of (DocumentChunk, combined_score) tuples.
        """
        tasks = [
            self._dense_retrieval(query, top_k, chapter_filter),
            self._summary_retrieval(query, top_k, chapter_filter),
            self._sparse_retrieval(query, top_k, chapter_filter),
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        merged_results = []

        for result in results:
            if isinstance(result, Exception):
                continue
            merged_results.extend(result)

        return merged_results

    async def _dense_retrieval(
        self,
        query: str,
        top_k: int,
        chapter_filter: Optional[str] = None,
    ) -> List[tuple[DocumentChunk, float]]:
        """
        Perform dense vector retrieval.

        Args:
            query: Query string.
            top_k: Number of results to retrieve.
            chapter_filter: Optional section path prefix filter.

        Returns:
            List of (DocumentChunk, score) tuples with dense scores.
        """
        loop = asyncio.get_event_loop()

        def _run_dense():
            query_embedding = self.embed_model.get_text_embedding(query)

            filter_conditions = None
            if chapter_filter:
                filter_conditions = {"section_path": chapter_filter}

            chunks = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                filter_conditions=filter_conditions,
            )

            return chunks

        chunks = await loop.run_in_executor(None, _run_dense)

        scored_results = [(chunk, self.dense_weight) for chunk in chunks]

        return scored_results

    async def _summary_retrieval(
        self,
        query: str,
        top_k: int,
        chapter_filter: Optional[str] = None,
    ) -> List[tuple[DocumentChunk, float]]:
        """
        Perform summary and hypothetical question retrieval.

        Args:
            query: Query string.
            top_k: Number of results to retrieve.
            chapter_filter: Optional section path prefix filter.

        Returns:
            List of (DocumentChunk, score) tuples with summary scores.
        """
        loop = asyncio.get_event_loop()

        def _run_summary():
            filter_type = None
            parent_chunk_id = None

            results = self.summary_indexer.search(
                query=query,
                top_k=top_k,
                filter_type=filter_type,
                parent_chunk_id=parent_chunk_id,
            )

            filtered_results = []
            for result in results:
                if chapter_filter and not result.get("section_path", "").startswith(
                    chapter_filter
                ):
                    continue

                chunk = DocumentChunk(
                    text=result.get("text", ""),
                    metadata={
                        "chunk_id": result.get("parent_chunk_id", ""),
                        "page_num": result.get("page_num", 1),
                        "section_path": result.get("section_path", ""),
                        "content_type": "parent_section",
                        "parent_chunk_id": None,
                    },
                )

                score = result.get("score", 0.0) * self.dense_weight
                filtered_results.append((chunk, score))

            return filtered_results

        scored_results = await loop.run_in_executor(None, _run_summary)

        return scored_results

    async def _sparse_retrieval(
        self,
        query: str,
        top_k: int,
        chapter_filter: Optional[str] = None,
    ) -> List[tuple[DocumentChunk, float]]:
        """
        Perform BM25 sparse retrieval.

        Args:
            query: Query string.
            top_k: Number of results to retrieve.
            chapter_filter: Optional section path prefix filter.

        Returns:
            List of (DocumentChunk, score) tuples with sparse scores.
        """
        loop = asyncio.get_event_loop()

        def _run_sparse():
            results = self.sparse_index.search(query=query, top_k=top_k)

            filtered_results = []
            for chunk, score in results:
                if chapter_filter and not chunk.metadata.section_path.startswith(
                    chapter_filter
                ):
                    continue

                weighted_score = score * self.sparse_weight
                filtered_results.append((chunk, weighted_score))

            return filtered_results

        scored_results = await loop.run_in_executor(None, _run_sparse)

        return scored_results
