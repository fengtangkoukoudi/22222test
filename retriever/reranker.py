"""Reranker implementation using BGE reranker model with diversity mechanism."""

from typing import List, Optional
from collections import defaultdict

from models import DocumentChunk


class Reranker:
    """Reranker using BGE reranker model with diversity promotion."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        """
        Initialize reranker with specified model.

        Args:
            model_name: Name of the reranker model to use.
                Defaults to "BAAI/bge-reranker-large".
        """
        self.model_name = model_name
        self._model = None
        self._diversity_penalty = 0.05
        self._same_chapter_threshold = 2

    def _load_model(self):
        """Lazy load the reranker model."""
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
                self._model = FlagReranker(
                    self.model_name,
                    use_fp16=True
                )
            except ImportError:
                raise ImportError(
                    "FlagEmbedding is not installed. "
                    "Install it with: pip install -U FlagEmbedding"
                )

    def rerank(
        self,
        query: str,
        chunks: List[DocumentChunk],
        top_n: int
    ) -> List[DocumentChunk]:
        """
        Rerank chunks using BGE reranker with diversity mechanism.

        This method:
        1. Computes relevance scores for each (query, chunk) pair
        2. Applies diversity penalty to consecutive chunks from same chapter
        3. Returns top_n chunks after reranking

        Args:
            query: Query string to score chunks against.
            chunks: List of DocumentChunk objects to rerank.
            top_n: Number of top chunks to return.

        Returns:
            List of top_n DocumentChunk objects after reranking.
        """
        if not chunks:
            return []

        if top_n <= 0:
            return []

        if len(chunks) <= top_n:
            return chunks

        self._load_model()

        scores = self._compute_scores(query, chunks)

        adjusted_scores = self._apply_diversity_penalty(
            chunks, scores
        )

        sorted_chunks = sorted(
            zip(chunks, adjusted_scores),
            key=lambda x: x[1],
            reverse=True
        )

        top_chunks = [chunk for chunk, _ in sorted_chunks[:top_n]]

        return top_chunks

    def _compute_scores(
        self,
        query: str,
        chunks: List[DocumentChunk]
    ) -> List[float]:
        """
        Compute relevance scores for all chunks.

        Args:
            query: Query string.
            chunks: List of DocumentChunk objects.

        Returns:
            List of relevance scores corresponding to input chunks.
        """
        pairs = [[query, chunk.text] for chunk in chunks]

        scores = self._model.compute_score(pairs)

        if not isinstance(scores, list):
            scores = [scores]

        return scores

    def _apply_diversity_penalty(
        self,
        chunks: List[DocumentChunk],
        scores: List[float]
    ) -> List[float]:
        """
        Apply diversity penalty to consecutive chunks from same chapter.

        For each consecutive occurrence of chunks from the same section_path,
        apply a penalty to promote diversity in results.

        Args:
            chunks: List of DocumentChunk objects.
            scores: Original relevance scores.

        Returns:
            List of adjusted scores after diversity penalty.
        """
        adjusted_scores = list(scores)
        chapter_count = defaultdict(int)

        sorted_indices = sorted(
            range(len(chunks)),
            key=lambda i: scores[i],
            reverse=True
        )

        for idx in sorted_indices:
            chunk = chunks[idx]
            chapter = chunk.metadata.section_path

            chapter_count[chapter] += 1

            if chapter_count[chapter] > self._same_chapter_threshold:
                penalty = self._diversity_penalty * (
                    chapter_count[chapter] - self._same_chapter_threshold
                )
                adjusted_scores[idx] *= (1.0 - penalty)

        return adjusted_scores

    def set_diversity_params(
        self,
        penalty: float = 0.05,
        threshold: int = 2
    ):
        """
        Set diversity penalty parameters.

        Args:
            penalty: Penalty factor for consecutive same-chapter chunks (0-0.5).
            threshold: Number of chunks allowed from same chapter before penalty.
        """
        if not 0 <= penalty <= 0.5:
            raise ValueError("Penalty must be between 0 and 0.5")

        if threshold < 1:
            raise ValueError("Threshold must be at least 1")

        self._diversity_penalty = penalty
        self._same_chapter_threshold = threshold
