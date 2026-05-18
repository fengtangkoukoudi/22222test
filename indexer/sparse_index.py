"""Sparse index implementation using BM25 with Chinese tokenization support."""

from typing import List, Tuple
import jieba
from rank_bm25 import BM25Okapi
import numpy as np

from models import DocumentChunk


class SparseIndex:
    """BM25-based sparse index for document retrieval with Chinese support."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        """
        Initialize SparseIndex with BM25 parameters.

        Args:
            k1: BM25 parameter k1, controls term frequency saturation.
                Higher values increase the impact of term frequency.
            b: BM25 parameter b, controls document length normalization.
                Values range from 0 to 1, where 1 means full normalization.
            epsilon: BM25 parameter epsilon, for idf smoothing.
                Prevents division by zero for terms not in corpus.
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.bm25: BM25Okapi = None
        self.tokenized_docs: List[List[str]] = []
        self.chunks: List[DocumentChunk] = []
        self._is_built = False

    def _tokenize_chinese(self, text: str) -> List[str]:
        """
        Tokenize Chinese text using jieba.

        Args:
            text: Input text to tokenize.

        Returns:
            List of tokens.
        """
        return list(jieba.cut(text))

    def build_index(self, chunks: List[DocumentChunk]) -> None:
        """
        Build BM25 index from document chunks.

        Args:
            chunks: List of DocumentChunk objects to index.
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunks list")

        self.chunks = chunks
        
        # Tokenize all chunk texts
        self.tokenized_docs = [
            self._tokenize_chinese(chunk.text) 
            for chunk in chunks
        ]

        # Initialize BM25 model
        self.bm25 = BM25Okapi(
            self.tokenized_docs,
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon
        )
        
        self._is_built = True

    def search(
        self, 
        query: str, 
        top_k: int = 10
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Search for relevant chunks using BM25 scoring.

        Args:
            query: Search query string.
            top_k: Number of top results to return.

        Returns:
            List of tuples containing (DocumentChunk, score), sorted by score
            in descending order.
        """
        if not self._is_built:
            raise ValueError(
                "Index has not been built. Please call build_index() first."
            )

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        # Tokenize query
        tokenized_query = self._tokenize_chinese(query)

        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score (descending)
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Prepare results with chunk and score pairs
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:  # Only include results with positive scores
                results.append((self.chunks[idx], score))

        return results

    def get_index_stats(self) -> dict:
        """
        Get statistics about the current index.

        Returns:
            Dictionary containing index statistics including number of documents,
            total tokens, and average document length.
        """
        if not self._is_built:
            return {
                "is_built": False,
                "num_documents": 0,
                "total_tokens": 0,
                "avg_doc_length": 0.0,
            }

        total_tokens = sum(len(doc) for doc in self.tokenized_docs)
        avg_doc_length = total_tokens / len(self.tokenized_docs) if self.tokenized_docs else 0

        return {
            "is_built": True,
            "num_documents": len(self.chunks),
            "total_tokens": total_tokens,
            "avg_doc_length": avg_doc_length,
        }
