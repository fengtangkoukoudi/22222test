"""Summary index implementation for document chunks with LLM-generated summaries and questions."""

from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import uuid

from models import DocumentChunk, ChunkMetadata


class SummaryIndexer:
    """Index for storing summaries and hypothetical questions of parent chunks."""

    COLLECTION_NAME = "summary"

    def __init__(self, llm_client: Any, embed_model: Any):
        """
        Initialize SummaryIndexer with LLM client and embedding model.

        Args:
            llm_client: LLM client with complete(prompt) method.
            embed_model: Embedding model for generating text embeddings.
        """
        self.llm_client = llm_client
        self.embed_model = embed_model
        self.qdrant_client: Optional[QdrantClient] = None
        self._collection_name = self.COLLECTION_NAME

    def _initialize_qdrant(self, host: str = "localhost", port: int = 6333) -> None:
        """
        Initialize Qdrant client connection.

        Args:
            host: Qdrant server host.
            port: Qdrant server port.
        """
        if self.qdrant_client is None:
            self.qdrant_client = QdrantClient(host=host, port=port)
            self._ensure_collection_exists()

    def _ensure_collection_exists(self) -> None:
        """Ensure Qdrant collection exists, create if not."""
        if self.qdrant_client is None:
            raise ValueError("Qdrant client not initialized. Call _initialize_qdrant first.")

        collections = self.qdrant_client.get_collections().collections
        collection_names = [col.name for col in collections]

        if self._collection_name not in collection_names:
            test_embedding = self.embed_model.get_text_embedding("test")
            embedding_dim = len(test_embedding)

            self.qdrant_client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=embedding_dim,
                    distance=Distance.COSINE,
                ),
            )

    def generate_summary(self, chunk_text: str) -> str:
        """
        Generate a concise summary for a chunk of text using LLM.

        Args:
            chunk_text: Text content to summarize.

        Returns:
            Generated summary string.
        """
        prompt = f"""请为以下文本生成一个简洁的摘要（不超过100字），捕捉主要内容：
        {chunk_text}

        摘要："""

        response = self.llm_client.complete(prompt)
        return str(response).strip()

    def generate_hypothetical_questions(self, chunk_text: str) -> List[str]:
        """
        Generate hypothetical questions that can be answered by the chunk text.

        Args:
            chunk_text: Text content to generate questions for.

        Returns:
            List of 3 hypothetical question strings.
        """
        prompt = f"""基于以下文本内容，生成3个假设性问题，这些问题可以通过该文本内容回答。
        问题应该多样化，涵盖不同角度的信息点。

        文本内容：
        {chunk_text}

        请按以下格式输出，每行一个问题：
        1. 问题一
        2. 问题二
        3. 问题三"""

        response = self.llm_client.complete(prompt)
        response_text = str(response).strip()

        questions = []
        for line in response_text.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                question = line
                for prefix in ['1. ', '2. ', '3. ', '- ', '• ', '1、', '2、', '3、']:
                    if question.startswith(prefix):
                        question = question[len(prefix):].strip()
                        break
                if question:
                    questions.append(question)

        if len(questions) < 3:
            questions = [
                f"关于{chunk_text[:20]}...的主要内容是什么？",
                f"如何理解{chunk_text[:20]}...中提到的概念？",
                f"{chunk_text[:20]}...有哪些关键点？"
            ][:3]

        return questions[:3]

    def build_indices(
        self,
        parent_chunks: List[DocumentChunk],
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333
    ) -> None:
        """
        Build summary indices for parent chunks.

        For each parent chunk:
        - Generate a summary and embed it
        - Generate 3 hypothetical questions and embed them
        - Store all embeddings in the "summary" collection

        Args:
            parent_chunks: List of parent DocumentChunk objects to index.
            qdrant_host: Qdrant server host.
            qdrant_port: Qdrant server port.
        """
        if not parent_chunks:
            raise ValueError("Cannot build index from empty chunks list")

        self._initialize_qdrant(qdrant_host, qdrant_port)

        points = []
        point_id = 0

        for chunk in parent_chunks:
            chunk_id = chunk.metadata.chunk_id
            chunk_text = chunk.text

            summary = self.generate_summary(chunk_text)
            summary_embedding = self.embed_model.get_text_embedding(summary)

            points.append(
                PointStruct(
                    id=point_id,
                    vector=summary_embedding,
                    payload={
                        "text": summary,
                        "type": "summary",
                        "parent_chunk_id": chunk_id,
                        "section_path": chunk.metadata.section_path,
                        "page_num": chunk.metadata.page_num,
                    },
                )
            )
            point_id += 1

            questions = self.generate_hypothetical_questions(chunk_text)

            for question in questions:
                question_embedding = self.embed_model.get_text_embedding(question)

                points.append(
                    PointStruct(
                        id=point_id,
                        vector=question_embedding,
                        payload={
                            "text": question,
                            "type": "question",
                            "parent_chunk_id": chunk_id,
                            "section_path": chunk.metadata.section_path,
                            "page_num": chunk.metadata.page_num,
                        },
                    )
                )
                point_id += 1

        if points:
            self.qdrant_client.upsert(
                collection_name=self._collection_name,
                points=points,
            )

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_type: Optional[str] = None,
        parent_chunk_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant summaries or questions.

        Args:
            query: Query text to search for.
            top_k: Number of results to return.
            filter_type: Optional filter by payload type ("summary" or "question").
            parent_chunk_id: Optional filter by parent_chunk_id.

        Returns:
            List of search results with payload and score.
        """
        if self.qdrant_client is None:
            raise ValueError("Qdrant client not initialized. Call build_indices first.")

        query_embedding = self.embed_model.get_text_embedding(query)

        conditions = []
        if filter_type:
            conditions.append(
                FieldCondition(key="type", match=MatchValue(value=filter_type))
            )
        if parent_chunk_id:
            conditions.append(
                FieldCondition(key="parent_chunk_id", match=MatchValue(value=parent_chunk_id))
            )

        search_filter = Filter(must=conditions) if conditions else None

        search_results = self.qdrant_client.search(
            collection_name=self._collection_name,
            query_vector=query_embedding,
            limit=top_k,
            query_filter=search_filter,
        )

        results = []
        for result in search_results:
            results.append({
                "text": result.payload.get("text", ""),
                "type": result.payload.get("type", ""),
                "parent_chunk_id": result.payload.get("parent_chunk_id", ""),
                "section_path": result.payload.get("section_path", ""),
                "page_num": result.payload.get("page_num", 0),
                "score": result.score,
            })

        return results

    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the summary index.

        Returns:
            Dictionary containing index statistics.
        """
        if self.qdrant_client is None:
            return {
                "collection_name": self._collection_name,
                "is_initialized": False,
                "total_points": 0,
            }

        collection_info = self.qdrant_client.get_collection(self._collection_name)

        return {
            "collection_name": self._collection_name,
            "is_initialized": True,
            "total_points": collection_info.points_count,
            "vector_size": collection_info.config.params.vectors.size,
        }
