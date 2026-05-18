"""Vector store implementation using Qdrant and LlamaIndex."""

from typing import List, Dict, Any, Optional
from llama_index.core import VectorStoreIndex, Document, StorageContext
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

from models import DocumentChunk, ChunkMetadata


class VectorStore:
    """Vector store for building and searching document indices."""

    def __init__(self, config: Any):
        """
        Initialize vector store with Qdrant connection.

        Args:
            config: Configuration object containing Qdrant and embedding settings.
        """
        self.config = config
        self.embed_model = HuggingFaceEmbedding(
            model_name=config.embedding.model_name,
            device=config.embedding.device,
            normalize_embeddings=config.embedding.normalize_embeddings,
            max_length=config.embedding.max_length,
        )
        
        # Initialize Qdrant client
        if config.qdrant.url:
            # Cloud connection
            self.client = QdrantClient(
                url=config.qdrant.url,
                api_key=config.qdrant.api_key,
                prefer_grpc=config.qdrant.prefer_grpc,
            )
        else:
            # Local or in-memory connection
            self.client = QdrantClient(
                host=config.qdrant.host,
                port=config.qdrant.port,
                prefer_grpc=config.qdrant.prefer_grpc,
            )
        
        self._vector_store = None
        self._index = None

    def build_index(
        self,
        chunks: List[DocumentChunk],
        collection_name: str
    ) -> None:
        """
        Build vector index from document chunks.

        Args:
            chunks: List of DocumentChunk objects to index.
            collection_name: Name of the Qdrant collection to create/update.
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunks list")

        # Create collection if it doesn't exist
        self._ensure_collection_exists(collection_name)

        # Convert DocumentChunk to LlamaIndex Documents
        documents = []
        for chunk in chunks:
            doc = Document(
                text=chunk.text,
                metadata={
                    "chunk_id": chunk.metadata.chunk_id,
                    "page_num": chunk.metadata.page_num,
                    "section_path": chunk.metadata.section_path,
                    "content_type": chunk.metadata.content_type,
                    "parent_chunk_id": chunk.metadata.parent_chunk_id,
                },
            )
            documents.append(doc)

        # Initialize Qdrant vector store
        self._vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
        )

        # Create storage context
        storage_context = StorageContext.from_defaults(vector_store=self._vector_store)

        # Build index with batch size 32
        self._index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=self.embed_model,
            show_progress=True,
        )

    def _ensure_collection_exists(self, collection_name: str) -> None:
        """
        Ensure Qdrant collection exists, create if not.

        Args:
            collection_name: Name of the collection to check/create.
        """
        collections = self.client.get_collections().collections
        collection_names = [col.name for col in collections]

        if collection_name not in collection_names:
            # Get embedding dimension from model
            test_embedding = self.embed_model.get_text_embedding("test")
            embedding_dim = len(test_embedding)

            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=embedding_dim,
                    distance=Distance.COSINE,
                ),
            )

    def search(
        self,
        query_embedding: List[float],
        top_k: int,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[DocumentChunk]:
        """
        Search for similar chunks by query embedding.

        Args:
            query_embedding: Query vector embedding.
            top_k: Number of results to return.
            filter_conditions: Optional filter conditions for metadata.
                Example: {"section_path": "1.1", "content_type": "text"}

        Returns:
            List of DocumentChunk objects ranked by similarity.
        """
        if not self._vector_store:
            raise ValueError("Index not built. Call build_index first.")

        # Build filter if conditions provided
        search_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                if value is not None:
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value),
                        )
                    )
            if conditions:
                search_filter = Filter(must=conditions)

        # Search in Qdrant
        collection_name = self._vector_store.collection_name
        search_results = self.client.search(
            collection_name=collection_name,
            query_vector=query_embedding,
            limit=top_k,
            query_filter=search_filter,
        )

        # Convert results back to DocumentChunk
        chunks = []
        for result in search_results:
            payload = result.payload
            metadata = ChunkMetadata(
                chunk_id=payload.get("chunk_id", ""),
                page_num=payload.get("page_num", 1),
                section_path=payload.get("section_path", ""),
                content_type=payload.get("content_type", "text"),
                parent_chunk_id=payload.get("parent_chunk_id"),
            )
            chunk = DocumentChunk(
                text=payload.get("text", ""),
                metadata=metadata,
            )
            chunks.append(chunk)

        return chunks

    def get_text_embedding(self, text: str) -> List[float]:
        """
        Get embedding for a single text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector.
        """
        return self.embed_model.get_text_embedding(text)

    def get_text_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Get embeddings for multiple texts in batch.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        return self.embed_model.get_text_embedding_batch(texts)
