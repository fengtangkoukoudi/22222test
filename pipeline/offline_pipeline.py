"""Offline pipeline for processing and indexing PDF documents."""

import hashlib
import logging
from pathlib import Path
from typing import Optional, List, Set, Dict, Any
from tqdm import tqdm

from parser.pdf_parser import PDFParser
from chunker.hierarchical_chunker import HierarchicalChunker
from indexer.vector_store import VectorStore
from indexer.sparse_index import SparseIndex
from indexer.summary_indexer import SummaryIndexer
from generator.llm_client import LLMClient
from config import Config
from models import DocumentChunk


logger = logging.getLogger(__name__)


class OfflinePipeline:
    """Pipeline for offline PDF document processing and indexing."""

    def __init__(self, config: Config):
        """
        Initialize offline pipeline with configuration.

        Args:
            config: Configuration object containing all settings.
        """
        self.config = config
        
        self.parser = PDFParser(config)
        self.chunker = HierarchicalChunker(config)
        self.vector_store = VectorStore(config)
        self.sparse_index = SparseIndex(
            k1=config.chunking.bm25_k1,
            b=config.chunking.bm25_b,
            epsilon=config.chunking.bm25_epsilon,
        )
        
        self.llm_client = LLMClient(config)
        self.summary_indexer = SummaryIndexer(
            self.llm_client,
            self.vector_store.embed_model,
        )
        
        self._indexed_doc_ids: Set[str] = set()
        self._is_initialized = False

    def _get_document_id(self, pdf_path: str) -> str:
        """
        Generate unique document ID from PDF path.

        Args:
            pdf_path: Path to PDF file.

        Returns:
            Unique document identifier.
        """
        path_obj = Path(pdf_path)
        file_name = path_obj.stem
        
        doc_id = f"doc_{file_name}_{hashlib.md5(file_name.encode()).hexdigest()[:8]}"
        
        return doc_id

    def _initialize_indexed_docs(self) -> None:
        """Initialize set of already indexed document IDs."""
        try:
            collections = self.vector_store.client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            for collection_name in collection_names:
                try:
                    collection_info = self.vector_store.client.get_collection(collection_name)
                    points = self.vector_store.client.scroll(
                        collection_name=collection_name,
                        limit=1000,
                        with_payload=True,
                    )[0]
                    
                    for point in points:
                        payload = point.payload or {}
                        doc_id = payload.get("doc_id")
                        if doc_id:
                            self._indexed_doc_ids.add(doc_id)
                            
                except Exception as e:
                    logger.warning(f"Failed to load indexed docs from collection {collection_name}: {e}")
                    
            logger.info(f"Loaded {len(self._indexed_doc_ids)} previously indexed document IDs")
            
        except Exception as e:
            logger.warning(f"Failed to initialize indexed documents tracking: {e}")

    def run(self, pdf_path: str) -> Dict[str, Any]:
        """
        Run offline pipeline to process and index PDF document.

        Args:
            pdf_path: Path to PDF file to process.

        Returns:
            Dictionary containing processing statistics and metadata.
        """
        if not self._is_initialized:
            self._initialize_indexed_docs()
            self._is_initialized = True
        
        doc_id = self._get_document_id(pdf_path)
        
        if doc_id in self._indexed_doc_ids:
            logger.info(f"Document {doc_id} already indexed, skipping")
            return {
                "status": "skipped",
                "doc_id": doc_id,
                "message": "Document already indexed",
            }
        
        stats = {
            "doc_id": doc_id,
            "pdf_path": pdf_path,
            "parsed_chunks": 0,
            "parent_chunks": 0,
            "child_chunks": 0,
            "summary_entries": 0,
            "status": "processing",
        }
        
        steps = [
            "Parsing PDF",
            "Creating hierarchical chunks",
            "Building vector index",
            "Building BM25 index",
            "Building summary index",
        ]
        
        with tqdm(steps, desc="Processing pipeline", unit="step") as pbar:
            try:
                pbar.set_description(steps[0])
                logger.info(f"Parsing PDF: {pdf_path}")
                
                chunks = self.parser.parse(pdf_path)
                stats["parsed_chunks"] = len(chunks)
                
                if not chunks:
                    raise ValueError("Parser returned no chunks from PDF")
                
                logger.info(f"Parsed {len(chunks)} chunks from PDF")
                pbar.update(1)
                
                pbar.set_description(steps[1])
                logger.info("Creating hierarchical chunks")
                
                parent_chunks, child_chunks = self.chunker.chunk(chunks)
                stats["parent_chunks"] = len(parent_chunks)
                stats["child_chunks"] = len(child_chunks)
                
                logger.info(f"Created {len(parent_chunks)} parent chunks and {len(child_chunks)} child chunks")
                pbar.update(1)
                
                pbar.set_description(steps[2])
                logger.info("Building vector index for child chunks")
                
                self.vector_store.build_index(
                    child_chunks,
                    collection_name=self.config.qdrant.collection_name,
                )
                logger.info("Vector index built successfully")
                pbar.update(1)
                
                pbar.set_description(steps[3])
                logger.info("Building BM25 sparse index")
                
                self.sparse_index.build_index(child_chunks)
                logger.info("BM25 index built successfully")
                pbar.update(1)
                
                pbar.set_description(steps[4])
                logger.info("Building summary index for parent chunks")
                
                self.summary_indexer.build_indices(
                    parent_chunks,
                    qdrant_host=self.config.qdrant.host,
                    qdrant_port=self.config.qdrant.port,
                )
                
                stats["summary_entries"] = len(parent_chunks) * 4
                logger.info("Summary index built successfully")
                pbar.update(1)
                
                self._indexed_doc_ids.add(doc_id)
                
                stats["status"] = "completed"
                logger.info(f"Pipeline completed successfully for document {doc_id}")
                
            except Exception as e:
                stats["status"] = "failed"
                stats["error"] = str(e)
                logger.error(f"Pipeline failed for document {doc_id}: {e}", exc_info=True)
                raise
                
        return stats

    def get_indexed_documents(self) -> Set[str]:
        """
        Get set of indexed document IDs.

        Returns:
            Set of document IDs that have been indexed.
        """
        return self._indexed_doc_ids.copy()

    def reindex_document(self, pdf_path: str) -> Dict[str, Any]:
        """
        Reindex a document, removing existing index first.

        Args:
            pdf_path: Path to PDF file to reindex.

        Returns:
            Dictionary containing processing statistics and metadata.
        """
        doc_id = self._get_document_id(pdf_path)
        
        if doc_id in self._indexed_doc_ids:
            logger.info(f"Removing existing index for document {doc_id}")
            self._remove_document_index(doc_id)
            self._indexed_doc_ids.discard(doc_id)
        
        return self.run(pdf_path)

    def _remove_document_index(self, doc_id: str) -> None:
        """
        Remove index data for a specific document.

        Args:
            doc_id: Document ID to remove from indices.
        """
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            filter_condition = Filter(
                must=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchValue(value=doc_id),
                    )
                ]
            )
            
            collections = self.vector_store.client.get_collections().collections
            
            for collection in collections:
                try:
                    self.vector_store.client.delete(
                        collection_name=collection.name,
                        points_selector=filter_condition,
                    )
                    logger.info(f"Deleted points for {doc_id} from collection {collection.name}")
                    
                except Exception as e:
                    logger.warning(f"Failed to delete from collection {collection.name}: {e}")
                    
        except Exception as e:
            logger.error(f"Failed to remove index for document {doc_id}: {e}")
