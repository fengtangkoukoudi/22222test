"""Online pipeline for processing user queries and generating answers."""

import logging
from typing import Dict, Any

from models import QueryRequest, AnswerResponse
from indexer.vector_store import VectorStore
from indexer.sparse_index import SparseIndex
from indexer.summary_indexer import SummaryIndexer
from retriever.hybrid_retriever import HybridRetriever
from retriever.query_rewriter import QueryRewriter
from retriever.reranker import Reranker
from generator.context_assembler import ContextAssembler
from generator.llm_client import LLMClient
from generator.prompt_templates import get_default_prompt
from config import Config
from utils.token_counter import TokenCounter


logger = logging.getLogger(__name__)


class OnlinePipeline:
    """Pipeline for online query processing and answer generation."""

    def __init__(self, config: Config):
        """
        Initialize online pipeline with configuration.

        Args:
            config: Configuration object containing all settings.
        """
        self.config = config
        
        self.vector_store = VectorStore(config)
        self.sparse_index = SparseIndex(
            k1=config.chunking.bm25_k1,
            b=config.chunking.bm25_b,
            epsilon=config.chunking.bm25_epsilon,
        )
        self.summary_indexer = SummaryIndexer(
            LLMClient(config),
            self.vector_store.embed_model,
        )
        
        self.llm_client = LLMClient(config)
        self.token_counter = TokenCounter()
        
        self.query_rewriter = QueryRewriter(self.llm_client)
        self.hybrid_retriever = HybridRetriever(
            self.vector_store,
            self.sparse_index,
            self.summary_indexer,
            self.vector_store.embed_model,
            config,
        )
        self.reranker = Reranker(model_name=config.retrieval.reranker_model)
        self.context_assembler = ContextAssembler(
            max_tokens=config.generation.max_context_tokens,
            token_counter=self.token_counter,
        )
        
        logger.info("Online pipeline initialized successfully")

    async def query(self, request: QueryRequest) -> AnswerResponse:
        """
        Process a user query and generate an answer.

        Args:
            request: QueryRequest containing question and optional filters.

        Returns:
            AnswerResponse with generated answer and source chunks.
        """
        logger.info(f"Processing query: {request.question[:100]}...")
        
        top_k = getattr(self.config.retrieval, "top_k", 10)
        
        rewritten_queries = self.query_rewriter.rewrite(request.question)
        logger.info(f"Rewritten queries: {rewritten_queries}")
        
        retrieved_chunks = await self.hybrid_retriever.retrieve(
            queries=rewritten_queries,
            top_k=top_k,
            chapter_filter=request.chapter_filter,
        )
        
        if not retrieved_chunks:
            logger.warning("No chunks retrieved for query")
            return AnswerResponse(
                answer="抱歉，未找到相关文档内容来回答您的问题。",
                sources=[],
            )
        
        logger.info(f"Retrieved {len(retrieved_chunks)} chunks before reranking")
        
        rerank_top_n = getattr(self.config.retrieval, "rerank_top_n", 5)
        reranked_chunks = self.reranker.rerank(
            query=request.question,
            chunks=retrieved_chunks,
            top_n=rerank_top_n,
        )
        
        logger.info(f"Reranked to {len(reranked_chunks)} chunks")
        
        context = self.context_assembler.assemble(reranked_chunks)
        context_tokens = self.token_counter.count(context)
        logger.info(f"Assembled context with {context_tokens} tokens")
        
        prompt_template = get_default_prompt()
        prompt_value = prompt_template.format_messages(
            context=context,
            question=request.question,
        )
        
        messages = [{"role": msg.type, "content": msg.content} for msg in prompt_value]
        
        answer = self.llm_client.complete(
            prompt=messages,
            max_tokens=request.max_tokens,
        )
        
        logger.info(f"Generated answer with {len(answer)} characters")
        
        source_metadata = [chunk.metadata for chunk in reranked_chunks]
        
        return AnswerResponse(
            answer=str(answer),
            sources=source_metadata,
        )

    async def health_check(self) -> Dict[str, Any]:
        """
        Check the health status of the online pipeline components.

        Returns:
            Dictionary with health status of each component.
        """
        status = {
            "pipeline": "healthy",
            "components": {},
        }
        
        try:
            self.vector_store.client.get_collections()
            status["components"]["vector_store"] = "healthy"
        except Exception as e:
            status["components"]["vector_store"] = f"unhealthy: {e}"
            status["pipeline"] = "degraded"
        
        try:
            if self.sparse_index.index:
                status["components"]["sparse_index"] = "healthy"
            else:
                status["components"]["sparse_index"] = "no_index"
                status["pipeline"] = "degraded"
        except Exception as e:
            status["components"]["sparse_index"] = f"unhealthy: {e}"
            status["pipeline"] = "degraded"
        
        try:
            if self.reranker._model:
                status["components"]["reranker"] = "healthy"
            else:
                status["components"]["reranker"] = "not_loaded"
        except Exception as e:
            status["components"]["reranker"] = f"unhealthy: {e}"
        
        return status
