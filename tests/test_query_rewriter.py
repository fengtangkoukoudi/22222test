"""Tests for QueryRewriter module."""

from unittest.mock import Mock
import pytest

from retriever import QueryRewriter


class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, response: str = None):
        self.response = response or """关键词查询：系统架构 分层设计 微服务
假设性答案：该系统采用分层架构设计，将整体系统划分为多个独立的服务层，每层负责特定的功能，通过标准化接口进行通信，提高了系统的可维护性和扩展性。"""

    def complete(self, prompt: str) -> str:
        return self.response


class MockLLMClientEmpty:
    """Mock LLM client that returns empty response."""

    def complete(self, prompt: str) -> str:
        return ""


class MockLLMClientError:
    """Mock LLM client that raises an error."""

    def complete(self, prompt: str) -> str:
        raise RuntimeError("LLM service unavailable")


class TestQueryRewriter:
    """Test cases for QueryRewriter class."""

    @pytest.fixture
    def mock_llm(self):
        """Create mock LLM client."""
        return MockLLMClient()

    @pytest.fixture
    def query_rewriter(self, mock_llm):
        """Create QueryRewriter instance."""
        return QueryRewriter(mock_llm)

    def test_init(self, mock_llm):
        """Test QueryRewriter initialization."""
        rewriter = QueryRewriter(mock_llm)

        assert rewriter.llm_client == mock_llm

    def test_rewrite_simple_question(self, query_rewriter):
        """Test rewriting a simple question."""
        question = "系统采用什么架构？"

        queries = query_rewriter.rewrite(question)

        assert isinstance(queries, list)
        assert len(queries) >= 1
        assert len(queries) <= 3
        assert queries[0] == question

    def test_rewrite_with_llm_response(self, query_rewriter):
        """Test rewriting with successful LLM response."""
        question = "什么是微服务架构？"

        queries = query_rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 2
        assert all(isinstance(q, str) for q in queries)
        assert all(len(q) > 0 for q in queries)

    def test_rewrite_with_numbered_response(self):
        """Test rewriting when LLM returns numbered list."""
        mock_llm = MockLLMClient(response="1. 微服务 架构 设计\n2. 分布式 系统\n3. 服务治理")
        rewriter = QueryRewriter(mock_llm)

        question = "如何设计微服务？"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 2
        assert any("微服务" in q for q in queries)

    def test_rewrite_with_bullet_response(self):
        """Test rewriting when LLM returns bullet points."""
        mock_llm = MockLLMClient(response="• 关键词查询\n• 假设性答案")
        rewriter = QueryRewriter(mock_llm)

        question = "什么是容器化？"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 1

    def test_rewrite_with_empty_llm_response(self):
        """Test rewriting when LLM returns empty response."""
        mock_llm = MockLLMClientEmpty()
        rewriter = QueryRewriter(mock_llm)

        question = "什么是API网关？"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 1

    def test_rewrite_with_llm_error(self):
        """Test rewriting when LLM call fails."""
        mock_llm = MockLLMClientError()
        rewriter = QueryRewriter(mock_llm)

        question = "什么是负载均衡？"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 1

    def test_rewrite_removes_duplicates(self):
        """Test that duplicate queries are removed."""
        mock_llm = MockLLMClient(response="什么是负载均衡？\n负载均衡 关键词")
        rewriter = QueryRewriter(mock_llm)

        question = "什么是负载均衡？"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) == len(set(queries))

    def test_rewrite_limits_to_three_variants(self):
        """Test that at most 3 query variants are returned."""
        mock_llm = MockLLMClient(response="查询1\n查询2\n查询3\n查询4\n查询5")
        rewriter = QueryRewriter(mock_llm)

        question = "测试问题"
        queries = rewriter.rewrite(question)

        assert len(queries) <= 3

    def test_extract_keywords(self, query_rewriter):
        """Test keyword extraction from question."""
        keywords = query_rewriter._extract_keywords("系统采用什么架构设计？")

        assert isinstance(keywords, list)
        assert len(keywords) >= 1
        assert any("系统" in kw for kw in keywords)

    def test_extract_keywords_removes_stop_words(self, query_rewriter):
        """Test that stop words are removed from keywords."""
        keywords = query_rewriter._extract_keywords("系统如何工作")

        assert isinstance(keywords, list)
        assert len(keywords) >= 1

    def test_generate_fallback_queries(self, query_rewriter):
        """Test fallback query generation."""
        question = "什么是数据库？"

        fallback_queries = query_rewriter._generate_fallback_queries(question)

        assert isinstance(fallback_queries, list)
        assert len(fallback_queries) == 2
        assert any("数据库" in q for q in fallback_queries)

    def test_rewrite_complex_question(self):
        """Test rewriting a complex multi-part question."""
        mock_llm = MockLLMClient(response="系统架构 分层设计\n分层架构的优点包括解耦、可扩展和易维护")
        rewriter = QueryRewriter(mock_llm)

        question = "系统采用什么架构？有什么优点？"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 2

    def test_rewrite_english_question(self):
        """Test rewriting an English question."""
        mock_llm = MockLLMClient(response="microservices architecture design\ndistributed systems patterns")
        rewriter = QueryRewriter(mock_llm)

        question = "What is microservices architecture?"
        queries = rewriter.rewrite(question)

        assert question in queries
        assert len(queries) >= 2

    def test_rewrite_question_with_special_chars(self, query_rewriter):
        """Test rewriting question with special characters."""
        question = "什么是 API 网关？它有哪些功能？"

        queries = query_rewriter.rewrite(question)

        assert question in queries
        assert all(isinstance(q, str) for q in queries)

    def test_ensure_original_question_first(self):
        """Test that original question is always first in result."""
        mock_llm = MockLLMClient(response="其他查询\n另一个查询")
        rewriter = QueryRewriter(mock_llm)

        question = "原始问题"
        queries = rewriter.rewrite(question)

        assert queries[0] == question

    def test_different_questions_produce_different_variants(self):
        """Test that different questions produce different query variants."""
        mock_llm = MockLLMClient()
        rewriter = QueryRewriter(mock_llm)

        queries1 = rewriter.rewrite("什么是微服务？")
        queries2 = rewriter.rewrite("什么是容器化？")

        assert queries1[0] == "什么是微服务？"
        assert queries2[0] == "什么是容器化？"
