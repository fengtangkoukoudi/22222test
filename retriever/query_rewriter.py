"""Query rewrite implementation using LLM for query expansion."""

from typing import List, Any


class QueryRewriter:
    """Query rewriter for generating multiple query variants to improve retrieval recall."""

    def __init__(self, llm_client: Any) -> None:
        """
        Initialize QueryRewriter with an LLM client.

        Args:
            llm_client: LLM client with complete(prompt) method for generating query variants.
        """
        self.llm_client = llm_client

    def rewrite(self, question: str) -> List[str]:
        """
        Generate multiple query variants for improved retrieval.

        This method creates three types of queries:
        1. The original question
        2. A more specific keyword-based query
        3. A hypothetical answer query (HyDE - Hypothetical Document Embeddings)

        Args:
            question: Original user question.

        Returns:
            List of query variants including:
            - Original question (always first)
            - Keyword-focused query
            - Hypothetical answer query (HyDE)
        """
        prompt = f"""你是一个查询扩展专家，根据用户问题生成最多3个不同的检索查询，用以提高召回率。只输出查询列表，每行一个。用户问题：{question}"""

        try:
            response = self.llm_client.complete(prompt)
            response_text = str(response).strip()

            queries = []
            for line in response_text.split('\n'):
                line = line.strip()
                if line and not line.startswith('#') and not line.startswith('//'):
                    for prefix in ['1. ', '2. ', '3. ', '- ', '• ', '1、', '2、', '3、']:
                        if line.startswith(prefix):
                            line = line[len(prefix):].strip()
                            break
                    if line and line not in queries:
                        queries.append(line)

            if len(queries) < 2:
                queries = self._generate_fallback_queries(question)

        except Exception:
            queries = self._generate_fallback_queries(question)

        result_queries = [question]

        for query in queries:
            if query.lower() != question.lower() and query not in result_queries:
                result_queries.append(query)

        return result_queries[:3]

    def _generate_fallback_queries(self, question: str) -> List[str]:
        """
        Generate fallback queries when LLM call fails.

        Args:
            question: Original user question.

        Returns:
            List of fallback query variants.
        """
        keywords = self._extract_keywords(question)

        keyword_query = ' '.join(keywords) if keywords else question

        hyde_query = f"关于{question}的详细回答和解释"

        return [keyword_query, hyde_query]

    def _extract_keywords(self, question: str) -> List[str]:
        """
        Extract key terms from the question.

        Args:
            question: Input question.

        Returns:
            List of extracted keywords.
        """
        stop_words = {
            '的', '了', '是', '在', '有', '和', '与', '或', '但', '而', '如果',
            '怎么', '如何', '什么', '哪里', '哪个', '哪些', '谁', '何时', '为何',
            '吗', '呢', '吧', '啊', '呀', '哦', '哪', '么', '这个', '那个', '这些',
            'the', 'is', 'a', 'an', 'and', 'or', 'but', 'how', 'what', 'where',
            'when', 'why', 'who', 'which', 'can', 'could', 'would', 'should'
        }

        import re

        words = re.findall(r'[\u4e00-\u9fff]{2,}|[a-zA-Z]{2,}|\d+', question)

        keywords = []
        for word in words:
            if word not in stop_words:
                keywords.append(word)

        return keywords[:10]
