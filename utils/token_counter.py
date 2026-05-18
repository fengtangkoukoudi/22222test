"""Token counter utility for estimating token usage in text."""

import re
from typing import List

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False


class TokenCounter:
    """Token counter for estimating token counts in text using simple heuristics."""

    def __init__(self):
        """Initialize TokenCounter."""
        pass

    def count(self, text: str) -> int:
        """
        Estimate the number of tokens in a text string.

        Uses a simple heuristic: approximately 1 token per 3 characters for English,
        and 1 token per 1.5 characters for Chinese text. This is a rough estimate
        and may not be as accurate as actual tokenizer.

        Args:
            text: Input text to count tokens for.

        Returns:
            Estimated number of tokens.
        """
        if not text:
            return 0

        # Count Chinese characters
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        
        # Count non-Chinese characters (rough approximation for words)
        non_chinese_text = re.sub(r'[\u4e00-\u9fff]', ' ', text)
        non_chinese_words = len(non_chinese_text.split())
        
        # Estimate tokens: Chinese ~1.5 chars per token, English ~4 chars per token
        chinese_tokens = int(chinese_chars / 1.5)
        english_tokens = non_chinese_words
        
        return chinese_tokens + english_tokens

    def count_batch(self, texts: List[str]) -> int:
        """
        Count total tokens across multiple texts.

        Args:
            texts: List of text strings.

        Returns:
            Total estimated token count.
        """
        return sum(self.count(text) for text in texts)

    def count_chunks(self, chunks) -> int:
        """
        Count total tokens in a list of DocumentChunk objects.

        Args:
            chunks: List of DocumentChunk objects.

        Returns:
            Total estimated token count.
        """
        return sum(self.count(chunk.text) for chunk in chunks)


def count_tokens(text: str) -> int:
    """
    Count tokens in text using tiktoken or fall back to estimation.

    Uses tiktoken with cl100k_base encoding (GPT-4/GPT-3.5-turbo) if available.
    Falls back to character count / 2 estimation if tiktoken is not installed.

    Args:
        text: Input text to count tokens for.

    Returns:
        Number of tokens in the text.
    """
    if not text:
        return 0

    if TIKTOKEN_AVAILABLE:
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            tokens = encoding.encode(text)
            return len(tokens)
        except Exception:
            pass

    return len(text) // 2
