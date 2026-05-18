"""Tests for LLMClient module."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from openai import APIError, APIConnectionError, RateLimitError

from generator import LLMClient
from config import LLMConfig


@pytest.fixture
def llm_config():
    """Create LLM configuration for testing."""
    return LLMConfig(
        model_name="gpt-3.5-turbo",
        api_key="test-api-key",
        temperature=0.1,
        max_tokens=1000,
        timeout=30.0,
        max_retries=3,
    )


@pytest.fixture
def mock_openai_client():
    """Create mock OpenAI client."""
    with patch("generator.llm_client.OpenAI") as mock_openai:
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        yield mock_client


class TestLLMClient:
    """Test cases for LLMClient class."""

    def test_init(self, llm_config):
        """Test LLMClient initialization."""
        with patch("generator.llm_client.OpenAI"):
            client = LLMClient(llm_config)

            assert client.config == llm_config
            assert client.max_retries == 3

    def test_init_with_custom_api_base(self, llm_config):
        """Test initialization with custom API base URL."""
        llm_config.api_base = "https://custom.api/v1"
        
        with patch("generator.llm_client.OpenAI") as mock_openai:
            client = LLMClient(llm_config)
            
            mock_openai.assert_called_once()
            call_kwargs = mock_openai.call_args[1]
            assert call_kwargs["base_url"] == "https://custom.api/v1"
            assert call_kwargs["api_key"] == "test-api-key"

    def test_complete_basic(self, llm_config, mock_openai_client):
        """Test basic completion."""
        with patch("generator.llm_client.OpenAI", return_value=mock_openai_client):
            client = LLMClient(llm_config)
            response = client.complete("What is the system architecture?")

            assert response == "Test response"
            mock_openai_client.chat.completions.create.assert_called_once()

    def test_complete_with_system_prompt(self, llm_config, mock_openai_client):
        """Test completion with custom system prompt."""
        with patch("generator.llm_client.OpenAI", return_value=mock_openai_client):
            client = LLMClient(llm_config)
            response = client.complete(
                "Explain microservices",
                system_prompt="You are a technical expert."
            )

            assert response == "Test response"
            call_args = mock_openai_client.chat.completions.create.call_args
            messages = call_args[1]["messages"]
            
            assert messages[0]["role"] == "system"
            assert messages[0]["content"] == "You are a technical expert."
            assert messages[1]["role"] == "user"
            assert messages[1]["content"] == "Explain microservices"

    def test_complete_with_max_tokens(self, llm_config, mock_openai_client):
        """Test completion with custom max_tokens."""
        with patch("generator.llm_client.OpenAI", return_value=mock_openai_client):
            client = LLMClient(llm_config)
            response = client.complete("Summarize this", max_tokens=500)

            assert response == "Test response"
            call_args = mock_openai_client.chat.completions.create.call_args
            assert call_args[1]["max_tokens"] == 500

    def test_complete_from_template(self, llm_config, mock_openai_client):
        """Test completion from ChatPromptTemplate."""
        from langchain_core.prompts import ChatPromptTemplate

        template = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            ("human", "Context: {context}\nQuestion: {question}")
        ])

        with patch("generator.llm_client.OpenAI", return_value=mock_openai_client):
            client = LLMClient(llm_config)
            response = client.complete_from_template(
                template,
                context="System uses microservices architecture.",
                question="What is the architecture?"
            )

            assert response == "Test response"
            call_args = mock_openai_client.chat.completions.create.call_args
            messages = call_args[1]["messages"]
            
            assert len(messages) == 2
            assert messages[0]["role"] == "system"
            assert messages[1]["role"] == "user"

    @patch("generator.llm_client.logger")
    def test_retry_on_connection_error(
        self, mock_logger, llm_config
    ):
        """Test retry mechanism on APIConnectionError."""
        mock_client = Mock()
        
        side_effects = [
            APIConnectionError("Connection failed"),
            APIConnectionError("Connection failed again"),
            MagicMock(choices=[Mock(message=Mock(content="Success after retries"))])
        ]
        mock_client.chat.completions.create.side_effect = side_effects

        with patch("generator.llm_client.OpenAI", return_value=mock_client):
            client = LLMClient(llm_config)
            response = client.complete("Test prompt")

            assert response == "Success after retries"
            assert mock_client.chat.completions.create.call_count == 3

    @patch("generator.llm_client.logger")
    def test_retry_on_rate_limit_error(
        self, mock_logger, llm_config
    ):
        """Test retry mechanism on RateLimitError."""
        mock_client = Mock()
        
        side_effects = [
            RateLimitError("Rate limit exceeded"),
            MagicMock(choices=[Mock(message=Mock(content="Success after retry"))])
        ]
        mock_client.chat.completions.create.side_effect = side_effects

        with patch("generator.llm_client.OpenAI", return_value=mock_client):
            client = LLMClient(llm_config)
            response = client.complete("Test prompt")

            assert response == "Success after retry"
            assert mock_client.chat.completions.create.call_count == 2

    @patch("generator.llm_client.logger")
    def test_retry_fails_after_max_attempts(
        self, mock_logger, llm_config
    ):
        """Test that retry mechanism gives up after max attempts."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = APIConnectionError("Always fails")

        with patch("generator.llm_client.OpenAI", return_value=mock_client):
            client = LLMClient(llm_config)
            
            with pytest.raises(APIConnectionError):
                client.complete("Test prompt")

            assert mock_client.chat.completions.create.call_count == 3

    def test_repr(self, llm_config):
        """Test string representation of LLMClient."""
        with patch("generator.llm_client.OpenAI"):
            client = LLMClient(llm_config)
            
            repr_str = repr(client)
            assert "LLMClient" in repr_str
            assert "gpt-3.5-turbo" in repr_str
            assert "max_retries=3" in repr_str

    def test_complete_with_default_system_prompt(self, llm_config, mock_openai_client):
        """Test completion uses default system prompt when none provided."""
        with patch("generator.llm_client.OpenAI", return_value=mock_openai_client):
            client = LLMClient(llm_config)
            client.complete("Test question")

            call_args = mock_openai_client.chat.completions.create.call_args
            messages = call_args[1]["messages"]
            
            assert messages[0]["role"] == "system"
            assert "helpful assistant" in messages[0]["content"]
