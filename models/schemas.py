from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    page_num: int = Field(..., description="Page number where the chunk is located", ge=1)
    section_path: str = Field(..., description="Section path in hierarchical format (e.g., '3.2.1')")
    content_type: Literal["text", "table", "code", "parent_section"] = Field(
        ..., description="Type of content: text, table, code, or parent_section"
    )
    parent_chunk_id: Optional[str] = Field(
        None, description="Parent chunk ID if this is a sub-chunk"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "chunk_id": "chunk_001",
                    "page_num": 42,
                    "section_path": "3.2.1",
                    "content_type": "text",
                    "parent_chunk_id": None,
                },
                {
                    "chunk_id": "chunk_002",
                    "page_num": 15,
                    "section_path": "2.1",
                    "content_type": "table",
                    "parent_chunk_id": "chunk_001",
                },
            ]
        }
    }


class DocumentChunk(BaseModel):
    text: str = Field(..., description="Content of the document chunk", min_length=1)
    metadata: ChunkMetadata = Field(..., description="Metadata associated with the chunk")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "This is a sample text chunk containing important information about the topic.",
                    "metadata": {
                        "chunk_id": "chunk_001",
                        "page_num": 42,
                        "section_path": "3.2.1",
                        "content_type": "text",
                        "parent_chunk_id": None,
                    },
                },
                {
                    "text": "| Column 1 | Column 2 |\n|----------|----------|\n| Value 1  | Value 2  |",
                    "metadata": {
                        "chunk_id": "chunk_002",
                        "page_num": 15,
                        "section_path": "2.1",
                        "content_type": "table",
                        "parent_chunk_id": "chunk_001",
                    },
                },
            ]
        }
    }


class QueryRequest(BaseModel):
    question: str = Field(
        ..., description="User question to query the document", min_length=1
    )
    max_tokens: int = Field(
        2048,
        description="Maximum number of tokens in the generated answer",
        ge=100,
        le=8192,
    )
    chapter_filter: Optional[str] = Field(
        None, description="Optional filter to restrict search to specific chapter (e.g., '3.2')"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What are the main components of the system architecture?",
                    "max_tokens": 2048,
                    "chapter_filter": None,
                },
                {
                    "question": "Explain the data processing pipeline",
                    "max_tokens": 4096,
                    "chapter_filter": "3.2",
                },
                {
                    "question": "How does the authentication mechanism work?",
                    "max_tokens": 1024,
                    "chapter_filter": "4",
                },
            ]
        }
    }


class AnswerResponse(BaseModel):
    answer: str = Field(..., description="Generated answer to the user's question", min_length=1)
    sources: List[ChunkMetadata] = Field(
        ..., description="List of source chunks used to generate the answer", min_length=1
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "answer": "The main components of the system architecture include the data ingestion layer, processing engine, and output interface. The data ingestion layer handles incoming data streams and validates them before processing.",
                    "sources": [
                        {
                            "chunk_id": "chunk_001",
                            "page_num": 42,
                            "section_path": "3.2.1",
                            "content_type": "text",
                            "parent_chunk_id": None,
                        },
                        {
                            "chunk_id": "chunk_002",
                            "page_num": 43,
                            "section_path": "3.2.2",
                            "content_type": "text",
                            "parent_chunk_id": None,
                        },
                    ],
                }
            ]
        }
    }
