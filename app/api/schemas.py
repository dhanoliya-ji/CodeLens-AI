"""Request and response schemas for the FastAPI backend."""

from typing import Literal

from pydantic import BaseModel, Field


class IndexRepositoryRequest(BaseModel):
    """Payload to ingest and index any public GitHub repository."""

    repo_url: str = Field(..., examples=["https://github.com/fastapi/fastapi"])
    branch: str | None = Field(default=None)


class ChatTurn(BaseModel):
    """A single turn in conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Payload to ask a question about an indexed repository."""

    repo_id: str = Field(..., examples=["fastapi/fastapi"])
    question: str = Field(..., min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    top_k: int = Field(default=8, ge=1, le=20)
    language: str | None = Field(default=None)
    llm_provider: Literal["gemini", "groq"] | None = Field(default=None)
    api_key: str | None = Field(default=None)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    llm_provider: str
    llm_model: str
    llm_configured: bool
    embedding_model: str
