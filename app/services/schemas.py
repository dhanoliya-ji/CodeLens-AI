"""Pydantic schemas for source-grounded Q&A responses."""

from typing import Literal

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """A single citation pointing to an indexed repository location."""

    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol: str = ""
    reason: str


class StructuredLLMOutput(BaseModel):
    """Structured response schema requested from the LLM."""

    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    insufficient_evidence: bool = False


class ValidatedSource(SourceReference):
    """Citation enriched with a commit-pinned GitHub link and real source snippet."""

    github_url: str
    snippet: str


class GroundedAnswer(BaseModel):
    """Final verified response returned by CodeLens AI."""

    repository: str
    commit_sha: str
    answer: str
    sources: list[ValidatedSource] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    insufficient_evidence: bool = False
