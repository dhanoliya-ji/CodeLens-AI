"""Pydantic data models for repository ingestion."""

from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field


class ParsedRepoURL(BaseModel):
    """Validated and normalized GitHub repository URL."""

    owner: str
    name: str
    normalized_url: str

    @property
    def repo_id(self) -> str:
        """Return canonical owner/name identifier."""
        return f"{self.owner}/{self.name}"


class RepositoryMetadata(BaseModel):
    """Metadata recorded for an ingested repository snapshot."""

    repo_id: str
    owner: str
    name: str
    url: str
    commit_sha: str
    branch: str
    local_path: Path
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    file_count: int = 0
    total_bytes: int = 0


class SourceFile(BaseModel):
    """A single supported, filtered source file extracted from a repository."""

    repo_id: str
    commit_sha: str
    file_path: str
    language: str
    size_bytes: int
    line_count: int
    content: str


class IngestionResult(BaseModel):
    """Complete result of ingesting a repository."""

    metadata: RepositoryMetadata
    files: list[SourceFile]
