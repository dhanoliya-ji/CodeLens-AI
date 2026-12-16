"""Pydantic schemas for parsed code and documentation chunks."""

from langchain_core.documents import Document
from pydantic import BaseModel, Field


class CodeChunk(BaseModel):
    """A structure-aware chunk of source code or documentation with exact line metadata."""

    repository: str
    commit_sha: str
    file_path: str
    language: str
    symbol: str
    symbol_type: str
    parent_symbol: str | None = None
    imports: list[str] = Field(default_factory=list)
    docstring: str | None = None
    heading_hierarchy: str | None = None
    start_line: int
    end_line: int
    content: str

    @property
    def chunk_id(self) -> str:
        """Deterministic identifier for deduplication and citation lookup."""
        return f"{self.file_path}:{self.start_line}-{self.end_line}:{self.symbol}"

    def to_langchain_document(self) -> Document:
        """Convert this chunk into a LangChain Document with searchable context."""
        header_parts = [f"File: {self.file_path} (lines {self.start_line}-{self.end_line})"]
        if self.parent_symbol:
            header_parts.append(f"Symbol: {self.parent_symbol}.{self.symbol} ({self.symbol_type})")
        else:
            header_parts.append(f"Symbol: {self.symbol} ({self.symbol_type})")
        if self.heading_hierarchy:
            header_parts.append(f"Section: {self.heading_hierarchy}")

        page_content = "\n".join(header_parts) + "\n\n" + self.content
        metadata = {
            "chunk_id": self.chunk_id,
            "repository": self.repository,
            "commit_sha": self.commit_sha,
            "file_path": self.file_path,
            "language": self.language,
            "symbol": self.symbol,
            "symbol_type": self.symbol_type,
            "parent_symbol": self.parent_symbol or "",
            "imports": self.imports,
            "docstring": self.docstring or "",
            "heading_hierarchy": self.heading_hierarchy or "",
            "start_line": self.start_line,
            "end_line": self.end_line,
            "raw_content": self.content,
        }
        return Document(page_content=page_content, metadata=metadata)
