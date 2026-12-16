"""Code-aware BM25 keyword index with JSON persistence."""

import json
import re
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.parsing.schemas import CodeChunk

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")


def tokenize_code(text: str) -> list[str]:
    """Tokenize source code and prose, splitting camelCase and snake_case identifiers."""
    spaced = _CAMEL_RE.sub(r"\1 \2", text)
    raw_tokens = _TOKEN_SPLIT_RE.split(spaced.lower())
    return [tok for tok in raw_tokens if len(tok) >= 2]


class BM25Index:
    """In-memory BM25Okapi index over CodeChunks with disk persistence."""

    def __init__(self, chunks: list[CodeChunk]) -> None:
        self.chunks = chunks
        self._documents = [c.to_langchain_document() for c in chunks]
        corpus = [tokenize_code(doc.page_content) for doc in self._documents]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(
        self,
        query: str,
        k: int = 8,
        language: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Return top-k (Document, bm25_score) pairs matching the query."""
        if self._bm25 is None or not self._documents:
            return []

        tokens = tokenize_code(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results: list[tuple[Document, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            doc = self._documents[idx]
            if language and doc.metadata.get("language") != language:
                continue
            results.append((doc, score))
            if len(results) >= k:
                break
        return results

    def save(self, chunks_path: Path) -> None:
        """Persist chunks to JSON so BM25 can be reloaded without re-parsing."""
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump() for chunk in self.chunks]
        chunks_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, chunks_path: Path) -> "BM25Index":
        """Load chunks from JSON and rebuild the BM25 index."""
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found at {chunks_path}")
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [CodeChunk(**item) for item in raw]
        return cls(chunks=chunks)
