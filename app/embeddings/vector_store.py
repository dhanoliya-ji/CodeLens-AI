"""FAISS vector store wrapper with disk persistence per repository."""

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import get_logger

logger = get_logger(__name__)


class FaissVectorStore:
    """Manages building, saving, loading, and querying a FAISS index."""

    def __init__(self, embeddings: Embeddings, index: FAISS | None = None) -> None:
        self.embeddings = embeddings
        self._index = index

    @property
    def is_ready(self) -> bool:
        """Return True if a FAISS index is loaded in memory."""
        return self._index is not None

    def build(self, documents: list[Document]) -> None:
        """Build a new FAISS index from LangChain Documents."""
        if not documents:
            raise ValueError("Cannot build FAISS index from an empty document list.")
        logger.info("Building FAISS index for %d documents", len(documents))
        self._index = FAISS.from_documents(documents, self.embeddings)

    def save(self, index_dir: Path) -> None:
        """Persist the FAISS index to disk."""
        if self._index is None:
            raise RuntimeError("No FAISS index to save.")
        index_dir.mkdir(parents=True, exist_ok=True)
        self._index.save_local(str(index_dir))
        logger.info("Saved FAISS index to %s", index_dir)

    @classmethod
    def load(cls, index_dir: Path, embeddings: Embeddings) -> "FaissVectorStore":
        """Load an existing FAISS index from disk."""
        if not (index_dir / "index.faiss").exists():
            raise FileNotFoundError(f"FAISS index not found at {index_dir}")
        index = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return cls(embeddings=embeddings, index=index)

    def search(
        self,
        query: str,
        k: int = 8,
        filter_dict: dict[str, str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Return top-k (Document, score) pairs for a semantic query."""
        if self._index is None:
            raise RuntimeError("FAISS index is not loaded.")
        return self._index.similarity_search_with_score(
            query,
            k=k,
            filter=filter_dict,
        )
