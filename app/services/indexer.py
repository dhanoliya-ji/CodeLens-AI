"""End-to-end repository indexing service (Ingest -> Chunk -> FAISS + BM25)."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings

from app.chunking import CodeAwareChunker
from app.config import get_logger
from app.embeddings import FaissVectorStore, create_embeddings
from app.ingestion import RepositoryIngestionService, RepositoryMetadata
from app.retrieval import BM25Index, HybridRetriever

logger = get_logger(__name__)


@dataclass
class IndexedRepository:
    """Loaded repository metadata and retrievers ready for querying."""

    metadata: RepositoryMetadata
    vector_store: FaissVectorStore
    bm25_index: BM25Index
    hybrid_retriever: HybridRetriever


class RepositoryIndexService:
    """Manages indexing, persistence, and loading of repositories."""

    def __init__(
        self,
        data_dir: Path,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        embedding_device: str = "auto",
        embeddings: Embeddings | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.indexes_dir = data_dir / "indexes"
        self.metadata_dir = data_dir / "metadata"
        self.embedding_model = embedding_model
        self.embedding_device = embedding_device
        self._embeddings = embeddings
        self._ingestion_service = RepositoryIngestionService(data_dir=data_dir)
        self._chunker = CodeAwareChunker()
        self._cache: dict[str, IndexedRepository] = {}

    @property
    def embeddings(self) -> Embeddings:
        """Lazily load the embedding model on first use."""
        if self._embeddings is None:
            self._embeddings = create_embeddings(
                model_name=self.embedding_model,
                device=self.embedding_device,
            )
        return self._embeddings

    def _repo_key(self, owner: str, name: str) -> str:
        return f"{owner}__{name}"

    def index_repository(self, repo_url: str, branch: str | None = None) -> RepositoryMetadata:
        """Clone/ingest a GitHub repo, chunk it, and persist FAISS + BM25 indexes."""
        ingestion = self._ingestion_service.ingest(repo_url=repo_url, branch=branch)
        meta = ingestion.metadata

        chunks = self._chunker.chunk_files(ingestion.files)
        if not chunks:
            raise ValueError(f"No supported source files found in {meta.repo_id}.")

        documents = [chunk.to_langchain_document() for chunk in chunks]
        repo_index_dir = self.indexes_dir / self._repo_key(meta.owner, meta.name)

        vector_store = FaissVectorStore(embeddings=self.embeddings)
        vector_store.build(documents)
        vector_store.save(repo_index_dir / "faiss")

        bm25_index = BM25Index(chunks=chunks)
        bm25_index.save(repo_index_dir / "chunks.json")

        self._cache[meta.repo_id] = IndexedRepository(
            metadata=meta,
            vector_store=vector_store,
            bm25_index=bm25_index,
            hybrid_retriever=HybridRetriever(vector_store, bm25_index),
        )
        logger.info("Indexed %s (%d chunks)", meta.repo_id, len(chunks))
        return meta

    def list_repositories(self) -> list[RepositoryMetadata]:
        """List all ingested/indexed repositories from metadata JSON files."""
        if not self.metadata_dir.exists():
            return []
        repos: list[RepositoryMetadata] = []
        for path in sorted(self.metadata_dir.glob("*.json")):
            meta = RepositoryMetadata.model_validate_json(path.read_text(encoding="utf-8"))
            if (self.indexes_dir / self._repo_key(meta.owner, meta.name) / "faiss" / "index.faiss").exists():
                repos.append(meta)
        return repos

    def load_repository(self, owner: str, name: str) -> IndexedRepository:
        """Load an indexed repository from cache or disk."""
        repo_id = f"{owner}/{name}"
        if repo_id in self._cache:
            return self._cache[repo_id]

        meta_path = self.metadata_dir / f"{self._repo_key(owner, name)}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Repository '{repo_id}' is not indexed yet.")
        meta = RepositoryMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))

        repo_index_dir = self.indexes_dir / self._repo_key(owner, name)
        vector_store = FaissVectorStore.load(repo_index_dir / "faiss", self.embeddings)
        bm25_index = BM25Index.load(repo_index_dir / "chunks.json")

        loaded = IndexedRepository(
            metadata=meta,
            vector_store=vector_store,
            bm25_index=bm25_index,
            hybrid_retriever=HybridRetriever(vector_store, bm25_index),
        )
        self._cache[repo_id] = loaded
        return loaded
