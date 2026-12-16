"""Unit tests for FAISS, BM25, Hybrid RRF, citation validation, tools, and FastAPI."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from git import Repo
from langchain_core.embeddings import Embeddings

from app.agents import build_repo_tools
from app.api.dependencies import get_index_service
from app.api.main import app
from app.embeddings import FaissVectorStore
from app.ingestion.schemas import RepositoryMetadata
from app.parsing.schemas import CodeChunk
from app.retrieval import BM25Index, HybridRetriever, tokenize_code
from app.services.qa_service import validate_citations
from app.services.schemas import SourceReference


class FakeDeterministicEmbeddings(Embeddings):
    """Lightweight normalized offline embeddings for deterministic unit tests."""

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [
            float(lower.count("auth") + lower.count("token")),
            float(lower.count("route") + lower.count("fastapi")),
            float(lower.count("database") + lower.count("sql")),
            1.0,
        ]
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_tokenize_code_splits_camel_and_snake_case() -> None:
    """Verify code tokenizer splits camelCase and snake_case identifiers."""
    tokens = tokenize_code("APIRoute.get_route_handler")
    assert "route" in tokens
    assert "handler" in tokens
    assert "get" in tokens


def test_hybrid_retrieval_combines_faiss_and_bm25(tmp_path: Path) -> None:
    """Verify FAISS + BM25 + HybridRetriever return relevant code chunks."""
    chunks = [
        CodeChunk(
            repository="demo/repo",
            commit_sha="abc123",
            file_path="auth.py",
            language="python",
            symbol="verify_token",
            symbol_type="function",
            start_line=1,
            end_line=3,
            content="def verify_token(token: str) -> bool:\n    return token == 'valid'",
        ),
        CodeChunk(
            repository="demo/repo",
            commit_sha="abc123",
            file_path="db.py",
            language="python",
            symbol="connect_database",
            symbol_type="function",
            start_line=1,
            end_line=2,
            content="def connect_database(url: str):\n    return None",
        ),
        CodeChunk(
            repository="demo/repo",
            commit_sha="abc123",
            file_path="routes.py",
            language="python",
            symbol="register_routes",
            symbol_type="function",
            start_line=1,
            end_line=2,
            content="def register_routes(app):\n    return app",
        ),
        CodeChunk(
            repository="demo/repo",
            commit_sha="abc123",
            file_path="cache.py",
            language="python",
            symbol="clear_cache",
            symbol_type="function",
            start_line=1,
            end_line=2,
            content="def clear_cache():\n    return True",
        ),
    ]

    embeddings = FakeDeterministicEmbeddings()
    vs = FaissVectorStore(embeddings=embeddings)
    vs.build([c.to_langchain_document() for c in chunks])
    vs.save(tmp_path / "faiss")

    loaded_vs = FaissVectorStore.load(tmp_path / "faiss", embeddings)
    bm25 = BM25Index(chunks=chunks)
    bm25.save(tmp_path / "chunks.json")
    loaded_bm25 = BM25Index.load(tmp_path / "chunks.json")

    hybrid = HybridRetriever(loaded_vs, loaded_bm25)
    results = hybrid.retrieve("verify_token auth", top_k=2)
    assert results[0].metadata["file_path"] == "auth.py"


def test_validate_citations_filters_hallucinated_paths_and_builds_github_url(tmp_path: Path) -> None:
    """Citation validator drops fake paths and attaches real snippets + pinned URLs."""
    (tmp_path / "app.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    meta = RepositoryMetadata(
        repo_id="demo/repo",
        owner="demo",
        name="repo",
        url="https://github.com/demo/repo.git",
        commit_sha="1234567890abcdef",
        branch="main",
        local_path=tmp_path,
    )

    refs = [
        SourceReference(file_path="app.py", start_line=1, end_line=2, symbol="app", reason="Real file"),
        SourceReference(file_path="nonexistent.py", start_line=1, end_line=5, symbol="fake", reason="Hallucinated"),
        SourceReference(file_path="../secret.txt", start_line=1, end_line=2, symbol="bad", reason="Traversal"),
    ]
    validated = validate_citations(refs, meta)
    assert len(validated) == 1
    assert validated[0].snippet == "line1\nline2"
    assert validated[0].github_url == "https://github.com/demo/repo/blob/1234567890abcdef/app.py#L1-L2"


def test_repo_tools_block_path_traversal(tmp_path: Path) -> None:
    """get_file_content tool blocks reading files outside repo_root."""
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    chunk = CodeChunk(
        repository="demo/repo",
        commit_sha="abc",
        file_path="main.py",
        language="python",
        symbol="main.py",
        symbol_type="module",
        start_line=1,
        end_line=1,
        content="print('hi')",
    )
    vs = FaissVectorStore(embeddings=FakeDeterministicEmbeddings())
    vs.build([chunk.to_langchain_document()])
    bm25 = BM25Index([chunk])
    tools = {t.name: t for t in build_repo_tools(tmp_path, HybridRetriever(vs, bm25), bm25)}

    assert "1: print('hi')" in tools["get_file_content"].invoke({"file_path": "main.py"})
    with pytest.raises(ValueError):
        tools["get_file_content"].invoke({"file_path": "../outside.txt"})


def test_fastapi_endpoints_health_and_repositories(tmp_path: Path) -> None:
    """Verify FastAPI /health and /repositories endpoints respond cleanly."""
    from app.services.indexer import RepositoryIndexService

    repo_dir = tmp_path / "repos" / "demo" / "sample"
    repo_dir.mkdir(parents=True)
    repo = Repo.init(repo_dir)
    (repo_dir / "hello.py").write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    repo.index.add(["hello.py"])
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test")
        cfg.set_value("user", "email", "test@example.com")
    repo.index.commit("init")

    svc = RepositoryIndexService(
        data_dir=tmp_path,
        embeddings=FakeDeterministicEmbeddings(),
    )
    svc.index_repository("https://github.com/demo/sample")

    app.dependency_overrides[get_index_service] = lambda: svc
    try:
        client = TestClient(app)
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        repos_resp = client.get("/repositories")
        assert repos_resp.status_code == 200
        data = repos_resp.json()
        assert len(data) == 1
        assert data[0]["repo_id"] == "demo/sample"

        chat_resp = client.post(
            "/chat",
            json={"repo_id": "demo/sample", "question": "What does greet do?"},
        )
        assert chat_resp.status_code == 400
        assert "API_KEY is missing" in chat_resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()
