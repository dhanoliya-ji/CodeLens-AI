"""Unit tests for Milestone 1 repository ingestion."""

import json
from pathlib import Path

import pytest
from git import Repo

from app.ingestion.file_filter import discover_source_files
from app.ingestion.git_client import RepositoryIngestionError, clone_or_update_repo
from app.ingestion.schemas import ParsedRepoURL
from app.ingestion.service import RepositoryIngestionService
from app.ingestion.url_validator import validate_github_url


def test_validate_github_url_accepts_valid_urls() -> None:
    """Valid GitHub HTTPS URLs normalize cleanly."""
    parsed = validate_github_url("https://github.com/fastapi/fastapi")
    assert parsed.owner == "fastapi"
    assert parsed.name == "fastapi"
    assert parsed.repo_id == "fastapi/fastapi"
    assert parsed.normalized_url == "https://github.com/fastapi/fastapi.git"

    with_git = validate_github_url("https://github.com/pydantic/pydantic.git/")
    assert with_git.repo_id == "pydantic/pydantic"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://github.com/fastapi/fastapi",
        "https://gitlab.com/fastapi/fastapi",
        "https://github.com/fastapi",
        "https://github.com/../secret",
    ],
)
def test_validate_github_url_rejects_invalid(bad_url: str) -> None:
    """Invalid or non-GitHub URLs raise ValueError."""
    with pytest.raises(ValueError):
        validate_github_url(bad_url)


def test_discover_source_files_filters_ignored_and_binary(tmp_path: Path) -> None:
    """File discovery skips ignored dirs, secrets, binary, and oversized files."""
    (tmp_path / "main.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"\x00\x01\x02binary")
    (tmp_path / "oversized.py").write_text("x = 1\n" * 200, encoding="utf-8")

    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / "ignored.py").write_text("print('ignore')\n", encoding="utf-8")

    files = list(
        discover_source_files(
            repo_path=tmp_path,
            repo_id="demo/repo",
            commit_sha="abc123",
            max_file_size_bytes=200,
        )
    )

    paths = [f.file_path for f in files]
    assert paths == ["README.md", "main.py"]
    assert files[1].language == "python"
    assert files[1].line_count == 2


def test_ingestion_service_reads_git_repo_and_saves_metadata(
    tmp_path: Path,
) -> None:
    """End-to-end ingestion reads a real Git repo, extracts files, and writes metadata."""
    data_dir = tmp_path / "data"
    repo_dir = data_dir / "repos" / "demo" / "sample"
    repo_dir.mkdir(parents=True)

    repo = Repo.init(repo_dir)
    (repo_dir / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    (repo_dir / ".env").write_text("SECRET=123\n", encoding="utf-8")

    repo.index.add(["app.py", "README.md", ".env"])
    with repo.config_writer() as cfg:
        cfg.set_value("user", "name", "Test User")
        cfg.set_value("user", "email", "test@example.com")
    commit = repo.index.commit("Initial commit")

    service = RepositoryIngestionService(data_dir=data_dir)
    result = service.ingest("https://github.com/demo/sample")

    assert result.metadata.commit_sha == commit.hexsha
    assert result.metadata.file_count == 2
    assert [f.file_path for f in result.files] == ["README.md", "app.py"]

    metadata_file = data_dir / "metadata" / "demo__sample.json"
    assert metadata_file.exists()
    saved = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert saved["commit_sha"] == commit.hexsha


def test_clone_invalid_repo_raises_ingestion_error(tmp_path: Path) -> None:
    """Non-existent repository URL raises RepositoryIngestionError."""
    with pytest.raises(RepositoryIngestionError):
        clone_or_update_repo(
            repo_url=str(tmp_path / "does_not_exist"),
            target_dir=tmp_path / "target",
        )
