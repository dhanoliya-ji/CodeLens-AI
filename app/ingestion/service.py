"""High-level repository ingestion service."""

from pathlib import Path

from app.config import get_logger
from app.ingestion.file_filter import discover_source_files
from app.ingestion.git_client import clone_or_update_repo
from app.ingestion.schemas import (
    IngestionResult,
    RepositoryMetadata,
)
from app.ingestion.url_validator import validate_github_url

logger = get_logger(__name__)


class RepositoryIngestionService:
    """Coordinates URL validation, Git cloning, file discovery, and metadata storage."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.repos_dir = data_dir / "repos"
        self.metadata_dir = data_dir / "metadata"

    def ingest(self, repo_url: str, branch: str | None = None) -> IngestionResult:
        """Ingest a public GitHub repository and persist its metadata."""
        parsed = validate_github_url(repo_url)
        target_dir = self.repos_dir / parsed.owner / parsed.name

        local_path, commit_sha, active_branch = clone_or_update_repo(
            repo_url=parsed.normalized_url,
            target_dir=target_dir,
            branch=branch,
        )

        files = list(
            discover_source_files(
                repo_path=local_path,
                repo_id=parsed.repo_id,
                commit_sha=commit_sha,
            )
        )
        total_bytes = sum(f.size_bytes for f in files)

        metadata = RepositoryMetadata(
            repo_id=parsed.repo_id,
            owner=parsed.owner,
            name=parsed.name,
            url=parsed.normalized_url,
            commit_sha=commit_sha,
            branch=active_branch,
            local_path=local_path,
            file_count=len(files),
            total_bytes=total_bytes,
        )

        self._save_metadata(metadata)
        logger.info(
            "Ingested %s (%d files, %d bytes) at commit %s",
            metadata.repo_id,
            metadata.file_count,
            metadata.total_bytes,
            metadata.commit_sha[:8],
        )
        return IngestionResult(metadata=metadata, files=files)

    def _save_metadata(self, metadata: RepositoryMetadata) -> Path:
        """Persist repository metadata as JSON on disk."""
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        out_file = self.metadata_dir / f"{metadata.owner}__{metadata.name}.json"
        out_file.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        return out_file
