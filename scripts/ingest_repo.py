"""CLI helper to ingest a public GitHub repository for Milestone 1."""

import sys

from app.config import get_logger, get_settings, setup_logging
from app.ingestion import RepositoryIngestionService


def main() -> None:
    """Ingest a repository URL passed via CLI (defaults to FastAPI)."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = get_logger(__name__)

    repo_url = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/fastapi/fastapi"
    service = RepositoryIngestionService(data_dir=settings.data_dir)
    result = service.ingest(repo_url)

    logger.info("Repo ID:    %s", result.metadata.repo_id)
    logger.info("Commit SHA: %s", result.metadata.commit_sha)
    logger.info("Branch:     %s", result.metadata.branch)
    logger.info("Files:      %d", result.metadata.file_count)
    logger.info("Total Size: %.2f KB", result.metadata.total_bytes / 1024)


if __name__ == "__main__":
    main()
