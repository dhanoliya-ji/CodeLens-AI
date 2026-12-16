"""Directory traversal, filtering, and streaming source extraction."""

import os
from collections.abc import Iterator
from pathlib import Path

from app.config import get_logger
from app.ingestion.schemas import SourceFile

logger = get_logger(__name__)

MAX_FILE_SIZE_BYTES = 500_000  # 500 KB cap to skip generated/minified bundles

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".tox",
        ".eggs",
        "site-packages",
    }
)

IGNORED_FILES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".DS_Store",
        "Thumbs.db",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "Pipfile.lock",
    }
)

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".md": "markdown",
    ".mdx": "markdown",
    ".rst": "restructuredtext",
    ".txt": "text",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
}


def is_binary_bytes(raw: bytes) -> bool:
    """Heuristically detect binary content by checking for null bytes."""
    return b"\x00" in raw[:8192]


def _is_secret_file(filename: str) -> bool:
    """Block .env* secret files while allowing .env.example templates."""
    lower = filename.lower()
    if lower in IGNORED_FILES:
        return True
    return lower.startswith(".env.") and lower != ".env.example"


def discover_source_files(
    repo_path: Path,
    repo_id: str,
    commit_sha: str,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> Iterator[SourceFile]:
    """Lazily yield supported, non-binary source files from a repository."""
    if not repo_path.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")

    for root, dirnames, filenames in os.walk(repo_path):
        # Prune ignored directories in-place so os.walk never descends into them
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)

        for filename in sorted(filenames):
            if _is_secret_file(filename):
                continue

            file_path = Path(root) / filename
            ext = file_path.suffix.lower()
            language = EXTENSION_LANGUAGE_MAP.get(ext)
            if language is None:
                continue

            try:
                size_bytes = file_path.stat().st_size
            except OSError as exc:
                logger.warning("Skipping unreadable file %s: %s", file_path, exc)
                continue

            if size_bytes == 0 or size_bytes > max_file_size_bytes:
                continue

            try:
                raw = file_path.read_bytes()
            except OSError as exc:
                logger.warning("Failed reading %s: %s", file_path, exc)
                continue

            if is_binary_bytes(raw):
                continue

            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError:
                logger.debug("Skipping non-UTF-8 file %s", file_path)
                continue

            relative_posix = file_path.relative_to(repo_path).as_posix()
            line_count = content.count("\n") + (0 if content.endswith("\n") else 1)

            yield SourceFile(
                repo_id=repo_id,
                commit_sha=commit_sha,
                file_path=relative_posix,
                language=language,
                size_bytes=size_bytes,
                line_count=line_count,
                content=content,
            )
