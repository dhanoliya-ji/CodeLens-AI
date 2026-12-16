"""Validation and normalization for GitHub repository URLs."""

import re
from urllib.parse import urlparse

from app.ingestion.schemas import ParsedRepoURL

_VALID_SEGMENT = re.compile(r"^[A-Za-z0-9_.-]+$")


def validate_github_url(url: str) -> ParsedRepoURL:
    """Validate a public GitHub HTTPS URL and extract owner and repository name."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Repository URL cannot be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise ValueError("Only HTTPS GitHub URLs are supported (e.g., https://github.com/owner/repo).")

    if parsed.netloc.lower() != "github.com":
        raise ValueError("Only github.com URLs are supported.")

    path_parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(path_parts) < 2:
        raise ValueError("URL must include both owner and repository name (https://github.com/owner/repo).")

    owner = path_parts[0]
    repo_name = path_parts[1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]

    if not owner or not repo_name or owner in {".", ".."} or repo_name in {".", ".."}:
        raise ValueError("Invalid owner or repository name in URL.")

    if not _VALID_SEGMENT.match(owner) or not _VALID_SEGMENT.match(repo_name):
        raise ValueError("Repository owner and name contain unsupported characters.")

    normalized_url = f"https://github.com/{owner}/{repo_name}.git"
    return ParsedRepoURL(owner=owner, name=repo_name, normalized_url=normalized_url)
