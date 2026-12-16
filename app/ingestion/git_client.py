"""Git operations for cloning repositories and reading commit metadata."""

from pathlib import Path

from git import GitCommandError, InvalidGitRepositoryError, Repo

from app.config import get_logger

logger = get_logger(__name__)


class RepositoryIngestionError(RuntimeError):
    """Raised when cloning, updating, or reading a Git repository fails."""


def _get_branch_name(repo: Repo) -> str:
    """Return the active branch name, or 'HEAD' when detached."""
    if repo.head.is_detached:
        return "HEAD"
    return repo.active_branch.name


def clone_or_update_repo(
    repo_url: str,
    target_dir: Path,
    branch: str | None = None,
    depth: int = 1,
) -> tuple[Path, str, str]:
    """Clone a repository (shallow by default) or open an existing clone.

    Returns:
        Tuple of (local_repo_path, commit_sha, active_branch).
    """
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        if (target_dir / ".git").exists():
            logger.info("Opening existing repository at %s", target_dir)
            repo = Repo(target_dir)
            if branch and not repo.head.is_detached and repo.active_branch.name != branch:
                repo.git.checkout(branch)
        else:
            logger.info("Cloning %s into %s (depth=%d)", repo_url, target_dir, depth)
            clone_kwargs: dict[str, object] = {"depth": depth}
            if branch:
                clone_kwargs["branch"] = branch
            repo = Repo.clone_from(repo_url, target_dir, **clone_kwargs)

        commit_sha = repo.head.commit.hexsha
        active_branch = _get_branch_name(repo)
        logger.info("Repository ready at commit %s (branch=%s)", commit_sha[:8], active_branch)
        return target_dir, commit_sha, active_branch

    except (GitCommandError, InvalidGitRepositoryError, ValueError) as exc:
        raise RepositoryIngestionError(
            f"Failed to ingest repository '{repo_url}': {exc}"
        ) from exc
