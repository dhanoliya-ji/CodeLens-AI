"""Dependency providers for FastAPI endpoints."""

from functools import lru_cache

from app.config import get_settings
from app.services import CodeQAService, RepositoryIndexService, create_chat_model


@lru_cache
def get_index_service() -> RepositoryIndexService:
    """Return a singleton RepositoryIndexService."""
    settings = get_settings()
    return RepositoryIndexService(
        data_dir=settings.data_dir,
        embedding_model=settings.embedding_model,
        embedding_device=settings.embedding_device,
    )


@lru_cache
def get_qa_service() -> CodeQAService:
    """Return a singleton CodeQAService using the configured LLM."""
    settings = get_settings()
    llm = create_chat_model(settings)
    return CodeQAService(llm=llm)
