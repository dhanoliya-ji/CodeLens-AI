"""FastAPI application exposing CodeLens AI indexing and Q&A endpoints."""

from fastapi import Depends, FastAPI, HTTPException

from app.api.dependencies import get_index_service
from app.api.schemas import ChatRequest, HealthResponse, IndexRepositoryRequest
from app.config import get_logger, get_settings, setup_logging
from app.ingestion import RepositoryIngestionError, RepositoryMetadata
from app.services import CodeQAService, GroundedAnswer, RepositoryIndexService, create_chat_model
from app.services.llm_factory import has_configured_api_key

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger(__name__)

app = FastAPI(
    title="CodeLens AI API",
    description="General-purpose agentic RAG assistant for any public GitHub repository.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report service health and active model configuration."""
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        llm_configured=has_configured_api_key(settings),
        embedding_model=settings.embedding_model,
    )


@app.get("/repositories", response_model=list[RepositoryMetadata])
def list_repositories(
    index_service: RepositoryIndexService = Depends(get_index_service),
) -> list[RepositoryMetadata]:
    """List all indexed repositories available for querying."""
    return index_service.list_repositories()


@app.post("/repositories/index", response_model=RepositoryMetadata)
def index_repository(
    payload: IndexRepositoryRequest,
    index_service: RepositoryIndexService = Depends(get_index_service),
) -> RepositoryMetadata:
    """Clone, parse, chunk, and index a public GitHub repository."""
    try:
        return index_service.index_repository(
            repo_url=payload.repo_url,
            branch=payload.branch,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RepositoryIngestionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error indexing repository %s", payload.repo_url)
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc


@app.post("/chat", response_model=GroundedAnswer)
def chat(
    payload: ChatRequest,
    index_service: RepositoryIndexService = Depends(get_index_service),
) -> GroundedAnswer:
    """Answer a developer question grounded in an indexed repository."""
    if "/" not in payload.repo_id:
        raise HTTPException(status_code=400, detail="repo_id must be in 'owner/name' format.")
    owner, name = payload.repo_id.split("/", 1)

    try:
        indexed_repo = index_service.load_repository(owner, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        llm = create_chat_model(
            settings,
            provider_override=payload.llm_provider,
            api_key_override=payload.api_key,
        )
        qa_service = CodeQAService(llm=llm)
        return qa_service.answer_question(
            indexed_repo=indexed_repo,
            question=payload.question,
            history=[turn.model_dump() for turn in payload.history],
            top_k=payload.top_k,
            language=payload.language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error answering question for %s", payload.repo_id)
        raise HTTPException(status_code=500, detail=f"Q&A failed: {exc}") from exc
