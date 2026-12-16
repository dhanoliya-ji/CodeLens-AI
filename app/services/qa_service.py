"""Source-grounded Q&A service with citation verification."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_logger
from app.ingestion.schemas import RepositoryMetadata
from app.services.indexer import IndexedRepository
from app.services.prompts import QA_PROMPT
from app.services.schemas import (
    GroundedAnswer,
    SourceReference,
    StructuredLLMOutput,
    ValidatedSource,
)

logger = get_logger(__name__)


def format_retrieved_context(docs: list[Document]) -> str:
    """Format retrieved LangChain Documents into numbered context blocks for the LLM."""
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        m = doc.metadata
        blocks.append(
            f"--- CONTEXT {idx} ---\n"
            f"file_path: {m['file_path']}\n"
            f"symbol: {m['symbol']} ({m['symbol_type']})\n"
            f"lines: {m['start_line']}-{m['end_line']}\n"
            f"{m['raw_content']}"
        )
    return "\n\n".join(blocks)


def validate_citations(
    sources: list[SourceReference],
    metadata: RepositoryMetadata,
    max_snippet_lines: int = 25,
) -> list[ValidatedSource]:
    """Verify every LLM citation against real files on disk and attach commit-pinned links."""
    validated: list[ValidatedSource] = []
    seen: set[tuple[str, int, int]] = set()
    repo_root = Path(metadata.local_path).resolve()

    for src in sources:
        candidate = (repo_root / src.file_path.lstrip("/\\")).resolve()
        if not candidate.is_relative_to(repo_root) or not candidate.is_file():
            logger.warning("Dropping invalid citation path: %s", src.file_path)
            continue

        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            continue

        start = max(1, min(src.start_line, len(lines)))
        end = max(start, min(src.end_line, len(lines)))
        key = (src.file_path, start, end)
        if key in seen:
            continue
        seen.add(key)

        snippet_end = min(end, start + max_snippet_lines - 1)
        snippet = "\n".join(lines[start - 1 : snippet_end])
        github_url = (
            f"https://github.com/{metadata.repo_id}/blob/{metadata.commit_sha}/"
            f"{src.file_path}#L{start}-L{end}"
        )

        validated.append(
            ValidatedSource(
                file_path=src.file_path,
                start_line=start,
                end_line=end,
                symbol=src.symbol,
                reason=src.reason,
                github_url=github_url,
                snippet=snippet,
            )
        )
    return validated


class CodeQAService:
    """Answers natural-language questions over any indexed repository."""

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

    def answer_question(
        self,
        indexed_repo: IndexedRepository,
        question: str,
        history: list[dict[str, str]] | None = None,
        top_k: int = 8,
        language: str | None = None,
    ) -> GroundedAnswer:
        """Retrieve relevant code, invoke the LLM with structured output, and verify citations."""
        docs = indexed_repo.hybrid_retriever.retrieve(
            query=question,
            top_k=top_k,
            language=language,
        )
        meta = indexed_repo.metadata

        if not docs:
            return GroundedAnswer(
                repository=meta.repo_id,
                commit_sha=meta.commit_sha,
                answer="No relevant code or documentation was found in the indexed repository for this question.",
                sources=[],
                confidence="low",
                insufficient_evidence=True,
            )

        history_text = (
            "\n".join(f"{turn['role']}: {turn['content']}" for turn in (history or [])[-6:])
            or "None"
        )
        context_text = format_retrieved_context(docs)

        structured_llm = self.llm.with_structured_output(StructuredLLMOutput)
        chain = QA_PROMPT | structured_llm
        raw_output: StructuredLLMOutput | None = chain.invoke(
            {
                "repository": meta.repo_id,
                "commit_sha": meta.commit_sha[:8],
                "history": history_text,
                "context": context_text,
                "question": question,
            }
        )

        if raw_output is None:
            return GroundedAnswer(
                repository=meta.repo_id,
                commit_sha=meta.commit_sha,
                answer="The LLM returned an empty structured response. Please try rephrasing your question.",
                sources=[],
                confidence="low",
                insufficient_evidence=True,
            )

        verified_sources = validate_citations(raw_output.sources, meta)
        return GroundedAnswer(
            repository=meta.repo_id,
            commit_sha=meta.commit_sha,
            answer=raw_output.answer,
            sources=verified_sources,
            confidence=raw_output.confidence,
            insufficient_evidence=raw_output.insufficient_evidence,
        )
