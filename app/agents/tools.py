"""Safe, read-only LangChain tools scoped to a specific indexed repository."""

from pathlib import Path

from langchain_core.tools import BaseTool, tool

from app.retrieval import BM25Index, HybridRetriever


def _safe_resolve_file(repo_root: Path, relative_path: str) -> Path:
    """Resolve a relative file path inside repo_root, blocking path traversal."""
    cleaned = relative_path.lstrip("/\\")
    candidate = (repo_root / cleaned).resolve()
    root_resolved = repo_root.resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Access denied outside repository root: {relative_path}")
    if not candidate.is_file():
        raise FileNotFoundError(f"File not found in repository: {relative_path}")
    return candidate


def build_repo_tools(
    repo_root: Path,
    retriever: HybridRetriever,
    bm25_index: BM25Index,
) -> list[BaseTool]:
    """Create read-only repository tools bound to a single repository snapshot."""

    @tool
    def semantic_code_search(query: str, language: str | None = None) -> str:
        """Search code and documentation by meaning using hybrid semantic+keyword retrieval."""
        docs = retriever.retrieve(query=query, top_k=6, language=language)
        if not docs:
            return "No matching code chunks found."
        parts = []
        for doc in docs:
            m = doc.metadata
            parts.append(
                f"[{m['file_path']}:{m['start_line']}-{m['end_line']} | {m['symbol']}]\n"
                f"{m['raw_content']}"
            )
        return "\n\n---\n\n".join(parts)

    @tool
    def keyword_code_search(identifier: str) -> str:
        """Search exact function names, class names, or identifiers using BM25."""
        hits = bm25_index.search(query=identifier, k=6)
        if not hits:
            return f"No keyword matches found for '{identifier}'."
        parts = []
        for doc, score in hits:
            m = doc.metadata
            parts.append(
                f"[{m['file_path']}:{m['start_line']}-{m['end_line']} | score={score:.2f}]\n"
                f"{m['raw_content']}"
            )
        return "\n\n---\n\n".join(parts)

    @tool
    def get_file_content(file_path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read a specific line range from a repository file (max 200 lines per call)."""
        target = _safe_resolve_file(repo_root, file_path)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = min(len(lines), max(start, min(end_line, start + 199)))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        return f"File: {file_path} (lines {start}-{end} of {len(lines)})\n" + "\n".join(numbered)

    @tool
    def get_symbol_definition(symbol_name: str) -> str:
        """Look up the exact AST-parsed definition of a class, function, or method."""
        matches = [
            c for c in bm25_index.chunks
            if c.symbol == symbol_name or f"{c.parent_symbol}.{c.symbol}" == symbol_name
        ]
        if not matches:
            return f"No symbol named '{symbol_name}' found in parsed chunks."
        return "\n\n---\n\n".join(
            f"[{c.file_path}:{c.start_line}-{c.end_line} | {c.symbol_type}]\n{c.content}"
            for c in matches[:5]
        )

    @tool
    def get_imports(file_path: str) -> str:
        """List imports recorded for a Python file."""
        for chunk in bm25_index.chunks:
            if chunk.file_path == file_path and chunk.imports:
                return f"Imports in {file_path}:\n" + "\n".join(chunk.imports)
        return f"No parsed imports found for '{file_path}'."

    return [
        semantic_code_search,
        keyword_code_search,
        get_file_content,
        get_symbol_definition,
        get_imports,
    ]
