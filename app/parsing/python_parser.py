"""Python AST parser for extracting classes, methods, functions, imports, and docstrings."""

import ast

from app.config import get_logger
from app.ingestion.schemas import SourceFile
from app.parsing.schemas import CodeChunk

logger = get_logger(__name__)


def _extract_imports(tree: ast.Module) -> list[str]:
    """Collect top-level and module-level import statements."""
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = ", ".join(alias.name for alias in node.names)
            imports.append(f"from {module} import {names}")
    return imports


def _node_start_line(node: ast.AST) -> int:
    """Include decorator lines when computing a symbol's start line."""
    lineno = getattr(node, "lineno", 1)
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        return min([lineno] + [getattr(d, "lineno", lineno) for d in decorators])
    return lineno


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Extract 1-indexed inclusive line range from source lines."""
    return "\n".join(lines[start_line - 1 : end_line])


def parse_python_file(source_file: SourceFile) -> list[CodeChunk]:
    """Parse a Python SourceFile into structure-aware CodeChunks using Python's AST."""
    lines = source_file.content.splitlines()
    if not lines:
        return []

    try:
        tree = ast.parse(source_file.content, filename=source_file.file_path)
    except SyntaxError as exc:
        logger.warning("AST SyntaxError in %s: %s (falling back to module chunk)", source_file.file_path, exc)
        return [
            CodeChunk(
                repository=source_file.repo_id,
                commit_sha=source_file.commit_sha,
                file_path=source_file.file_path,
                language="python",
                symbol=source_file.file_path.rsplit("/", 1)[-1],
                symbol_type="module",
                start_line=1,
                end_line=len(lines),
                content=source_file.content,
            )
        ]

    imports = _extract_imports(tree)
    chunks: list[CodeChunk] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _node_start_line(node)
            end = node.end_lineno or start
            chunks.append(
                CodeChunk(
                    repository=source_file.repo_id,
                    commit_sha=source_file.commit_sha,
                    file_path=source_file.file_path,
                    language="python",
                    symbol=node.name,
                    symbol_type="function",
                    imports=imports,
                    docstring=ast.get_docstring(node),
                    start_line=start,
                    end_line=end,
                    content=_slice_lines(lines, start, end),
                )
            )
        elif isinstance(node, ast.ClassDef):
            class_start = _node_start_line(node)
            class_end = node.end_lineno or class_start
            class_doc = ast.get_docstring(node)

            methods = [
                item for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            if methods:
                # Emit a concise class header chunk (signature + docstring + class attributes)
                # so methods are not embedded twice.
                first_method_start = _node_start_line(methods[0])
                header_end = max(class_start, first_method_start - 1)
                chunks.append(
                    CodeChunk(
                        repository=source_file.repo_id,
                        commit_sha=source_file.commit_sha,
                        file_path=source_file.file_path,
                        language="python",
                        symbol=node.name,
                        symbol_type="class",
                        imports=imports,
                        docstring=class_doc,
                        start_line=class_start,
                        end_line=header_end,
                        content=_slice_lines(lines, class_start, header_end),
                    )
                )

                for item in methods:
                    m_start = _node_start_line(item)
                    m_end = item.end_lineno or m_start
                    chunks.append(
                        CodeChunk(
                            repository=source_file.repo_id,
                            commit_sha=source_file.commit_sha,
                            file_path=source_file.file_path,
                            language="python",
                            symbol=item.name,
                            symbol_type="method",
                            parent_symbol=node.name,
                            imports=imports,
                            docstring=ast.get_docstring(item),
                            start_line=m_start,
                            end_line=m_end,
                            content=_slice_lines(lines, m_start, m_end),
                        )
                    )
            else:
                chunks.append(
                    CodeChunk(
                        repository=source_file.repo_id,
                        commit_sha=source_file.commit_sha,
                        file_path=source_file.file_path,
                        language="python",
                        symbol=node.name,
                        symbol_type="class",
                        imports=imports,
                        docstring=class_doc,
                        start_line=class_start,
                        end_line=class_end,
                        content=_slice_lines(lines, class_start, class_end),
                    )
                )

    # If the file has no classes or functions (e.g., __init__.py, constants, scripts)
    if not chunks:
        chunks.append(
            CodeChunk(
                repository=source_file.repo_id,
                commit_sha=source_file.commit_sha,
                file_path=source_file.file_path,
                language="python",
                symbol=source_file.file_path.rsplit("/", 1)[-1],
                symbol_type="module",
                imports=imports,
                docstring=ast.get_docstring(tree),
                start_line=1,
                end_line=len(lines),
                content=source_file.content,
            )
        )

    return chunks
