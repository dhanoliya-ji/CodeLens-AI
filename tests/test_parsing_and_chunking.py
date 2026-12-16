"""Unit tests for Python AST parsing, Markdown parsing, and code-aware chunking."""

from app.chunking import CodeAwareChunker
from app.ingestion.schemas import SourceFile
from app.parsing import parse_markdown_file, parse_python_file


def test_python_ast_extracts_classes_methods_functions_and_imports() -> None:
    """Verify Python AST parser records exact line numbers, imports, and parent_symbol."""
    code = (
        "import os\n"
        "from pathlib import Path\n\n"
        "def helper(x: int) -> int:\n"
        "    \"\"\"Double x.\"\"\"\n"
        "    return x * 2\n\n"
        "class Calculator:\n"
        "    \"\"\"Simple calculator.\"\"\"\n\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n"
    )
    sf = SourceFile(
        repo_id="demo/repo",
        commit_sha="deadbeef",
        file_path="calc.py",
        language="python",
        size_bytes=len(code),
        line_count=12,
        content=code,
    )

    chunks = parse_python_file(sf)
    symbols = [(c.symbol, c.symbol_type, c.parent_symbol, c.start_line, c.end_line) for c in chunks]
    assert ("helper", "function", None, 4, 6) in symbols
    assert ("Calculator", "class", None, 8, 12) in symbols
    assert ("add", "method", "Calculator", 11, 12) in symbols
    assert chunks[0].imports == ["import os", "from pathlib import Path"]


def test_python_parser_handles_syntax_error_gracefully() -> None:
    """SyntaxError in a source file falls back to a module chunk instead of crashing."""
    bad_code = "def broken(:\n    pass\n"
    sf = SourceFile(
        repo_id="demo/repo",
        commit_sha="deadbeef",
        file_path="broken.py",
        language="python",
        size_bytes=len(bad_code),
        line_count=2,
        content=bad_code,
    )
    chunks = parse_python_file(sf)
    assert len(chunks) == 1
    assert chunks[0].symbol_type == "module"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 2


def test_markdown_parser_preserves_hierarchy_and_ignores_code_fences() -> None:
    """Verify Markdown parser tracks heading hierarchy and ignores # inside code blocks."""
    md = (
        "# Guide\n"
        "Intro text\n\n"
        "## Setup\n"
        "```bash\n"
        "# Not a heading\n"
        "pip install fastapi\n"
        "```\n"
    )
    sf = SourceFile(
        repo_id="demo/repo",
        commit_sha="deadbeef",
        file_path="README.md",
        language="markdown",
        size_bytes=len(md),
        line_count=8,
        content=md,
    )
    chunks = parse_markdown_file(sf)
    assert len(chunks) == 2
    assert chunks[0].heading_hierarchy == "Guide"
    assert chunks[1].heading_hierarchy == "Guide > Setup"
    assert chunks[1].start_line == 4
    assert chunks[1].end_line == 8


def test_code_aware_chunker_splits_oversized_chunk_preserving_line_numbers() -> None:
    """Oversized chunks split along line boundaries with accurate line ranges."""
    long_func = "def big():\n" + "\n".join(f"    x_{i} = {i}" for i in range(40))
    sf = SourceFile(
        repo_id="demo/repo",
        commit_sha="deadbeef",
        file_path="big.py",
        language="python",
        size_bytes=len(long_func),
        line_count=41,
        content=long_func,
    )
    chunker = CodeAwareChunker(max_chunk_chars=150, overlap_lines=2)
    chunks = chunker.chunk_file(sf)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 41
