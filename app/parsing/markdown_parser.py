"""Markdown parser that preserves heading hierarchy and exact line ranges."""

import re

from app.ingestion.schemas import SourceFile
from app.parsing.schemas import CodeChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_markdown_file(source_file: SourceFile) -> list[CodeChunk]:
    """Split a Markdown file into heading-scoped sections with accurate line numbers."""
    lines = source_file.content.splitlines()
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = source_file.file_path.rsplit("/", 1)[-1]
    current_hierarchy = current_title
    current_start = 1
    current_lines: list[str] = []
    in_code_fence = False

    def flush(end_line: int) -> None:
        text = "\n".join(current_lines).strip()
        if not text:
            return
        chunks.append(
            CodeChunk(
                repository=source_file.repo_id,
                commit_sha=source_file.commit_sha,
                file_path=source_file.file_path,
                language=source_file.language,
                symbol=current_title,
                symbol_type="section",
                heading_hierarchy=current_hierarchy,
                start_line=current_start,
                end_line=end_line,
                content="\n".join(current_lines),
            )
        )

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_fence = not in_code_fence

        match = None if in_code_fence else _HEADING_RE.match(line)
        if match:
            if current_lines:
                flush(idx - 1)
                current_lines = []

            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))

            current_title = title
            current_hierarchy = " > ".join(h[1] for h in heading_stack)
            current_start = idx
            current_lines.append(line)
        else:
            current_lines.append(line)

    if current_lines:
        flush(len(lines))

    return chunks
