"""Code-aware chunker that preserves AST/Markdown structure and exact line numbers."""

from app.ingestion.schemas import SourceFile
from app.parsing import CodeChunk, parse_markdown_file, parse_python_file


class CodeAwareChunker:
    """Transforms SourceFiles into bounded CodeChunks without fabricating line numbers."""

    def __init__(self, max_chunk_chars: int = 2400, overlap_lines: int = 5) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.overlap_lines = overlap_lines

    def chunk_file(self, source_file: SourceFile) -> list[CodeChunk]:
        """Parse and chunk a single SourceFile according to its language."""
        if source_file.language == "python":
            raw_chunks = parse_python_file(source_file)
        elif source_file.language == "markdown":
            raw_chunks = parse_markdown_file(source_file)
        else:
            lines = source_file.content.splitlines()
            if not lines:
                return []
            raw_chunks = [
                CodeChunk(
                    repository=source_file.repo_id,
                    commit_sha=source_file.commit_sha,
                    file_path=source_file.file_path,
                    language=source_file.language,
                    symbol=source_file.file_path.rsplit("/", 1)[-1],
                    symbol_type="text",
                    start_line=1,
                    end_line=len(lines),
                    content=source_file.content,
                )
            ]

        final_chunks: list[CodeChunk] = []
        for chunk in raw_chunks:
            if len(chunk.content) <= self.max_chunk_chars:
                final_chunks.append(chunk)
            else:
                final_chunks.extend(self._split_by_lines(chunk))
        return final_chunks

    def chunk_files(self, source_files: list[SourceFile]) -> list[CodeChunk]:
        """Chunk a list of SourceFiles into CodeChunks."""
        all_chunks: list[CodeChunk] = []
        for source_file in source_files:
            all_chunks.extend(self.chunk_file(source_file))
        return all_chunks

    def _split_by_lines(self, chunk: CodeChunk) -> list[CodeChunk]:
        """Split an oversized chunk along line boundaries while keeping exact line numbers."""
        lines = chunk.content.splitlines()
        if not lines:
            return []

        sub_chunks: list[CodeChunk] = []
        idx = 0
        total = len(lines)

        while idx < total:
            char_count = 0
            end_idx = idx
            while end_idx < total:
                line_len = len(lines[end_idx]) + 1
                if end_idx > idx and char_count + line_len > self.max_chunk_chars:
                    break
                char_count += line_len
                end_idx += 1

            sub_start_line = chunk.start_line + idx
            sub_end_line = chunk.start_line + end_idx - 1
            sub_chunks.append(
                chunk.model_copy(
                    update={
                        "start_line": sub_start_line,
                        "end_line": sub_end_line,
                        "content": "\n".join(lines[idx:end_idx]),
                    }
                )
            )

            if end_idx >= total:
                break
            idx = max(idx + 1, end_idx - self.overlap_lines)

        return sub_chunks
