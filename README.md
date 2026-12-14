# CodeLens AI

An agentic AI assistant for understanding, searching, and reasoning over software codebases with source-grounded, line-level citations.

## Architecture

1. **Offline Indexing Pipeline:** GitHub Repo -> Ingestion & Filtering -> Python AST & Markdown Parsing -> Code-Aware Chunking -> Embeddings + BM25 -> FAISS + Metadata Store
2. **Online Query Pipeline:** User Query -> Hybrid Retrieval (FAISS + BM25) -> Reranking -> LLM / LangGraph Agent -> Source-Grounded Answer

## Setup (Milestone 0)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
pytest
```
