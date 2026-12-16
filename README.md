# CodeLens AI

A general-purpose agentic AI assistant for understanding, searching, and reasoning over **any public GitHub repository**, with source-grounded answers, exact line numbers, code snippets, and commit-pinned GitHub links.

## Architecture

1. **Ingestion (`app/ingestion/`):** Validates GitHub URLs, shallow-clones via GitPython, records the exact `commit_sha`, and filters out binaries, secrets (`.env`), and build/venv directories.
2. **Parsing & Code-Aware Chunking (`app/parsing/`, `app/chunking/`):** Uses Python `ast` for classes, methods, functions, imports, and docstrings, plus a heading-hierarchy Markdown parser with exact line ranges.
3. **Hybrid Retrieval (`app/embeddings/`, `app/retrieval/`):** Local `BAAI/bge-small-en-v1.5` embeddings in **FAISS** combined with code-aware **BM25** via **Reciprocal Rank Fusion (RRF)**.
4. **Source-Grounded Q&A (`app/services/`, `app/agents/`):** Configurable free-tier **Gemini** (`gemini-2.5-flash`) or **Groq** LLM with Pydantic structured output and disk-verified line citations.
5. **Backend & Interactive UI (`app/api/`, `frontend/`):** FastAPI REST API + Streamlit chat application.

## Quick Start

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Add your free **Gemini API key** (`GEMINI_API_KEY`) or **Groq API key** (`GROQ_API_KEY` + `LLM_PROVIDER=groq`) to `.env`.

### 2. Run the FastAPI Backend (Terminal 1)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload
```

### 3. Run the Streamlit App (Terminal 2)
```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

Open the Streamlit URL in your browser, paste **any public GitHub repository URL**, click **Ingest & Index Repository**, and start asking questions!

### 4. Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
