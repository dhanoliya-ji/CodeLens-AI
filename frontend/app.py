"""Streamlit interactive UI for CodeLens AI."""

import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("CODELENS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="CodeLens AI", page_icon="🔍", layout="wide")
st.title("CodeLens AI")
st.caption("Ask natural-language questions about any public GitHub repository with line-level citations.")


def _extract_error_detail(resp: requests.Response) -> str:
    """Safely extract an error message from JSON or plain-text HTTP responses."""
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
        return str(data)
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"


def fetch_health() -> dict | None:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def fetch_repositories() -> list[dict]:
    try:
        resp = requests.get(f"{API_BASE_URL}/repositories", timeout=10)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return []


with st.sidebar:
    st.header("1. Index a GitHub Repo")
    repo_url = st.text_input(
        "Public GitHub Repository URL",
        placeholder="https://github.com/fastapi/fastapi",
    )
    branch = st.text_input("Branch (optional)", placeholder="main")

    if st.button("Ingest & Index Repository", type="primary", use_container_width=True):
        if not repo_url.strip():
            st.warning("Please enter a GitHub repository URL.")
        else:
            with st.spinner("Cloning, parsing AST, and building FAISS + BM25 indexes..."):
                try:
                    resp = requests.post(
                        f"{API_BASE_URL}/repositories/index",
                        json={
                            "repo_url": repo_url.strip(),
                            "branch": branch.strip() or None,
                        },
                        timeout=600,
                    )
                    if resp.ok:
                        meta = resp.json()
                        st.success(
                            f"Indexed **{meta['repo_id']}** ({meta['file_count']} files @ `{meta['commit_sha'][:8]}`)"
                        )
                        st.session_state["selected_repo"] = meta["repo_id"]
                    else:
                        st.error(_extract_error_detail(resp))
                except requests.RequestException as exc:
                    st.error(f"Could not reach backend API at {API_BASE_URL}: {exc}")

    st.divider()
    st.header("2. Select Repository")
    repos = fetch_repositories()
    repo_ids = [r["repo_id"] for r in repos]

    if repo_ids:
        default_idx = 0
        if st.session_state.get("selected_repo") in repo_ids:
            default_idx = repo_ids.index(st.session_state["selected_repo"])
        selected_repo = st.selectbox("Indexed Repositories", repo_ids, index=default_idx)
        selected_meta = next(r for r in repos if r["repo_id"] == selected_repo)
        st.caption(
            f"Branch: `{selected_meta['branch']}` | "
            f"Commit: `{selected_meta['commit_sha'][:8]}` | "
            f"Files: `{selected_meta['file_count']}`"
        )
    else:
        selected_repo = None
        st.info("No repositories indexed yet. Paste a GitHub URL above to begin.")

    language_filter = st.selectbox("Language Filter (optional)", ["All", "python", "markdown"])
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=3, max_value=15, value=8)

    st.divider()
    st.header("3. Free LLM API Key")
    health = fetch_health()
    if health:
        if health.get("llm_configured"):
            st.success(f"Backend: Online | `{health['llm_provider']}/{health['llm_model']}` (Key loaded from `.env`)")
        else:
            st.warning("No API key found in `.env`. Paste a free Gemini or Groq key below to chat:")
        provider_choice = st.selectbox(
            "Provider Override (optional)",
            ["Use .env default", "gemini", "groq"],
        )
        api_key_input = st.text_input(
            "API Key Override (optional)",
            type="password",
            placeholder="Paste Gemini or Groq key if not in .env",
        )
    else:
        provider_choice = "Use .env default"
        api_key_input = ""
        st.error(f"Backend offline at `{API_BASE_URL}`. Start FastAPI with `uvicorn app.api.main:app --reload`.")


if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            for src in msg["sources"]:
                label = f"{src['file_path']} (lines {src['start_line']}-{src['end_line']})"
                with st.expander(label):
                    st.markdown(f"**Why:** {src['reason']}")
                    st.markdown(f"[View on GitHub (pinned commit)]({src['github_url']})")
                    st.code(src["snippet"])

question = st.chat_input(
    "Ask anything about the selected repository..." if selected_repo else "Index a repository in the sidebar first..."
)

if question:
    if not selected_repo:
        st.warning("Please index and select a repository first.")
    else:
        with st.chat_message("user"):
            st.markdown(question)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"]
        ]

        payload: dict[str, object] = {
            "repo_id": selected_repo,
            "question": question,
            "history": history,
            "top_k": top_k,
            "language": None if language_filter == "All" else language_filter,
        }
        if provider_choice != "Use .env default":
            payload["llm_provider"] = provider_choice
        if api_key_input.strip():
            payload["api_key"] = api_key_input.strip()

        with st.chat_message("assistant"):
            with st.spinner("Searching codebase and generating grounded answer..."):
                try:
                    resp = requests.post(
                        f"{API_BASE_URL}/chat",
                        json=payload,
                        timeout=120,
                    )
                    if resp.ok:
                        data = resp.json()
                        badge = f"**Confidence:** `{data['confidence']}` | **Commit:** `{data['commit_sha'][:8]}`"
                        if data.get("insufficient_evidence"):
                            badge += " | ⚠️ *Insufficient evidence in retrieved context*"
                        full_answer = f"{data['answer']}\n\n---\n{badge}"
                        st.markdown(full_answer)

                        for src in data.get("sources", []):
                            label = f"{src['file_path']} (lines {src['start_line']}-{src['end_line']})"
                            with st.expander(label):
                                st.markdown(f"**Why:** {src['reason']}")
                                st.markdown(f"[View on GitHub (pinned commit)]({src['github_url']})")
                                st.code(src["snippet"])

                        st.session_state["messages"].append({"role": "user", "content": question})
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": full_answer,
                                "sources": data.get("sources", []),
                            }
                        )
                    else:
                        st.error(f"Error: {_extract_error_detail(resp)}")
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")
