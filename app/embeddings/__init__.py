"""Embeddings and FAISS vector store package."""

from app.embeddings.embedder import create_embeddings, resolve_device
from app.embeddings.vector_store import FaissVectorStore

__all__ = ["FaissVectorStore", "create_embeddings", "resolve_device"]
