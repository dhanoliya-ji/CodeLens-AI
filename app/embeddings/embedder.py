"""HuggingFace embedding model loader with automatic GPU/CPU detection."""

import torch
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_logger

logger = get_logger(__name__)


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' when an NVIDIA GPU is available, else 'cpu'."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def create_embeddings(
    model_name: str = "BAAI/bge-small-en-v1.5",
    device: str = "auto",
) -> HuggingFaceEmbeddings:
    """Create a normalized HuggingFaceEmbeddings instance for code and technical text."""
    resolved = resolve_device(device)
    logger.info("Loading embedding model %s on device=%s", model_name, resolved)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": resolved},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 128},
    )
