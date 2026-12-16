"""Hybrid retriever merging semantic (FAISS) and lexical (BM25) results via RRF."""

from langchain_core.documents import Document

from app.embeddings.vector_store import FaissVectorStore
from app.retrieval.bm25_retriever import BM25Index


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k_rrf: int = 60,
    top_k: int = 8,
) -> list[Document]:
    """Fuse multiple ranked Document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    doc_by_id: dict[str, Document] = {}

    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list, start=1):
            doc_id = str(doc.metadata.get("chunk_id", hash(doc.page_content)))
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
            doc_by_id[doc_id] = doc

    sorted_ids = sorted(scores.keys(), key=lambda did: scores[did], reverse=True)
    return [doc_by_id[did] for did in sorted_ids[:top_k]]


class HybridRetriever:
    """Combines FAISS semantic search and BM25 keyword search."""

    def __init__(self, vector_store: FaissVectorStore, bm25_index: BM25Index) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        language: str | None = None,
    ) -> list[Document]:
        """Retrieve top_k documents using RRF over semantic + BM25 rankings."""
        filter_dict = {"language": language} if language else None
        fetch_k = max(top_k * 2, 12)

        semantic_hits = [
            doc for doc, _score in self.vector_store.search(query, k=fetch_k, filter_dict=filter_dict)
        ]
        keyword_hits = [
            doc for doc, _score in self.bm25_index.search(query, k=fetch_k, language=language)
        ]

        return reciprocal_rank_fusion([semantic_hits, keyword_hits], top_k=top_k)
