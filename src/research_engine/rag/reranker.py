"""Re-ranking retrieved documents with Cohere or BGE cross-encoder."""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.documents import Document

from research_engine.config import Settings, get_settings

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]: ...


class CohereReranker:
    """Cohere rerank API for maximum context relevance."""

    def __init__(self, api_key: str, model: str = "rerank-english-v3.0"):
        import cohere

        self._client = cohere.Client(api_key)
        self._model = model

    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]:
        if not documents:
            return []

        texts = [doc.page_content for doc in documents]
        response = self._client.rerank(
            model=self._model,
            query=query,
            documents=texts,
            top_n=min(top_n, len(documents)),
        )

        reranked: list[Document] = []
        for item in response.results:
            doc = documents[item.index]
            doc.metadata["rerank_score"] = item.relevance_score
            reranked.append(doc)
        return reranked


class BGEReranker:
    """Local BGE cross-encoder fallback (no API key required)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]:
        if not documents:
            return []

        pairs = [[query, doc.page_content] for doc in documents]
        scores = self._model.predict(pairs)

        scored = sorted(zip(scores, documents, strict=True), key=lambda x: x[0], reverse=True)
        reranked: list[Document] = []
        for score, doc in scored[:top_n]:
            doc.metadata["rerank_score"] = float(score)
            reranked.append(doc)
        return reranked


def get_reranker(settings: Settings | None = None) -> Reranker:
    settings = settings or get_settings()

    if settings.reranker_provider == "cohere" and settings.cohere_api_key:
        return CohereReranker(settings.cohere_api_key)

    logger.info("Using BGE cross-encoder reranker (local)")
    return BGEReranker()


def retrieve_and_rerank(
    query: str,
    *,
    retrieve_k: int = 15,
    top_n: int = 5,
    settings: Settings | None = None,
) -> list[Document]:
    """Full RAG retrieval pipeline: similarity search → re-rank."""
    from research_engine.rag.retriever import retrieve

    settings = settings or get_settings()
    candidates = retrieve(query, k=retrieve_k, settings=settings)

    if not candidates:
        return []

    reranker = get_reranker(settings)
    return reranker.rerank(query, candidates, top_n)
