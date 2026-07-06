"""ChromaDB vector store and retrieval."""

from __future__ import annotations

import logging
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from research_engine.config import Settings, get_settings
from research_engine.rag.ingestion import ingest_directory

logger = logging.getLogger(__name__)


@lru_cache
def get_embeddings(settings: Settings | None = None) -> HuggingFaceEmbeddings:
    settings = settings or get_settings()
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def get_vector_store(
    settings: Settings | None = None,
    *,
    collection_name: str = "research_docs",
) -> Chroma:
    """Get or create a persistent ChromaDB vector store."""
    settings = settings or get_settings()
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(settings.chroma_persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )

    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=get_embeddings(settings),
    )


def index_documents(
    settings: Settings | None = None,
    *,
    force_reindex: bool = False,
) -> int:
    """Ingest local documents and index into ChromaDB. Returns chunk count."""
    settings = settings or get_settings()
    chunks = ingest_directory(settings=settings)

    if not chunks:
        logger.warning("No documents to index")
        return 0

    store = get_vector_store(settings)

    if force_reindex:
        try:
            store.delete_collection()
        except Exception:
            pass
        store = get_vector_store(settings)

    store.add_documents(chunks)
    logger.info("Indexed %d chunks into ChromaDB", len(chunks))
    return len(chunks)


def retrieve(
    query: str,
    *,
    k: int = 10,
    settings: Settings | None = None,
) -> list[Document]:
    """Retrieve top-k document chunks by similarity."""
    settings = settings or get_settings()
    store = get_vector_store(settings)

    try:
        return store.similarity_search(query, k=k)
    except Exception as exc:
        logger.warning("Retrieval failed (empty index?): %s", exc)
        return []
