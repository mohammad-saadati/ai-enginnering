"""Tests for RAG ingestion."""

from pathlib import Path

from research_engine.rag.ingestion import ingest_directory, semantic_chunk
from langchain_core.documents import Document


def test_semantic_chunk_splits_documents():
    docs = [Document(page_content="A" * 600 + "\n\n" + "B" * 600, metadata={"source": "test"})]
    chunks = semantic_chunk(docs, chunk_size=512, chunk_overlap=64)
    assert len(chunks) >= 2


def test_ingest_sample_documents():
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "documents"
    chunks = ingest_directory(docs_dir)
    assert len(chunks) > 0
    assert any("RAG" in c.page_content or "LangGraph" in c.page_content for c in chunks)
