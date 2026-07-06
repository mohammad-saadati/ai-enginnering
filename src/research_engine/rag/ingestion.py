"""Document ingestion with semantic chunking."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from research_engine.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Semantic boundaries: split on headings, paragraphs, then sentences
SEMANTIC_SEPARATORS = [
    "\n## ",
    "\n### ",
    "\n#### ",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


def _file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]


def load_document(path: Path) -> list[Document]:
    """Load a single PDF or Markdown file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix in {".md", ".markdown"}:
        loader = UnstructuredMarkdownLoader(str(path))
    else:
        logger.warning("Unsupported file type: %s", path)
        return []

    docs = loader.load()
    for doc in docs:
        doc.metadata["source_file"] = path.name
        doc.metadata["file_hash"] = _file_hash(path)
    return docs


def semantic_chunk(
    documents: list[Document],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Document]:
    """Chunk documents using semantic-aware separators (headings → paragraphs → sentences)."""
    splitter = RecursiveCharacterTextSplitter(
        separators=SEMANTIC_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(documents)


def ingest_directory(
    directory: Path | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    """Load and chunk all supported documents from a directory."""
    settings = settings or get_settings()
    directory = directory or settings.documents_dir

    if not directory.exists():
        logger.info("Documents directory does not exist: %s", directory)
        return []

    all_chunks: list[Document] = []
    supported = {".pdf", ".md", ".markdown"}

    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in supported:
            continue
        try:
            docs = load_document(path)
            chunks = semantic_chunk(docs)
            all_chunks.extend(chunks)
            logger.info("Ingested %s → %d chunks", path.name, len(chunks))
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", path, exc)

    return all_chunks


def extract_headings(text: str) -> list[str]:
    """Extract markdown headings for metadata enrichment."""
    return re.findall(r"^#{1,4}\s+(.+)$", text, re.MULTILINE)
