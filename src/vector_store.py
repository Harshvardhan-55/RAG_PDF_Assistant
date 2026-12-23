"""ChromaDB wrapper: add, deduplicate, list, delete and search PDF chunks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.pdf_processor import ProcessedPDF

logger = logging.getLogger(__name__)


class DuplicateDocumentError(Exception):
    """Raised when a PDF (or a file with the same name) is already indexed."""


class VectorStoreManager:
    """Persistent vector store for PDF chunks."""

    BATCH_SIZE = 50  # embed/store in small batches to respect API rate limits

    def __init__(self, embeddings: Embeddings, persist_dir: Path, collection_name: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
            # Cosine distance: similarity = 1 - distance (used by the retriever)
            collection_metadata={"hnsw:space": "cosine"},
        )

    # ---------- checks ----------
    def _exists(self, where: dict[str, Any]) -> bool:
        return len(self._store.get(where=where, limit=1)["ids"]) > 0

    def hash_exists(self, file_hash: str) -> bool:
        """True if a file with identical content is already indexed."""
        return self._exists({"file_hash": file_hash})

    def filename_exists(self, filename: str) -> bool:
        return self._exists({"source": filename})

    # ---------- write ----------
    def add_pdf(self, pdf: ProcessedPDF) -> int:
        """Embed and store all chunks of a PDF. Returns the number of chunks stored."""
        if self.hash_exists(pdf.file_hash):
            raise DuplicateDocumentError(f"'{pdf.filename}' is already indexed.")
        if self.filename_exists(pdf.filename):
            raise DuplicateDocumentError(
                f"A different file named '{pdf.filename}' is already indexed. "
                "Rename the new file or delete the old one first."
            )

        try:
            for start in range(0, len(pdf.chunks), self.BATCH_SIZE):
                batch = pdf.chunks[start : start + self.BATCH_SIZE]
                self._store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
        except Exception:
            # Roll back partial inserts so a retry is not blocked as a "duplicate"
            logger.exception("Indexing failed for %s; rolling back", pdf.filename)
            self.delete_document(pdf.file_hash)
            raise

        logger.info("Indexed %s (%d chunks)", pdf.filename, len(pdf.chunks))
        return len(pdf.chunks)

    def delete_document(self, file_hash: str) -> int:
        """Delete every chunk of a document. Returns how many were removed."""
        ids = self._store.get(where={"file_hash": file_hash})["ids"]
        if ids:
            self._store.delete(ids=ids)
        return len(ids)

    # ---------- read ----------
    def list_documents(self) -> list[dict[str, Any]]:
        """Summarise indexed documents: filename, hash, chunk count, page count."""
        metadatas = self._store.get(include=["metadatas"])["metadatas"] or []
        docs: dict[str, dict[str, Any]] = {}
        for meta in metadatas:
            entry = docs.setdefault(
                meta["file_hash"],
                {"file_hash": meta["file_hash"], "filename": meta["source"], "chunks": 0, "pages": set()},
            )
            entry["chunks"] += 1
            entry["pages"].add(meta["page"])
        result = [{**d, "pages": len(d["pages"])} for d in docs.values()]
        return sorted(result, key=lambda d: d["filename"].lower())

    def count(self) -> int:
        """Total number of chunks stored."""
        return len(self._store.get(include=[])["ids"])

    def search(
        self, query: str, k: int, filenames: list[str] | None = None
    ) -> list[tuple[Document, float]]:
        """Similarity search. Returns (chunk, cosine distance); lower = more similar.

        If `filenames` is given, only those documents are searched.
        """
        metadata_filter = {"source": {"$in": filenames}} if filenames else None
        return self._store.similarity_search_with_score(query, k=k, filter=metadata_filter)


if __name__ == "__main__":
    # Test:  python -m src.vector_store sample.pdf
    import sys

    from config import get_settings
    from src.embeddings import get_embeddings
    from src.pdf_processor import PDFProcessor
    from src.utils import setup_logging

    setup_logging()
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.vector_store path/to/file.pdf")

    cfg = get_settings()
    store = VectorStoreManager(get_embeddings(cfg), cfg.chroma_dir, cfg.collection_name)
    path = Path(sys.argv[1])
    pdf = PDFProcessor(cfg.chunk_size, cfg.chunk_overlap, cfg.max_file_size_mb).process(
        path.read_bytes(), path.name
    )
    try:
        print("Indexed chunks:", store.add_pdf(pdf))
    except DuplicateDocumentError as err:
        print("Skipped:", err)

    print("Documents:", store.list_documents())
    print("Total chunks:", store.count())
    for doc, dist in store.search("What is this document about?", k=2):
        print(f"\n[{doc.metadata['source']} | page {doc.metadata['page']}] distance={dist:.3f}")
        print(doc.page_content[:200])