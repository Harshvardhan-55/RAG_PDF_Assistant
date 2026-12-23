"""Retrieval layer: Top-K search, similarity scores, per-document filtering."""

from __future__ import annotations

from dataclasses import dataclass

from src.vector_store import VectorStoreManager


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved passage with everything needed for citation."""

    text: str
    source: str      # PDF filename
    page: int        # 1-based page number
    score: float     # similarity in [0, 1]; higher = more relevant
    chunk_id: str


class DocumentRetriever:
    """Finds the chunks most relevant to a question."""

    def __init__(self, store: VectorStoreManager, default_top_k: int = 4) -> None:
        self._store = store
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filenames: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` chunks, best first, dropping any below `min_score`."""
        results = self._store.search(query, k=top_k or self.default_top_k, filenames=filenames)

        chunks: list[RetrievedChunk] = []
        for doc, distance in results:
            score = max(0.0, min(1.0, 1.0 - float(distance)))  # cosine distance -> similarity
            if score < min_score:
                continue
            chunks.append(
                RetrievedChunk(
                    text=doc.page_content,
                    source=str(doc.metadata.get("source", "unknown")),
                    page=int(doc.metadata.get("page", 0)),
                    score=score,
                    chunk_id=str(doc.metadata.get("chunk_id", "")),
                )
            )
        return chunks


if __name__ == "__main__":
    # Test:  python -m src.retriever "your question"   (index a PDF first)
    import sys

    from config import get_settings
    from src.embeddings import get_embeddings

    if len(sys.argv) < 2:
        sys.exit('Usage: python -m src.retriever "your question"')

    cfg = get_settings()
    store = VectorStoreManager(get_embeddings(cfg), cfg.chroma_dir, cfg.collection_name)
    for c in DocumentRetriever(store, cfg.top_k).retrieve(" ".join(sys.argv[1:])):
        print(f"\n{c.source} | page {c.page} | similarity {c.score:.2f}\n{c.text[:200]}")