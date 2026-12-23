"""Streamlit UI for the RAG-Based PDF Assistant."""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime
from typing import Any

import streamlit as st

from config import get_settings
from src.embeddings import get_embeddings
from src.pdf_processor import PDFProcessingError, PDFProcessor
from src.rag_chain import RAGChain, RAGError
from src.retriever import DocumentRetriever
from src.utils import setup_logging
from src.vector_store import DuplicateDocumentError, VectorStoreManager

st.set_page_config(page_title="RAG PDF Assistant", page_icon="📚", layout="wide")
setup_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- setup
@st.cache_resource(show_spinner="Starting up...")
def load_components():
    """Create settings, vector store and RAG chain once per server process."""
    settings = get_settings()
    store = VectorStoreManager(get_embeddings(settings), settings.chroma_dir, settings.collection_name)
    chain = RAGChain(DocumentRetriever(store, settings.top_k), settings)
    return settings, store, chain


def init_state() -> None:
    st.session_state.setdefault("messages", [])        # chat history
    st.session_state.setdefault("uploader_key", 0)     # changing it resets the uploader
    st.session_state.setdefault("ingest_report", [])   # messages shown after processing


# ---------------------------------------------------------------- helpers
def ingest_files(files, store: VectorStoreManager, settings, chunk_size: int, chunk_overlap: int) -> None:
    """Process and index uploaded PDFs; store a report to show after the rerun."""
    processor = PDFProcessor(chunk_size, chunk_overlap, settings.max_file_size_mb)
    report: list[tuple[str, str]] = []

    for f in files:
        with st.spinner(f"Processing {f.name}..."):
            try:
                pdf = processor.process(f.getvalue(), f.name)
                n_chunks = store.add_pdf(pdf)
                report.append(("success", f"{f.name}: indexed {n_chunks} chunks from {pdf.page_count} pages."))
                if pdf.skipped_pages:
                    report.append(("warning", f"{f.name}: no text on pages {pdf.skipped_pages} (skipped)."))
            except DuplicateDocumentError as err:
                report.append(("warning", str(err)))
            except PDFProcessingError as err:
                report.append(("error", str(err)))
            except Exception as err:  # e.g. network or API errors during embedding
                logger.exception("Ingestion failed for %s", f.name)
                report.append(("error", f"{f.name}: unexpected error: {err}"))

    st.session_state.ingest_report = report
    st.session_state.uploader_key += 1  # clear the uploader
    st.rerun()


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Show filenames, pages, similarity scores and text snippets for an answer."""
    if not sources:
        return
    files = sorted({s["source"] for s in sources})
    with st.expander(f"📎 Sources: {len(sources)} passages from {', '.join(files)}"):
        for i, s in enumerate(sources, start=1):
            st.markdown(f"**{i}. {s['source']}** · page {s['page']} · similarity `{s['score']:.2f}`")
            snippet = s["text"][:600] + ("…" if len(s["text"]) > 600 else "")
            st.caption(snippet)


def chat_to_text(messages: list[dict[str, Any]]) -> str:
    """Format the chat history as a downloadable text file."""
    lines = [f"RAG PDF Assistant - chat export ({datetime.now():%Y-%m-%d %H:%M})", "=" * 60, ""]
    for m in messages:
        lines.append(f"{'You' if m['role'] == 'user' else 'Assistant'}: {m['content']}")
        for s in m.get("sources", []):
            lines.append(f"    - {s['source']} (page {s['page']}, similarity {s['score']:.2f})")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main() -> None:
    init_state()

    try:
        settings, store, chain = load_components()
    except (RuntimeError, ValueError) as err:
        st.error(f"Configuration problem: {err}")
        st.stop()

    docs = store.list_documents()

    # ----- sidebar -----
    with st.sidebar:
        st.header("📄 Documents")

        # Result of the last upload
        for level, msg in st.session_state.ingest_report:
            getattr(st, level)(msg)
        st.session_state.ingest_report = []

        uploaded = st.file_uploader(
            f"Upload PDFs (max {settings.max_file_size_mb} MB each)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )

        with st.expander("Processing settings"):
            chunk_size = st.number_input("Chunk size", 200, 4000, settings.chunk_size, step=100)
            chunk_overlap = st.number_input("Chunk overlap", 0, 1000, settings.chunk_overlap, step=50)
            st.caption("Applies to newly processed PDFs only.")

        if st.button("Process documents", type="primary", disabled=not uploaded, use_container_width=True):
            if chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                ingest_files(uploaded, store, settings, int(chunk_size), int(chunk_overlap))

        st.divider()
        st.subheader("Indexed documents")
        if not docs:
            st.info("No documents yet.")
        for doc in docs:
            col_name, col_btn = st.columns([4, 1])
            col_name.markdown(f"**{doc['filename']}**  \n{doc['chunks']} chunks · {doc['pages']} pages")
            if col_btn.button("🗑️", key=f"del_{doc['file_hash']}", help=f"Delete {doc['filename']}"):
                store.delete_document(doc["file_hash"])
                st.rerun()

        st.divider()
        st.subheader("Retrieval settings")
        top_k = st.slider("Top-K passages", 1, 15, settings.top_k)
        min_score = st.slider("Minimum similarity", 0.0, 1.0, 0.0, 0.05,
                              help="Passages scoring below this are ignored.")
        selected = st.multiselect("Search only in", [d["filename"] for d in docs],
                                  placeholder="All documents")

        st.divider()
        st.subheader("Chat")
        if st.button("🧹 Clear chat", use_container_width=True, disabled=not st.session_state.messages):
            st.session_state.messages = []
            st.rerun()
        st.download_button(
            "⬇️ Download chat (.txt)",
            data=chat_to_text(st.session_state.messages),
            file_name=f"chat_{datetime.now():%Y%m%d_%H%M}.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=not st.session_state.messages,
        )

    # ----- main area -----
    st.title("📚 RAG PDF Assistant")
    st.caption("Upload PDFs in the sidebar, then ask questions. Answers come only from your documents.")

    if not docs:
        st.info("👈 Upload and process at least one PDF to start chatting.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            render_sources(m.get("sources", []))

    question = st.chat_input("Ask a question about your PDFs...", disabled=not docs)
    if not question:
        return

    history = list(st.session_state.messages)  # history BEFORE this question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and thinking..."):
                result = chain.ask(
                    question,
                    history=history,
                    top_k=top_k,
                    filenames=selected or None,
                    min_score=min_score,
                )
        except RAGError as err:
            st.session_state.messages.pop()  # remove the unanswered question
            st.error(str(err))
            return

        sources = [asdict(s) for s in result.sources]
        st.markdown(result.answer)
        render_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": result.answer, "sources": sources}
    )


main()