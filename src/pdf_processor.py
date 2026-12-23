"""PDF ingestion: validate, extract text page by page, and split into chunks."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.utils import compute_file_hash, validate_pdf_upload

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no usable text."""


@dataclass
class ProcessedPDF:
    """Result of processing one PDF."""

    filename: str
    file_hash: str
    page_count: int
    chunks: list[Document]
    skipped_pages: list[int] = field(default_factory=list)  # pages with no text


class PDFProcessor:
    """Turns PDF bytes into metadata-rich text chunks."""

    def __init__(self, chunk_size: int, chunk_overlap: int, max_size_mb: int) -> None:
        self.max_size_mb = max_size_mb
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Try to split on paragraphs first, then lines, then words
            separators=["\n\n", "\n", " ", ""],
        )

    def extract_pages(
        self, data: bytes, filename: str, file_hash: str
    ) -> tuple[list[Document], int, list[int]]:
        """Extract one Document per page that contains text.

        Returns (page_documents, total_page_count, skipped_page_numbers).
        """
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                # Many "encrypted" PDFs just use an empty password
                if not reader.decrypt(""):
                    raise PDFProcessingError(f"'{filename}' is password-protected.")
            total_pages = len(reader.pages)
        except PDFProcessingError:
            raise
        except Exception as exc:  # pypdf can raise many error types on bad files
            logger.exception("Failed to open %s", filename)
            raise PDFProcessingError(f"Could not read '{filename}': {exc}") from exc

        pages: list[Document] = []
        skipped: list[int] = []

        for page_number, page in enumerate(reader.pages, start=1):  # 1-based for humans
            try:
                text = (page.extract_text() or "").strip()
            except Exception:
                logger.warning("Could not extract page %d of %s", page_number, filename)
                text = ""

            if not text:
                skipped.append(page_number)
                continue

            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_number,
                        "file_hash": file_hash,
                    },
                )
            )

        if not pages:
            raise PDFProcessingError(
                f"No extractable text in '{filename}'. It may be a scanned/image-only PDF."
            )
        return pages, total_pages, skipped

    def split_pages(self, pages: list[Document], file_hash: str) -> list[Document]:
        """Split page documents into chunks and attach a unique chunk id."""
        chunks = self.splitter.split_documents(pages)  # metadata is copied to each chunk
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index
            # Stable id: same file + same settings => same ids (helps avoid duplicates)
            chunk.metadata["chunk_id"] = f"{file_hash[:16]}-{index}"
        return chunks

    def process(self, data: bytes, filename: str) -> ProcessedPDF:
        """Full pipeline: validate -> extract -> chunk."""
        try:
            validate_pdf_upload(filename, data, self.max_size_mb)
        except ValueError as exc:
            raise PDFProcessingError(str(exc)) from exc

        file_hash = compute_file_hash(data)
        pages, total_pages, skipped = self.extract_pages(data, filename, file_hash)
        chunks = self.split_pages(pages, file_hash)

        logger.info(
            "Processed %s: %d pages, %d chunks, %d skipped",
            filename, total_pages, len(chunks), len(skipped),
        )
        return ProcessedPDF(
            filename=filename,
            file_hash=file_hash,
            page_count=total_pages,
            chunks=chunks,
            skipped_pages=skipped,
        )


if __name__ == "__main__":
    # Quick manual test:  python -m src.pdf_processor path/to/file.pdf
    import sys
    from pathlib import Path

    from config import get_settings
    from src.utils import setup_logging

    setup_logging()
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.pdf_processor path/to/file.pdf")

    settings = get_settings()
    path = Path(sys.argv[1])
    processor = PDFProcessor(settings.chunk_size, settings.chunk_overlap, settings.max_file_size_mb)

    try:
        result = processor.process(path.read_bytes(), path.name)
    except PDFProcessingError as err:
        sys.exit(f"Error: {err}")

    print(f"\nFile: {result.filename}")
    print(f"Hash: {result.file_hash[:16]}...")
    print(f"Pages: {result.page_count} | Chunks: {len(result.chunks)} | Skipped pages: {result.skipped_pages}")
    first = result.chunks[0]
    print(f"\nFirst chunk metadata: {first.metadata}")
    print(f"First chunk text ({len(first.page_content)} chars):\n{first.page_content[:300]}...")