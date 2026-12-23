"""Small shared helpers: logging, hashing, and upload validation."""

from __future__ import annotations

import hashlib
import logging

PDF_MAGIC = b"%PDF"  # every valid PDF file starts with these bytes


def setup_logging(level: int = logging.INFO) -> None:
    """Configure application-wide logging once."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def compute_file_hash(data: bytes) -> str:
    """Return the SHA-256 hex digest of the file contents (used for dedupe)."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_upload(filename: str, data: bytes, max_size_mb: int) -> None:
    """Validate an uploaded file. Raises ValueError with a user-friendly message."""
    if not filename.lower().endswith(".pdf"):
        raise ValueError(f"'{filename}' is not a PDF file.")
    if len(data) == 0:
        raise ValueError(f"'{filename}' is empty.")
    if len(data) > max_size_mb * 1024 * 1024:
        raise ValueError(f"'{filename}' exceeds the {max_size_mb} MB size limit.")
    if not data.startswith(PDF_MAGIC):
        raise ValueError(f"'{filename}' does not look like a valid PDF.")