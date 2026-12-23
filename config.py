"""Central configuration. All settings come from environment variables (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load variables from .env into os.environ (does nothing if the file is absent)
load_dotenv(BASE_DIR / ".env")


def _get_int(name: str, default: int) -> int:
    """Read an integer env var; fall back to default if missing or invalid."""
    raw = os.getenv(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    google_api_key: str
    gemini_model: str
    embedding_model: str
    chroma_dir: Path
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_file_size_mb: int

    def validate(self) -> None:
        """Raise ValueError if settings are inconsistent."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1.")

    def require_api_key(self) -> str:
        """Return the API key or raise a clear error if it is missing."""
        if not self.google_api_key or self.google_api_key == "your_google_api_key":
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.google_api_key


def get_settings() -> Settings:
    """Build a Settings object from the current environment."""
    settings = Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"),
        chroma_dir=BASE_DIR / "data" / "chroma_db",
        collection_name="pdf_documents",
        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 200),
        top_k=_get_int("TOP_K", 4),
        max_file_size_mb=_get_int("MAX_FILE_SIZE_MB", 20),
    )
    settings.validate()
    return settings