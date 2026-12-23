"""Creates the Gemini embedding model used for both chunks and questions."""

from __future__ import annotations

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import Settings, get_settings


def get_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    """Build the embedding model. Raises RuntimeError if the API key is missing."""
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.require_api_key(),
    )


if __name__ == "__main__":
    # Test:  python -m src.embeddings
    cfg = get_settings()
    vector = get_embeddings(cfg).embed_query("What is machine learning?")
    print(f"Model: {cfg.embedding_model}")
    print(f"Vector length: {len(vector)}")
    print(f"First 5 numbers: {[round(x, 4) for x in vector[:5]]}")