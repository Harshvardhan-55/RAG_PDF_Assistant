"""RAG chain: follow-up rewriting, grounded answering and source collection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from config import Settings
from src.retriever import DocumentRetriever, RetrievedChunk

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."
MAX_HISTORY_MESSAGES = 10  # only the most recent messages are sent to the model

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and the latest user question, rewrite the question "
            "so it can be understood without the chat history. Do NOT answer it. "
            "If it is already standalone, return it unchanged. Return only the question.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful assistant that answers questions about the user's PDF documents.\n"
            "Rules:\n"
            "1. Use ONLY the context below. Do not use outside knowledge.\n"
            f"2. If the context does not contain the answer, reply exactly: {NOT_FOUND_MESSAGE}\n"
            "3. Never guess or invent facts, numbers or quotes.\n"
            "4. Mention the source after each key fact like this: [filename, p.PAGE].\n"
            "5. Be clear and concise.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


class RAGError(Exception):
    """Raised when the LLM call fails (bad key, quota, network, ...)."""


@dataclass
class RAGAnswer:
    """Everything the UI needs to display one answer."""

    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    standalone_question: str = ""


class RAGChain:
    """Retrieve relevant chunks, then ask Gemini to answer from them only."""

    def __init__(self, retriever: DocumentRetriever, settings: Settings) -> None:
        self._retriever = retriever
        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.require_api_key(),
            temperature=0,  # deterministic, fact-focused answers
        )
        self._condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()
        self._answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    @staticmethod
    def _to_messages(history: list[dict[str, Any]]) -> list[BaseMessage]:
        """Convert [{'role','content'}] dicts into LangChain messages (recent ones only)."""
        messages: list[BaseMessage] = []
        for item in history[-MAX_HISTORY_MESSAGES:]:
            cls = HumanMessage if item["role"] == "user" else AIMessage
            messages.append(cls(content=item["content"]))
        return messages

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(f"[Source: {c.source} | Page: {c.page}]\n{c.text}" for c in chunks)

    def ask(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
        top_k: int | None = None,
        filenames: list[str] | None = None,
        min_score: float = 0.0,
    ) -> RAGAnswer:
        """Answer a question using the indexed PDFs."""
        history_msgs = self._to_messages(history or [])
        try:
            # 1) Make follow-up questions searchable on their own
            standalone = question
            if history_msgs:
                standalone = self._condense_chain.invoke(
                    {"history": history_msgs, "question": question}
                ).strip() or question

            # 2) Retrieve
            chunks = self._retriever.retrieve(
                standalone, top_k=top_k, filenames=filenames, min_score=min_score
            )
            if not chunks:
                return RAGAnswer(NOT_FOUND_MESSAGE, [], standalone)

            # 3) Generate a grounded answer
            answer = self._answer_chain.invoke(
                {
                    "context": self._format_context(chunks),
                    "history": history_msgs,
                    "question": question,
                }
            ).strip()
            return RAGAnswer(answer or NOT_FOUND_MESSAGE, chunks, standalone)

        except Exception as exc:
            logger.exception("RAG chain failed")
            raise RAGError(_friendly_error(exc)) from exc


def _friendly_error(exc: Exception) -> str:
    """Translate common API failures into readable messages."""
    text = str(exc).lower()
    if "429" in text or "quota" in text or "rate" in text:
        return "Gemini rate limit or quota reached. Wait a minute and try again."
    if "api key" in text or "api_key" in text or "permission" in text or "401" in text or "403" in text:
        return "Gemini rejected the API key. Check GOOGLE_API_KEY in your .env file."
    if "404" in text or "not found" in text:
        return "Gemini model not found. Check GEMINI_MODEL in your .env file."
    return f"Something went wrong while generating the answer: {exc}"


if __name__ == "__main__":
    # Test:  python -m src.rag_chain "your question"   (index a PDF first)
    import sys

    from config import get_settings
    from src.embeddings import get_embeddings
    from src.vector_store import VectorStoreManager

    if len(sys.argv) < 2:
        sys.exit('Usage: python -m src.rag_chain "your question"')

    cfg = get_settings()
    store = VectorStoreManager(get_embeddings(cfg), cfg.chroma_dir, cfg.collection_name)
    chain = RAGChain(DocumentRetriever(store, cfg.top_k), cfg)
    result = chain.ask(" ".join(sys.argv[1:]))
    print("\nANSWER:\n", result.answer)
    print("\nSOURCES:")
    for s in result.sources:
        print(f" - {s.source}, page {s.page}, similarity {s.score:.2f}")