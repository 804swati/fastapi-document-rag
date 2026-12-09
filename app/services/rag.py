"""Custom conversational RAG pipeline (no RetrievalQAChain / no framework chains).

One chat turn goes through these steps:

1. Load the conversation history and any half-filled booking from Redis.
2. Ask the LLM whether the user wants to book an interview (and extract details).
3. Booking path: validate -> ask for what is missing -> save to SQL when complete.
4. Question path: rewrite the question to be standalone (multi-turn), embed it,
   search Qdrant, build a grounded prompt, and ask the LLM to answer.
5. Save both messages to Redis memory.
"""

from datetime import date

from sqlalchemy.orm import Session

from app.schemas import BookingOut, ChatResponse, Source
from app.services.booking import (
    advance_booking,
    ask_for_missing,
    extract_booking_info,
    save_booking,
)
from app.services.embeddings import Embedder
from app.services.llm import LLM
from app.services.memory import ChatMemory, Message
from app.services.vector_store import QdrantVectorStore, SearchHit

_ANSWER_SYSTEM = """You are a helpful assistant that answers questions using ONLY the
provided context from the user's documents. If the context does not contain the answer,
say you could not find it in the documents. Be concise. Use the conversation history to
understand follow-up questions."""

_REWRITE_SYSTEM = """Rewrite the user's latest question so it is fully self-contained,
using the conversation history to resolve words like "it", "that" or "they".
Output only the rewritten question. If it is already self-contained, repeat it unchanged."""

_SNIPPET_CHARS = 200


class RagService:
    """Coordinates memory, retrieval, generation and bookings for the chat API."""

    def __init__(
        self,
        llm: LLM,
        embedder: Embedder,
        store: QdrantVectorStore,
        memory: ChatMemory,
        top_k: int,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._store = store
        self._memory = memory
        self._top_k = top_k

    def chat(
        self,
        db: Session,
        session_id: str,
        message: str,
        document_id: str | None = None,
        today: date | None = None,
    ) -> ChatResponse:
        """Handle one user message and return the assistant's reply."""
        today = today or date.today()
        history = self._memory.history(session_id)
        draft = self._memory.get_booking_draft(session_id)  # None = no booking in progress

        extraction = extract_booking_info(self._llm, message, history, draft, today)

        if extraction.intent == "book":
            response = self._handle_booking(db, session_id, draft or {}, extraction.fields, today)
        else:
            response = self._handle_question(session_id, message, history, document_id)

        self._memory.add(session_id, "user", message)
        self._memory.add(session_id, "assistant", response.answer)
        return response

    # -- booking path ------------------------------------------------------

    def _handle_booking(
        self,
        db: Session,
        session_id: str,
        draft: dict[str, str],
        new_fields: dict[str, str],
        today: date,
    ) -> ChatResponse:
        step = advance_booking(draft, new_fields, today)

        if step.details is not None:
            saved = save_booking(db, session_id, step.details)
            self._memory.clear_booking_draft(session_id)
            answer = (
                f"Your interview is booked, {saved.name}! "
                f"{saved.interview_date.isoformat()} at {saved.interview_time.strftime('%H:%M')}. "
                f"A confirmation will go to {saved.email}."
            )
            return ChatResponse(
                session_id=session_id,
                answer=answer,
                kind="booking_confirmed",
                booking=BookingOut(
                    id=saved.id,
                    name=saved.name,
                    email=saved.email,
                    interview_date=saved.interview_date,
                    interview_time=saved.interview_time,
                ),
            )

        self._memory.save_booking_draft(session_id, step.draft)
        return ChatResponse(
            session_id=session_id, answer=ask_for_missing(step), kind="booking_in_progress"
        )

    # -- question path -----------------------------------------------------

    def _handle_question(
        self,
        session_id: str,
        message: str,
        history: list[Message],
        document_id: str | None,
    ) -> ChatResponse:
        standalone = self._standalone_question(message, history)
        query_vector = self._embedder.embed_query(standalone)
        hits = self._store.search(query_vector, self._top_k, document_id)

        if not hits:
            return ChatResponse(
                session_id=session_id,
                answer="I could not find anything relevant. Please upload a document first.",
                kind="answer",
            )

        prompt = self._build_prompt(standalone, hits, history)
        answer = self._llm.generate(prompt, system=_ANSWER_SYSTEM).strip()
        return ChatResponse(
            session_id=session_id,
            answer=answer,
            kind="answer",
            sources=[_to_source(h) for h in hits],
        )

    def _standalone_question(self, message: str, history: list[Message]) -> str:
        """Turn a follow-up like "and its price?" into a full question."""
        if not history:
            return message
        prompt = f"History:\n{_format_history(history)}\n\nLatest question: {message}"
        rewritten = self._llm.generate(prompt, system=_REWRITE_SYSTEM).strip()
        return rewritten or message

    @staticmethod
    def _build_prompt(question: str, hits: list[SearchHit], history: list[Message]) -> str:
        context = "\n\n".join(
            f"[{i}] ({h.filename}, chunk {h.chunk_index})\n{h.text}" for i, h in enumerate(hits, 1)
        )
        return (
            f"Context:\n{context}\n\n"
            f"Conversation so far:\n{_format_history(history) or '(none)'}\n\n"
            f"Question: {question}\nAnswer:"
        )


def _format_history(history: list[Message]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history)


def _to_source(hit: SearchHit) -> Source:
    snippet = hit.text[:_SNIPPET_CHARS] + ("..." if len(hit.text) > _SNIPPET_CHARS else "")
    return Source(
        document_id=hit.document_id,
        filename=hit.filename,
        chunk_index=hit.chunk_index,
        score=round(hit.score, 4),
        snippet=snippet,
    )
