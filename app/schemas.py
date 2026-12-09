"""Pydantic request / response models for the REST API."""

from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel, EmailStr, Field

from app.services.chunking import ChunkingStrategy


class IngestResponse(BaseModel):
    """Result of a successful document upload."""

    document_id: str
    filename: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int
    char_count: int
    created_at: datetime


class ChatRequest(BaseModel):
    """One user message in a conversation."""

    session_id: str = Field(min_length=1, max_length=128, description="Conversation id")
    message: str = Field(min_length=1, max_length=4000)
    document_id: str | None = Field(
        default=None, description="Optional: restrict retrieval to one document"
    )


class Source(BaseModel):
    """A chunk that was used to answer the question."""

    document_id: str
    filename: str
    chunk_index: int
    score: float
    snippet: str


class BookingOut(BaseModel):
    """A stored interview booking."""

    id: int
    name: str
    email: EmailStr
    interview_date: date
    interview_time: time


class ChatResponse(BaseModel):
    """The assistant's reply."""

    session_id: str
    answer: str
    kind: Literal["answer", "booking_in_progress", "booking_confirmed"]
    sources: list[Source] = Field(default_factory=list)
    booking: BookingOut | None = None
