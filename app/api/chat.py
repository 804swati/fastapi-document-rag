"""API 2: Conversational RAG (with interview booking)."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_container, get_db
from app.container import Container
from app.db.models import Booking
from app.schemas import BookingOut, ChatRequest, ChatResponse

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    container: Annotated[Container, Depends(get_container)],
    db: Annotated[Session, Depends(get_db)],
) -> ChatResponse:
    """Answer a question from the uploaded documents, or help book an interview."""
    return container.rag.chat(db, body.session_id, body.message, body.document_id)


@router.get("/bookings", response_model=list[BookingOut])
def list_bookings(db: Annotated[Session, Depends(get_db)]) -> list[BookingOut]:
    """List stored bookings (handy for checking that bookings were saved)."""
    rows = db.scalars(select(Booking).order_by(Booking.id)).all()
    return [
        BookingOut(
            id=r.id,
            name=r.name,
            email=r.email,
            interview_date=r.interview_date,
            interview_time=r.interview_time,
        )
        for r in rows
    ]
