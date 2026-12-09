"""Interview booking: LLM extracts the details, plain code validates and stores them.

The LLM is only trusted to *read* the user's message (name, email, date, time).
Validation (is the email valid? is the date in the future?) is done in normal
Python, because model output must never be stored without checking.
"""

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel, EmailStr, ValidationError
from sqlalchemy.orm import Session

from app.db.models import Booking
from app.services.llm import LLM
from app.services.memory import Message

BOOKING_FIELDS: tuple[str, ...] = ("name", "email", "date", "time")

_EXTRACTION_SYSTEM = """You read a chat with a user and output JSON only.
Decide the user's intent for their LATEST message and extract interview-booking details.

Return exactly this JSON object:
{"intent": "book" | "question",
 "name": string or null,
 "email": string or null,
 "date": "YYYY-MM-DD" or null,
 "time": "HH:MM" (24-hour) or null}

Rules:
- intent is "book" if the user wants to book/schedule an interview, OR they are
  supplying details (name, email, date, time) for a booking that is already in progress.
  Otherwise "question".
- Only fill a field if the user clearly stated it. Never invent values; use null.
- Resolve relative dates such as "tomorrow" or "next Monday" using today's date.
- Keep values already collected in the draft unless the user corrects them."""


class BookingDetails(BaseModel):
    """A fully validated booking."""

    name: str
    email: EmailStr
    interview_date: date
    interview_time: time


@dataclass(frozen=True)
class Extraction:
    """What the LLM understood from the latest message."""

    intent: Literal["book", "question"]
    fields: dict[str, str]


@dataclass(frozen=True)
class BookingStep:
    """Outcome of processing one booking message."""

    draft: dict[str, str]
    missing: list[str]
    problems: list[str]
    details: BookingDetails | None


def extract_booking_info(
    llm: LLM, message: str, history: list[Message], draft: dict[str, str] | None, today: date
) -> Extraction:
    """Ask the LLM for the user's intent and any booking fields in ``message``.

    ``draft`` is ``None`` when no booking is in progress.
    """
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = (
        f"Today's date: {today.isoformat()}\n"
        f"Booking in progress: {'yes' if draft is not None else 'no'}\n"
        f"Booking draft so far: {json.dumps(draft or {})}\n"
        f"Recent conversation:\n{transcript or '(none)'}\n"
        f"Latest user message: {message}"
    )
    raw = llm.generate(prompt, system=_EXTRACTION_SYSTEM, json_mode=True)
    data = _parse_json(raw)
    if data is None:
        return Extraction(intent="question", fields={})

    intent: Literal["book", "question"] = "book" if data.get("intent") == "book" else "question"
    fields = {
        key: str(data[key]).strip()
        for key in BOOKING_FIELDS
        if data.get(key) not in (None, "", "null")
    }
    return Extraction(intent=intent, fields=fields)


def advance_booking(
    draft: dict[str, str], new_fields: dict[str, str], today: date
) -> BookingStep:
    """Merge new fields into the draft, validate, and report what is still needed."""
    merged = {**draft, **new_fields}
    problems: list[str] = []

    email = merged.get("email")
    if email and not _valid_email(email):
        problems.append(f"'{email}' does not look like a valid email address.")
        merged.pop("email")

    parsed_date = _parse_date(merged.get("date"))
    if "date" in merged and parsed_date is None:
        problems.append("I could not understand the date. Please give it like 2026-12-15.")
        merged.pop("date")
    elif parsed_date is not None and parsed_date < today:
        problems.append("That date is in the past. Please choose a future date.")
        merged.pop("date")
        parsed_date = None

    parsed_time = _parse_time(merged.get("time"))
    if "time" in merged and parsed_time is None:
        problems.append("I could not understand the time. Please give it like 14:30.")
        merged.pop("time")

    missing = [f for f in BOOKING_FIELDS if f not in merged]
    details: BookingDetails | None = None
    if not missing and parsed_date and parsed_time:
        try:
            details = BookingDetails(
                name=merged["name"],
                email=merged["email"],
                interview_date=parsed_date,
                interview_time=parsed_time,
            )
        except ValidationError:
            problems.append("Some details were invalid. Please re-enter them.")
            missing = list(BOOKING_FIELDS)
            merged = {}
    return BookingStep(draft=merged, missing=missing, problems=problems, details=details)


def save_booking(db: Session, session_id: str, details: BookingDetails) -> Booking:
    """Store a validated booking in the SQL database."""
    booking = Booking(
        session_id=session_id,
        name=details.name,
        email=str(details.email),
        interview_date=details.interview_date,
        interview_time=details.interview_time,
    )
    db.add(booking)
    db.commit()
    db.refresh(booking)
    return booking


def ask_for_missing(step: BookingStep) -> str:
    """Build the assistant's follow-up message for an incomplete booking."""
    labels = {"name": "your full name", "email": "your email address",
              "date": "the interview date", "time": "the interview time"}
    asked = ", ".join(labels[m] for m in step.missing)
    prefix = " ".join(step.problems)
    text = f"To book your interview, I still need {asked}."
    return f"{prefix} {text}".strip()


def _parse_json(raw: str) -> dict[str, object] | None:
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _valid_email(value: str) -> bool:
    return bool(_EMAIL_RE.match(value))


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _parse_time(value: str | None) -> time | None:
    if not value:
        return None
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I %p"):
        try:
            return datetime.strptime(value.strip().upper(), fmt).time()
        except ValueError:
            continue
    return None
