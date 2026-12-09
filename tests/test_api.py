from datetime import date, timedelta

from fastapi.testclient import TestClient

from tests.conftest import FakeLLM
from tests.test_extraction import make_pdf

DOC = (
    "Qdrant is a vector database used for similarity search. "
    "Redis is an in-memory store that is great for chat memory. "
    "FastAPI is a Python framework for building REST APIs. "
    "Interviews at Palm Mind are held on weekdays."
)


def upload(client: TestClient, strategy: str = "sentence", name: str = "kb.txt") -> dict[str, object]:
    response = client.post(
        "/api/v1/documents",
        files={"file": (name, DOC.encode(), "text/plain")},
        data={"strategy": strategy, "chunk_size": 100, "overlap": 20},
    )
    assert response.status_code == 201, response.text
    body: dict[str, object] = response.json()
    return body


def chat(client: TestClient, session: str, message: str) -> dict[str, object]:
    response = client.post("/api/v1/chat", json={"session_id": session, "message": message})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


# ---------- ingestion ----------


def test_upload_with_both_strategies(client: TestClient) -> None:
    fixed = upload(client, "fixed")
    sentence = upload(client, "sentence")
    assert fixed["chunking_strategy"] == "fixed"
    assert sentence["chunking_strategy"] == "sentence"
    assert int(str(fixed["chunk_count"])) >= 2


def test_upload_pdf(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("a.pdf", make_pdf("Hello vector world"), "application/pdf")},
    )
    assert response.status_code == 201


def test_upload_rejects_unsupported_type(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents", files={"file": ("a.docx", b"x", "application/octet-stream")}
    )
    assert response.status_code == 415


def test_upload_rejects_empty_file(client: TestClient) -> None:
    response = client.post("/api/v1/documents", files={"file": ("a.txt", b"  ", "text/plain")})
    assert response.status_code == 422


def test_upload_rejects_bad_strategy(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"strategy": "magic"},
    )
    assert response.status_code == 422


# ---------- conversational RAG ----------


def test_chat_returns_grounded_answer_with_sources(client: TestClient) -> None:
    upload(client)
    body = chat(client, "s1", "Which store is great for chat memory?")
    assert body["kind"] == "answer"
    sources = body["sources"]
    assert isinstance(sources, list) and sources
    assert any("Redis" in str(s["snippet"]) for s in sources)


def test_chat_without_documents_says_so(client: TestClient) -> None:
    body = chat(client, "empty", "What is Qdrant?")
    assert "could not find" in str(body["answer"])


def test_multi_turn_uses_memory_and_rewrites_followups(client: TestClient, llm: FakeLLM) -> None:
    upload(client)
    chat(client, "s2", "What is Qdrant?")
    assert llm.rewrite_calls == 0  # first turn has no history to resolve
    chat(client, "s2", "And what is Redis?")
    assert llm.rewrite_calls == 1
    # the second answer prompt contains the first exchange
    assert "What is Qdrant?" in llm.answer_prompts[-1]


def test_sessions_are_isolated(client: TestClient, llm: FakeLLM) -> None:
    upload(client)
    chat(client, "a", "What is Qdrant?")
    chat(client, "b", "What is Redis?")
    assert llm.rewrite_calls == 0


# ---------- interview booking ----------


def test_booking_flow_collects_details_over_several_turns(client: TestClient) -> None:
    when = (date.today() + timedelta(days=7)).isoformat()

    first = chat(client, "book1", "I want to book an interview")
    assert first["kind"] == "booking_in_progress"
    assert "your full name" in str(first["answer"])

    second = chat(client, "book1", "my name is Swati Shah and swati@example.com")
    assert second["kind"] == "booking_in_progress"
    assert "date" in str(second["answer"]) and "your full name" not in str(second["answer"])

    third = chat(client, "book1", f"{when} at 14:30")
    assert third["kind"] == "booking_confirmed"
    booking = third["booking"]
    assert isinstance(booking, dict)
    assert booking["name"] == "Swati Shah"
    assert booking["interview_date"] == when

    stored = client.get("/api/v1/bookings").json()
    assert len(stored) == 1 and stored[0]["email"] == "swati@example.com"


def test_booking_rejects_past_date(client: TestClient) -> None:
    past = (date.today() - timedelta(days=1)).isoformat()
    chat(client, "book2", "Book an interview")
    body = chat(client, "book2", f"my name is Ram Shah ram@example.com {past} 10:00")
    assert body["kind"] == "booking_in_progress"
    assert "in the past" in str(body["answer"])
    assert client.get("/api/v1/bookings").json() == []


def test_booking_rejects_invalid_email(client: TestClient) -> None:
    when = (date.today() + timedelta(days=3)).isoformat()
    body = chat(client, "book3", f"Book an interview, email bad@mail {when} 10:00")
    assert body["kind"] == "booking_in_progress"
    assert client.get("/api/v1/bookings").json() == []


def test_question_during_booking_keeps_draft(client: TestClient) -> None:
    upload(client)
    chat(client, "book4", "Book an interview. my name is Sita Rai")
    answer = chat(client, "book4", "What is Qdrant?")
    assert answer["kind"] == "answer"
    # the earlier name is still remembered
    when = (date.today() + timedelta(days=2)).isoformat()
    done = chat(client, "book4", f"sita@example.com {when} 09:00")
    assert done["kind"] == "booking_confirmed"
    assert done["booking"]["name"] == "Sita Rai"  # type: ignore[index]
