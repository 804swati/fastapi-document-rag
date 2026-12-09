"""Shared test fixtures: fake LLM, in-memory Qdrant/Redis/SQLite, ready test client."""

import json
import re
from collections.abc import Iterator

import fakeredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.container import Container, build_container
from app.core.config import Settings
from app.main import create_app
from app.services.embeddings import HashingEmbedder


class FakeLLM:
    """A scripted stand-in for Gemini so tests are fast, free and deterministic."""

    def __init__(self) -> None:
        self.rewrite_calls = 0
        self.answer_prompts: list[str] = []

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        if json_mode:
            return json.dumps(self._extract(prompt))
        if system and "self-contained" in system:
            self.rewrite_calls += 1
            return prompt.split("Latest question:", 1)[1].strip() + " (standalone)"
        self.answer_prompts.append(prompt)
        context_line = prompt.split("Context:\n", 1)[1].splitlines()[1]
        return f"Based on the documents: {context_line}"

    @staticmethod
    def _extract(prompt: str) -> dict[str, str | None]:
        message = prompt.split("Latest user message:", 1)[1].strip()
        draft_in_progress = "Booking in progress: yes" in prompt
        email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", message)
        date_ = re.search(r"\d{4}-\d{2}-\d{2}", message)
        time_ = re.search(r"\b\d{1,2}:\d{2}\b", message)
        name = re.search(r"my name is ([A-Z][a-z]+(?: [A-Z][a-z]+)?)", message)
        wants = (
            "interview" in message.lower()
            or draft_in_progress
            and any([email, date_, time_, name])
        )
        return {
            "intent": "book" if wants else "question",
            "name": name.group(1) if name else None,
            "email": email.group(0) if email else None,
            "date": date_.group(0) if date_ else None,
            "time": time_.group(0) if time_ else None,
        }


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def container(llm: FakeLLM) -> Container:
    settings = Settings(database_url="sqlite:///:memory:", retrieval_top_k=3, embedding_dim=256)
    return build_container(
        settings,
        llm=llm,
        embedder=HashingEmbedder(dim=256),
        redis=fakeredis.FakeRedis(),
        qdrant=QdrantClient(":memory:"),
    )


@pytest.fixture
def client(container: Container) -> Iterator[TestClient]:
    with TestClient(create_app(container)) as test_client:
        yield test_client
