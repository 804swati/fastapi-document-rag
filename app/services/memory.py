"""Redis-backed chat memory and booking-slot state, keyed by session id."""

import json
from typing import Literal, TypedDict

from redis import Redis


class Message(TypedDict):
    """One chat message."""

    role: Literal["user", "assistant"]
    content: str


class ChatMemory:
    """Stores the recent conversation and any half-filled booking per session."""

    def __init__(self, redis: Redis, max_turns: int, ttl_seconds: int) -> None:
        self._redis = redis
        self._max_messages = max_turns * 2
        self._ttl = ttl_seconds

    @staticmethod
    def _history_key(session_id: str) -> str:
        return f"chat:{session_id}:history"

    @staticmethod
    def _booking_key(session_id: str) -> str:
        return f"chat:{session_id}:booking"

    def add(self, session_id: str, role: Literal["user", "assistant"], content: str) -> None:
        """Append a message and trim the list to the most recent turns."""
        key = self._history_key(session_id)
        pipe = self._redis.pipeline()
        pipe.rpush(key, json.dumps({"role": role, "content": content}))
        pipe.ltrim(key, -self._max_messages, -1)
        pipe.expire(key, self._ttl)
        pipe.execute()

    def history(self, session_id: str) -> list[Message]:
        """Return the stored messages, oldest first."""
        raw = self._redis.lrange(self._history_key(session_id), 0, -1)
        items = [json.loads(_as_str(r)) for r in raw]
        return [Message(role=i["role"], content=i["content"]) for i in items]

    def get_booking_draft(self, session_id: str) -> dict[str, str] | None:
        """Return the booking fields collected so far.

        ``None`` means no booking is in progress; ``{}`` means one was started but
        nothing has been collected yet. The difference matters for follow-ups.
        """
        raw = self._redis.get(self._booking_key(session_id))
        if raw is None:
            return None
        data = json.loads(_as_str(raw))
        return {str(k): str(v) for k, v in data.items()}

    def save_booking_draft(self, session_id: str, draft: dict[str, str]) -> None:
        """Persist the in-progress booking fields."""
        self._redis.set(self._booking_key(session_id), json.dumps(draft), ex=self._ttl)

    def clear_booking_draft(self, session_id: str) -> None:
        """Forget the in-progress booking (after it is saved)."""
        self._redis.delete(self._booking_key(session_id))


def _as_str(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
