
"""LLM access behind a tiny interface (Gemini in production, a fake in tests)."""

import time
from typing import Protocol

from google import genai
from google.genai import types
from google.genai.errors import ServerError


class LLM(Protocol):
    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        ...


class GeminiLLM:
    """Gemini chat model with retry handling for temporary server errors."""

    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
            response_mime_type="application/json" if json_mode else None,
        )

        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                )
                return response.text or ""

            except ServerError:
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError("Gemini generation failed after 3 attempts")
