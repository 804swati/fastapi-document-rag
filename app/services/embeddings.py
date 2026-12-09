"""Embedding models behind a small interface so they are easy to swap or fake."""

import hashlib
import math
from typing import Protocol, cast

from google import genai
from google.genai import types


class Embedder(Protocol):
    """Anything that can turn text into fixed-size vectors."""

    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages that will be stored in the vector DB."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question used for searching."""
        ...


class GeminiEmbedder:
    """Embeddings from the Gemini API (``gemini-embedding-001`` by default)."""

    _BATCH_SIZE = 50

    def __init__(self, api_key: str, model: str, dim: int) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._BATCH_SIZE):
            vectors.extend(self._embed(texts[start : start + self._BATCH_SIZE], "RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self._client.models.embed_content(
            model=self._model,
            contents=cast(types.ContentListUnion, texts),
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=self.dim
            ),
        )
        embeddings = response.embeddings or []
        return [_normalize(list(e.values or [])) for e in embeddings]


class HashingEmbedder:
    """Deterministic bag-of-words embedder used in tests and offline demos.

    Not semantically smart, but texts that share words get similar vectors, which
    is enough to test the retrieval plumbing without any API key.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in text.lower().split():
            digest = hashlib.md5(word.strip(".,!?;:").encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        return _normalize(vector)


def _normalize(vector: list[float]) -> list[float]:
    """Scale to unit length so cosine similarity behaves well."""
    norm = math.sqrt(sum(v * v for v in vector))
    return vector if norm == 0 else [v / norm for v in vector]
