"""Two selectable chunking strategies.

* ``fixed``     - slide a fixed-size character window with overlap. Simple and
                  predictable, but may cut a sentence in half.
* ``sentence``  - split into sentences, then pack whole sentences into chunks up
                  to a size limit. Chunks respect sentence boundaries, so each
                  one reads naturally and embeds more cleanly.
"""

import re
from collections.abc import Callable
from enum import Enum


class ChunkingStrategy(str, Enum):
    """Strategy names accepted by the ingestion API."""

    FIXED = "fixed"
    SENTENCE = "sentence"


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def fixed_size_chunks(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split ``text`` into windows of ``chunk_size`` characters with ``overlap``."""
    _validate(chunk_size, overlap)
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break
    return chunks


def sentence_chunks(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Pack whole sentences into chunks of at most ``chunk_size`` characters.

    ``overlap`` is the approximate number of characters of trailing sentences
    repeated at the start of the next chunk, so context is not lost at borders.
    """
    _validate(chunk_size, overlap)
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        # A single very long sentence is hard-split so it still fits.
        for part in _split_long(sentence, chunk_size):
            added = len(part) + (1 if current else 0)
            if current and current_len + added > chunk_size:
                chunks.append(" ".join(current))
                current = _overlap_tail(current, overlap)
                current_len = len(" ".join(current))
                added = len(part) + (1 if current else 0)
            current.append(part)
            current_len += added

    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_long(sentence: str, chunk_size: int) -> list[str]:
    if len(sentence) <= chunk_size:
        return [sentence]
    return [sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size)]


def _overlap_tail(sentences: list[str], overlap: int) -> list[str]:
    """Return the last sentences whose combined length is within ``overlap``."""
    tail: list[str] = []
    total = 0
    for sentence in reversed(sentences):
        if total + len(sentence) > overlap:
            break
        tail.insert(0, sentence)
        total += len(sentence) + 1
    return tail


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")


_STRATEGIES: dict[ChunkingStrategy, Callable[[str, int, int], list[str]]] = {
    ChunkingStrategy.FIXED: fixed_size_chunks,
    ChunkingStrategy.SENTENCE: sentence_chunks,
}


def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[str]:
    """Chunk ``text`` using the selected strategy."""
    return _STRATEGIES[strategy](text, chunk_size, overlap)
