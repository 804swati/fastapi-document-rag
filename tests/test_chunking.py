import pytest

from app.services.chunking import (
    ChunkingStrategy,
    chunk_text,
    fixed_size_chunks,
    sentence_chunks,
)

TEXT = (
    "Python is a programming language. It is widely used for data science. "
    "FastAPI builds web APIs quickly. Qdrant stores vectors for similarity search. "
    "Redis keeps chat memory fast. "
) * 5


def test_fixed_chunks_respect_size_and_overlap() -> None:
    chunks = fixed_size_chunks(TEXT, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # consecutive windows share the overlapping characters
    assert chunks[0][-10:] in TEXT[60:140]


def test_fixed_chunks_cover_all_text() -> None:
    chunks = fixed_size_chunks("a" * 250, chunk_size=100, overlap=0)
    assert sum(len(c) for c in chunks) == 250


def test_sentence_chunks_do_not_split_sentences() -> None:
    chunks = sentence_chunks(TEXT, chunk_size=150, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 150 for c in chunks)
    assert all(c.rstrip().endswith(".") for c in chunks)


def test_sentence_chunks_overlap_repeats_trailing_sentence() -> None:
    chunks = sentence_chunks(TEXT, chunk_size=150, overlap=60)
    first_last_sentence = chunks[0].split(". ")[-1]
    assert first_last_sentence.rstrip(".") in chunks[1]


def test_sentence_chunks_split_one_huge_sentence() -> None:
    chunks = sentence_chunks("x" * 500, chunk_size=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)


def test_strategies_give_different_results() -> None:
    fixed = chunk_text(TEXT, ChunkingStrategy.FIXED, 150, 0)
    sentence = chunk_text(TEXT, ChunkingStrategy.SENTENCE, 150, 0)
    assert fixed != sentence


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_raise(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        fixed_size_chunks("text", size, overlap)
