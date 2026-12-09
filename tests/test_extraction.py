import pymupdf
import pytest

from app.services.extraction import EmptyDocumentError, UnsupportedFileTypeError, extract_text


def make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def test_extract_txt() -> None:
    assert extract_text("notes.txt", b"hello world") == "hello world"


def test_extract_pdf() -> None:
    assert "Qdrant stores vectors" in extract_text("a.pdf", make_pdf("Qdrant stores vectors"))


def test_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("report.docx", b"data")


def test_empty_text_raises() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text("empty.txt", b"   \n  ")
