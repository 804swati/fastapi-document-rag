"""Text extraction from uploaded .pdf and .txt files."""

from pathlib import PurePath

import pymupdf

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


class UnsupportedFileTypeError(ValueError):
    """Raised when the uploaded file is not a .pdf or .txt."""


class EmptyDocumentError(ValueError):
    """Raised when no text could be extracted (e.g. a scanned PDF)."""


def extract_text(filename: str, data: bytes) -> str:
    """Return the plain text of an uploaded file.

    Raises:
        UnsupportedFileTypeError: for any extension other than .pdf / .txt.
        EmptyDocumentError: if the file contains no extractable text.
    """
    suffix = PurePath(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(f"Unsupported file type '{suffix}'. Use .pdf or .txt.")

    text = _extract_pdf(data) if suffix == ".pdf" else _extract_txt(data)
    text = text.strip()
    if not text:
        raise EmptyDocumentError("No extractable text found in the file.")
    return text


def _extract_pdf(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call]
        pages = [str(page.get_text()) for page in doc]
    return "\n\n".join(pages)


def _extract_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")
