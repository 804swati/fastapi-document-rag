"""API 1: Document Ingestion."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_container, get_db
from app.container import Container
from app.schemas import IngestResponse
from app.services.chunking import ChunkingStrategy
from app.services.extraction import EmptyDocumentError, UnsupportedFileTypeError

router = APIRouter(prefix="/api/v1", tags=["ingestion"])


@router.post("/documents", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    container: Annotated[Container, Depends(get_container)],
    db: Annotated[Session, Depends(get_db)],
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.SENTENCE,
    chunk_size: Annotated[int, Form(ge=100, le=4000)] = 800,
    overlap: Annotated[int, Form(ge=0, le=1000)] = 100,
) -> IngestResponse:
    """Upload a file, chunk it with the chosen strategy, embed and store it."""
    if overlap >= chunk_size:
        raise HTTPException(422, "overlap must be < chunk_size")

    data = await file.read()
    if len(data) > container.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File is too large.")

    try:
        document = container.ingestion.ingest(
            db,
            filename=file.filename or "upload",
            content_type=file.content_type or "application/octet-stream",
            data=data,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(422, str(exc)) from exc

    return IngestResponse(
        document_id=document.id,
        filename=document.filename,
        chunking_strategy=ChunkingStrategy(document.chunking_strategy),
        chunk_count=document.chunk_count,
        char_count=document.char_count,
        created_at=document.created_at,
    )
