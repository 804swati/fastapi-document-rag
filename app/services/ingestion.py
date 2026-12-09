"""Document ingestion: extract -> chunk -> embed -> store vectors -> save metadata."""

import uuid

from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.services.chunking import ChunkingStrategy, chunk_text
from app.services.embeddings import Embedder
from app.services.extraction import EmptyDocumentError, extract_text
from app.services.vector_store import QdrantVectorStore, VectorRecord


class IngestionService:
    """Turns an uploaded file into searchable chunks."""

    def __init__(self, embedder: Embedder, store: QdrantVectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def ingest(
        self,
        db: Session,
        filename: str,
        content_type: str,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int = 800,
        overlap: int = 100,
    ) -> Document:
        """Process one file and return its stored ``Document`` row."""
        text = extract_text(filename, data)
        chunks = chunk_text(text, strategy, chunk_size, overlap)
        if not chunks:
            raise EmptyDocumentError("The file produced no chunks.")

        document_id = str(uuid.uuid4())
        chunk_ids = [str(uuid.uuid4()) for _ in chunks]
        vectors = self._embedder.embed_documents(chunks)

        self._store.upsert(
            [
                VectorRecord(
                    chunk_id=cid,
                    vector=vec,
                    text=chunk,
                    document_id=document_id,
                    filename=filename,
                    chunk_index=i,
                )
                for i, (cid, vec, chunk) in enumerate(zip(chunk_ids, vectors, chunks, strict=True))
            ]
        )

        document = Document(
            id=document_id,
            filename=filename,
            content_type=content_type,
            chunking_strategy=strategy.value,
            chunk_count=len(chunks),
            char_count=len(text),
            chunks=[
                Chunk(id=cid, chunk_index=i, char_count=len(chunk))
                for i, (cid, chunk) in enumerate(zip(chunk_ids, chunks, strict=True))
            ],
        )
        db.add(document)
        db.commit()
        return document
