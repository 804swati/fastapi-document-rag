"""Qdrant vector store wrapper (the allowed vector DB for this task)."""

from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams


@dataclass(frozen=True)
class VectorRecord:
    """One chunk ready to be stored."""

    chunk_id: str
    vector: list[float]
    text: str
    document_id: str
    filename: str
    chunk_index: int


@dataclass(frozen=True)
class SearchHit:
    """One search result."""

    chunk_id: str
    score: float
    text: str
    document_id: str
    filename: str
    chunk_index: int


class QdrantVectorStore:
    """Stores chunk vectors plus their text payload and searches by similarity."""

    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or update chunk vectors."""
        points = [
            PointStruct(
                id=r.chunk_id,
                vector=r.vector,
                payload={
                    "text": r.text,
                    "document_id": r.document_id,
                    "filename": r.filename,
                    "chunk_index": r.chunk_index,
                },
            )
            for r in records
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(
        self, vector: list[float], top_k: int, document_id: str | None = None
    ) -> list[SearchHit]:
        """Return the ``top_k`` most similar chunks, optionally within one document."""
        query_filter = (
            Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
            if document_id
            else None
        )
        result = self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for point in result.points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    chunk_id=str(point.id),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return hits
