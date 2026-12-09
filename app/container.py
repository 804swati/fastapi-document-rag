"""Dependency container: builds the real services once and wires them together."""

from dataclasses import dataclass

from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.session import make_engine, make_session_factory
from app.services.embeddings import Embedder, GeminiEmbedder
from app.services.ingestion import IngestionService
from app.services.llm import LLM, GeminiLLM
from app.services.memory import ChatMemory
from app.services.rag import RagService
from app.services.vector_store import QdrantVectorStore


@dataclass
class Container:
    """Everything the API routes need, created once at start-up."""

    session_factory: sessionmaker[Session]
    ingestion: IngestionService
    rag: RagService
    max_upload_bytes: int


def build_container(
    settings: Settings,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    redis: Redis | None = None,
    qdrant: QdrantClient | None = None,
) -> Container:
    """Create all services. Any argument can be replaced (tests pass fakes)."""
    embedder = embedder or GeminiEmbedder(
        settings.gemini_api_key, settings.gemini_embedding_model, settings.embedding_dim
    )
    llm = llm or GeminiLLM(settings.gemini_api_key, settings.gemini_chat_model)
    redis = redis or Redis.from_url(settings.redis_url)
    qdrant = qdrant or _make_qdrant(settings)

    store = QdrantVectorStore(qdrant, settings.qdrant_collection, embedder.dim)
    memory = ChatMemory(redis, settings.chat_history_turns, settings.chat_ttl_seconds)
    factory = make_session_factory(make_engine(settings.database_url))

    return Container(
        session_factory=factory,
        ingestion=IngestionService(embedder, store),
        rag=RagService(llm, embedder, store, memory, settings.retrieval_top_k),
        max_upload_bytes=settings.upload_max_mb * 1024 * 1024,
    )


def _make_qdrant(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    return QdrantClient(path=settings.qdrant_path)
