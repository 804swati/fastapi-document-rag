"""FastAPI application factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import chat, ingestion
from app.container import Container, build_container
from app.core.config import get_settings


def create_app(container: Container | None = None) -> FastAPI:
    """Build the app. Tests pass a ready-made container with fake services."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container is None:
            app.state.container = build_container(get_settings())
        else:
            app.state.container = container
        yield

    app = FastAPI(title="Palm Mind RAG Backend", version="1.0.0", lifespan=lifespan)
    app.include_router(ingestion.router)
    app.include_router(chat.router)

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
