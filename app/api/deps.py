"""FastAPI dependencies that hand routes the shared container and a DB session."""

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy.orm import Session

from app.container import Container


def get_container(request: Request) -> Container:
    """Return the container stored on the app at start-up."""
    container: Container = request.app.state.container
    return container


def get_db(request: Request) -> Iterator[Session]:
    """Yield a database session for the duration of one request."""
    container = get_container(request)
    session = container.session_factory()
    try:
        yield session
    finally:
        session.close()
