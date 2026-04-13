"""
app/sql/db.py
-------------
SQLAlchemy async engine, session factory, and base model.

Design notes:
- Async engine (asyncpg driver) for FastAPI compatibility.
- Sync engine (psycopg2) is kept for Alembic migrations and scripts.
- Base is imported by all ORM models to register them in metadata.
- get_async_session() is a FastAPI dependency.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

import structlog
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Declarative base – all ORM models inherit from this
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    """SQLAlchemy declarative base.

    All table models in app/sql/models.py extend this class.
    """
    pass


# ---------------------------------------------------------------------------
# Engine singletons (created lazily)
# ---------------------------------------------------------------------------
_async_engine: AsyncEngine | None = None
_async_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_async_engine() -> AsyncEngine:
    """Return (or create) the async SQLAlchemy engine.

    The engine is a singleton; creating multiple engines would waste
    connection pool resources.
    """
    global _async_engine
    if _async_engine is None:
        settings = get_settings()
        _async_engine = create_async_engine(
            settings.database_url,
            pool_size=settings.database_pool_size,
            max_overflow=settings.database_max_overflow,
            pool_pre_ping=True,   # verify connections before use
            echo=settings.app_debug,
        )
        log.info("db.engine_created", url=settings.database_url.split("@")[-1])
    return _async_engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return (or create) the async session factory."""
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(
            bind=get_async_engine(),
            class_=AsyncSession,
            expire_on_commit=False,  # keep objects accessible after commit
            autocommit=False,
            autoflush=False,
        )
    return _async_session_factory


async def get_async_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency that yields a scoped async database session.

    Usage in route:
        async def my_route(db: AsyncSession = Depends(get_async_session)):
            ...
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def check_db_health() -> dict:
    """Verify the database connection is alive.

    Returns a dict with 'status' key for health endpoint use.
    """
    try:
        async with get_session_factory()() as session:
            await session.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as exc:
        log.error("db.health_check_failed", error=str(exc))
        return {"status": "error", "detail": str(exc)}
