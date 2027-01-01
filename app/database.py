"""SupportDesk AI - Database connection and session management (SQLAlchemy).

- engine:        the connection pool to MySQL (created from DATABASE_URL)
- SessionLocal:  a factory that opens one database session (one unit of work)
- Base:          the parent class of every ORM model (models.py)
- get_db():      FastAPI dependency: one session per HTTP request, always closed
"""

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app import config


class Base(DeclarativeBase):
    """1. Parent class of all ORM models. Alembic reads Base.metadata to build migrations."""


def make_engine(url):
    """2. Create an engine for a database URL.

    - pool_pre_ping: test a pooled connection before use (MySQL closes idle connections).
    - pool_recycle: replace connections older than 1 hour.
    - SQLite (used only by the automated tests) needs foreign keys switched on by hand.
    """
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def enable_foreign_keys(dbapi_connection, _record):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")

        return engine
    return create_engine(url, pool_pre_ping=True, pool_recycle=3600)


# 3. The application's engine and session factory. The engine does not connect until it is
#    first used, so importing this module never needs a running database.
engine = make_engine(config.DATABASE_URL) if config.DATABASE_URL else None
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db():
    """4. FastAPI dependency: open a session for one request, roll back on errors, always close.

    Tools commit their own changes (tools.py). If anything raises before a commit,
    rollback() undoes the half-finished work, so the database is never left inconsistent.
    """
    config.require_database_url()
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
