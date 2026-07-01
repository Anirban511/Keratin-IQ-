"""
app/core/database.py
SQLAlchemy database setup.

Uses SQLite locally (zero config) and Postgres in production simply by
changing DATABASE_URL. The session dependency (get_db) is injected into
route handlers by FastAPI's dependency system.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from app.core.config import settings


# SQLite needs a special connect arg for multi-threaded access; Postgres doesn't.
db_url = settings.database_url
connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}

engine = create_engine(db_url, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db() -> Session:
    """
    FastAPI dependency that yields a DB session and guarantees it's closed.
    Used as: def route(db: Session = Depends(get_db)).
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables. Called on app startup."""
    # import models so they register on Base.metadata
    from app.models import user, scan  # noqa: F401
    Base.metadata.create_all(bind=engine)
