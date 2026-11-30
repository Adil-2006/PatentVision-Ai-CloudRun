import threading
from collections.abc import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings
from app.core.errors import ApiError


class Base(DeclarativeBase):
    pass


def normalize_url(url: str) -> str:
    """Neon/Heroku style postgres:// URLs -> SQLAlchemy + psycopg 3 driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


def _make_engine() -> Engine:
    url = normalize_url(get_settings().database_url)
    if url.startswith("sqlite"):
        engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_conn, _record):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=15000")
            try:
                cur.execute("PRAGMA journal_mode=WAL")
            except Exception:
                pass
            cur.close()

        return engine
    # Cloud-friendly pool: verified before use, recycled before Supabase/Postgres idles them out.
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, pool_recycle=300)


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

_init_lock = threading.Lock()
_initialized = False


def init_db() -> None:
    """Create tables once per process (idempotent). Serverless instances may skip ASGI lifespan."""
    global _initialized
    if _initialized:
        return
    with _init_lock:
        if _initialized:
            return
        if get_settings().auto_create_tables:
            from app import models  # noqa: F401  (registers tables)

            Base.metadata.create_all(engine)
        _initialized = True


def get_db() -> Iterator[Session]:
    init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
