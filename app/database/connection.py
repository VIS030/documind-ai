from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.database.models import Base


engine: Engine | None = None
SessionLocal: sessionmaker[Session] | None = None


def init_engine(settings: Settings) -> Engine:
    global engine, SessionLocal
    settings.ensure_directories()
    database_url = f"sqlite:///{settings.sqlite_path.as_posix()}"
    engine = create_engine(
        database_url,
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    Base.metadata.create_all(bind=engine)
    return engine


def get_session() -> Generator[Session, None, None]:
    if SessionLocal is None:
        raise RuntimeError("Database is not initialized.")
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def dispose_engine() -> None:
    """Release SQLite file handles (needed on Windows before deleting storage)."""
    global engine, SessionLocal
    if engine is not None:
        engine.dispose()
        engine = None
    SessionLocal = None
