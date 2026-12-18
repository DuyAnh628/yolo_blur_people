from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.pool import NullPool

from core.config import DB_PATH


class Base(DeclarativeBase):
    pass


@lru_cache(maxsize=16)
def _create_sqlite_engine(db_file: str):
    # NullPool avoids lingering SQLite file locks on Windows
    return create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        poolclass=NullPool,
    )


def get_engine(db_path: Path | str = DB_PATH):
    return _create_sqlite_engine(str(Path(db_path).resolve()))


@contextmanager
def db_session(db_path: Path | str = DB_PATH) -> Iterator[Session]:
    session = Session(get_engine(db_path))
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    import db.models  # noqa: F401 - register ORM models before create_all

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = get_engine(path)
    with engine.begin() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL"))
    Base.metadata.create_all(engine)
