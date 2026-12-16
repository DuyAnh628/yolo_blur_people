from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from core.config import DB_PATH

UPDATABLE_FIELDS = {"status", "output_path", "frames_done", "total_frames", "error"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as conn:
        with conn:
            # WAL lets API status reads run alongside worker progress writes
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    faces_dir TEXT NOT NULL,
                    output_path TEXT,
                    frames_done INTEGER NOT NULL DEFAULT 0,
                    total_frames INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )


def create_job(
    job_id: str,
    input_path: Path | str,
    faces_dir: Path | str,
    total_frames: int = 0,
    status: str = "uploaded",
    db_path: Path | str = DB_PATH,
) -> dict:
    now = _now()
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, status, input_path, faces_dir, output_path,
                    frames_done, total_frames, error, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, NULL, 0, ?, NULL, ?, ?)
                """,
                (job_id, status, str(input_path), str(faces_dir), total_frames, now, now),
            )
    return get_job(job_id, db_path=db_path)


def get_job(job_id: str, db_path: Path | str = DB_PATH) -> dict | None:
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row is not None else None


def update_job(job_id: str, db_path: Path | str = DB_PATH, **fields) -> dict | None:
    invalid = set(fields) - UPDATABLE_FIELDS
    if invalid:
        raise ValueError(f"Invalid job field(s): {sorted(invalid)}")
    if not fields:
        return get_job(job_id, db_path=db_path)

    clean = {k: (str(v) if isinstance(v, Path) else v) for k, v in fields.items()}
    clean["updated_at"] = _now()

    assignments = ", ".join(f"{k} = ?" for k in clean)
    values = [*clean.values(), job_id]

    with closing(_connect(db_path)) as conn:
        with conn:
            cur = conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", values)
            if cur.rowcount == 0:
                return None
    return get_job(job_id, db_path=db_path)


def delete_job(job_id: str, db_path: Path | str = DB_PATH) -> bool:
    with closing(_connect(db_path)) as conn:
        with conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0
