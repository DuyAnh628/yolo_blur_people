from datetime import datetime, timezone
from pathlib import Path

from core.config import DB_PATH
from db.database import db_session, init_db
from db.models import Job

UPDATABLE_FIELDS = {"status", "output_path", "frames_done", "total_frames", "error"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_job(
    job_id: str,
    input_path: Path | str,
    faces_dir: Path | str,
    total_frames: int = 0,
    status: str = "uploaded",
    db_path: Path | str = DB_PATH,
) -> dict:
    now = _now()
    with db_session(db_path) as session:
        job = Job(
            id=job_id,
            status=status,
            input_path=str(input_path),
            faces_dir=str(faces_dir),
            output_path=None,
            frames_done=0,
            total_frames=total_frames,
            error=None,
            created_at=now,
            updated_at=now,
        )
        session.add(job)
        session.flush()
        return job.to_dict()


def get_job(job_id: str, db_path: Path | str = DB_PATH) -> dict | None:
    with db_session(db_path) as session:
        job = session.get(Job, job_id)
        return job.to_dict() if job is not None else None


def update_job(job_id: str, db_path: Path | str = DB_PATH, **fields) -> dict | None:
    invalid = set(fields) - UPDATABLE_FIELDS
    if invalid:
        raise ValueError(f"Invalid job field(s): {sorted(invalid)}")
    if not fields:
        return get_job(job_id, db_path=db_path)

    with db_session(db_path) as session:
        job = session.get(Job, job_id)
        if job is None:
            return None
        for key, value in fields.items():
            setattr(job, key, str(value) if isinstance(value, Path) else value)
        job.updated_at = _now()
        session.flush()
        return job.to_dict()


def delete_job(job_id: str, db_path: Path | str = DB_PATH) -> bool:
    with db_session(db_path) as session:
        job = session.get(Job, job_id)
        if job is None:
            return False
        session.delete(job)
        return True
