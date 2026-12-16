from pathlib import Path

import pytest

from db.jobs import create_job, delete_job, get_job, init_db, update_job


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    init_db(path)
    return path


def test_init_db_is_idempotent(db_path):
    init_db(db_path)
    assert db_path.exists()


def test_create_and_get_job(db_path):
    job = create_job("vid-1", Path("in.mp4"), Path("faces"), total_frames=120, db_path=db_path)
    assert job["id"] == "vid-1"
    assert job["status"] == "uploaded"
    assert job["total_frames"] == 120
    assert job["frames_done"] == 0
    assert job["output_path"] is None
    assert get_job("vid-1", db_path=db_path) == job
    assert get_job("missing", db_path=db_path) is None


def test_update_job_fields_and_validation(db_path):
    create_job("vid-2", "in.mp4", "faces", db_path=db_path)
    updated = update_job(
        "vid-2",
        db_path=db_path,
        status="done",
        frames_done=50,
        output_path=Path("out.mp4"),
        error=None,
    )
    assert updated["status"] == "done"
    assert updated["frames_done"] == 50
    assert updated["output_path"] == "out.mp4"

    assert update_job("missing", db_path=db_path, status="done") is None
    with pytest.raises(ValueError):
        update_job("vid-2", db_path=db_path, unknown_col="x")


def test_delete_job(db_path):
    create_job("vid-3", "in.mp4", "faces", db_path=db_path)
    assert delete_job("vid-3", db_path=db_path) is True
    assert delete_job("vid-3", db_path=db_path) is False
    assert get_job("vid-3", db_path=db_path) is None
