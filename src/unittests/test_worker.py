from pathlib import Path
import threading
import time

import pytest

from app.worker import JobWorker
from db.jobs import create_job, get_job, init_db


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    init_db(path)
    return path


def _wait_for_status(job_id, db_path, targets, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = get_job(job_id, db_path=db_path)
        if job and job["status"] in targets:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {targets}; last={get_job(job_id, db_path=db_path)}")


def test_worker_completes_job(tmp_path, db_path):
    job_dir = tmp_path / "vid-1"
    job_dir.mkdir()
    inp = job_dir / "input.mp4"
    inp.write_bytes(b"fake")
    create_job("vid-1", inp, job_dir / "faces", total_frames=5, db_path=db_path)

    def runner(video_path, output_path, reference_sources, cancel_event, on_progress):
        for i in range(1, 6):
            on_progress(i)
        Path(output_path).write_bytes(b"out")
        return output_path

    w = JobWorker(db_path=db_path, runner=runner, progress_every=2)
    try:
        queued = w.enqueue("vid-1")
        assert queued["status"] == "queued"
        done = _wait_for_status("vid-1", db_path, {"done"})
        assert done["frames_done"] == 5
        assert Path(done["output_path"]).exists()
    finally:
        w.stop()


def test_worker_cancel_mid_run(tmp_path, db_path):
    job_dir = tmp_path / "vid-2"
    job_dir.mkdir()
    inp = job_dir / "input.mp4"
    inp.write_bytes(b"fake")
    create_job("vid-2", inp, job_dir / "faces", total_frames=10, db_path=db_path)

    started = threading.Event()

    def runner(video_path, output_path, reference_sources, cancel_event, on_progress):
        Path(output_path).write_bytes(b"partial")
        started.set()
        cancel_event.wait(timeout=3.0)
        return output_path

    w = JobWorker(db_path=db_path, runner=runner)
    try:
        w.enqueue("vid-2")
        assert started.wait(timeout=2.0)
        assert w.cancel("vid-2") is True
        w.stop()
        cancelled = get_job("vid-2", db_path=db_path)
        assert cancelled["status"] == "cancelled"
        assert cancelled["output_path"] is None
        assert not (job_dir / "output.mp4").exists()
    finally:
        w.stop()


def test_worker_handles_failure(tmp_path, db_path):
    job_dir = tmp_path / "vid-3"
    job_dir.mkdir()
    inp = job_dir / "input.mp4"
    inp.write_bytes(b"fake")
    create_job("vid-3", inp, job_dir / "faces", db_path=db_path)

    def runner(**kwargs):
        raise RuntimeError("boom")

    w = JobWorker(db_path=db_path, runner=runner)
    try:
        w.enqueue("vid-3")
        failed = _wait_for_status("vid-3", db_path, {"failed"})
        assert failed["error"] == "boom"
    finally:
        w.stop()


def test_worker_missing_job(db_path):
    w = JobWorker(db_path=db_path)
    try:
        assert w.enqueue("missing") is None
        assert w.cancel("missing") is False
    finally:
        w.stop()
