from pathlib import Path
import queue
import threading

from core.config import DB_PATH
from db.jobs import get_job, update_job
from features.people_detector import person_detector


class JobWorker:
    def __init__(self, db_path: Path | str = DB_PATH, runner=None, progress_every: int = 10):
        self._db_path = db_path
        self._runner = runner or person_detector
        self._progress_every = progress_every
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def _update(self, job_id: str, **fields) -> dict | None:
        return update_job(job_id, db_path=self._db_path, **fields)

    def _cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            return self._cancel_events.setdefault(job_id, threading.Event())

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run_loop, name="yoloblur-worker", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return
        self._queue.put(None)
        thread.join(timeout=timeout)

    def enqueue(self, job_id: str) -> dict | None:
        updated = self._update(job_id, status="queued", frames_done=0, error=None)
        if updated is None:
            return None
        with self._lock:
            self._cancel_events[job_id] = threading.Event()
        self.start()
        self._queue.put(job_id)
        return updated

    def cancel(self, job_id: str) -> bool:
        job = get_job(job_id, db_path=self._db_path)
        if job is None or job["status"] not in {"queued", "processing"}:
            return False
        self._cancel_event(job_id).set()
        self._update(job_id, status="cancelled")
        return True

    def _run_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                if job_id is None:
                    break
                self._process(job_id)
            finally:
                self._queue.task_done()

    def _process(self, job_id: str) -> None:
        cancel_event = self._cancel_event(job_id)
        try:
            job = get_job(job_id, db_path=self._db_path)
            if job is None:
                return
            if cancel_event.is_set():
                self._update(job_id, status="cancelled")
                return

            output_path = Path(job["input_path"]).parent / "output.mp4"
            self._update(
                job_id,
                status="processing",
                output_path=output_path,
                frames_done=0,
                error=None,
            )

            last_frame = 0

            def on_progress(frame_index: int) -> None:
                nonlocal last_frame
                last_frame = frame_index
                if frame_index % self._progress_every == 0:
                    self._update(job_id, frames_done=frame_index)

            self._runner(
                video_path=job["input_path"],
                output_path=output_path,
                reference_sources=job["faces_dir"],
                cancel_event=cancel_event,
                on_progress=on_progress,
            )

            if cancel_event.is_set():
                output_path.unlink(missing_ok=True)
                self._update(job_id, status="cancelled", output_path=None)
            else:
                self._update(
                    job_id,
                    status="done",
                    frames_done=last_frame,
                    output_path=output_path,
                )
        except Exception as exc:
            self._update(job_id, status="failed", error=str(exc))
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)


worker = JobWorker()
