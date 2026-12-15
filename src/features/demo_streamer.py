from collections.abc import Iterator

import cv2
import numpy as np

from core.config import FACES_DIR, MEDIA_DIR
from features.people_detector import frame_processor, identity_cache, reference_loader


def frame_limiter(fps: float, duration_sec: float | None) -> int | None:
    # None means play the whole video
    if duration_sec is None:
        return None
    if duration_sec <= 0:
        return 0
    fps = fps if fps and fps > 0 else 30.0
    return int(fps * duration_sec)


def jpeg_encoder(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buf.tobytes()


def demo_streamer(video_path, reference_sources=FACES_DIR, duration_sec=None,
                  draw_boxes=False, model=None, analyzer=None, scorer=None) -> Iterator[np.ndarray]:
    identity_cache.clear()
    reference_embeddings = reference_loader(reference_sources, analyzer=analyzer)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Video couldn't be opened.")
        return

    max_frames = frame_limiter(cap.get(cv2.CAP_PROP_FPS), duration_sec)
    frame_index = 0
    try:
        while True:
            # stop when the time limit is reached
            if max_frames is not None and frame_index >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1

            yield frame_processor(frame, frame_index, reference_embeddings, model=model,
                                  draw_boxes=draw_boxes, analyzer=analyzer, scorer=scorer)
    finally:
        cap.release()
        identity_cache.clear()


def mjpeg_streamer(video_path, reference_sources=FACES_DIR, duration_sec=None,
                   draw_boxes=False, quality=80, model=None, analyzer=None,
                   scorer=None) -> Iterator[bytes]:
    # each chunk is one jpeg frame, ready for a StreamingResponse
    for frame in demo_streamer(video_path, reference_sources=reference_sources,
                               duration_sec=duration_sec, draw_boxes=draw_boxes,
                               model=model, analyzer=analyzer, scorer=scorer):
        jpg = jpeg_encoder(frame, quality=quality)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


def demo_player(video_path, reference_sources=FACES_DIR, duration_sec=None,
                draw_boxes=False, model=None, analyzer=None, scorer=None) -> None:
    # local preview only, press q to quit
    stream = demo_streamer(video_path, reference_sources=reference_sources,
                           duration_sec=duration_sec, draw_boxes=draw_boxes,
                           model=model, analyzer=analyzer, scorer=scorer)
    try:
        for frame in stream:
            cv2.imshow("Live Demo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    demo_player(MEDIA_DIR / "vlog_warehouse.mp4", duration_sec=60)
