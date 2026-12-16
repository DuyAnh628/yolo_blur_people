from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.config import (
    BLUR_KERNEL_SIZE,
    BLUR_PADDING_RATIO,
    DEVICE,
    FACE_RECHECK_INTERVAL,
    FACE_SIMILARITY_THRESHOLD,
    FACES_DIR,
    IMAGE_EXTENSIONS,
    MEDIA_DIR,
    YOLO_CONF,
    YOLO_MODEL_PATH,
)
from features.face_detector import face_analyzer

# track_id -> status, last check frame and relative face box
identity_cache: dict[int, dict] = {}

LABELS = {
    "match": "target",
    "no_match": "stranger",
    "no_face": "no visible face",
    "pending": "checking face",
}


@lru_cache(maxsize=1)
def _device_resolver() -> str:
    if DEVICE != "auto":
        return DEVICE
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _yolo_loader():
    from ultralytics import YOLO

    return YOLO(str(YOLO_MODEL_PATH)).to(_device_resolver())


def reference_loader(sources=FACES_DIR, analyzer=None) -> dict[str, np.ndarray]:
    # every image is its own person to keep unblurred
    if isinstance(sources, (str, Path)):
        paths = sorted(Path(sources).glob("face_*"))
    else:
        paths = [Path(p) for p in sources]

    run_analyzer = analyzer or face_analyzer
    embeddings = {}
    for path in paths:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        results = run_analyzer(path, max_faces=1)
        if results:
            embeddings[path.stem] = results[0].embedding
    return embeddings


def face_matcher(embedding, reference_embeddings, threshold=FACE_SIMILARITY_THRESHOLD, scorer=None) -> str:
    # no reference means nobody can be matched
    if not reference_embeddings:
        return "no_match"

    if scorer is None:
        from uniface.face_utils import compute_similarity

        def scorer(a, b):
            return compute_similarity(a, b, normalized=True)

    # matching any one reference is enough
    best = max(scorer(embedding, ref) for ref in reference_embeddings.values())
    return "match" if best > threshold else "no_match"


def identity_tracker(track_id, crop, reference_embeddings, analyzer=None, scorer=None):
    status = "no_face"
    rel_box = None
    try:
        results = (analyzer or face_analyzer)(crop, max_faces=1)
        if results:
            status = face_matcher(results[0].embedding, reference_embeddings, scorer=scorer)
            h, w = crop.shape[:2]
            x1, y1, x2, y2 = results[0].bbox
            rel_box = (x1 / w, y1 / h, x2 / w, y2 / h)
    except Exception as exc:
        print(f"[WARN] Face check failed for track {track_id}: {exc}")

    state = identity_cache.get(track_id)
    if state is not None:
        state["status"] = status
        state["face_box"] = rel_box
    return status, rel_box


def face_blurrer(frame, person_box, face_box, padding_ratio=BLUR_PADDING_RATIO, kernel_size=BLUR_KERNEL_SIZE):
    x1, y1, x2, y2 = person_box
    person_w, person_h = x2 - x1, y2 - y1

    # turn relative face box into frame pixels
    face_x1 = x1 + int(face_box[0] * person_w)
    face_y1 = y1 + int(face_box[1] * person_h)
    face_x2 = x1 + int(face_box[2] * person_w)
    face_y2 = y1 + int(face_box[3] * person_h)

    # pad a bit but stay inside the person box
    pad_x = int((face_x2 - face_x1) * padding_ratio)
    pad_y = int((face_y2 - face_y1) * padding_ratio)
    fx1 = max(x1, face_x1 - pad_x)
    fy1 = max(y1, face_y1 - pad_y)
    fx2 = min(x2, face_x2 + pad_x)
    fy2 = min(y2, face_y2 + pad_y)

    if fx2 > fx1 and fy2 > fy1:
        frame[fy1:fy2, fx1:fx2] = cv2.blur(frame[fy1:fy2, fx1:fx2], kernel_size)
    return frame


def box_drawer(frame, person_box, label):
    x1, y1, x2, y2 = person_box
    color = (0, 255, 0) if label == "match" else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, LABELS.get(label, "unknown"), (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return frame


def cache_pruner(active_ids) -> None:
    # people who left the frame get re-checked when they come back
    for track_id in list(identity_cache):
        if track_id not in active_ids:
            del identity_cache[track_id]


def frame_processor(frame, frame_index, reference_embeddings, model=None,
                    draw_boxes=False, analyzer=None, scorer=None):
    track_kwargs = {"persist": True, "classes": [0], "conf": YOLO_CONF, "verbose": False}
    if model is None:
        track_kwargs["device"] = _device_resolver()
    results = (model or _yolo_loader()).track(frame, **track_kwargs)

    active_ids = set()
    for r in results:
        if r.boxes.id is None:
            continue
        for box, track_id_t in zip(r.boxes, r.boxes.id):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls != 0 or conf <= YOLO_CONF:
                continue

            track_id = int(track_id_t)
            active_ids.add(track_id)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                continue

            state = identity_cache.setdefault(track_id, {
                "status": "pending",
                "last_check": -FACE_RECHECK_INTERVAL,
                "face_box": None,
            })

            # only re-check the face every few frames
            if frame_index - state["last_check"] >= FACE_RECHECK_INTERVAL:
                state["last_check"] = frame_index
                crop = frame[y1:y2, x1:x2].copy()
                identity_tracker(track_id, crop, reference_embeddings,
                                 analyzer=analyzer, scorer=scorer)

            if state["status"] == "no_match" and state["face_box"] is not None:
                face_blurrer(frame, (x1, y1, x2, y2), state["face_box"])
            if draw_boxes:
                box_drawer(frame, (x1, y1, x2, y2), state["status"])

    cache_pruner(active_ids)
    return frame


def person_detector(video_path, output_path=None, reference_sources=FACES_DIR,
                    show_preview=False, draw_boxes=False, model=None,
                    analyzer=None, scorer=None, cancel_event=None, on_progress=None):
    identity_cache.clear()
    reference_embeddings = reference_loader(reference_sources, analyzer=analyzer)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Video couldn't be opened.")
        return None

    writer = None
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    frame_index = 0
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1

            frame = frame_processor(frame, frame_index, reference_embeddings, model=model,
                                    draw_boxes=draw_boxes, analyzer=analyzer, scorer=scorer)

            if writer is not None:
                writer.write(frame)
            if on_progress is not None:
                on_progress(frame_index)
            if show_preview:
                cv2.imshow("Person Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_preview:
            cv2.destroyAllWindows()
        identity_cache.clear()

    print("[INFO] Detection complete.")
    return output_path


if __name__ == "__main__":
    person_detector(MEDIA_DIR / "vlog_warehouse.mp4", show_preview=True, draw_boxes=True)
