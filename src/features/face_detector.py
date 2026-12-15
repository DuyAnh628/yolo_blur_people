from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from core.config import FACE_CONF, FACE_MAX_DIM, FACES_DIR, ONNX_PROVIDERS


class FaceDetection(NamedTuple):
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    confidence: float


class FaceResult(NamedTuple):
    embedding: np.ndarray
    bbox: tuple[int, int, int, int]
    confidence: float


@lru_cache(maxsize=1)
def _retina_loader():
    from uniface import RetinaFace

    return RetinaFace(providers=ONNX_PROVIDERS, confidence_threshold=FACE_CONF)


@lru_cache(maxsize=1)
def _adaface_loader():
    from uniface import AdaFace

    return AdaFace(providers=ONNX_PROVIDERS)


@lru_cache(maxsize=1)
def _landmarker_loader():
    from uniface.landmark import Landmark106

    return Landmark106(providers=ONNX_PROVIDERS)


def _image_loader(image: str | Path | np.ndarray) -> np.ndarray | None:
    if isinstance(image, (str, Path)):
        return cv2.imread(str(image))
    return image


def face_detector(
    image: str | Path | np.ndarray,
    max_dim: int | None = FACE_MAX_DIM,
    max_faces: int | None = None,
    detector=None,
) -> list[FaceDetection]:
    img = _image_loader(image)
    if img is None:
        return []

    scale = 1.0
    scaled = img
    if max_dim is not None:
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            scaled = cv2.resize(img, (int(w * scale), int(h * scale)))
    faces = (detector or _retina_loader()).detect(scaled)
    if not faces:
        return []

    faces = sorted(faces, key=lambda f: f.confidence, reverse=True)
    if max_faces is not None:
        faces = faces[:max_faces]

    return [
        FaceDetection(
            bbox=tuple(int(round(coord / scale)) for coord in f.bbox),
            landmarks=np.asarray(f.landmarks, dtype=np.float32) / scale,
            confidence=float(f.confidence),
        )
        for f in faces
    ]


def face_embedder(
    image: str | Path | np.ndarray,
    landmarks: np.ndarray,
    recognizer=None,
) -> np.ndarray | None:
    img = _image_loader(image)
    if img is None:
        return None
    return (recognizer or _adaface_loader()).get_normalized_embedding(img, landmarks)


def face_analyzer(
    image: str | Path | np.ndarray,
    max_dim: int | None = FACE_MAX_DIM,
    max_faces: int | None = None,
    detector=None,
    recognizer=None,
) -> list[FaceResult]:
    img = _image_loader(image)
    if img is None:
        return []

    detections = face_detector(img, max_dim=max_dim, max_faces=max_faces, detector=detector)
    if not detections:
        return []

    rec = recognizer or _adaface_loader()
    return [
        FaceResult(
            embedding=rec.get_normalized_embedding(img, det.landmarks),
            bbox=det.bbox,
            confidence=det.confidence,
        )
        for det in detections
    ]


def landmark_detector(
    image: str | Path | np.ndarray,
    max_dim: int | None = FACE_MAX_DIM,
    max_faces: int | None = None,
    detector=None,
    landmarker=None,
) -> list[dict]:
    img = _image_loader(image)
    if img is None:
        return []

    detections = face_detector(img, max_dim=max_dim, max_faces=max_faces, detector=detector)
    if not detections:
        return []

    lm = landmarker or _landmarker_loader()
    results = []
    for det in detections:
        landmarks = lm.get_landmarks(img, det.bbox)
        results.append(
            {
                "contour": landmarks[0:33],
                "left_eyebrow": landmarks[33:42],
                "right_eyebrow": landmarks[42:51],
                "nose": landmarks[51:63],
                "left_eye": landmarks[63:72],
                "right_eye": landmarks[76:84],
                "mouth": landmarks[87:106],
            }
        )
    return results


if __name__ == "__main__":
    from uniface.face_utils import compute_similarity

    res1 = face_analyzer(FACES_DIR / "face_1.png", max_faces=1)
    res2 = face_analyzer(FACES_DIR / "face_2.png", max_faces=1)
    if res1 and res2:
        score = compute_similarity(res1[0].embedding, res2[0].embedding, normalized=True)
        print(f"{score:+.3f}", "match" if score > 0.4 else "no match")
