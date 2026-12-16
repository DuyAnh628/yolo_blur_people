from fastapi import APIRouter

from api.schemas import HealthResponse, ModelInfoResponse
from core.config import (
    DEVICE,
    FACE_CONF,
    FACE_MAX_DIM,
    FACE_SIMILARITY_THRESHOLD,
    ONNX_PROVIDERS,
    YOLO_CONF,
    YOLO_MODEL_PATH,
)

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@router.get("/models/info", response_model=ModelInfoResponse)
def model_info():
    # read directly from config so this endpoint stays instant and GPU-free
    return ModelInfoResponse(
        yolo_model=YOLO_MODEL_PATH.name,
        yolo_model_exists=YOLO_MODEL_PATH.exists(),
        device=DEVICE,
        yolo_conf=YOLO_CONF,
        face_conf=FACE_CONF,
        face_max_dim=FACE_MAX_DIM,
        face_similarity_threshold=FACE_SIMILARITY_THRESHOLD,
        onnx_providers=ONNX_PROVIDERS,
    )
