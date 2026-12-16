from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class ModelInfoResponse(BaseModel):
    yolo_model: str
    yolo_model_exists: bool
    device: str
    yolo_conf: float
    face_conf: float
    face_max_dim: int
    face_similarity_threshold: float
    onnx_providers: list[str]
