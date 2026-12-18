from typing import Literal

from pydantic import BaseModel

JobStatus = Literal["uploaded", "queued", "processing", "done", "cancelled", "failed"]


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


class VideoUploadResponse(BaseModel):
    video_id: str
    status: JobStatus
    total_frames: int
    faces_count: int


class FacesUpdateResponse(BaseModel):
    video_id: str
    faces_count: int


class JobStatusResponse(BaseModel):
    video_id: str
    status: JobStatus
    frames_done: int
    total_frames: int
    progress_pct: float
    error: str | None = None
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    message: str
