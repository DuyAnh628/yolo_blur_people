from pathlib import Path

# Directories & paths
BASE_DIR = Path(__file__).resolve().parents[2]
ASSETS_DIR = BASE_DIR / "assets"
FACES_DIR = ASSETS_DIR / "images"
MODELS_DIR = BASE_DIR / "models"
YOLO_MODEL_PATH = MODELS_DIR / "yolo26n.pt"
MEDIA_DIR = ASSETS_DIR / "media"
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = STORAGE_DIR / "yoloblur.db"

# API / server
APP_NAME = "YoloBlur"
APP_VERSION = "0.1.0"
API_HOST = "127.0.0.1"
API_PORT = 8000
CORS_ORIGINS = ["*"]

# Vision / detection
DEVICE = "auto"  # "auto" | "cpu" | "cuda"
YOLO_CONF = 0.2
FACE_CONF = 0.4
FACE_MAX_DIM = 640
FACE_SIMILARITY_THRESHOLD = 0.15
FACE_RECHECK_INTERVAL = 3
BLUR_KERNEL_SIZE = (31, 31)
BLUR_PADDING_RATIO = 0.3
ONNX_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
