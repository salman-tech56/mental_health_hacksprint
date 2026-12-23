"""Central configuration for the CalmPath FastAPI backend."""

import os
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
MULTIMODAL_MODELS_DIR = MODELS_DIR / "multimodal"
DB_PATH = Path(os.environ.get("CALMPATH_DB_PATH", str(DATA_DIR / "support.db")))

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MULTIMODAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)

APP_NAME = "CalmPath — Emotion-Aware Personalised Mental Health Support System"
APP_VERSION = "1.0.0"

# CORS configuration
_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_env_origins = os.environ.get("CORS_ORIGINS", "")
CORS_ORIGINS: List[str] = (
    [o.strip() for o in _env_origins.split(",") if o.strip()]
    if _env_origins.strip()
    else _default_origins
)

# Model artifact paths
GOEMOTIONS_MODEL_PATH = MODELS_DIR / "goemotions_multilabel.joblib"
DAIR_MODEL_PATH = MODELS_DIR / "dair_emotion_model.joblib"
REQUIREMENT_MODEL_PATH = MODELS_DIR / "requirement_model.joblib"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
DATASET_STATS_PATH = PROCESSED_DATA_DIR / "dataset_stats.json"

# Support Requirement dataset path
REQUIREMENTS_CSV_PATH = DATA_DIR / "support_requirements.csv"

# Privacy-by-design defaults
STORE_CONVERSATIONS_DEFAULT = False
SAVE_CAMERA_FRAMES_DEFAULT = False
MAX_MESSAGE_LENGTH = 2000
MIN_MESSAGE_LENGTH = 2
MAX_CAMERA_PAYLOAD_BYTES = 4 * 1024 * 1024  # 4 MB base64 cap

# Multimodal ONNX model paths
YUNET_MODEL_PATH = MULTIMODAL_MODELS_DIR / "face_detection_yunet_2023mar.onnx"
FERPLUS_MODEL_PATH = MULTIMODAL_MODELS_DIR / "emotion-ferplus-8.onnx"
SER_QUANTIZED_MODEL_PATH = MULTIMODAL_MODELS_DIR / "wav2vec2_ser_quantized.onnx"
SER_FP32_MODEL_PATH = MULTIMODAL_MODELS_DIR / "wav2vec2_ser.onnx"
SER_CONFIG_PATH = MULTIMODAL_MODELS_DIR / "ser_config.json"

# Voice audio validation limits
VOICE_TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_AUDIO_DURATION_SEC = 1.0
MAX_AUDIO_DURATION_SEC = 30.0
MIN_AUDIO_RMS_SILENCE = 0.004
VOICE_UNCERTAINTY_CONF_THRESHOLD = 0.42

# Transparent default fusion weights (text > voice > face; renormalized across available valid modalities)
FUSION_WEIGHTS = {
    "text": 0.55,
    "voice": 0.27,
    "face": 0.18,
}

# Confidence / uncertainty thresholds
REQUIREMENT_CONFIDENCE_THRESHOLD = float(os.environ.get("REQ_CONF_THRESHOLD", "0.34"))
EMOTION_UNCERTAINTY_ENTROPY = float(os.environ.get("EMO_ENTROPY_THRESHOLD", "2.6"))
