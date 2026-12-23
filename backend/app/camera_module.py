"""Facial Expression Recognition Module using OpenCV YuNet (FaceDetectorYN) + FER+ ONNX Runtime.

PRIVACY & ETHICS GUARANTEES:
- Disabled by default; runs only after explicit user consent.
- Decodes and processes frames strictly IN MEMORY (never saves images/videos to disk).
- Detects visible facial expression categories only — never diagnoses psychological conditions.
- Handles no-face, single-face, and multiple-face frames transparently.
- Returns genuine ONNX Runtime softmax probabilities (never fabricated or random).
"""

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import FERPLUS_MODEL_PATH, MAX_CAMERA_PAYLOAD_BYTES, YUNET_MODEL_PATH

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore
    HAS_CV2 = False

try:
    import onnxruntime as ort  # type: ignore
    HAS_ORT = True
except Exception:
    ort = None  # type: ignore
    HAS_ORT = False

# Official ONNX Model Zoo FER+ 8-class label order
FERPLUS_LABELS: List[str] = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
]

CAMERA_DISCLAIMER = (
    "Facial expression snapshots describe visible facial muscle patterns only. "
    "They are optional, processed temporarily in memory, never saved to disk, "
    "never used to diagnose psychological conditions, and always secondary to your own words."
)

LOW_CONF_THRESHOLD = 0.38
FACE_SCORE_THRESHOLD = 0.65


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp), 1e-12)


class CameraExpressionService:
    def __init__(
        self,
        model_path: Path = FERPLUS_MODEL_PATH,
        yunet_path: Path = YUNET_MODEL_PATH,
    ) -> None:
        self.model_path = model_path
        self.yunet_path = yunet_path
        self._session = None
        self._input_name: Optional[str] = None
        self._detector = None
        self._detector_mode: str = "none"
        self._init_error: str = ""
        self._load_engine()

    def _load_engine(self) -> None:
        if not HAS_CV2:
            self._init_error = "OpenCV (opencv-python-headless) is not installed."
            return
        if not HAS_ORT:
            self._init_error = "ONNX Runtime (onnxruntime) is not installed."
            return
        if not self.model_path.exists():
            self._init_error = (
                f"FER+ ONNX model file not found at {self.model_path.name}. "
                "Run backend/ml/download_multimodal_models.py."
            )
            return

        # Prefer OpenCV 5.x native YuNet DNN face detector (far more accurate than Haar)
        if hasattr(cv2, "FaceDetectorYN") and self.yunet_path.exists():
            try:
                self._detector = cv2.FaceDetectorYN.create(
                    model=str(self.yunet_path),
                    config="",
                    input_size=(320, 320),
                    score_threshold=FACE_SCORE_THRESHOLD,
                    nms_threshold=0.3,
                    top_k=5000,
                )
                self._detector_mode = "yunet"
            except Exception as exc:
                self._init_error = f"Failed to load YuNet face detector: {exc}"
                return
        elif hasattr(cv2, "CascadeClassifier"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                self._init_error = "OpenCV Haar cascade XML failed to load."
                return
            self._detector = cascade
            self._detector_mode = "haar"
        else:
            self._init_error = (
                f"YuNet face detector model ({self.yunet_path.name}) not found. "
                "Run backend/ml/download_multimodal_models.py."
            )
            return

        try:
            self._session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._init_error = ""
        except Exception as exc:
            self._session = None
            self._init_error = f"Failed to initialize FER+ ONNX session: {exc}"

    @property
    def available(self) -> bool:
        return self._session is not None and self._detector is not None

    @property
    def engine_name(self) -> str:
        if self.available:
            det_name = "YuNet (FaceDetectorYN)" if self._detector_mode == "yunet" else "Haar Cascade"
            return f"OpenCV {det_name} + FER+ (ONNX Runtime CPU)"
        return f"Unavailable ({self._init_error or 'not initialized'})"

    def status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "engine": self.engine_name,
            "detector_mode": self._detector_mode,
            "model_name": "emotion-ferplus-8.onnx" if self.available else None,
            "labels": FERPLUS_LABELS if self.available else [],
            "opencv_installed": HAS_CV2,
            "opencv_version": getattr(cv2, "__version__", None) if HAS_CV2 else None,
            "onnxruntime_installed": HAS_ORT,
            "yunet_file_present": self.yunet_path.exists(),
            "model_file_present": self.model_path.exists(),
            "saves_images": False,
            "default_enabled": False,
            "disclaimer": CAMERA_DISCLAIMER,
            "error": self._init_error if not self.available else "",
        }

    def _detect_faces(self, frame_bgr: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        h, w = frame_bgr.shape[:2]
        if self._detector_mode == "yunet":
            self._detector.setInputSize((w, h))
            _, raw_faces = self._detector.detect(frame_bgr)
            if raw_faces is None or len(raw_faces) == 0:
                return []
            boxes: List[Tuple[int, int, int, int, float]] = []
            for row in raw_faces:
                x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                det_score = float(row[-1])
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)
                if bw >= 32 and bh >= 32:
                    boxes.append((x, y, bw, bh, det_score))
            return boxes

        gray_eq = cv2.equalizeHist(gray)
        faces = self._detector.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
        )
        return [(int(x), int(y), int(bw), int(bh), 1.0) for (x, y, bw, bh) in faces]

    def _preprocess_face(self, gray: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        pad = int(0.08 * max(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(gray.shape[1], x + w + pad)
        y2 = min(gray.shape[0], y + h + pad)
        crop = gray[y1:y2, x1:x2]
        resized = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        # Official FER+ ONNX expects float32 pixel intensities [0..255] shape (1, 1, 64, 64)
        return resized.astype(np.float32).reshape(1, 1, 64, 64)

    def _score_face(self, gray: np.ndarray, box: Tuple[int, int, int, int, float]) -> Dict[str, Any]:
        x, y, w, h, det_score = box
        inp = self._preprocess_face(gray, (x, y, w, h))
        logits = self._session.run(None, {self._input_name: inp})[0][0]
        probs = _softmax(np.asarray(logits, dtype=np.float32))
        order = np.argsort(probs)[::-1]
        dominant = FERPLUS_LABELS[int(order[0])]
        confidence = float(probs[int(order[0])])
        expressions = {
            FERPLUS_LABELS[i]: round(float(probs[i]), 4)
            for i in range(len(FERPLUS_LABELS))
        }
        top_expressions = [
            {"label": FERPLUS_LABELS[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in order
        ]
        return {
            "bbox": {"x": x, "y": y, "w": w, "h": h},
            "detection_confidence": round(det_score, 4),
            "area": w * h,
            "dominant_expression": dominant,
            "confidence": round(confidence, 4),
            "uncertain": bool(confidence < LOW_CONF_THRESHOLD),
            "expressions": expressions,
            "top_expressions": top_expressions,
        }

    def analyze_base64_frame(self, image_base64: str) -> Dict[str, Any]:
        """Decode a single base64 JPEG/PNG frame in memory and run YuNet + FER+ ONNX inference."""
        if not image_base64 or not isinstance(image_base64, str):
            return {"ok": False, "error": "No image frame provided.", "disclaimer": CAMERA_DISCLAIMER}
        if len(image_base64) > MAX_CAMERA_PAYLOAD_BYTES:
            return {"ok": False, "error": "Image payload exceeds the 4 MB limit.", "disclaimer": CAMERA_DISCLAIMER}
        if not self.available:
            return {
                "ok": False,
                "error": f"Facial expression model unavailable: {self._init_error}",
                "engine": self.engine_name,
                "saved_to_disk": False,
                "disclaimer": CAMERA_DISCLAIMER,
            }

        raw_b64 = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
        try:
            img_bytes = base64.b64decode(raw_b64)
            np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception:
            return {"ok": False, "error": "Invalid image data; send a valid JPEG or PNG frame.", "disclaimer": CAMERA_DISCLAIMER}

        if frame is None or frame.size == 0:
            return {"ok": False, "error": "Could not decode image frame.", "disclaimer": CAMERA_DISCLAIMER}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self._detect_faces(frame, gray)

        if len(boxes) == 0:
            return {
                "ok": False,
                "face_detected": False,
                "face_count": 0,
                "engine": self.engine_name,
                "error": "No face detected. Ensure good front lighting and keep your face centered in the preview.",
                "saved_to_disk": False,
                "disclaimer": CAMERA_DISCLAIMER,
            }

        scored_faces = [self._score_face(gray, box) for box in boxes]
        scored_faces.sort(key=lambda f: f["area"], reverse=True)
        primary = scored_faces[0]

        multiple_faces = len(scored_faces) > 1
        warning = (
            f"Detected {len(scored_faces)} faces; showing expression for the largest/closest face. "
            "For best accuracy, only one person should appear in frame."
            if multiple_faces
            else ""
        )

        return {
            "ok": True,
            "engine": self.engine_name,
            "model_name": "emotion-ferplus-8.onnx",
            "face_detected": True,
            "face_count": len(scored_faces),
            "multiple_faces": multiple_faces,
            "warning": warning,
            "dominant_expression": primary["dominant_expression"],
            "confidence": primary["confidence"],
            "uncertain": primary["uncertain"],
            "expressions": primary["expressions"],
            "top_expressions": primary["top_expressions"],
            "all_faces": [
                {
                    "bbox": f["bbox"],
                    "detection_confidence": f["detection_confidence"],
                    "dominant_expression": f["dominant_expression"],
                    "confidence": f["confidence"],
                    "uncertain": f["uncertain"],
                }
                for f in scored_faces
            ],
            "saved_to_disk": False,
            "disclaimer": CAMERA_DISCLAIMER,
        }
