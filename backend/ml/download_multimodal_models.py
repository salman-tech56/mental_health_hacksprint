"""Download lightweight pretrained ONNX models for Facial Expression & Voice Emotion Recognition.

Models:
1. Facial Expression Recognition: `onnxmodelzoo/emotion-ferplus-8` (FER+, 8 classes, ~35 MB)
2. Speech Emotion Recognition: `onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX`
   (Wav2Vec2-base fine-tuned on IEMOCAP, 4 classes: neutral, happy, angry, sad).
   Prefers quantized INT8 ONNX (`model_quantized.onnx`) if available on HuggingFace,
   otherwise falls back to FP32 `model.onnx` (~379 MB).

Saves SHA-256 manifest to `backend/models/multimodal/model_manifest.json`.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

import requests

MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "multimodal"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "CalmPath-Multimodal-Academic/1.0"}

YUNET_CANDIDATES: List[Tuple[str, str]] = [
    (
        "face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ),
    (
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
]

FERPLUS_CANDIDATES: List[Tuple[str, str]] = [
    (
        "emotion-ferplus-8.onnx",
        "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
    ),
    (
        "emotion-ferplus-8.onnx",
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    ),
]

SER_BASE = "https://huggingface.co/onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX/resolve/main"
SER_META_FILES = [
    ("ser_config.json", f"{SER_BASE}/config.json"),
    ("ser_preprocessor_config.json", f"{SER_BASE}/preprocessor_config.json"),
]
SER_MODEL_CANDIDATES: List[Tuple[str, str]] = [
    ("wav2vec2_ser_quantized.onnx", f"{SER_BASE}/onnx/model_quantized.onnx"),
    ("wav2vec2_ser.onnx", f"{SER_BASE}/onnx/model.onnx"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path, timeout: int = 180) -> Dict[str, Any]:
    if dest.exists() and dest.stat().st_size > 1024:
        return {
            "status": "cached",
            "url": url,
            "file": dest.name,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=timeout, allow_redirects=True) as r:
            if r.status_code != 200:
                return {"status": "http_error", "code": r.status_code, "url": url, "file": dest.name}
            tmp = dest.with_suffix(dest.suffix + ".part")
            total = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=131072):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
            if total < 500:
                tmp.unlink(missing_ok=True)
                return {"status": "too_small", "bytes": total, "url": url, "file": dest.name}
            tmp.replace(dest)
            return {
                "status": "downloaded",
                "url": url,
                "file": dest.name,
                "bytes": total,
                "sha256": sha256_file(dest),
            }
    except Exception as exc:
        return {"status": "failed", "url": url, "file": dest.name, "error": str(exc)}


def main() -> int:
    manifest: Dict[str, Any] = {"yunet": {}, "ferplus": {}, "wav2vec2_ser": {}}

    print("=== Downloading YuNet Face Detector ONNX Model ===")
    yn_ok = False
    for fname, url in YUNET_CANDIDATES:
        res = download_url(url, MODELS_DIR / fname)
        print(f"  [{res['status']}] {fname} <- {url} ({res.get('bytes', res.get('code', res.get('error')))})")
        if res["status"] in ("downloaded", "cached"):
            manifest["yunet"] = res
            yn_ok = True
            break
    if not yn_ok:
        manifest["yunet"] = {"status": "failed"}

    print("\n=== Downloading FER+ Facial Expression ONNX Model ===")
    fer_ok = False
    for fname, url in FERPLUS_CANDIDATES:
        res = download_url(url, MODELS_DIR / fname)
        print(f"  [{res['status']}] {fname} <- {url} ({res.get('bytes', res.get('code', res.get('error')))})")
        if res["status"] in ("downloaded", "cached"):
            manifest["ferplus"] = res
            fer_ok = True
            break
    if not fer_ok:
        manifest["ferplus"] = {"status": "failed"}

    print("\n=== Downloading Wav2Vec2 Speech Emotion Recognition ONNX Config ===")
    meta_results = {}
    for fname, url in SER_META_FILES:
        res = download_url(url, MODELS_DIR / fname, timeout=60)
        print(f"  [{res['status']}] {fname}: {res.get('bytes', res.get('code', res.get('error')))}")
        meta_results[fname] = res
    manifest["wav2vec2_ser"]["meta"] = meta_results

    print("\n=== Downloading Wav2Vec2 Speech Emotion Recognition ONNX Weights ===")
    ser_ok = False
    for fname, url in SER_MODEL_CANDIDATES:
        res = download_url(url, MODELS_DIR / fname, timeout=300)
        mb = round(res["bytes"] / (1024 * 1024), 2) if "bytes" in res else None
        print(f"  [{res['status']}] {fname}: {f'{mb} MB' if mb else res.get('code', res.get('error'))}")
        if res["status"] in ("downloaded", "cached"):
            manifest["wav2vec2_ser"]["model"] = res
            ser_ok = True
            break
    if not ser_ok:
        manifest["wav2vec2_ser"]["model"] = {"status": "failed"}

    manifest_path = MODELS_DIR / "model_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved manifest -> {manifest_path}")
    return 0 if (fer_ok and ser_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
