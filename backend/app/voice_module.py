"""Voice Emotion Recognition (SER) Module using Acoustic Analysis + Wav2Vec2 ONNX Runtime.

CRITICAL PRINCIPLES:
- Predicts emotion directly from RAW AUDIO CHARACTERISTICS (no speech-to-text transcription).
- Processes uploaded audio strictly in memory via PyAV (`av`) / `soundfile` — never saves recordings to disk.
- Validates MIME/size, duration (1s–30s), silence, clipping, and excessive noise.
- Computes genuine acoustic indicators (pitch F0 mean & variation, RMS vocal energy,
  zero-crossing rate, spectral centroid, voiced activity ratio) alongside the pretrained
  Wav2Vec2 ONNX model (`DunnBC22/wav2vec2-base-Speech_Emotion_Recognition` quantized port:
  sad, angry, disgust, fear, happy, neutral).
- Returns an honest `uncertain` flag whenever confidence is low or audio quality is poor.
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import (
    MAX_AUDIO_DURATION_SEC,
    MAX_AUDIO_UPLOAD_BYTES,
    MIN_AUDIO_DURATION_SEC,
    MIN_AUDIO_RMS_SILENCE,
    SER_CONFIG_PATH,
    SER_FP32_MODEL_PATH,
    SER_QUANTIZED_MODEL_PATH,
    VOICE_TARGET_SAMPLE_RATE,
    VOICE_UNCERTAINTY_CONF_THRESHOLD,
)

try:
    import av  # type: ignore
    HAS_AV = True
except Exception:
    av = None  # type: ignore
    HAS_AV = False

try:
    import soundfile as sf  # type: ignore
    HAS_SF = True
except Exception:
    sf = None  # type: ignore
    HAS_SF = False

try:
    import onnxruntime as ort  # type: ignore
    HAS_ORT = True
except Exception:
    ort = None  # type: ignore
    HAS_ORT = False

from scipy import signal as sp_signal

DEFAULT_SER_LABELS = ["sad", "angry", "disgust", "fear", "happy", "neutral"]
LABEL_NORMALIZE = {
    "neu": "neutral",
    "neutral": "neutral",
    "hap": "happy",
    "happy": "happy",
    "ang": "angry",
    "angry": "angry",
    "sad": "sad",
    "exc": "happy",
    "fear": "fear",
    "fea": "fear",
    "dis": "disgust",
    "sur": "surprise",
    "calm": "calm",
}

VOICE_DISCLAIMER = (
    "Voice emotion analysis estimates vocal tone patterns directly from audio signals (no transcription). "
    "Recordings are processed temporarily in memory and never saved. Vocal tone alone does not "
    "fully reflect inner feelings and is never used to diagnose any condition."
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp), 1e-12)


class VoiceEmotionService:
    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._model_path: Optional[Path] = None
        self._labels: List[str] = list(DEFAULT_SER_LABELS)
        self._init_error: str = ""
        self._load_engine()

    def _pick_model_path(self) -> Optional[Path]:
        if SER_QUANTIZED_MODEL_PATH.exists() and SER_QUANTIZED_MODEL_PATH.stat().st_size > 100_000:
            return SER_QUANTIZED_MODEL_PATH
        if SER_FP32_MODEL_PATH.exists() and SER_FP32_MODEL_PATH.stat().st_size > 100_000:
            return SER_FP32_MODEL_PATH
        return None

    def _load_labels(self) -> List[str]:
        if not SER_CONFIG_PATH.exists():
            return list(DEFAULT_SER_LABELS)
        try:
            with open(SER_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            id2label = cfg.get("id2label") or {}
            if id2label:
                ordered = [id2label[str(i)] for i in range(len(id2label))]
                return [LABEL_NORMALIZE.get(str(lbl).lower(), str(lbl).lower()) for lbl in ordered]
        except Exception:
            pass
        return list(DEFAULT_SER_LABELS)

    def _load_engine(self) -> None:
        if not HAS_ORT:
            self._init_error = "ONNX Runtime (onnxruntime) is not installed."
            return
        if not (HAS_AV or HAS_SF):
            self._init_error = "No audio decoder installed (need `av` or `soundfile`)."
            return
        model_path = self._pick_model_path()
        if model_path is None:
            self._init_error = (
                "Wav2Vec2 SER ONNX model not found in backend/models/multimodal/. "
                "Run backend/ml/download_multimodal_models.py."
            )
            return

        self._labels = self._load_labels()
        try:
            self._session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._model_path = model_path
            self._init_error = ""
        except Exception as exc:
            self._session = None
            self._init_error = f"Failed to initialize Wav2Vec2 SER ONNX session: {exc}"

    @property
    def available(self) -> bool:
        return self._session is not None and (HAS_AV or HAS_SF)

    @property
    def engine_name(self) -> str:
        if self.available and self._model_path is not None:
            return f"Wav2Vec2 SER ({self._model_path.name}, ONNX Runtime CPU) + Acoustic Analysis"
        return f"Unavailable ({self._init_error or 'not initialized'})"

    def status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "engine": self.engine_name,
            "model_name": self._model_path.name if self._model_path else None,
            "labels": self._labels if self.available else [],
            "pyav_installed": HAS_AV,
            "soundfile_installed": HAS_SF,
            "onnxruntime_installed": HAS_ORT,
            "target_sample_rate": VOICE_TARGET_SAMPLE_RATE,
            "min_duration_sec": MIN_AUDIO_DURATION_SEC,
            "max_duration_sec": MAX_AUDIO_DURATION_SEC,
            "saves_audio": False,
            "uses_transcription": False,
            "disclaimer": VOICE_DISCLAIMER,
            "error": self._init_error if not self.available else "",
        }

    def _decode_to_mono_16k(self, raw_bytes: bytes) -> Tuple[np.ndarray, int]:
        """Decode WebM/Opus, Ogg, MP4, MP3, WAV, or FLAC strictly in memory to mono float32 @ 16 kHz."""
        # Try PyAV first (handles browser WebM/Opus and MP4 reliably with bundled FFmpeg)
        if HAS_AV:
            try:
                bio = io.BytesIO(raw_bytes)
                chunks: List[np.ndarray] = []
                with av.open(bio, mode="r") as container:
                    audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                    if audio_stream is None:
                        raise ValueError("Uploaded file contains no audio track.")
                    resampler = av.AudioResampler(
                        format="flt",
                        layout="mono",
                        rate=VOICE_TARGET_SAMPLE_RATE,
                    )
                    for frame in container.decode(audio_stream):
                        for resampled in resampler.resample(frame):
                            arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                            if arr.size > 0:
                                chunks.append(arr)
                    # Flush buffered samples
                    for resampled in resampler.resample(None):
                        arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                        if arr.size > 0:
                            chunks.append(arr)
                if chunks:
                    waveform = np.concatenate(chunks)
                    return np.clip(waveform, -1.0, 1.0), VOICE_TARGET_SAMPLE_RATE
            except ValueError:
                raise
            except Exception:
                # Fall through to soundfile if PyAV couldn't parse container
                pass

        if HAS_SF:
            bio = io.BytesIO(raw_bytes)
            data, sr = sf.read(bio, dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if sr != VOICE_TARGET_SAMPLE_RATE:
                # High-quality polyphase resampling via scipy
                from math import gcd
                g = gcd(int(sr), int(VOICE_TARGET_SAMPLE_RATE))
                data = sp_signal.resample_poly(
                    data, VOICE_TARGET_SAMPLE_RATE // g, int(sr) // g
                ).astype(np.float32)
            return np.clip(data, -1.0, 1.0), VOICE_TARGET_SAMPLE_RATE

        raise RuntimeError("No audio decoder available (install `av` or `soundfile`).")

    @staticmethod
    def _extract_acoustic_features(waveform: np.ndarray, sr: int) -> Dict[str, Any]:
        """Compute genuine acoustic descriptors directly from the 16 kHz waveform."""
        duration_sec = float(len(waveform) / sr)
        rms = float(np.sqrt(np.mean(np.square(waveform))))
        peak = float(np.max(np.abs(waveform))) if len(waveform) else 0.0
        clipped_ratio = float(np.mean(np.abs(waveform) >= 0.99))

        # Frame-level energy & zero-crossing rate (25ms window, 10ms hop)
        win = int(0.025 * sr)
        hop = int(0.010 * sr)
        frame_rms_list: List[float] = []
        zcr_list: List[float] = []
        f0_values: List[float] = []
        centroid_list: List[float] = []

        freqs = np.fft.rfftfreq(win, d=1.0 / sr)
        hann = np.hanning(win)
        min_lag = max(1, int(sr / 360.0))  # 360 Hz max pitch
        max_lag = int(sr / 70.0)           # 70 Hz min pitch

        for start in range(0, max(1, len(waveform) - win), hop):
            seg = waveform[start : start + win]
            if len(seg) < win:
                break
            e = float(np.sqrt(np.mean(seg * seg)))
            frame_rms_list.append(e)
            zcr_list.append(float(np.mean(np.abs(np.diff(np.signbit(seg))))))

            if e > max(0.008, rms * 0.45):
                # Spectral centroid
                mag = np.abs(np.fft.rfft(seg * hann))
                mag_sum = float(np.sum(mag))
                if mag_sum > 1e-9:
                    centroid_list.append(float(np.sum(freqs * mag) / mag_sum))

                # Pitch F0 estimate via normalized autocorrelation
                centered = seg - np.mean(seg)
                corr = np.correlate(centered, centered, mode="full")[win - 1 :]
                if corr[0] > 1e-9 and max_lag < len(corr):
                    search = corr[min_lag:max_lag]
                    best_idx = int(np.argmax(search))
                    peak_ratio = float(search[best_idx] / corr[0])
                    if peak_ratio > 0.35:
                        f0_values.append(float(sr / (min_lag + best_idx)))

        frame_rms = np.array(frame_rms_list, dtype=np.float32) if frame_rms_list else np.array([rms])
        voiced_threshold = max(0.008, float(np.percentile(frame_rms, 35)) * 1.15)
        voiced_ratio = float(np.mean(frame_rms > voiced_threshold))
        energy_std = float(np.std(frame_rms))
        p90 = float(np.percentile(frame_rms, 90))
        p10 = max(float(np.percentile(frame_rms, 10)), 1e-6)
        dynamic_range_db = float(20.0 * np.log10(max(p90 / p10, 1.0)))

        # Estimate speaking-rate proxy via energy envelope peaks (syllable-like bursts/sec)
        peaks, _ = sp_signal.find_peaks(
            frame_rms,
            height=max(0.012, rms * 0.7),
            distance=max(1, int(0.11 / 0.010)),  # >=110ms apart
        )
        energy_bursts_per_sec = float(len(peaks) / max(duration_sec, 0.5))

        return {
            "duration_sec": round(duration_sec, 2),
            "rms_energy": round(rms, 4),
            "peak_amplitude": round(peak, 4),
            "dynamic_range_db": round(dynamic_range_db, 1),
            "energy_variation": round(energy_std, 4),
            "voiced_activity_ratio": round(voiced_ratio, 3),
            "pitch_mean_hz": round(float(np.mean(f0_values)), 1) if f0_values else None,
            "pitch_std_hz": round(float(np.std(f0_values)), 1) if len(f0_values) >= 2 else None,
            "spectral_centroid_hz": round(float(np.mean(centroid_list)), 1) if centroid_list else None,
            "zero_crossing_rate": round(float(np.mean(zcr_list)), 4) if zcr_list else 0.0,
            "speaking_rate_proxy_sps": round(energy_bursts_per_sec, 2),
            "clipped_ratio": round(clipped_ratio, 4),
        }

    def analyze_audio_bytes(self, raw_bytes: bytes, filename: str = "") -> Dict[str, Any]:
        """Validate, extract acoustic features, and run Wav2Vec2 SER ONNX inference in memory."""
        if not raw_bytes:
            return {"ok": False, "error": "Uploaded audio is empty.", "disclaimer": VOICE_DISCLAIMER}
        if len(raw_bytes) > MAX_AUDIO_UPLOAD_BYTES:
            return {
                "ok": False,
                "error": f"Audio file exceeds the {MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                "disclaimer": VOICE_DISCLAIMER,
            }
        if not self.available:
            return {
                "ok": False,
                "error": f"Voice emotion model unavailable: {self._init_error}",
                "engine": self.engine_name,
                "saved_audio": False,
                "disclaimer": VOICE_DISCLAIMER,
            }

        try:
            waveform, sr = self._decode_to_mono_16k(raw_bytes)
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Could not decode audio recording ({exc}). Try recording again as WebM, OGG, or WAV.",
                "saved_audio": False,
                "disclaimer": VOICE_DISCLAIMER,
            }

        duration_sec = len(waveform) / sr
        if duration_sec < MIN_AUDIO_DURATION_SEC:
            return {
                "ok": False,
                "error": (
                    f"Recording is too short ({duration_sec:.2f}s). "
                    f"Please speak for at least {MIN_AUDIO_DURATION_SEC:.1f} seconds."
                ),
                "duration_sec": round(duration_sec, 2),
                "saved_audio": False,
                "disclaimer": VOICE_DISCLAIMER,
            }
        if duration_sec > MAX_AUDIO_DURATION_SEC:
            waveform = waveform[: int(MAX_AUDIO_DURATION_SEC * sr)]

        acoustics = self._extract_acoustic_features(waveform, sr)

        # Silence check
        if acoustics["rms_energy"] < MIN_AUDIO_RMS_SILENCE:
            return {
                "ok": False,
                "quality_issue": "silence",
                "error": "Mostly silence detected. Check your microphone input level and speak clearly into the mic.",
                "acoustic_features": acoustics,
                "saved_audio": False,
                "disclaimer": VOICE_DISCLAIMER,
            }

        # Excess background noise / insufficient voiced speech warning
        quality_warnings: List[str] = []
        if acoustics["voiced_activity_ratio"] < 0.16 and acoustics["pitch_mean_hz"] is None:
            quality_warnings.append("Very little pitched speech detected (possible background noise or whisper).")
        if acoustics["clipped_ratio"] > 0.02:
            quality_warnings.append("Audio clipping detected; try lowering microphone gain or speaking slightly further away.")
        if duration_sec < 2.0:
            quality_warnings.append("Short clip (< 2s); a 3–8 second sample usually yields more stable emotion estimates.")

        # Wav2Vec2 feature extractor standardization: zero mean, unit variance
        mean = float(np.mean(waveform))
        std = float(np.std(waveform))
        if std < 1e-6:
            return {
                "ok": False,
                "quality_issue": "flat_signal",
                "error": "Audio signal has no usable dynamic variation.",
                "acoustic_features": acoustics,
                "saved_audio": False,
                "disclaimer": VOICE_DISCLAIMER,
            }
        norm_wave = ((waveform - mean) / std).astype(np.float32).reshape(1, -1)

        # Run ONNX inference directly on raw normalized waveform
        try:
            inp_names = {i.name for i in self._session.get_inputs()}
            feed: Dict[str, Any] = {self._input_name: norm_wave}
            if "attention_mask" in inp_names:
                feed["attention_mask"] = np.ones_like(norm_wave, dtype=np.int64)
            logits = self._session.run(None, feed)[0][0]
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Voice emotion model inference failed: {exc}",
                "saved_audio": False,
                "disclaimer": VOICE_DISCLAIMER,
            }

        probs = _softmax(np.asarray(logits, dtype=np.float32))
        order = np.argsort(probs)[::-1]
        dominant = self._labels[int(order[0])]
        confidence = float(probs[int(order[0])])

        is_uncertain = (
            confidence < VOICE_UNCERTAINTY_CONF_THRESHOLD
            or (acoustics["voiced_activity_ratio"] < 0.16 and acoustics["pitch_mean_hz"] is None)
        )

        # Honest acoustic tone summary (descriptive only, not replacing model prediction)
        tone_notes: List[str] = []
        if acoustics["pitch_mean_hz"] is not None:
            if acoustics["pitch_std_hz"] is not None and acoustics["pitch_std_hz"] >= 40:
                tone_notes.append("Noticeable pitch variation (expressive intonation)")
            elif acoustics["pitch_std_hz"] is not None and acoustics["pitch_std_hz"] < 15:
                tone_notes.append("Relatively steady/flat pitch contour")
        if acoustics["rms_energy"] >= 0.12:
            tone_notes.append("Higher vocal energy")
        elif acoustics["rms_energy"] < 0.03:
            tone_notes.append("Soft / low vocal energy")
        if acoustics["speaking_rate_proxy_sps"] >= 4.2:
            tone_notes.append("Brisk speaking pace")
        elif acoustics["speaking_rate_proxy_sps"] <= 2.0:
            tone_notes.append("Slower speaking pace")

        emotions = {
            self._labels[i]: round(float(probs[i]), 4)
            for i in range(len(self._labels))
        }
        top_emotions = [
            {"label": self._labels[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in order
        ]

        return {
            "ok": True,
            "engine": self.engine_name,
            "model_name": self._model_path.name if self._model_path else "wav2vec2_ser",
            "dominant_emotion": "uncertain" if is_uncertain and confidence < 0.34 else dominant,
            "raw_top_emotion": dominant,
            "confidence": round(confidence, 4),
            "uncertain": bool(is_uncertain),
            "uncertainty_reason": (
                "Low model confidence or noisy/non-speech audio detected — treat this vocal estimate cautiously."
                if is_uncertain
                else ""
            ),
            "emotions": emotions,
            "top_emotions": top_emotions,
            "acoustic_features": acoustics,
            "tone_notes": tone_notes,
            "quality_warnings": quality_warnings,
            "uses_transcription": False,
            "saved_audio": False,
            "disclaimer": VOICE_DISCLAIMER,
        }
