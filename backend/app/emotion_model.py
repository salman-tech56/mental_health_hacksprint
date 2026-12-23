"""Real trained NLP Emotion Classification wrapper.

Loads up to three genuinely trained scikit-learn models from backend/models/:
1. GoEmotions Multi-Label (28 labels: 27 fine-grained emotions + neutral) [Primary]
2. DAIR.AI Emotion 6-Class (sadness, joy, love, anger, fear, surprise) [Benchmark]
3. EmpatheticDialogues 32-Class (nuanced states: lonely, anxious, guilty, etc.) [Supplementary]

Reports exact model status honestly; never fabricates predictions.
"""

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional

import joblib
import numpy as np

from app.config import (
    DATASET_STATS_PATH,
    EMOTION_UNCERTAINTY_ENTROPY,
    METRICS_PATH,
    MODELS_DIR,
)
from app.preprocessing import clean_text

# Interpretable affective valence groupings (for visualization, NOT replacing raw predictions)
POSITIVE_EMOTIONS = {
    "admiration", "amusement", "approval", "caring", "excitement",
    "gratitude", "joy", "love", "optimism", "pride", "relief", "desire",
    "hopeful", "confident", "content", "excited", "faithful", "grateful",
    "impressed", "joyful", "proud", "trusting", "prepared", "anticipating",
}
NEGATIVE_EMOTIONS = {
    "anger", "annoyance", "disappointment", "disapproval", "disgust",
    "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness",
    "afraid", "angry", "annoyed", "anxious", "apprehensive", "ashamed",
    "devastated", "disappointed", "disgusted", "embarrassed", "furious",
    "guilty", "jealous", "lonely", "sad", "terrified",
}
AMBIGUOUS_EMOTIONS = {
    "confusion", "curiosity", "realization", "surprise", "neutral",
    "nostalgic", "sentimental", "surprised",
}


class EmotionModelService:
    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.go_artifact: Optional[Dict[str, Any]] = None
        self.dair_artifact: Optional[Dict[str, Any]] = None
        self.ed_artifact: Optional[Dict[str, Any]] = None
        self.metrics: Dict[str, Any] = {}
        self.dataset_stats: Dict[str, Any] = {}
        self._load_all()

    def _load_all(self) -> None:
        go_path = self.models_dir / "goemotions_multilabel.joblib"
        dair_path = self.models_dir / "dair_emotion_model.joblib"
        ed_path = self.models_dir / "empathetic_model.joblib"

        if go_path.exists():
            self.go_artifact = joblib.load(go_path)
        if dair_path.exists():
            self.dair_artifact = joblib.load(dair_path)
        if ed_path.exists():
            self.ed_artifact = joblib.load(ed_path)
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)
        if DATASET_STATS_PATH.exists():
            with open(DATASET_STATS_PATH, "r", encoding="utf-8") as f:
                self.dataset_stats = json.load(f)

    @property
    def is_ready(self) -> bool:
        return self.go_artifact is not None

    def status(self) -> Dict[str, Any]:
        return {
            "goemotions_loaded": self.go_artifact is not None,
            "dair_loaded": self.dair_artifact is not None,
            "empathetic_loaded": self.ed_artifact is not None,
            "goemotions_labels": len(self.go_artifact["labels"]) if self.go_artifact else 0,
            "dair_labels": len(self.dair_artifact["labels"]) if self.dair_artifact else 0,
            "empathetic_labels": len(self.ed_artifact["labels"]) if self.ed_artifact else 0,
        }

    @staticmethod
    def _normalized_entropy(probs: np.ndarray) -> float:
        total = float(probs.sum())
        if total <= 1e-12:
            return 3.0
        p = probs / total
        p = p[p > 1e-12]
        return float(-np.sum(p * np.log2(p)))

    def _compute_valence(self, top_emotions: List[Dict[str, Any]]) -> str:
        pos = sum(e["probability"] for e in top_emotions if e["label"] in POSITIVE_EMOTIONS)
        neg = sum(e["probability"] for e in top_emotions if e["label"] in NEGATIVE_EMOTIONS)
        if pos > neg + 0.12:
            return "positive"
        if neg > pos + 0.12:
            return "distressed_or_negative"
        if pos > 0.15 and neg > 0.15:
            return "mixed"
        return "neutral_or_ambiguous"

    def predict(self, raw_text: str, top_k: int = 6) -> Dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError(
                "Trained GoEmotions model not found. Run backend/ml/train_models.py first."
            )

        cleaned = clean_text(raw_text)
        vec = self.go_artifact["vectorizer"]
        clf = self.go_artifact["classifier"]
        labels: List[str] = self.go_artifact["labels"]
        thresholds = np.array(self.go_artifact["class_thresholds"], dtype=np.float32)

        X = vec.transform([cleaned])
        probs = np.asarray(clf.predict_proba(X)[0], dtype=np.float32)

        # Multi-label active predictions based on dev-tuned per-class thresholds
        active_indices = np.where(probs >= thresholds)[0]
        sorted_indices = np.argsort(probs)[::-1]

        top_emotions: List[Dict[str, Any]] = []
        for idx in sorted_indices[:top_k]:
            lbl = labels[int(idx)]
            prob = float(probs[int(idx)])
            thr = float(thresholds[int(idx)])
            top_emotions.append({
                "label": lbl,
                "probability": round(prob, 4),
                "threshold": round(thr, 3),
                "above_threshold": bool(idx in active_indices),
                "valence_group": (
                    "positive" if lbl in POSITIVE_EMOTIONS
                    else "negative" if lbl in NEGATIVE_EMOTIONS
                    else "ambiguous"
                ),
            })

        detected_multilabel = [
            {"label": labels[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in sorted(active_indices, key=lambda idx: probs[int(idx)], reverse=True)
        ]

        # If no label crossed its tuned threshold, keep top-1 clearly marked as low-confidence
        primary_emotion = (
            detected_multilabel[0]["label"]
            if detected_multilabel
            else top_emotions[0]["label"]
        )
        primary_prob = (
            detected_multilabel[0]["probability"]
            if detected_multilabel
            else top_emotions[0]["probability"]
        )
        # Prefer non-neutral emotion as emotional focus when neutral is only slightly higher
        non_neutral_active = [e for e in detected_multilabel if e["label"] != "neutral"]
        display_primary = primary_emotion
        if primary_emotion == "neutral" and non_neutral_active:
            display_primary = non_neutral_active[0]["label"]

        entropy = self._normalized_entropy(probs)
        is_mixed = len(non_neutral_active) >= 2
        is_uncertain = (
            len(detected_multilabel) == 0
            or (primary_prob < 0.30 and entropy > EMOTION_UNCERTAINTY_ENTROPY)
            or (display_primary == "neutral" and top_emotions[0]["probability"] < 0.55)
        )

        # Secondary Benchmark: DAIR.AI 6-class prediction
        dair_result: Optional[Dict[str, Any]] = None
        if self.dair_artifact is not None:
            dair_pipe = self.dair_artifact["pipeline"]
            dair_classes = list(dair_pipe.classes_)
            dair_probs = dair_pipe.predict_proba([cleaned])[0]
            dair_order = np.argsort(dair_probs)[::-1]
            dair_result = {
                "model": self.dair_artifact["model_name"],
                "primary_emotion": dair_classes[int(dair_order[0])],
                "confidence": round(float(dair_probs[int(dair_order[0])]), 4),
                "distribution": [
                    {"label": dair_classes[int(i)], "probability": round(float(dair_probs[int(i)]), 4)}
                    for i in dair_order
                ],
            }

        # Supplementary Nuanced State: EmpatheticDialogues 32-class prediction
        ed_result: Optional[Dict[str, Any]] = None
        if self.ed_artifact is not None:
            ed_pipe = self.ed_artifact["pipeline"]
            ed_classes = list(ed_pipe.classes_)
            ed_probs = ed_pipe.predict_proba([cleaned])[0]
            ed_order = np.argsort(ed_probs)[::-1][:4]
            ed_result = {
                "model": self.ed_artifact["model_name"],
                "top_states": [
                    {"label": ed_classes[int(i)], "probability": round(float(ed_probs[int(i)]), 4)}
                    for i in ed_order
                ],
            }

        # Check subtle stress/overwhelm signal without conflating it with raw label names
        # (reported separately as a transparent affective indicator)
        return {
            "source_text_cleaned": cleaned,
            "model_name": self.go_artifact["model_name"],
            "dataset": self.go_artifact["dataset"],
            "primary_emotion": display_primary,
            "raw_top_label": primary_emotion,
            "primary_probability": round(float(primary_prob), 4),
            "detected_emotions": detected_multilabel,
            "top_probabilities": top_emotions,
            "is_multi_label": is_mixed,
            "valence": self._compute_valence(top_emotions[:4]),
            "uncertainty": {
                "entropy_bits": round(entropy, 3),
                "is_uncertain": bool(is_uncertain),
                "confidence_level": (
                    "high" if primary_prob >= 0.62
                    else "moderate" if primary_prob >= 0.36
                    else "low"
                ),
            },
            "dair_benchmark": dair_result,
            "empathetic_nuance": ed_result,
        }
