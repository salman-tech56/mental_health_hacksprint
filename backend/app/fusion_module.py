"""Explainable Multimodal Emotion Fusion Module.

Combines any valid subset of independent emotion predictions from:
1. Text Emotion Detection (GoEmotions 28-label ML model)
2. Voice Emotion Recognition (Wav2Vec2 SER ONNX acoustic model)
3. Facial Expression Recognition (FER+ 8-class ONNX model)

TRANSPARENCY GUARANTEES:
- Preserves EVERY individual modality's native label, probability, confidence, and source.
- Never fabricates missing modalities or forces all 3 modalities to be enabled.
- Maps heterogeneous label spaces into a shared 5-group affective axis ONLY for
  cross-modality comparison and explainable weighted fusion.
- Weights combine reliability prior (text > voice > face) with actual model confidence.
- Explicitly reports agreement vs disagreement across modalities.
- Always states that text (the user's own words) takes priority and that facial/vocal
  signals never fully represent internal feelings.
"""

from typing import Any, Dict, List, Optional

from app.config import FUSION_WEIGHTS

SHARED_GROUPS = [
    "positive",
    "sadness_low",
    "anger_frustration",
    "fear_tension",
    "neutral_unclear",
]

GROUP_DISPLAY = {
    "positive": "Positive / Uplifted",
    "sadness_low": "Sadness / Low mood",
    "anger_frustration": "Anger / Frustration",
    "fear_tension": "Fear / Tension / Anxiety",
    "neutral_unclear": "Neutral / Unclear",
}

# Explicit, inspectable label mapping across the 3 heterogeneous models
LABEL_TO_GROUP = {
    # GoEmotions (28)
    "admiration": "positive",
    "amusement": "positive",
    "approval": "positive",
    "caring": "positive",
    "desire": "positive",
    "excitement": "positive",
    "gratitude": "positive",
    "joy": "positive",
    "love": "positive",
    "optimism": "positive",
    "pride": "positive",
    "relief": "positive",
    "sadness": "sadness_low",
    "grief": "sadness_low",
    "disappointment": "sadness_low",
    "remorse": "sadness_low",
    "embarrassment": "sadness_low",
    "anger": "anger_frustration",
    "annoyance": "anger_frustration",
    "disapproval": "anger_frustration",
    "disgust": "anger_frustration",
    "fear": "fear_tension",
    "nervousness": "fear_tension",
    "neutral": "neutral_unclear",
    "confusion": "neutral_unclear",
    "curiosity": "neutral_unclear",
    "realization": "neutral_unclear",
    "surprise": "neutral_unclear",
    # FER+ (8)
    "happiness": "positive",
    "contempt": "anger_frustration",
    # Wav2Vec2 SER (4)
    "happy": "positive",
    "angry": "anger_frustration",
    "sad": "sadness_low",
    "uncertain": "neutral_unclear",
    "calm": "positive",
    "fearful": "fear_tension",
    "surprised": "neutral_unclear",
}


def _distribution_to_groups(probs_map: Dict[str, float]) -> Dict[str, float]:
    groups = {g: 0.0 for g in SHARED_GROUPS}
    for label, val in (probs_map or {}).items():
        grp = LABEL_TO_GROUP.get(str(label).lower(), "neutral_unclear")
        groups[grp] += float(val)
    total = sum(groups.values())
    if total > 1e-9:
        groups = {k: v / total for k, v in groups.items()}
    return groups


def _dominant_group(groups: Dict[str, float]) -> str:
    return max(groups, key=groups.get) if groups else "neutral_unclear"


class MultimodalFusionService:
    def fuse(
        self,
        text_emotion: Optional[Dict[str, Any]] = None,
        face_expression: Optional[Dict[str, Any]] = None,
        voice_emotion: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        modalities: List[Dict[str, Any]] = []
        raw_scores: Dict[str, float] = {}
        group_vecs: Dict[str, Dict[str, float]] = {}

        # 1. Text modality
        if text_emotion and text_emotion.get("primary_emotion"):
            top_probs = {
                e["label"]: float(e["probability"])
                for e in text_emotion.get("top_probabilities", [])
            }
            conf = float(text_emotion.get("primary_probability", 0.0))
            grp_vec = _distribution_to_groups(top_probs or {text_emotion["primary_emotion"]: 1.0})
            dom_grp = _dominant_group(grp_vec)
            uncertain = bool(text_emotion.get("uncertainty", {}).get("is_uncertain", False))
            reliability = 0.65 if uncertain else 1.0
            eff_weight = FUSION_WEIGHTS["text"] * max(0.30, conf) * reliability

            modalities.append({
                "modality": "text",
                "source": text_emotion.get("dataset", "GoEmotions (28 labels)"),
                "label": text_emotion["primary_emotion"],
                "confidence": round(conf, 4),
                "affective_group": dom_grp,
                "affective_group_label": GROUP_DISPLAY[dom_grp],
                "uncertain": uncertain,
                "base_weight": FUSION_WEIGHTS["text"],
                "effective_weight_raw": eff_weight,
            })
            raw_scores["text"] = eff_weight
            group_vecs["text"] = grp_vec

        # 2. Voice modality (only if valid prediction succeeded)
        if voice_emotion and voice_emotion.get("ok") and voice_emotion.get("raw_top_emotion"):
            conf = float(voice_emotion.get("confidence", 0.0))
            uncertain = bool(voice_emotion.get("uncertain", False))
            probs_map = voice_emotion.get("emotions") or {voice_emotion["raw_top_emotion"]: 1.0}
            grp_vec = _distribution_to_groups(probs_map)
            dom_grp = _dominant_group(grp_vec)
            reliability = 0.45 if uncertain else 0.90
            eff_weight = FUSION_WEIGHTS["voice"] * max(0.25, conf) * reliability

            modalities.append({
                "modality": "voice",
                "source": voice_emotion.get("model_name", "Wav2Vec2 SER ONNX"),
                "label": voice_emotion.get("dominant_emotion", voice_emotion["raw_top_emotion"]),
                "raw_label": voice_emotion["raw_top_emotion"],
                "confidence": round(conf, 4),
                "affective_group": dom_grp,
                "affective_group_label": GROUP_DISPLAY[dom_grp],
                "uncertain": uncertain,
                "base_weight": FUSION_WEIGHTS["voice"],
                "effective_weight_raw": eff_weight,
            })
            raw_scores["voice"] = eff_weight
            group_vecs["voice"] = grp_vec

        # 3. Face modality (only if valid prediction succeeded with a face)
        if face_expression and face_expression.get("dominant_expression"):
            conf = float(face_expression.get("confidence", 0.0))
            uncertain = bool(face_expression.get("uncertain", False))
            probs_map = face_expression.get("expressions") or {face_expression["dominant_expression"]: 1.0}
            grp_vec = _distribution_to_groups(probs_map)
            dom_grp = _dominant_group(grp_vec)
            reliability = 0.40 if uncertain else 0.85
            eff_weight = FUSION_WEIGHTS["face"] * max(0.25, conf) * reliability

            modalities.append({
                "modality": "face",
                "source": face_expression.get("model_name", "FER+ ONNX"),
                "label": face_expression["dominant_expression"],
                "confidence": round(conf, 4),
                "affective_group": dom_grp,
                "affective_group_label": GROUP_DISPLAY[dom_grp],
                "uncertain": uncertain,
                "base_weight": FUSION_WEIGHTS["face"],
                "effective_weight_raw": eff_weight,
            })
            raw_scores["face"] = eff_weight
            group_vecs["face"] = grp_vec

        if not modalities:
            return {
                "available_modalities": [],
                "modality_count": 0,
                "fusion_mode": "none",
                "integrated_group": "neutral_unclear",
                "integrated_group_label": GROUP_DISPLAY["neutral_unclear"],
                "integrated_confidence": 0.0,
                "agreement_status": "no_modalities",
                "differences": [],
                "explanation": "No valid emotion modality outputs were provided.",
                "modalities": [],
                "group_distribution": {g: 0.0 for g in SHARED_GROUPS},
            }

        # Normalize effective weights across active valid modalities
        total_w = sum(raw_scores.values())
        norm_weights = {k: (v / max(total_w, 1e-9)) for k, v in raw_scores.items()}
        for m in modalities:
            m["normalized_weight"] = round(norm_weights[m["modality"]], 3)
            m.pop("effective_weight_raw", None)

        fused_groups = {g: 0.0 for g in SHARED_GROUPS}
        for mod_key, w in norm_weights.items():
            for g in SHARED_GROUPS:
                fused_groups[g] += w * group_vecs[mod_key][g]

        top_group = _dominant_group(fused_groups)
        top_conf = float(fused_groups[top_group])

        # Agreement / difference analysis
        unique_groups = {m["affective_group"] for m in modalities}
        differences: List[str] = []
        if len(modalities) == 1:
            agreement_status = "single_modality"
        elif len(unique_groups) == 1:
            agreement_status = "consistent"
        else:
            agreement_status = "divergent"
            for i in range(len(modalities)):
                for j in range(i + 1, len(modalities)):
                    a, b = modalities[i], modalities[j]
                    if a["affective_group"] != b["affective_group"]:
                        differences.append(
                            f"{a['modality'].title()} suggests '{a['label']}' ({a['affective_group_label']}), "
                            f"while {b['modality'].title()} suggests '{b['label']}' ({b['affective_group_label']})."
                        )

        active_names = [m["modality"] for m in modalities]
        if len(modalities) == 1:
            mode_label = f"single ({active_names[0]})"
            explanation = (
                f"Assessment uses only {active_names[0]} input ({modalities[0]['label']}, "
                f"{int(modalities[0]['confidence'] * 100)}% confidence). "
                "Additional modalities are optional."
            )
        else:
            weight_str = ", ".join(
                f"{m['modality']} {int(m['normalized_weight'] * 100)}%" for m in modalities
            )
            if agreement_status == "consistent":
                explanation = (
                    f"All active modalities ({', '.join(active_names)}) align around "
                    f"'{GROUP_DISPLAY[top_group]}' using confidence-weighted fusion ({weight_str})."
                )
            else:
                explanation = (
                    f"Active modalities show mixed cues ({weight_str}). Combined estimate leans toward "
                    f"'{GROUP_DISPLAY[top_group]}', with your written words prioritized over vocal tone "
                    "or facial expression because external cues never fully reflect inner feelings."
                )
            mode_label = "multimodal (" + " + ".join(active_names) + ")"

        return {
            "available_modalities": active_names,
            "modality_count": len(modalities),
            "fusion_mode": mode_label,
            "integrated_group": top_group,
            "integrated_group_label": GROUP_DISPLAY[top_group],
            "integrated_confidence": round(top_conf, 4),
            "agreement_status": agreement_status,
            "differences": differences,
            "explanation": explanation,
            "priority_rule": "When text is present, your own words carry the highest priority over voice and facial cues.",
            "modalities": modalities,
            "group_distribution": [
                {
                    "group": g,
                    "label": GROUP_DISPLAY[g],
                    "probability": round(float(fused_groups[g]), 4),
                }
                for g in sorted(SHARED_GROUPS, key=lambda k: fused_groups[k], reverse=True)
            ],
        }
