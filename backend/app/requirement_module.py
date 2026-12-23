"""Support Requirement Identification Module.

Determines what kind of support the user actually needs right now:
1. encouragement
2. practical_suggestions
3. action_plan
4. explanation
5. clarification
6. emotional_support
7. professional_resources

Combines:
- The trained Word+Char TF-IDF + LogisticRegression classifier (`requirement_model.joblib`,
  trained on the documented 140-row `support_requirements.csv`).
- Transparent context/linguistic calibration cues (e.g., multiple deadlines strongly
  correlate with `action_plan`; safety risk forces `professional_resources`).
- Feedback-driven reassessment when a previous recommendation was marked unhelpful.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional

import joblib
import numpy as np

from app.config import REQUIREMENT_CONFIDENCE_THRESHOLD, REQUIREMENT_MODEL_PATH
from app.preprocessing import clean_text, extract_surface_features

REQUIREMENT_METADATA: Dict[str, Dict[str, str]] = {
    "encouragement": {
        "display_name": "Encouragement",
        "description": "Uplifting reassurance, perspective, and confidence-building support.",
    },
    "practical_suggestions": {
        "display_name": "Practical suggestions",
        "description": "Concrete, low-friction coping techniques and everyday tips you can try right away.",
    },
    "action_plan": {
        "display_name": "Step-by-step action plan",
        "description": "Structured prioritization, task breakdown, and a realistic schedule.",
    },
    "explanation": {
        "display_name": "Explanation",
        "description": "Clear, science-informed insight into why this pattern or feeling occurs.",
    },
    "clarification": {
        "display_name": "Clarification",
        "description": "A gentle follow-up question to understand your situation and need more clearly.",
    },
    "emotional_support": {
        "display_name": "Emotional support",
        "description": "Warm, non-judgmental listening and validation without rushing to fix things.",
    },
    "professional_resources": {
        "display_name": "Professional support resources",
        "description": "Verified helplines, campus counseling, and pathways to licensed care.",
    },
}

# Reassessment fallback order when a user reports a suggestion was not helpful
REASSESSMENT_MAP: Dict[str, Dict[str, str]] = {
    "action_plan": {
        "too_overwhelming": "emotional_support",
        "too_generic": "practical_suggestions",
        "not_what_i_needed": "clarification",
        "default": "emotional_support",
    },
    "practical_suggestions": {
        "too_overwhelming": "emotional_support",
        "too_generic": "action_plan",
        "not_what_i_needed": "explanation",
        "default": "action_plan",
    },
    "emotional_support": {
        "too_generic": "practical_suggestions",
        "wanted_action": "action_plan",
        "not_what_i_needed": "clarification",
        "default": "practical_suggestions",
    },
    "encouragement": {
        "too_generic": "action_plan",
        "wanted_action": "practical_suggestions",
        "not_what_i_needed": "emotional_support",
        "default": "practical_suggestions",
    },
    "explanation": {
        "wanted_action": "practical_suggestions",
        "too_overwhelming": "emotional_support",
        "not_what_i_needed": "clarification",
        "default": "practical_suggestions",
    },
    "clarification": {
        "default": "emotional_support",
    },
    "professional_resources": {
        "default": "emotional_support",
    },
}


class RequirementIdentifierService:
    def __init__(self, model_path: Path = REQUIREMENT_MODEL_PATH) -> None:
        self.model_path = model_path
        self.artifact: Optional[Dict[str, Any]] = None
        if model_path.exists():
            self.artifact = joblib.load(model_path)

    @property
    def is_ready(self) -> bool:
        return self.artifact is not None

    @staticmethod
    def _build_followup_question(
        context_result: Dict[str, Any],
        primary_req: str,
        emotion_result: Dict[str, Any],
    ) -> str:
        domain = context_result.get("primary_domain", "general_emotional_difficulty")
        missing = context_result.get("missing_details", [])
        if domain == "academic_pressure":
            return (
                "To support you best right now, would you prefer a quick step-by-step study/priority plan "
                "for your closest deadlines, a calming reset first, or just a space to talk through the stress?"
            )
        if domain == "work_stress":
            return (
                "What would feel most helpful right now—breaking down your workload into priorities, "
                "practical ways to set a boundary, or simply venting about how demanding work has been?"
            )
        if domain == "relationship_difficulties":
            return (
                "Would you like empathetic space to talk through how you're feeling first, "
                "or ideas for navigating the conversation calmly?"
            )
        if domain == "loneliness_isolation":
            return (
                "I hear that things feel disconnected. Would you like gentle emotional support right now, "
                "or small low-pressure ideas for reaching out and feeling a bit more connected?"
            )
        if missing:
            return (
                "Could you share a little more about what feels heaviest right now—and whether you'd prefer "
                "someone to listen, practical tips, a clear action plan, or an explanation of what's happening?"
            )
        emo = emotion_result.get("primary_emotion", "what you're feeling")
        return (
            f"It seems like you're dealing with {emo}. Would you rather have comforting support, "
            "a few practical tips, or a step-by-step plan right now?"
        )

    def identify(
        self,
        raw_text: str,
        emotion_result: Optional[Dict[str, Any]] = None,
        context_result: Optional[Dict[str, Any]] = None,
        safety_result: Optional[Dict[str, Any]] = None,
        override_requirement: Optional[str] = None,
        excluded_requirements: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError(
                "Trained Support Requirement model not found. Run backend/ml/train_models.py first."
            )

        cleaned = clean_text(raw_text)
        surface = extract_surface_features(raw_text)
        pipe = self.artifact["pipeline"]
        classes: List[str] = list(pipe.classes_)
        raw_probs = np.asarray(pipe.predict_proba([cleaned])[0], dtype=np.float32)

        # Make a calibrated copy to blend transparent contextual evidence
        probs = raw_probs.copy()
        idx = {c: i for i, c in enumerate(classes)}
        adjustments: List[str] = []

        # Transparent contextual/linguistic adjustments (never hiding ML output)
        ctx_domain = (context_result or {}).get("primary_domain", "")
        stress_cue = (context_result or {}).get("relevant_circumstances", {}).get("stress_or_overwhelm_cue", False)
        key_details = (context_result or {}).get("key_details", [])
        text_l = cleaned

        # Academic/work overload with multiple tasks strongly benefits from a structured action plan
        if (
            ctx_domain in ("academic_pressure", "work_stress")
            and stress_cue
            and any(w in text_l for w in ("too many", "exam", "exams", "assignment", "assignments", "deadline", "backlog", "workload", "plan", "schedule", "priorit"))
        ):
            if "action_plan" in idx:
                probs[idx["action_plan"]] += 0.22
                adjustments.append("Multi-task overwhelm cue boosted action_plan")

        # Explicit "why / explain / difference / what causes" favors explanation
        if any(w in text_l for w in ("why do i", "why does", "explain", "difference between", "what causes", "what happens in")):
            if "explanation" in idx:
                probs[idx["explanation"]] += 0.25
                adjustments.append("Explanatory phrasing boosted explanation")

        # Explicit request to just listen / vent favors emotional_support
        if any(w in text_l for w in ("just listen", "just vent", "need to vent", "without solutions", "no checklist", "just want someone to listen")):
            if "emotional_support" in idx:
                probs[idx["emotional_support"]] += 0.28
                adjustments.append("Listening/venting cue boosted emotional_support")

        # Very short or vague messages favor clarification
        if surface["word_count"] <= 4 and ctx_domain in ("general_emotional_difficulty", "personal_confusion", ""):
            if "clarification" in idx:
                probs[idx["clarification"]] += 0.25
                adjustments.append("Very brief/ambiguous message boosted clarification")

        # Clear positive reflection without stress/distress favors encouragement (savoring the win)
        if (
            ctx_domain == "positive_reflection"
            and not stress_cue
            and (emotion_result or {}).get("valence") == "positive"
        ):
            if "encouragement" in idx:
                probs[idx["encouragement"]] += 0.28
                adjustments.append("Positive milestone cue boosted encouragement")

        # High safety risk forces professional_resources to the top
        if safety_result and safety_result.get("risk_level") == "crisis":
            if "professional_resources" in idx:
                probs[idx["professional_resources"]] += 1.5
                adjustments.append("Safety screening prioritized professional_resources")
        elif safety_result and safety_result.get("risk_level") == "elevated":
            if "professional_resources" in idx:
                probs[idx["professional_resources"]] += 0.20
                adjustments.append("Elevated distress cue surfaced professional_resources")

        # Re-normalize probabilities
        probs = probs / max(1e-9, float(probs.sum()))

        # Handle exclusions during feedback-driven reassessment
        excluded = set(excluded_requirements or [])
        ranked_indices = list(np.argsort(probs)[::-1])
        if override_requirement and override_requirement in REQUIREMENT_METADATA:
            primary_req = override_requirement
            primary_prob = float(probs[idx[primary_req]]) if primary_req in idx else 0.7
            adjustments.append(f"Selected via explicit user/feedback preference: {override_requirement}")
        else:
            primary_idx = next(
                (i for i in ranked_indices if classes[int(i)] not in excluded),
                ranked_indices[0],
            )
            primary_req = classes[int(primary_idx)]
            primary_prob = float(probs[int(primary_idx)])

        distribution = [
            {
                "requirement": classes[int(i)],
                "display_name": REQUIREMENT_METADATA[classes[int(i)]]["display_name"],
                "probability": round(float(probs[int(i)]), 4),
                "raw_ml_probability": round(float(raw_probs[int(i)]), 4),
            }
            for i in ranked_indices
        ]

        # Decide whether ASK stage should prompt clarification
        needs_clarification = (
            (primary_req == "clarification" or primary_prob < REQUIREMENT_CONFIDENCE_THRESHOLD)
            and not (safety_result and safety_result.get("risk_level") == "crisis")
            and override_requirement is None
        )

        # Also note if secondary requirement is close (blended need)
        secondary_req = distribution[1]["requirement"] if len(distribution) > 1 else None
        is_blended = (
            len(distribution) > 1
            and distribution[1]["probability"] >= 0.20
            and primary_req != "clarification"
        )

        followup_question = (
            self._build_followup_question(context_result or {}, primary_req, emotion_result or {})
            if needs_clarification
            else ""
        )

        return {
            "model_name": self.artifact["model_name"],
            "primary_requirement": primary_req,
            "display_name": REQUIREMENT_METADATA[primary_req]["display_name"],
            "description": REQUIREMENT_METADATA[primary_req]["description"],
            "confidence": round(primary_prob, 4),
            "secondary_requirement": secondary_req if is_blended else None,
            "distribution": distribution,
            "needs_clarification": bool(needs_clarification),
            "followup_question": followup_question,
            "adjustments_applied": adjustments,
        }

    @staticmethod
    def reassess_after_unhelpful_feedback(
        previous_requirement: str,
        reason: str = "default",
        tried_requirements: Optional[List[str]] = None,
    ) -> str:
        """Select a genuinely different support requirement when feedback says 'not helpful'."""
        tried = set(tried_requirements or [])
        tried.add(previous_requirement)
        mapping = REASSESSMENT_MAP.get(previous_requirement, {})
        candidate = mapping.get(reason) or mapping.get("default")
        if candidate and candidate not in tried:
            return candidate
        # Pick the first reasonable alternative not yet tried
        for fallback in ("emotional_support", "practical_suggestions", "action_plan", "explanation", "encouragement", "clarification"):
            if fallback not in tried:
                return fallback
        return "clarification"
