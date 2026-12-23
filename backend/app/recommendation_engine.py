"""Personalised Recommendation Engine.

Orchestrates the full CalmPath workflow:
  DETECT → ASK → UNDERSTAND → CHECK → RETRIEVE → RECOMMEND

Synthesizes genuinely context-specific, emotion-aware, requirement-matched guidance
using the user's actual message details, predicted multi-label emotions, context
domain, identified support requirement, retrieved SQLite knowledge base items,
optional camera expression (kept strictly separate; user text always takes priority),
safety screening, and feedback-driven reassessment.
"""

from typing import Dict, Any, List, Optional

from app.context_module import ContextUnderstandingService
from app.emotion_model import EmotionModelService
from app.fusion_module import MultimodalFusionService
from app.knowledge_retrieval import KnowledgeRetrievalService
from app.requirement_module import REQUIREMENT_METADATA, RequirementIdentifierService
from app.safety import EMERGENCY_RESOURCES, NON_DIAGNOSTIC_DISCLAIMER, assess_safety, validate_user_message


class RecommendationEngine:
    def __init__(
        self,
        emotion_service: EmotionModelService,
        context_service: ContextUnderstandingService,
        requirement_service: RequirementIdentifierService,
        retrieval_service: KnowledgeRetrievalService,
        fusion_service: Optional[MultimodalFusionService] = None,
    ) -> None:
        self.emotion_service = emotion_service
        self.context_service = context_service
        self.requirement_service = requirement_service
        self.retrieval_service = retrieval_service
        self.fusion_service = fusion_service or MultimodalFusionService()

    @staticmethod
    def _emotion_reflection(emotion_result: Dict[str, Any], context_result: Dict[str, Any]) -> str:
        primary = emotion_result.get("primary_emotion", "what you are feeling")
        detected = [e["label"] for e in emotion_result.get("detected_emotions", []) if e["label"] != "neutral"]
        stress_cue = context_result.get("relevant_circumstances", {}).get("stress_or_overwhelm_cue", False)
        domain_name = context_result.get("display_name", "your situation")
        main_problem = context_result.get("main_problem", "")

        if len(detected) >= 2:
            emo_text = f"{detected[0]} and {detected[1]}"
            if stress_cue:
                emo_text += " alongside stress/overwhelm"
            return (
                f"It sounds like you're carrying a mix of {emo_text} connected to {domain_name.lower()} "
                f"— especially around: \"{main_problem}\"."
            )
        if stress_cue and primary in ("neutral", "nervousness", "fear", "annoyance", "realization", "disappointment"):
            return (
                f"It sounds like you're feeling significant stress and pressure around {domain_name.lower()} "
                f"(ML text signal: {primary}), especially with: \"{main_problem}\"."
            )
        if context_result.get("primary_domain") == "positive_reflection":
            return (
                f"I hear genuine {primary} in what you shared! Taking a moment to appreciate moments like "
                f"\"{main_problem}\" really matters."
            )
        if emotion_result.get("uncertainty", {}).get("is_uncertain"):
            return (
                "Thanks for checking in. Your feelings come across a little subtle or mixed right now "
                f"(closest ML signal: {primary}), and it's completely okay not to have the exact label yet."
            )
        return (
            f"It sounds like you're experiencing {primary} in relation to {domain_name.lower()} — "
            f"specifically: \"{main_problem}\"."
        )

    @staticmethod
    def _build_tailored_steps(
        requirement: str,
        context_result: Dict[str, Any],
        emotion_result: Dict[str, Any],
        retrieved: List[Dict[str, Any]],
    ) -> List[str]:
        domain = context_result.get("primary_domain", "general_emotional_difficulty")
        details = context_result.get("key_details", [])
        detail_phrase = ", ".join(details[:3]) if details else "your current priorities"
        timeframes = context_result.get("relevant_circumstances", {}).get("timeframe", ["unspecified"])
        tf_phrase = timeframes[0] if timeframes and timeframes[0] != "unspecified" else "the next few days"

        if requirement == "action_plan":
            if domain == "academic_pressure":
                return [
                    f"1. Capture & rank ({tf_phrase}): Write every pending item involving {detail_phrase} with its deadline and grade weight.",
                    "2. Pick your Priority A: Choose the single closest or highest-impact task first so you stop mentally juggling all of them.",
                    "3. Break into 40-minute sprints: Schedule 2–3 realistic study blocks with 10-minute screen-free breaks — avoid marathon cramming.",
                    "4. Start small: Commit to a 10-minute outline or first two questions right now to break overwhelm.",
                    "5. Protect recovery: Lock in a simple wind-down time tonight so tomorrow's recall stays sharp.",
                ]
            if domain == "work_stress":
                return [
                    f"1. Inventory workload: List every commitment tied to {detail_phrase} with realistic hours remaining.",
                    "2. Flag trade-offs: Mark one lower-urgency task you can defer, simplify, or renegotiate.",
                    "3. Draft one calm boundary message aligning priorities with your manager or team.",
                    "4. Protect two uninterrupted focus blocks over " + tf_phrase + " before checking chat.",
                    "5. End today with a 3-minute shutdown note capturing tomorrow's #1 priority.",
                ]
            if domain == "relationship_difficulties":
                return [
                    "1. Cool-down window: Take at least 20 minutes to settle physical tension before replying.",
                    f"2. Clarify your side: Note what mattered most regarding {detail_phrase} and any part you want to own.",
                    "3. Choose the moment: Ask calmly when it's a good time to talk without interruptions.",
                    "4. Open with an 'I-statement' sharing how you felt and one concrete request going forward.",
                ]
            if domain == "health_sleep_wellbeing":
                return [
                    "1. Tonight's reset: Set aside screens 20 minutes before bed and park worries on paper.",
                    "2. Release tension: Do 4 rounds of 4-4-4-4 box breathing to lower physical alertness.",
                    "3. Anchor tomorrow: Pick one realistic wake-up anchor and a short morning daylight break.",
                    "4. Track patterns: Notice for 3 days how sleep, caffeine, and late stress affect your energy.",
                ]
            if retrieved and retrieved[0].get("steps"):
                return [f"{i+1}. {s}" for i, s in enumerate(retrieved[0]["steps"])]

        if requirement == "practical_suggestions":
            base = list(retrieved[0]["steps"]) if retrieved and retrieved[0].get("steps") else []
            if domain == "loneliness_isolation":
                return [
                    "Send one low-pressure message to a friend, sibling, or classmate: 'Thought of you today — how's your week going?'",
                    "Spend 25–30 minutes in a welcoming shared place (library, cafe, common room) to soften isolation.",
                    *base[:2],
                ]
            if details:
                return [
                    f"Start with one tiny change targeting {detail_phrase} rather than trying to fix everything at once.",
                    *base[:3],
                ]
            return base[:4]

        if requirement == "encouragement":
            if domain == "positive_reflection":
                return [
                    "Pause for 30 seconds to genuinely savor this progress — you earned the good feeling.",
                    f"Write down one thing about how you handled {detail_phrase} so you can remember it on tougher days.",
                    "Consider sharing the win with someone who supports you.",
                ]
            return [
                f"Handling {domain.replace('_', ' ')} while carrying strong emotions takes real energy — struggling doesn't mean failing.",
                "Pick one small thing you've already gotten through recently as proof you can take the next step too.",
                "Focus on just the very next manageable 10-minute step; you do not have to solve the whole week tonight.",
            ]

        if requirement == "explanation":
            if retrieved and retrieved[0].get("steps"):
                return retrieved[0]["steps"]
            return [
                f"Emotions like {emotion_result.get('primary_emotion', 'distress')} are natural threat or care signals tied to what matters to you.",
                f"When {domain.replace('_', ' ')} piles up, mental bandwidth shrinks — making even small tasks feel heavier than usual.",
                "Naming the exact feeling and context lowers physiological stress reactivity and helps clear thinking return.",
            ]

        if requirement == "emotional_support":
            return [
                "You don't have to rush straight into fixing this or pretending it feels lighter than it does.",
                f"Given what's happening with {detail_phrase}, it makes complete sense to feel drained or tender right now.",
                "If you'd like, keep sharing at your own pace — I'm here to listen without judgment.",
                "If this weight continues over many days, leaning on a trusted person or campus/professional counselor can help you carry it.",
            ]

        if requirement == "professional_resources":
            return [
                "Reach out to a free, confidential 24/7 helpline (Tele-MANAS 14416 in India, 988 in US/Canada, 116 123 in UK).",
                "Check if your university, workplace, or local clinic offers subsidized confidential counseling sessions.",
                "Bring 2–3 quick notes about what's been hardest and how long it has lasted to make your first chat easier.",
                "If you ever feel in immediate danger, please contact local emergency services (112 / 911 / 999) or someone nearby right away.",
            ]

        # clarification
        return [
            "Notice what feels loudest right now — a physical feeling (tight, tired, restless) or a specific thought?",
            "Think about what kind of help fits best right now: listening, quick tips, a step-by-step plan, or understanding why it feels this way.",
        ]

    @staticmethod
    def _compose_headline(
        requirement: str,
        context_result: Dict[str, Any],
        is_reassessment: bool,
    ) -> str:
        req_label = REQUIREMENT_METADATA.get(requirement, {}).get("display_name", requirement)
        ctx_label = context_result.get("display_name", "your situation")
        if is_reassessment:
            return f"Shifting approach to {req_label} for {ctx_label}"
        if requirement == "clarification":
            return "Let's clarify what would help you most"
        if context_result.get("primary_domain") == "positive_reflection":
            return f"Celebrating your moment ({ctx_label})"
        return f"{req_label} tailored to {ctx_label}"

    @staticmethod
    def _compose_encouragement_note(
        requirement: str,
        context_result: Dict[str, Any],
        emotion_result: Dict[str, Any],
    ) -> str:
        if context_result.get("primary_domain") == "positive_reflection":
            return "You deserve to enjoy this bright spot fully. Keep nurturing the habits that brought you here."
        if requirement == "emotional_support":
            return "You don't have to carry everything perfectly or alone. One gentle breath and one small moment at a time is enough."
        if requirement == "action_plan":
            return "You don't need to finish everything tonight — finishing one clear, prioritized step is real progress."
        if emotion_result.get("primary_emotion") in ("fear", "nervousness"):
            return "Feeling anxious often means something matters to you. Taking calm, small steps will build steadiness."
        return "Be patient with yourself as you navigate this. Clarity and calm tend to come back one step at a time."

    @staticmethod
    def _build_camera_note(
        camera_expression: Optional[Dict[str, Any]],
        emotion_result: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not camera_expression or not camera_expression.get("dominant_expression"):
            return None
        cam_emo = str(camera_expression.get("dominant_expression")).lower()
        text_emo = emotion_result.get("primary_emotion", "unspecified").lower()
        return {
            "visible_facial_expression": cam_emo,
            "confidence": camera_expression.get("confidence"),
            "text_emotion": text_emo,
            "priority_rule": "Your own written description ALWAYS takes priority over facial expression predictions.",
            "note": (
                f"Optional camera snapshot suggested visible expression '{cam_emo}', while your text indicates "
                f"'{text_emo}'. Facial expressions are kept strictly separate and are never used to diagnose any condition."
            ),
        }

    def run_pipeline(
        self,
        raw_text: str,
        clarification_answer: Optional[str] = None,
        override_requirement: Optional[str] = None,
        excluded_requirements: Optional[List[str]] = None,
        excluded_resource_ids: Optional[List[int]] = None,
        camera_expression: Optional[Dict[str, Any]] = None,
        voice_emotion: Optional[Dict[str, Any]] = None,
        is_reassessment: bool = False,
        reassessment_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Validate input first
        validation = validate_user_message(raw_text)
        if not validation["valid"]:
            return {"valid": False, "error": validation["error"]}
        text = validation["text"]
        effective_text = f"{text}. Follow-up: {clarification_answer.strip()}" if clarification_answer else text

        # Independent Safety Check (runs FIRST, never relies solely on ML emotion)
        safety = assess_safety(effective_text)

        # Stage 1: DETECT (Real trained ML Emotion Classification)
        emotion = self.emotion_service.predict(effective_text)

        # Stage 2: UNDERSTAND (Separate Context Understanding)
        context = self.context_service.analyze(effective_text, emotion_result=emotion)

        # Stage 3: Identify Support Requirement (Trained classifier + contextual calibration)
        requirement = self.requirement_service.identify(
            effective_text,
            emotion_result=emotion,
            context_result=context,
            safety_result=safety,
            override_requirement=override_requirement,
            excluded_requirements=excluded_requirements,
        )

        # Stage 4: CHECK (Uncertainty, missing context, safety & contradiction check)
        uncertainty_reasons: List[str] = []
        if emotion["uncertainty"]["is_uncertain"]:
            uncertainty_reasons.append("Emotion prediction has low confidence or mixed signals.")
        if requirement["needs_clarification"]:
            uncertainty_reasons.append("Support requirement is unclear or user asked for clarification.")
        if context["missing_details"]:
            uncertainty_reasons.append(f"Missing context: {', '.join(context['missing_details'])}.")
        if safety["risk_level"] != "standard":
            uncertainty_reasons.append(f"Safety screening flagged risk level: {safety['risk_level']}.")

        check_stage = {
            "needs_followup_question": bool(requirement["needs_clarification"] and not is_reassessment),
            "followup_question": requirement["followup_question"] if not is_reassessment else "",
            "uncertainty_reasons": uncertainty_reasons,
            "safety_risk_level": safety["risk_level"],
            "is_mixed_emotion": emotion["is_multi_label"],
        }

        # Stage 5: RETRIEVE (TF-IDF + SQLite Knowledge Base Retrieval)
        active_emotions = [e["label"] for e in emotion["detected_emotions"]] or [emotion["primary_emotion"]]
        retrieved_resources = self.retrieval_service.retrieve(
            query=effective_text,
            requirement=requirement["primary_requirement"],
            context_domain=context["primary_domain"],
            emotions=active_emotions,
            excluded_resource_ids=excluded_resource_ids,
            top_k=3,
        )

        # If crisis detected, ensure professional/crisis resources lead the recommendation
        if safety["risk_level"] == "crisis":
            headline = "Immediate Support & Safety Resources"
            reflection = safety["message"]
            tailored_steps = [
                "If you are in immediate physical danger, call local emergency services now (112 India/EU · 911 US/CA · 999 UK).",
                "Reach out right now to someone you trust — a friend, family member, roommate, or mentor — and tell them you need company.",
                "Contact a free, confidential 24/7 crisis counselor below (call or text).",
                "Move to a safer, more open space away from anything you could use to hurt yourself.",
            ]
            encouragement = "Your life and safety matter. Please reach out to a caring human support service right now."
        else:
            headline = self._compose_headline(requirement["primary_requirement"], context, is_reassessment)
            reflection = self._emotion_reflection(emotion, context)
            if is_reassessment and reassessment_reason:
                reflection = (
                    f"Thank you for telling me the previous suggestion wasn't quite right ({reassessment_reason.replace('_', ' ')}). "
                    f"I've reassessed your need to **{requirement['display_name']}**. " + reflection
                )
            tailored_steps = self._build_tailored_steps(
                requirement["primary_requirement"], context, emotion, retrieved_resources
            )
            encouragement = self._compose_encouragement_note(
                requirement["primary_requirement"], context, emotion
            )

        camera_note = self._build_camera_note(camera_expression, emotion)
        multimodal_fusion = self.fusion_service.fuse(
            text_emotion=emotion,
            face_expression=camera_expression,
            voice_emotion=voice_emotion,
        )

        # Build concise prose summary for chat bubble view
        prose_parts = [reflection]
        if multimodal_fusion["modality_count"] > 1 and multimodal_fusion["agreement_status"] == "divergent":
            prose_parts.append(
                "I also noticed mixed cues across your active modalities — I'll prioritize your own words while staying open to how your tone or expression may feel."
            )
        if check_stage["needs_followup_question"] and check_stage["followup_question"]:
            prose_parts.append(check_stage["followup_question"])
        elif safety["risk_level"] != "crisis":
            prose_parts.append(
                f"Based on your context ({context['display_name']}), I'm focusing on **{requirement['display_name']}** right now."
            )

        return {
            "valid": True,
            "workflow_stages": [
                {"stage": "DETECT", "status": "complete", "summary": f"{multimodal_fusion['fusion_mode']} · {emotion['primary_emotion']} ({int(emotion['primary_probability']*100)}%)"},
                {"stage": "ASK", "status": "prompting" if check_stage["needs_followup_question"] else "skipped_clear", "summary": "Asking clarifying question" if check_stage["needs_followup_question"] else "Intent sufficiently clear"},
                {"stage": "UNDERSTAND", "status": "complete", "summary": context["display_name"]},
                {"stage": "CHECK", "status": "flagged" if safety["risk_level"] != "standard" else ("caution" if uncertainty_reasons else "clear"), "summary": f"Safety: {safety['risk_level']}"},
                {"stage": "RETRIEVE", "status": "complete", "summary": f"{len(retrieved_resources)} SQLite KB items matched"},
                {"stage": "RECOMMEND", "status": "reassessed" if is_reassessment else "complete", "summary": requirement["display_name"]},
            ],
            "safety": safety,
            "emotion_analysis": emotion,
            "context_analysis": context,
            "requirement_analysis": requirement,
            "check_stage": check_stage,
            "retrieved_resources": retrieved_resources,
            "camera_comparison": camera_note,
            "voice_analysis": voice_emotion,
            "multimodal_fusion": multimodal_fusion,
            "recommendation": {
                "headline": headline,
                "message": " ".join(prose_parts),
                "reflection": reflection,
                "action_steps": tailored_steps,
                "encouragement": encouragement,
                "primary_resource_id": retrieved_resources[0]["id"] if retrieved_resources else None,
                "is_reassessment": is_reassessment,
                "support_requirement": requirement["primary_requirement"],
                "support_requirement_label": requirement["display_name"],
                "professional_resources": safety["emergency_resources"] if safety["recommend_professional_support"] or requirement["primary_requirement"] == "professional_resources" else [],
                "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
            },
        }
