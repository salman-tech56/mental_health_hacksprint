"""CalmPath FastAPI Backend — Emotion-Aware Personalised Mental Health Support System.

Exposes modular REST APIs connecting the trained NLP models, context understanding,
support requirement identification, SQLite knowledge base & TF-IDF retrieval,
feedback-driven recommendation engine, safety screening, and optional in-memory
facial expression analysis to the React frontend.
"""

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.camera_module import CameraExpressionService
from app.config import APP_NAME, APP_VERSION, CORS_ORIGINS
from app.context_module import ContextUnderstandingService
from app.database import (
    get_feedback_stats,
    get_preferences,
    init_db,
    list_resources,
    record_feedback,
    upsert_preferences,
)
from app.emotion_model import EmotionModelService
from app.fusion_module import MultimodalFusionService
from app.knowledge_retrieval import KnowledgeRetrievalService
from app.recommendation_engine import RecommendationEngine
from app.requirement_module import REQUIREMENT_METADATA, RequirementIdentifierService
from app.safety import EMERGENCY_RESOURCES, NON_DIAGNOSTIC_DISCLAIMER, assess_safety, validate_user_message
from app.voice_module import VoiceEmotionService


# --- Request Schemas ---
class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500)
    clarification_answer: Optional[str] = None
    override_requirement: Optional[str] = None
    excluded_requirements: Optional[List[str]] = None
    excluded_resource_ids: Optional[List[int]] = None
    camera_expression: Optional[Dict[str, Any]] = None
    voice_emotion: Optional[Dict[str, Any]] = None


class MultimodalFuseRequest(BaseModel):
    text_emotion: Optional[Dict[str, Any]] = None
    camera_expression: Optional[Dict[str, Any]] = None
    voice_emotion: Optional[Dict[str, Any]] = None


class KnowledgeSearchRequest(BaseModel):
    query: str = ""
    requirement: Optional[str] = None
    context_domain: Optional[str] = None
    emotions: Optional[List[str]] = None
    top_k: int = Field(default=6, ge=1, le=20)


class FeedbackRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2500, description="Used ONLY in memory to generate a reassessed alternative; NOT persisted.")
    helpful: bool
    reason: Optional[str] = "default"
    predicted_emotion: Optional[str] = None
    context_domain: Optional[str] = None
    previous_requirement: str
    tried_requirements: Optional[List[str]] = None
    excluded_resource_ids: Optional[List[int]] = None
    resource_id: Optional[int] = None
    consent_given: bool = True
    camera_expression: Optional[Dict[str, Any]] = None


class CameraFrameRequest(BaseModel):
    image_base64: str
    consent_confirmed: bool = False


class PreferencesRequest(BaseModel):
    client_id: str = Field(..., min_length=4, max_length=80)
    preferred_region: str = "India"
    show_pipeline_trace: bool = True


# --- Shared Services (initialized in lifespan) ---
emotion_service: EmotionModelService
context_service: ContextUnderstandingService
requirement_service: RequirementIdentifierService
retrieval_service: KnowledgeRetrievalService
recommendation_engine: RecommendationEngine
camera_service: CameraExpressionService
voice_service: VoiceEmotionService
fusion_service: MultimodalFusionService


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global emotion_service, context_service, requirement_service
    global retrieval_service, recommendation_engine, camera_service
    global voice_service, fusion_service

    init_db()
    emotion_service = EmotionModelService()
    context_service = ContextUnderstandingService()
    requirement_service = RequirementIdentifierService()
    retrieval_service = KnowledgeRetrievalService()
    camera_service = CameraExpressionService()
    voice_service = VoiceEmotionService()
    fusion_service = MultimodalFusionService()
    recommendation_engine = RecommendationEngine(
        emotion_service=emotion_service,
        context_service=context_service,
        requirement_service=requirement_service,
        retrieval_service=retrieval_service,
        fusion_service=fusion_service,
    )
    yield


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Academic AI/ML Emotion-Aware Personalised Mental Health Support System API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
        "models": emotion_service.status(),
        "requirement_model_loaded": requirement_service.is_ready,
        "knowledge_resources_count": len(retrieval_service.resources),
        "camera_analysis": camera_service.status(),
        "voice_analysis": voice_service.status(),
        "privacy": {
            "stores_conversations_by_default": False,
            "saves_camera_frames": False,
            "saves_voice_recordings": False,
        },
    }


@app.get("/api/model/info")
def get_model_info() -> Dict[str, Any]:
    return {
        "status": emotion_service.status(),
        "requirement_model_loaded": requirement_service.is_ready,
        "requirement_categories": REQUIREMENT_METADATA,
        "evaluation_metrics": emotion_service.metrics,
        "dataset_stats": emotion_service.dataset_stats,
        "camera_status": camera_service.status(),
        "voice_status": voice_service.status(),
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }


@app.post("/api/analyze")
def analyze_message(payload: AnalyzeRequest) -> Dict[str, Any]:
    if not emotion_service.is_ready or not requirement_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="ML models are not loaded. Run backend/ml/train_models.py to train model artifacts.",
        )
    result = recommendation_engine.run_pipeline(
        raw_text=payload.text,
        clarification_answer=payload.clarification_answer,
        override_requirement=payload.override_requirement,
        excluded_requirements=payload.excluded_requirements,
        excluded_resource_ids=payload.excluded_resource_ids,
        camera_expression=payload.camera_expression,
        voice_emotion=payload.voice_emotion,
    )
    if not result.get("valid", False):
        raise HTTPException(status_code=400, detail=result.get("error", "Invalid message."))
    return result


@app.post("/api/emotion/predict")
def predict_emotion(payload: TextRequest) -> Dict[str, Any]:
    val = validate_user_message(payload.text)
    if not val["valid"]:
        raise HTTPException(status_code=400, detail=val["error"])
    if not emotion_service.is_ready:
        raise HTTPException(status_code=503, detail="Emotion model not loaded.")
    return emotion_service.predict(val["text"])


@app.post("/api/context/analyze")
def analyze_context(payload: TextRequest) -> Dict[str, Any]:
    val = validate_user_message(payload.text)
    if not val["valid"]:
        raise HTTPException(status_code=400, detail=val["error"])
    emo = emotion_service.predict(val["text"]) if emotion_service.is_ready else None
    return context_service.analyze(val["text"], emotion_result=emo)


@app.post("/api/requirement/identify")
def identify_requirement(payload: TextRequest) -> Dict[str, Any]:
    val = validate_user_message(payload.text)
    if not val["valid"]:
        raise HTTPException(status_code=400, detail=val["error"])
    if not requirement_service.is_ready:
        raise HTTPException(status_code=503, detail="Support requirement model not loaded.")
    emo = emotion_service.predict(val["text"]) if emotion_service.is_ready else None
    ctx = context_service.analyze(val["text"], emotion_result=emo)
    safety = assess_safety(val["text"])
    return requirement_service.identify(val["text"], emo, ctx, safety)


@app.get("/api/knowledge/resources")
def get_knowledge_resources(
    category: Optional[str] = Query(default=None),
    context_domain: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    items = list_resources(category=category, context_domain=context_domain)
    return {"count": len(items), "resources": items}


@app.post("/api/knowledge/search")
def search_knowledge(payload: KnowledgeSearchRequest) -> Dict[str, Any]:
    results = retrieval_service.retrieve(
        query=payload.query,
        requirement=payload.requirement,
        context_domain=payload.context_domain,
        emotions=payload.emotions,
        top_k=payload.top_k,
    )
    return {"count": len(results), "resources": results}


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest) -> Dict[str, Any]:
    val = validate_user_message(payload.text)
    if not val["valid"]:
        raise HTTPException(status_code=400, detail=val["error"])

    reassessed_req: Optional[str] = None
    alternative_result: Optional[Dict[str, Any]] = None

    if not payload.helpful:
        reassessed_req = requirement_service.reassess_after_unhelpful_feedback(
            previous_requirement=payload.previous_requirement,
            reason=payload.reason or "default",
            tried_requirements=payload.tried_requirements,
        )
        excluded_res = list(payload.excluded_resource_ids or [])
        if payload.resource_id is not None and payload.resource_id not in excluded_res:
            excluded_res.append(payload.resource_id)

        alternative_result = recommendation_engine.run_pipeline(
            raw_text=val["text"],
            override_requirement=reassessed_req,
            excluded_requirements=list(set((payload.tried_requirements or []) + [payload.previous_requirement])),
            excluded_resource_ids=excluded_res,
            camera_expression=payload.camera_expression,
            is_reassessment=True,
            reassessment_reason=payload.reason or "not_helpful",
        )

    # Privacy-safe SQLite write: raw message text is NEVER stored
    db_res = record_feedback(
        helpful=payload.helpful,
        reason=payload.reason,
        predicted_emotion=payload.predicted_emotion,
        context_domain=payload.context_domain,
        requirement=payload.previous_requirement,
        reassessed_requirement=reassessed_req,
        resource_id=payload.resource_id,
        consent_given=payload.consent_given,
    )

    return {
        "feedback_record": db_res,
        "reassessed": not payload.helpful,
        "previous_requirement": payload.previous_requirement,
        "reassessed_requirement": reassessed_req,
        "alternative_recommendation": alternative_result,
    }


@app.get("/api/feedback/stats")
def feedback_statistics() -> Dict[str, Any]:
    return get_feedback_stats()


@app.get("/api/camera/status")
def camera_status() -> Dict[str, Any]:
    return camera_service.status()


@app.post("/api/camera/analyze")
def analyze_camera_frame(payload: CameraFrameRequest) -> Dict[str, Any]:
    if not payload.consent_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Explicit camera consent is required before analyzing a facial frame.",
        )
    return camera_service.analyze_base64_frame(payload.image_base64)


@app.get("/api/voice/status")
def voice_status() -> Dict[str, Any]:
    return voice_service.status()


@app.post("/api/voice/analyze")
async def analyze_voice_audio(
    audio: UploadFile = File(...),
    consent_confirmed: bool = Form(False),
) -> Dict[str, Any]:
    if not consent_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Explicit microphone consent is required before analyzing an audio recording.",
        )
    raw_bytes = await audio.read()
    try:
        return voice_service.analyze_audio_bytes(raw_bytes, filename=audio.filename or "")
    finally:
        # Release uploaded buffer reference explicitly — never written to disk
        del raw_bytes


@app.post("/api/multimodal/fuse")
def fuse_modalities(payload: MultimodalFuseRequest) -> Dict[str, Any]:
    return fusion_service.fuse(
        text_emotion=payload.text_emotion,
        face_expression=payload.camera_expression,
        voice_emotion=payload.voice_emotion,
    )


# Dormant backwards-compatibility routes (kept per project approval)
@app.get("/api/safety/resources")
def safety_resources() -> Dict[str, Any]:
    return {
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        "emergency_resources": EMERGENCY_RESOURCES,
    }


@app.get("/api/preferences")
def read_preferences(client_id: str = Query(..., min_length=4, max_length=80)) -> Dict[str, Any]:
    return get_preferences(client_id)


@app.put("/api/preferences")
def save_preferences(payload: PreferencesRequest) -> Dict[str, Any]:
    return upsert_preferences(
        client_id=payload.client_id,
        preferred_region=payload.preferred_region,
        show_pipeline_trace=payload.show_pipeline_trace,
    )
