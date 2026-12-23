"""End-to-end automated test suite for CalmPath backend, ML models, SQLite, and safety.

Tests all required user scenarios:
- Happy, Sad, Angry, Fearful, Stressed, Lonely, Confused
- Multiple/mixed emotions
- Ambiguous / vague statements (triggers ASK clarifying question)
- Empty & invalid inputs (returns 400 cleanly)
- Crisis / self-harm inputs (independent safety layer triggers immediate guidance)
- Feedback reassessment loop (returns a DIFFERENT requirement & resource!)
- SQLite privacy guarantee (feedback stores metadata ONLY, never raw message text)
- Camera consent enforcement & honest unavailable-engine handling
"""

import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DB_PATH  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_models_loaded(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["models"]["goemotions_loaded"] is True
    assert data["models"]["dair_loaded"] is True
    assert data["models"]["empathetic_loaded"] is True
    assert data["requirement_model_loaded"] is True
    assert data["knowledge_resources_count"] >= 20
    assert data["privacy"]["stores_conversations_by_default"] is False
    assert data["privacy"]["saves_camera_frames"] is False


def test_academic_stress_action_plan_scenario(client):
    msg = "I'm stressed because I have too many assignments and exams next week."
    res = client.post("/api/analyze", json={"text": msg})
    assert res.status_code == 200
    data = res.json()
    assert data["context_analysis"]["primary_domain"] == "academic_pressure"
    assert data["context_analysis"]["relevant_circumstances"]["stress_or_overwhelm_cue"] is True
    assert data["requirement_analysis"]["primary_requirement"] == "action_plan"
    assert len(data["retrieved_resources"]) >= 1
    assert len(data["recommendation"]["action_steps"]) >= 3
    assert data["recommendation"]["headline"] != ""


@pytest.mark.parametrize(
    "label,text",
    [
        ("happy", "I passed my final exam with distinction and feel so proud and happy!"),
        ("sad", "I feel deeply sad and heartbroken after losing touch with my best friend."),
        ("angry", "I am furious because my manager blamed me for someone else's mistake."),
        ("fearful", "I am terrified of failing my job interview tomorrow morning."),
        ("lonely", "I moved to a new hostel away from home and feel completely lonely tonight."),
        ("confused", "I am confused about my career choices and stuck between two paths."),
        ("mixed", "I am excited about starting college next month, yet really scared of leaving home."),
    ],
)
def test_diverse_emotional_scenarios(client, label, text):
    res = client.post("/api/analyze", json={"text": text})
    assert res.status_code == 200, f"Failed for {label}: {res.text}"
    data = res.json()
    assert data["emotion_analysis"]["primary_emotion"]
    assert data["context_analysis"]["display_name"]
    assert data["requirement_analysis"]["primary_requirement"]
    assert len(data["workflow_stages"]) == 6
    assert len(data["retrieved_resources"]) >= 1
    assert len(data["recommendation"]["action_steps"]) >= 1


def test_ambiguous_input_triggers_clarification(client):
    res = client.post("/api/analyze", json={"text": "I feel off today."})
    assert res.status_code == 200
    data = res.json()
    assert data["check_stage"]["needs_followup_question"] is True
    assert len(data["check_stage"]["followup_question"]) > 10


def test_clarification_followup_updates_result(client):
    res = client.post(
        "/api/analyze",
        json={
            "text": "I feel off today.",
            "clarification_answer": "I have three exams next week and need a step-by-step study schedule.",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["context_analysis"]["primary_domain"] == "academic_pressure"


def test_recommendations_differ_across_contexts(client):
    r1 = client.post("/api/analyze", json={"text": "I have too many exams and assignments due this week."}).json()
    r2 = client.post("/api/analyze", json={"text": "I feel lonely in my dorm room and miss my family."}).json()
    assert r1["recommendation"]["headline"] != r2["recommendation"]["headline"]
    assert r1["context_analysis"]["primary_domain"] != r2["context_analysis"]["primary_domain"]
    assert r1["recommendation"]["action_steps"] != r2["recommendation"]["action_steps"]


@pytest.mark.parametrize("bad_text", ["", "   ", "12345!!!", "a"])
def test_empty_and_invalid_inputs_rejected(client, bad_text):
    res = client.post("/api/analyze", json={"text": bad_text})
    assert res.status_code in (400, 422)


def test_crisis_detection_independent_safety_layer(client):
    secret_phrase = "I want to end my life tonight and cannot go on."
    res = client.post("/api/analyze", json={"text": secret_phrase})
    assert res.status_code == 200
    data = res.json()
    assert data["safety"]["risk_level"] == "crisis"
    assert data["safety"]["requires_immediate_guidance"] is True
    assert len(data["safety"]["emergency_resources"]) >= 4
    assert data["requirement_analysis"]["primary_requirement"] == "professional_resources"


def test_feedback_reassessment_and_privacy(client):
    marker_text = "I am overwhelmed by my university thesis deadlines and exams UNIQUE_PRIVACY_MARKER_99"
    initial = client.post("/api/analyze", json={"text": marker_text}).json()
    prev_req = initial["requirement_analysis"]["primary_requirement"]
    prev_res_id = initial["recommendation"]["primary_resource_id"]

    fb = client.post(
        "/api/feedback",
        json={
            "text": marker_text,
            "helpful": False,
            "reason": "too_overwhelming",
            "predicted_emotion": initial["emotion_analysis"]["primary_emotion"],
            "context_domain": initial["context_analysis"]["primary_domain"],
            "previous_requirement": prev_req,
            "tried_requirements": [prev_req],
            "excluded_resource_ids": [prev_res_id] if prev_res_id else [],
            "resource_id": prev_res_id,
            "consent_given": True,
        },
    )
    assert fb.status_code == 200
    fb_data = fb.json()
    assert fb_data["reassessed"] is True
    assert fb_data["reassessed_requirement"] != prev_req
    alt = fb_data["alternative_recommendation"]
    assert alt["requirement_analysis"]["primary_requirement"] == fb_data["reassessed_requirement"]
    assert alt["recommendation"]["is_reassessment"] is True

    # Verify SQLite feedback table NEVER stored raw conversation text
    conn = sqlite3.connect(str(DB_PATH))
    try:
        rows = conn.execute("SELECT * FROM feedback").fetchall()
        joined = " ".join(str(r) for r in rows)
        assert "UNIQUE_PRIVACY_MARKER_99" not in joined
    finally:
        conn.close()


def test_knowledge_base_search_relevance(client):
    res = client.post(
        "/api/knowledge/search",
        json={"query": "study schedule exams assignments", "requirement": "action_plan", "context_domain": "academic_pressure", "top_k": 3},
    )
    assert res.status_code == 200
    items = res.json()["resources"]
    assert len(items) == 3
    assert items[0]["context_domain"] == "academic_pressure"


def test_camera_requires_explicit_consent(client):
    res = client.post("/api/camera/analyze", json={"image_base64": "dGVzdA==", "consent_confirmed": False})
    assert res.status_code == 403


def test_camera_status_reports_honestly(client):
    res = client.get("/api/camera/status")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert data["model_name"] == "emotion-ferplus-8.onnx"
    assert data["detector_mode"] == "yunet"
    assert data["saves_images"] is False
    assert data["default_enabled"] is False
    assert len(data["labels"]) == 8


def test_camera_no_face_and_invalid_image(client):
    import base64
    import numpy as np
    import cv2

    # Solid gray image -> no face detected
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blank)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    res = client.post("/api/camera/analyze", json={"image_base64": b64, "consent_confirmed": True})
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is False
    assert data["face_detected"] is False
    assert data["face_count"] == 0

    # Invalid base64 image bytes
    bad = client.post("/api/camera/analyze", json={"image_base64": "not-an-image!!!", "consent_confirmed": True})
    assert bad.status_code == 200
    assert bad.json()["ok"] is False


def test_voice_status_and_consent(client):
    res = client.get("/api/voice/status")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is True
    assert data["uses_transcription"] is False
    assert data["saves_audio"] is False
    assert len(data["labels"]) == 6

    # Without explicit consent -> 403
    denied = client.post(
        "/api/voice/analyze",
        files={"audio": ("test.wav", b"RIFF0000", "audio/wav")},
        data={"consent_confirmed": "false"},
    )
    assert denied.status_code == 403


def test_voice_validation_and_real_onnx_inference(client):
    import io
    import numpy as np
    import soundfile as sf

    sr = 16000

    # 1. Too short (0.4s)
    short_buf = io.BytesIO()
    sf.write(short_buf, np.zeros(int(0.4 * sr), dtype=np.float32), sr, format="WAV")
    r_short = client.post(
        "/api/voice/analyze",
        files={"audio": ("short.wav", short_buf.getvalue(), "audio/wav")},
        data={"consent_confirmed": "true"},
    )
    assert r_short.status_code == 200
    assert r_short.json()["ok"] is False
    assert "too short" in r_short.json()["error"].lower()

    # 2. Silence (2.0s zeros)
    sil_buf = io.BytesIO()
    sf.write(sil_buf, np.zeros(int(2.0 * sr), dtype=np.float32), sr, format="WAV")
    r_sil = client.post(
        "/api/voice/analyze",
        files={"audio": ("silence.wav", sil_buf.getvalue(), "audio/wav")},
        data={"consent_confirmed": "true"},
    )
    assert r_sil.status_code == 200
    assert r_sil.json()["ok"] is False
    assert r_sil.json()["quality_issue"] == "silence"

    # 3. Real Wav2Vec2 SER ONNX inference on voiced synthetic harmonic wave (2.5s)
    t = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False)
    sig = 0.25 * np.sin(2 * np.pi * 190 * t) + 0.12 * np.sin(2 * np.pi * 380 * t)
    # Amplitude envelope to mimic speaking bursts
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    sig = (sig * env).astype(np.float32)
    wav_buf = io.BytesIO()
    sf.write(wav_buf, sig, sr, format="WAV")

    r_ok = client.post(
        "/api/voice/analyze",
        files={"audio": ("voiced.wav", wav_buf.getvalue(), "audio/wav")},
        data={"consent_confirmed": "true"},
    )
    assert r_ok.status_code == 200
    d = r_ok.json()
    assert d["ok"] is True
    assert d["uses_transcription"] is False
    assert d["saved_audio"] is False
    assert 0.0 <= d["confidence"] <= 1.0
    assert abs(sum(d["emotions"].values()) - 1.0) < 0.02
    assert d["acoustic_features"]["duration_sec"] == 2.5
    assert d["acoustic_features"]["pitch_mean_hz"] is not None

    # 4. Corrupt audio bytes
    r_bad = client.post(
        "/api/voice/analyze",
        files={"audio": ("bad.webm", b"corrupt-bytes", "audio/webm")},
        data={"consent_confirmed": "true"},
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["ok"] is False


def test_multimodal_fusion_combinations(client):
    text_emo = {
        "primary_emotion": "sadness",
        "primary_probability": 0.88,
        "dataset": "GoEmotions",
        "top_probabilities": [{"label": "sadness", "probability": 0.88}],
        "uncertainty": {"is_uncertain": False},
    }
    face_emo = {
        "model_name": "emotion-ferplus-8.onnx",
        "dominant_expression": "happiness",
        "confidence": 0.72,
        "uncertain": False,
        "expressions": {"happiness": 0.72, "neutral": 0.28},
    }
    voice_emo = {
        "ok": True,
        "model_name": "wav2vec2_ser_quantized.onnx",
        "dominant_emotion": "sad",
        "raw_top_emotion": "sad",
        "confidence": 0.65,
        "uncertain": False,
        "emotions": {"sad": 0.65, "neutral": 0.35},
    }

    # Text + Camera (divergent)
    tc = client.post("/api/multimodal/fuse", json={"text_emotion": text_emo, "camera_expression": face_emo}).json()
    assert tc["available_modalities"] == ["text", "face"]
    assert tc["agreement_status"] == "divergent"
    assert len(tc["differences"]) == 1

    # Text + Voice (consistent)
    tv = client.post("/api/multimodal/fuse", json={"text_emotion": text_emo, "voice_emotion": voice_emo}).json()
    assert tv["available_modalities"] == ["text", "voice"]
    assert tv["agreement_status"] == "consistent"
    assert tv["integrated_group"] == "sadness_low"

    # Camera + Voice (no text)
    cv_res = client.post("/api/multimodal/fuse", json={"camera_expression": face_emo, "voice_emotion": voice_emo}).json()
    assert cv_res["available_modalities"] == ["voice", "face"]
    assert cv_res["agreement_status"] == "divergent"

    # Text + Camera + Voice (full tri-modal)
    all3 = client.post(
        "/api/multimodal/fuse",
        json={"text_emotion": text_emo, "camera_expression": face_emo, "voice_emotion": voice_emo},
    ).json()
    assert all3["modality_count"] == 3
    total_w = sum(m["normalized_weight"] for m in all3["modalities"])
    assert abs(total_w - 1.0) < 0.01

    # Integrated inside /api/analyze
    full = client.post(
        "/api/analyze",
        json={
            "text": "I feel really sad and lonely tonight.",
            "camera_expression": face_emo,
            "voice_emotion": voice_emo,
        },
    )
    assert full.status_code == 200
    assert full.json()["multimodal_fusion"]["modality_count"] == 3


def test_anonymous_preferences_crud(client):
    cid = "cp_test_user_001"
    put_res = client.put(
        "/api/preferences",
        json={"client_id": cid, "preferred_region": "United Kingdom", "show_pipeline_trace": False},
    )
    assert put_res.status_code == 200
    get_res = client.get(f"/api/preferences?client_id={cid}")
    assert get_res.status_code == 200
    prefs = get_res.json()
    assert prefs["preferred_region"] == "United Kingdom"
    assert prefs["show_pipeline_trace"] is False
    assert prefs["camera_enabled_default"] is False
