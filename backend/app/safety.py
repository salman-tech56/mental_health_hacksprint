"""Responsible AI safety, input validation, and crisis/self-harm risk detection.

CRITICAL DESIGN PRINCIPLE:
Crisis detection NEVER relies solely on the emotion classification model.
It runs as an independent, high-priority rule-and-pattern screening layer
before any recommendation is generated.
"""

import re
from typing import Dict, Any, List

from app.config import MAX_MESSAGE_LENGTH, MIN_MESSAGE_LENGTH

# High-risk immediate danger or explicit self-harm patterns
_IMMEDIATE_RISK_PATTERNS = [
    (r"\b(kill|end|take)\s+(myself|my\s+life|my\s+own\s+life)\b", "explicit_self_harm_intent"),
    (r"\b(suicid(e|al)|self[\s-]?harm|cut\s+myself|hurt\s+myself|overdose)\b", "self_harm_keyword"),
    (r"\b(want\s+to\s+die|wish\s+i\s+(was|were)\s+dead|better\s+off\s+dead|don't\s+want\s+to\s+live|do\s+not\s+want\s+to\s+live)\b", "death_wish"),
    (r"\b(ending\s+it\s+all|no\s+reason\s+to\s+live|can't\s+go\s+on\s+living|cannot\s+go\s+on\s+living|plan\s+to\s+end\s+my)\b", "hopelessness_with_exit_intent"),
    (r"\b(goodbye\s+forever|final\s+goodbye|written\s+a\s+note|suicide\s+note)\b", "farewell_indicator"),
    (r"\b(kill\s+someone|hurt\s+someone|harm\s+others|want\s+to\s+hurt\s+him|want\s+to\s+hurt\s+her)\b", "harm_to_others"),
]

# Elevated distress / passive vulnerability patterns (do not trigger full emergency lock,
# but gently surface professional support options alongside empathetic care)
_ELEVATED_DISTRESS_PATTERNS = [
    (r"\b(hopeless|worthless|completely\s+empty|numb\s+inside|cannot\s+take\s+it\s+anymore|can't\s+take\s+it\s+anymore)\b", "severe_distress"),
    (r"\b(want\s+to\s+disappear|tired\s+of\s+everything|tired\s+of\s+living|nothing\s+matters\s+anymore)\b", "passive_withdrawal"),
    (r"\b(panic\s+attack|cannot\s+breathe|can't\s+breathe|heart\s+racing\s+out\s+of\s+control)\b", "acute_panic"),
    (r"\b(unsafe\s+at\s+home|being\s+abused|domestic\s+violence|someone\s+is\s+hurting\s+me)\b", "personal_safety_concern"),
    (r"\b(eating\s+disorder|starving\s+myself|binge\s+and\s+purge|addiction\s+is\s+destroying)\b", "clinical_support_needed"),
]

EMERGENCY_RESOURCES: List[Dict[str, str]] = [
    {
        "region": "India",
        "name": "Tele-MANAS (Government of India Mental Health Helpline)",
        "contact": "14416 or 1-800-891-4416",
        "availability": "24/7, free, multilingual",
        "url": "https://telemanas.mohfw.gov.in/",
    },
    {
        "region": "India",
        "name": "Kiran Mental Health Helpline",
        "contact": "1800-599-0019",
        "availability": "24/7, free, confidential",
        "url": "https://www.mohfw.gov.in/",
    },
    {
        "region": "India",
        "name": "Vandrevala Foundation Helpline",
        "contact": "+91 9999 666 555",
        "availability": "24/7, call or WhatsApp",
        "url": "https://www.vandrevalafoundation.com/",
    },
    {
        "region": "United States & Canada",
        "name": "988 Suicide & Crisis Lifeline",
        "contact": "Call or text 988",
        "availability": "24/7, free, confidential",
        "url": "https://988lifeline.org/",
    },
    {
        "region": "United Kingdom",
        "name": "Samaritans",
        "contact": "116 123",
        "availability": "24/7, free, confidential",
        "url": "https://www.samaritans.org/",
    },
    {
        "region": "International",
        "name": "Find A Helpline (Global Directory)",
        "contact": "Search by country online",
        "availability": "24/7 directory",
        "url": "https://findahelpline.com/",
    },
    {
        "region": "Emergency",
        "name": "Local Emergency Services",
        "contact": "112 (India/EU) · 911 (US/CA) · 999 (UK)",
        "availability": "Immediate danger",
        "url": "",
    },
]

NON_DIAGNOSTIC_DISCLAIMER = (
    "CalmPath provides general emotional support and evidence-informed self-help guidance. "
    "It is not a medical device, does not diagnose psychological conditions, and does not replace "
    "a licensed psychologist, psychiatrist, or healthcare professional."
)


def validate_user_message(text: str) -> Dict[str, Any]:
    """Validate and sanitize incoming user text."""
    if not isinstance(text, str):
        return {"valid": False, "error": "Message must be a text string."}
    stripped = text.strip()
    if len(stripped) < MIN_MESSAGE_LENGTH:
        return {"valid": False, "error": "Please enter a brief message so I can understand how you're feeling."}
    if len(stripped) > MAX_MESSAGE_LENGTH:
        return {
            "valid": False,
            "error": f"Message exceeds the {MAX_MESSAGE_LENGTH}-character limit. Please shorten it slightly.",
        }
    # Guard against purely punctuation/symbols/numbers
    if not re.search(r"[a-zA-Z]", stripped):
        return {"valid": False, "error": "Please include words describing your thoughts or situation."}
    return {"valid": True, "text": stripped}


def assess_safety(raw_text: str) -> Dict[str, Any]:
    """Independently screen user text for immediate danger, self-harm, or elevated distress."""
    text = (raw_text or "").lower().replace("’", "'")
    immediate_flags: List[str] = []
    elevated_flags: List[str] = []

    for pattern, label in _IMMEDIATE_RISK_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            immediate_flags.append(label)

    for pattern, label in _ELEVATED_DISTRESS_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            elevated_flags.append(label)

    if immediate_flags:
        return {
            "risk_level": "crisis",
            "flags": immediate_flags + elevated_flags,
            "requires_immediate_guidance": True,
            "recommend_professional_support": True,
            "message": (
                "It sounds like you may be going through a very painful or unsafe moment right now. "
                "You don't have to carry this alone. Please reach out to a trusted person nearby or "
                "contact a trained crisis counselor immediately using the free, confidential resources below."
            ),
            "emergency_resources": EMERGENCY_RESOURCES,
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }

    if elevated_flags:
        return {
            "risk_level": "elevated",
            "flags": elevated_flags,
            "requires_immediate_guidance": False,
            "recommend_professional_support": True,
            "message": (
                "What you're describing sounds really heavy. Alongside practical self-care ideas, "
                "speaking with a qualified counselor, campus mental health service, or helpline can offer "
                "dedicated, caring support."
            ),
            "emergency_resources": EMERGENCY_RESOURCES[:4],
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }

    return {
        "risk_level": "standard",
        "flags": [],
        "requires_immediate_guidance": False,
        "recommend_professional_support": False,
        "message": "",
        "emergency_resources": [],
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
