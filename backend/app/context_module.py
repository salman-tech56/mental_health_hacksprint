"""Context Understanding Module (strictly separated from Emotion Classification).

Identifies:
1. Primary life domain / situation (e.g., Academic pressure, Work-related stress,
   Relationship difficulties, Loneliness & social isolation, Personal confusion,
   Health & sleep wellbeing, Financial & life transition, General emotional difficulty).
2. Secondary contributing domains when a message spans multiple life areas.
3. Main problem statement extracted cleanly from the user's own text.
4. Relevant circumstances (urgency/deadlines, intensity, duration, social setting).
5. Key entities/details (specific stressors mentioned like "exams", "assignments", "boss").
6. Explicit relationship connecting the situation to the predicted emotion.

Approach: Transparent hybrid combining TF-IDF cosine similarity against structured
situation prototypes + curated linguistic cue matching (no hidden black-box logic).
"""

import re
from typing import Dict, Any, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.preprocessing import clean_text

CONTEXT_PROTOTYPES: Dict[str, Dict[str, Any]] = {
    "academic_pressure": {
        "display_name": "Academic pressure",
        "description": "Coursework load, exams, assignments, grades, thesis, or study overwhelm.",
        "keywords": [
            "exam", "exams", "assignment", "assignments", "homework", "thesis", "dissertation",
            "semester", "grade", "grades", "gpa", "study", "studying", "revision", "viva",
            "lecture", "lectures", "professor", "college", "university", "school", "class",
            "classes", "coursework", "lab report", "quiz", "finals", "midterm", "backlog",
            "submission", "presentation", "degree", "failing", "deadline", "deadlines", "campus",
        ],
        "prototype_text": (
            "too many assignments exams studying college university grades semester finals "
            "homework thesis deadlines viva lab report coursework failing class professor"
        ),
    },
    "work_stress": {
        "display_name": "Work-related stress",
        "description": "Job workload, workplace conflict, manager pressure, career uncertainty, or burnout.",
        "keywords": [
            "work", "job", "boss", "manager", "coworker", "coworkers", "colleague", "office",
            "shift", "promotion", "fired", "layoff", "internship", "interview", "salary",
            "career", "client", "clients", "meeting", "meetings", "overtime", "burnout",
            "workload", "project", "ticket", "tickets", "resume", "job search", "rejection",
            "team", "teammates", "workplace",
        ],
        "prototype_text": (
            "overwhelmed at work job stress boss manager coworker deadline burnout overtime "
            "career interview internship rejection workplace workload project meetings"
        ),
    },
    "relationship_difficulties": {
        "display_name": "Relationship difficulties",
        "description": "Conflict, breakup, trust strain, or communication challenges with partner, friends, or family.",
        "keywords": [
            "partner", "boyfriend", "girlfriend", "husband", "wife", "breakup", "broke up",
            "ex", "argument", "fight", "argued", "conflict", "family", "parents", "mom", "dad",
            "mother", "father", "sibling", "brother", "sister", "roommate", "roommates",
            "friend", "friends", "friendship", "trust", "betrayed", "ignored", "relationship",
            "marriage", "divorce", "snapped",
        ],
        "prototype_text": (
            "argument fight breakup relationship partner parents family mom dad friend "
            "friendship conflict ignored hurt roommate communication trust"
        ),
    },
    "loneliness_isolation": {
        "display_name": "Loneliness & social isolation",
        "description": "Feeling disconnected, isolated, homesick, left out, or missing meaningful connection.",
        "keywords": [
            "lonely", "alone", "loneliness", "isolated", "isolation", "homesick", "miss my family",
            "missing home", "no friends", "left out", "excluded", "invisible", "nobody cares",
            "no one talks", "empty room", "by myself", "disconnected", "nobody checks",
            "new city", "dorm", "hostel", "all alone", "grief", "lost my",
        ],
        "prototype_text": (
            "feeling lonely alone isolated disconnected homesick left out excluded no friends "
            "nobody checks in missing family empty room invisible grief"
        ),
    },
    "personal_confusion": {
        "display_name": "Personal confusion & uncertainty",
        "description": "Difficulty naming feelings, indecision, life direction questions, or mixed inner signals.",
        "keywords": [
            "confused", "confusion", "unsure", "uncertain", "lost", "direction", "purpose",
            "stuck", "indecisive", "mixed feelings", "don't know what", "do not know what",
            "cannot decide", "can't decide", "overthinking", "torn", "weird", "off today",
            "messy", "unclear", "complicated", "meh", "not sure", "meaning", "future",
            "two choices", "doubt myself", "imposter",
        ],
        "prototype_text": (
            "confused unsure uncertain do not know what I am feeling lost stuck indecisive "
            "mixed feelings overthinking future purpose unclear messy complicated"
        ),
    },
    "health_sleep_wellbeing": {
        "display_name": "Health, sleep & physical wellbeing",
        "description": "Fatigue, sleep disruption, physical tension, panic sensations, or health worry.",
        "keywords": [
            "sleep", "sleeping", "insomnia", "tired", "exhausted", "fatigue", "drained",
            "headache", "tense", "tension", "panic", "heart racing", "breathing", "ill",
            "sick", "health", "hospital", "doctor", "diagnosis", "appetite", "energy",
            "all-nighter", "all-nighters", "nightmares", "racing thoughts", "burnout", "rest",
        ],
        "prototype_text": (
            "cannot sleep insomnia tired exhausted fatigued physical tension panic heart racing "
            "health worry doctor nightmares drained no energy racing thoughts at night"
        ),
    },
    "financial_life_transition": {
        "display_name": "Financial & life transition",
        "description": "Money pressure, bills, moving cities, major changes, or adapting to unfamiliar routines.",
        "keywords": [
            "money", "bills", "rent", "debt", "loan", "tuition", "afford", "financial",
            "broke", "expenses", "saving", "moving", "apartment", "new place", "transition",
            "relocating", "budget", "cost", "fee", "fees",
        ],
        "prototype_text": (
            "money bills rent debt financial stress loan tuition afford moving apartment "
            "relocating new city transition expenses budget"
        ),
    },
    "positive_reflection": {
        "display_name": "Positive moment & personal growth",
        "description": "Celebrating progress, gratitude, relief, pride, excitement, or good news.",
        "keywords": [
            "passed", "achieved", "proud", "grateful", "thankful", "excited", "happy",
            "celebrate", "accomplished", "succeeded", "won", "got the job", "got accepted",
            "finished", "milestone", "promoted", "progress", "relief", "relieved", "amazing",
        ],
        "prototype_text": (
            "happy proud grateful excited passed exam got job milestone accomplished relief "
            "celebrating progress good news thankful"
        ),
    },
}

_TIMEFRAME_PATTERNS = [
    (r"\b(tonight|today|right now|this morning|this afternoon|this evening|currently)\b", "immediate / today"),
    (r"\b(tomorrow|next day)\b", "tomorrow"),
    (r"\b(this week|next week|few days|coming days|three days|two days|weekend)\b", "this or next week"),
    (r"\b(this month|next month|weeks|for months|lately|recently|all week|all month)\b", "ongoing / weeks+"),
    (r"\b(2am|3am|late at night|midnight|night)\b", "late night"),
]

_INTENSITY_PATTERNS = [
    (r"\b(too many|overwhelmed|completely|extremely|so much|exhausted|unbearable|drowning|crushed|paralyzed|deeply|painfully|terrible|awful|severely|really hard|can't handle|cannot handle)\b", "high"),
    (r"\b(stressed|worried|frustrated|upset|drained|anxious|scared|sad|lonely|angry|nervous|tired|heavy|hurt)\b", "moderate"),
    (r"\b(a bit|slightly|kind of|somewhat|a little|minor|meh|off)\b", "mild"),
]

_STRESS_TERMS = {
    "stressed", "stress", "stressful", "overwhelmed", "pressure", "burnout",
    "deadline", "deadlines", "too many", "piling up", "behind", "exhausted",
    "drained", "all-nighter", "tense", "anxious", "workload",
}


class ContextUnderstandingService:
    def __init__(self) -> None:
        self.domain_keys = list(CONTEXT_PROTOTYPES.keys())
        corpus = [CONTEXT_PROTOTYPES[k]["prototype_text"] for k in self.domain_keys]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.prototype_matrix = self.vectorizer.fit_transform(corpus)

    def _extract_details(self, raw_text: str, cleaned: str) -> List[str]:
        matched_terms: List[str] = []
        seen = set()
        for cfg in CONTEXT_PROTOTYPES.values():
            for kw in cfg["keywords"]:
                pat = r"\b" + re.escape(kw) + r"\b"
                if re.search(pat, cleaned) and kw not in seen:
                    seen.add(kw)
                    matched_terms.append(kw)
        # Keep concise, most informative terms (max 10)
        return matched_terms[:10]

    def _detect_timeframes(self, raw_text: str) -> List[str]:
        found = []
        for pat, label in _TIMEFRAME_PATTERNS:
            if re.search(pat, raw_text, flags=re.IGNORECASE):
                found.append(label)
        return found or ["unspecified"]

    def _detect_intensity(self, raw_text: str) -> str:
        for pat, level in _INTENSITY_PATTERNS:
            if re.search(pat, raw_text, flags=re.IGNORECASE):
                return level
        return "unclear"

    def _extract_main_problem(self, raw_text: str) -> str:
        """Pull the core causal clause ('because ...', 'about ...', 'with ...') when present."""
        m = re.search(
            r"\b(?:because|since|due to|about|over|from|after)\s+([^.!?\n]{4,140})",
            raw_text,
            flags=re.IGNORECASE,
        )
        if m:
            clause = m.group(1).strip(" ,;:")
            return clause[0].upper() + clause[1:] if clause else raw_text.strip()
        # Fall back to first substantive sentence
        sentences = [s.strip() for s in re.split(r"[.!?\n]+", raw_text) if s.strip()]
        if sentences:
            s = sentences[0]
            return s[:140] + ("…" if len(s) > 140 else "")
        return raw_text.strip()[:140]

    def _extract_social_setting(self, cleaned: str) -> str:
        if re.search(r"\b(alone|by myself|dorm|hostel|empty room|isolated)\b", cleaned):
            return "alone / isolated setting"
        if re.search(r"\b(parents|mom|dad|mother|father|family|home|sibling)\b", cleaned):
            return "family context"
        if re.search(r"\b(partner|boyfriend|girlfriend|husband|wife|ex|breakup)\b", cleaned):
            return "romantic relationship"
        if re.search(r"\b(friend|friends|roommate|roommates|classmates|team|teammates)\b", cleaned):
            return "peer / social group"
        if re.search(r"\b(boss|manager|coworker|coworkers|colleague|client)\b", cleaned):
            return "workplace interaction"
        if re.search(r"\b(professor|teacher|advisor)\b", cleaned):
            return "academic interaction"
        return "personal / unspecified"

    def _has_stress_signal(self, cleaned: str) -> bool:
        return any(
            re.search(r"\b" + re.escape(t) + r"\b", cleaned) if " " not in t else t in cleaned
            for t in _STRESS_TERMS
        )

    def _build_relationship(
        self,
        domain_key: str,
        display_name: str,
        main_problem: str,
        predicted_emotion: str,
        stress_signal: bool,
        timeframe: str,
    ) -> str:
        emo_phrase = (
            f"stress/overwhelm (ML emotion label: {predicted_emotion})"
            if stress_signal and predicted_emotion in ("neutral", "nervousness", "fear", "annoyance", "realization", "disappointment")
            else f"'{predicted_emotion}'"
        )
        if domain_key == "positive_reflection":
            return f"Your expressed feeling of {emo_phrase} reflects a positive development tied to: {main_problem}."
        if domain_key == "general_emotional_difficulty":
            return (
                f"Your message reflects {emo_phrase}, though the specific life trigger is not yet fully spelled out. "
                f"Clarifying what happened recently can help tailor support."
            )
        tf_note = f" (timeframe: {timeframe})" if timeframe != "unspecified" else ""
        return (
            f"The {display_name.lower()} context{tf_note} appears closely linked to your expressed {emo_phrase}, "
            f"specifically centering on: {main_problem}."
        )

    def analyze(
        self,
        raw_text: str,
        emotion_result: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        cleaned = clean_text(raw_text)
        vec = self.vectorizer.transform([cleaned])
        sims = cosine_similarity(vec, self.prototype_matrix)[0]

        scores: List[Tuple[str, float, List[str]]] = []
        for idx, key in enumerate(self.domain_keys):
            cfg = CONTEXT_PROTOTYPES[key]
            matched = [
                kw for kw in cfg["keywords"]
                if (re.search(r"\b" + re.escape(kw) + r"\b", cleaned) if " " not in kw else kw in cleaned)
            ]
            # Hybrid transparent score: keyword evidence + TF-IDF prototype similarity
            kw_score = min(1.0, len(matched) * 0.28)
            hybrid = 0.65 * kw_score + 0.35 * float(sims[idx])
            scores.append((key, hybrid, matched))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_key, top_score, top_matched = scores[0]

        # Fall back to general_emotional_difficulty if evidence is very weak
        if top_score < 0.14:
            primary_domain_key = "general_emotional_difficulty"
            primary_display = "General emotional difficulty"
            primary_description = "Emotional expression without a strongly specified external domain."
            primary_confidence = round(max(0.20, float(top_score)), 3)
            secondary_domains: List[Dict[str, Any]] = []
        else:
            primary_domain_key = top_key
            primary_display = CONTEXT_PROTOTYPES[top_key]["display_name"]
            primary_description = CONTEXT_PROTOTYPES[top_key]["description"]
            primary_confidence = round(min(0.98, float(top_score)), 3)
            secondary_domains = [
                {
                    "domain": k,
                    "display_name": CONTEXT_PROTOTYPES[k]["display_name"],
                    "score": round(float(sc), 3),
                    "matched_cues": m[:5],
                }
                for k, sc, m in scores[1:3]
                if sc >= 0.20
            ]

        timeframes = self._detect_timeframes(raw_text)
        intensity = self._detect_intensity(raw_text)
        main_problem = self._extract_main_problem(raw_text)
        key_details = self._extract_details(raw_text, cleaned)
        social_setting = self._extract_social_setting(cleaned)
        stress_signal = self._has_stress_signal(cleaned)

        predicted_emotion = (emotion_result or {}).get("primary_emotion", "unspecified")
        relationship = self._build_relationship(
            primary_domain_key,
            primary_display,
            main_problem,
            predicted_emotion,
            stress_signal,
            timeframes[0],
        )

        # Detect if important context is missing (helps CHECK stage ask a smart question)
        missing_details: List[str] = []
        if primary_domain_key == "general_emotional_difficulty":
            missing_details.append("specific situation or trigger")
        if timeframes[0] == "unspecified" and primary_domain_key in ("academic_pressure", "work_stress"):
            missing_details.append("upcoming deadline or timeframe")
        if len(cleaned.split()) <= 4:
            missing_details.append("a brief description of what led to this feeling")

        return {
            "primary_domain": primary_domain_key,
            "display_name": primary_display,
            "description": primary_description,
            "confidence": primary_confidence,
            "secondary_domains": secondary_domains,
            "main_problem": main_problem,
            "relevant_circumstances": {
                "timeframe": timeframes,
                "perceived_intensity": intensity,
                "social_setting": social_setting,
                "stress_or_overwhelm_cue": stress_signal,
            },
            "key_details": key_details,
            "situation_emotion_relationship": relationship,
            "missing_details": missing_details,
        }
