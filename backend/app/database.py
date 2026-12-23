"""SQLite database layer for CalmPath.

Stores ONLY privacy-safe application data:
- curated `knowledge_resources` (support strategies, exercises, psychoeducation, helplines)
- consent-based anonymized `feedback` (NO raw conversation text stored!)
- anonymous `user_preferences` (UI style, camera default off, preferred region)
- `app_config` (version, privacy flags, seed version)

Sensitive user chat messages are intentionally NOT persisted to SQLite by default.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

from app.config import APP_VERSION, DB_PATH

SEED_VERSION = "2026.1"

CURATED_RESOURCES: List[Dict[str, Any]] = [
    # --- Academic Pressure / Action Plan ---
    {
        "title": "Eisenhower Triage for Overwhelming Assignments",
        "category": "action_plan",
        "context_domain": "academic_pressure",
        "emotions": ["nervousness", "fear", "annoyance", "sadness", "neutral"],
        "summary": "Sort every pending exam or assignment by urgency and grade weight before starting.",
        "steps": [
            "Write every pending task, deadline date, and approximate grade weight on one sheet.",
            "Circle the 1–2 items due within 72 hours with the highest impact — these go in Priority A.",
            "Defer lower-impact tasks to Priority B/C so your working memory stops trying to track everything at once.",
            "Pick one tiny 20-minute first milestone for Priority A and start before polishing the rest.",
        ],
        "evidence_note": "Cognitive offloading and priority triage reduce working-memory load during academic crunch periods.",
        "duration": "10 min setup",
    },
    {
        "title": "Focused Study Block Schedule (Modified Pomodoro)",
        "category": "action_plan",
        "context_domain": "academic_pressure",
        "emotions": ["nervousness", "confusion", "fear", "neutral"],
        "summary": "Pair realistic 40-minute focus sprints with restorative 10-minute breaks to prevent cramming fatigue.",
        "steps": [
            "Schedule at most three deep-work blocks per half-day rather than marathon 6-hour sessions.",
            "Work on one defined sub-topic per 40-minute block (e.g., 'outline intro' or 'solve 5 problems').",
            "Take a 10-minute screen-free break: stand up, drink water, stretch, and look far away.",
            "Close the day by writing tomorrow's very first 10-minute starter task.",
        ],
        "evidence_note": "Spaced focus blocks preserve retention and lower end-of-day exhaustion compared to unbroken cramming.",
        "duration": "50 min cycle",
    },
    {
        "title": "Active Recall & Exam Confidence Blueprint",
        "category": "practical_suggestions",
        "context_domain": "academic_pressure",
        "emotions": ["fear", "nervousness", "confusion", "disappointment"],
        "summary": "Replace passive re-reading with quick self-testing to build genuine exam readiness faster.",
        "steps": [
            "Close your notes and write down everything you remember about one chapter for 3 minutes.",
            "Check your notes only to highlight the gaps — spend 80% of study time on those gaps.",
            "Turn headings into practice questions and answer them aloud.",
        ],
        "evidence_note": "Retrieval practice consistently outperforms passive re-reading for long-term exam recall.",
        "duration": "15–30 min",
    },
    {
        "title": "Why Stress Freezes Memory & Triggers Procrastination",
        "category": "explanation",
        "context_domain": "academic_pressure",
        "emotions": ["confusion", "fear", "embarrassment", "nervousness", "remorse"],
        "summary": "Understand the brain's threat response behind task avoidance and blanking out during exams.",
        "steps": [
            "Procrastination is rarely laziness — it is often short-term emotional avoidance when a task feels threatening or ambiguous.",
            "High acute stress activates fight-or-flight arousal, temporarily narrowing prefrontal working memory.",
            "Shrinking the task to a harmless 5-minute start lowers the perceived threat so focus can return.",
        ],
        "evidence_note": "Psychoeducation normalizes stress responses and lowers self-blame, improving re-engagement.",
        "duration": "2 min read",
    },
    {
        "title": "Kind Reassurance During Academic Setbacks",
        "category": "encouragement",
        "context_domain": "academic_pressure",
        "emotions": ["sadness", "disappointment", "embarrassment", "remorse", "nervousness"],
        "summary": "Separate your self-worth from a single exam score or stressful week.",
        "steps": [
            "Notice any all-or-nothing thought (e.g., 'I'm failing everything') and name the specific fact instead.",
            "Remind yourself: struggling under a heavy workload reflects load, not lack of capability.",
            "Acknowledge one effort you already made this week, even if small.",
        ],
        "evidence_note": "Self-compassion supports steadier persistence after setbacks than harsh self-criticism.",
        "duration": "3 min reflection",
    },
    # --- Work Stress ---
    {
        "title": "Workload Negotiation & Priority Alignment Plan",
        "category": "action_plan",
        "context_domain": "work_stress",
        "emotions": ["anger", "annoyance", "nervousness", "fear", "sadness"],
        "summary": "Clarify trade-offs professionally when multiple work commitments collide.",
        "steps": [
            "List your top 3 active deliverables alongside the estimated hours left for each.",
            "Identify one lower-urgency task that can wait or be simplified without major risk.",
            "Prepare a calm sentence for your manager: 'To deliver X with high quality by Friday, should I pause Y or adjust the timeline?'",
            "Block two protected no-meeting focus slots on your calendar this week.",
        ],
        "evidence_note": "Explicit scope-and-priority clarity reduces role overload and chronic workplace strain.",
        "duration": "15 min",
    },
    {
        "title": "End-of-Workday Shutdown Ritual",
        "category": "practical_suggestions",
        "context_domain": "work_stress",
        "emotions": ["annoyance", "nervousness", "sadness", "disappointment"],
        "summary": "Create a clean mental boundary between working hours and personal recovery.",
        "steps": [
            "Spend 3 minutes writing tomorrow's top 3 priorities so your brain stops rehearsing them tonight.",
            "Close work tabs, mute notifications, and physically move away from your desk.",
            "Do a small sensory transition cue: wash your face, change clothes, or step outside for 5 minutes.",
        ],
        "evidence_note": "Psychological detachment after work significantly reduces burnout and sleep disruption.",
        "duration": "5 min",
    },
    {
        "title": "Handling Critical Feedback Without Spiraling",
        "category": "emotional_support",
        "context_domain": "work_stress",
        "emotions": ["embarrassment", "sadness", "anger", "disappointment", "remorse"],
        "summary": "Give yourself room to feel stung before deciding what part of feedback is useful.",
        "steps": [
            "Validate that sharp or unexpected criticism naturally stings — you don't need to pretend it didn't.",
            "Wait until your heart rate settles before drafting a reply or making big conclusions.",
            "Separate the deliverable's tweak from your overall worth and track record.",
        ],
        "evidence_note": "Emotional regulation before cognitive reappraisal prevents defensive or self-attacking spirals.",
        "duration": "5 min",
    },
    {
        "title": "Imposter Syndrome & Burnout Explained",
        "category": "explanation",
        "context_domain": "work_stress",
        "emotions": ["confusion", "fear", "nervousness", "embarrassment"],
        "summary": "Learn why high-achieving people doubt their competence and how burnout differs from a busy week.",
        "steps": [
            "A busy week improves after a restful weekend; burnout lingers as exhaustion, cynicism, and reduced effectiveness.",
            "Imposter thoughts often flare during growth moments when your skills are stretching into new territory.",
            "Keeping an 'evidence log' of solved problems counters selective memory of mistakes.",
        ],
        "evidence_note": "Distinguishing fatigue from burnout helps choose earlier, more effective recovery actions.",
        "duration": "3 min read",
    },
    # --- Relationship Difficulties ---
    {
        "title": "Validating Space After Interpersonal Hurt",
        "category": "emotional_support",
        "context_domain": "relationship_difficulties",
        "emotions": ["sadness", "grief", "anger", "disappointment", "remorse"],
        "summary": "Slow down and honor the emotional weight of conflict, distance, or heartbreak.",
        "steps": [
            "Pause the urge to immediately solve, defend, or replay every word of the conversation.",
            "Name the hurt plainly: 'This mattered to me, and it makes sense that I feel upset.'",
            "Reach out to a calm, neutral supporter or write out what you wish had been heard.",
        ],
        "evidence_note": "Affect labeling lowers amygdala reactivity and supports clearer reflection.",
        "duration": "5–10 min",
    },
    {
        "title": "Calm 'I-Statement' Conversation Script",
        "category": "practical_suggestions",
        "context_domain": "relationship_difficulties",
        "emotions": ["anger", "annoyance", "sadness", "nervousness"],
        "summary": "Express your feelings and boundaries clearly without escalating conflict.",
        "steps": [
            "State the observable moment: 'When plans changed without a heads-up…'",
            "Share your feeling honestly: '…I felt hurt and sidelined.'",
            "Make one concrete, respectful request: 'Going forward, could we check in earlier?'",
        ],
        "evidence_note": "Nonviolent communication structures reduce defensiveness in close relationships.",
        "duration": "5 min prep",
    },
    {
        "title": "Step-by-Step Repair Plan After an Argument",
        "category": "action_plan",
        "context_domain": "relationship_difficulties",
        "emotions": ["remorse", "sadness", "anger", "embarrassment"],
        "summary": "Move calmly from cooled-down reflection to a constructive reconnection conversation.",
        "steps": [
            "Take a 20+ minute cooldown until both sides are physically calmer.",
            "Write down: (1) what you're sorry for on your side, and (2) the core need you want understood.",
            "Ask if it's a good time to talk rather than ambushing the other person.",
            "Summarize what you heard from them before asking for a next step.",
        ],
        "evidence_note": "Structured cooldowns followed by mutual repair protect long-term relational trust.",
        "duration": "20+ min",
    },
    # --- Loneliness & Social Isolation ---
    {
        "title": "Gentle Presence for Lonely Moments",
        "category": "emotional_support",
        "context_domain": "loneliness_isolation",
        "emotions": ["sadness", "grief", "neutral", "disappointment"],
        "summary": "Acknowledge the ache of disconnection without blaming yourself for feeling lonely.",
        "steps": [
            "Loneliness is a human signal that connection matters — not proof that you are unlikable.",
            "Offer yourself warmth as you would a close friend moving through a quiet season.",
            "Try comforting sensory company: a warm drink, familiar music, or sitting in a welcoming public space.",
        ],
        "evidence_note": "Normalizing loneliness reduces shame and makes future outreach feel safer.",
        "duration": "5–10 min",
    },
    {
        "title": "Low-Pressure Micro-Connection Ideas",
        "category": "practical_suggestions",
        "context_domain": "loneliness_isolation",
        "emotions": ["sadness", "nervousness", "fear", "disappointment"],
        "summary": "Build gentle social momentum with small, manageable interactions instead of big leaps.",
        "steps": [
            "Send one simple text or voice note to someone you haven't chatted with recently: 'Hey, thought of you — how's your week?'",
            "Spend 30 minutes studying or reading near others (library, cafe, common room).",
            "Join one recurring interest group or campus club where familiarity builds naturally over weeks.",
        ],
        "evidence_note": "Brief, low-stakes social contacts measurably improve mood and perceived belonging.",
        "duration": "5–30 min",
    },
    {
        "title": "Loneliness vs. Solitude Explained",
        "category": "explanation",
        "context_domain": "loneliness_isolation",
        "emotions": ["confusion", "sadness", "curiosity"],
        "summary": "Understand why you can feel lonely in a crowd and peaceful when happily alone.",
        "steps": [
            "Solitude is chosen quiet time that restores energy; loneliness is the gap between desired and felt connection.",
            "Feeling unseen around many people hurts more than being physically alone because emotional attunement is missing.",
            "Focusing on one genuine, safe connection beats chasing large social circles.",
        ],
        "evidence_note": "Clarity about connection quality guides healthier social choices.",
        "duration": "2 min read",
    },
    # --- Personal Confusion & Uncertainty ---
    {
        "title": "Gentle Emotional Check-In Guide",
        "category": "clarification",
        "context_domain": "personal_confusion",
        "emotions": ["confusion", "neutral", "realization", "curiosity"],
        "summary": "Unpack vague 'off' or 'messy' feelings into clearer words one layer at a time.",
        "steps": [
            "Start with the body: is the feeling tight, heavy, restless, numb, or tired?",
            "Ask: 'Did something shift in the last 24 hours, or has this been building slowly?'",
            "Complete the sentence: 'What I wish were slightly easier right now is…'",
        ],
        "evidence_note": "Somatic and situational prompts improve emotional granularity when words feel blurry.",
        "duration": "5 min",
    },
    {
        "title": "Two-Column Values Clarity Exercise",
        "category": "action_plan",
        "context_domain": "personal_confusion",
        "emotions": ["confusion", "nervousness", "curiosity", "fear"],
        "summary": "Untangle hard decisions by separating fears from what genuinely matters to you.",
        "steps": [
            "Write Option A and Option B at the top of a page.",
            "Under each, list one thing you'd gain and one worry driving hesitation.",
            "Ask: 'Which choice aligns better with the person I want to be six months from now?'",
            "Pick one tiny reversible experiment before making a permanent commitment.",
        ],
        "evidence_note": "Values-based decision framing lowers paralysis from decision fatigue.",
        "duration": "10 min",
    },
    {
        "title": "Why Mixed Emotions Happen at the Same Time",
        "category": "explanation",
        "context_domain": "personal_confusion",
        "emotions": ["confusion", "mixed", "realization", "curiosity", "surprise"],
        "summary": "Make sense of feeling grateful yet anxious, or relieved yet sad all at once.",
        "steps": [
            "Human emotion isn't a single switch — multiple appraisals can fire simultaneously during change.",
            "Excitement and nervousness share high physical arousal; naming both reduces confusion.",
            "Allowing mixed feelings to coexist removes the pressure to force one 'correct' mood.",
        ],
        "evidence_note": "Co-occurring emotions are typical during transitions and are reflected in multi-label datasets like GoEmotions.",
        "duration": "2 min read",
    },
    # --- Health, Sleep & Immediate Grounding ---
    {
        "title": "Box Breathing & 5-4-3-2-1 Grounding",
        "category": "practical_suggestions",
        "context_domain": "health_sleep_wellbeing",
        "emotions": ["fear", "nervousness", "anger", "annoyance"],
        "summary": "Calm a racing heart and anxious thoughts in under three minutes anywhere you are.",
        "steps": [
            "Inhale gently through your nose for 4 seconds, hold softly for 4, exhale slowly for 4, pause for 4 (repeat 4 rounds).",
            "Name 5 things you can see, 4 you can physically feel, 3 you can hear, 2 you can smell, and 1 you can taste.",
            "Drop your shoulders away from your ears and unclench your jaw.",
        ],
        "evidence_note": "Slow paced breathing activates parasympathetic braking; sensory grounding interrupts spiraling loops.",
        "duration": "3 min",
    },
    {
        "title": "Wind-Down Routine for Racing Thoughts at Night",
        "category": "action_plan",
        "context_domain": "health_sleep_wellbeing",
        "emotions": ["nervousness", "fear", "sadness", "confusion"],
        "summary": "A gentle 20-minute pre-sleep sequence to quiet rumination.",
        "steps": [
            "Park tomorrow's worries on a notepad beside your bed ('I will look at this at 9am').",
            "Dim bright overhead light and switch phones to grayscale or Do Not Disturb.",
            "Relax muscle groups slowly from toes to forehead, pairing each release with a long exhale.",
            "If awake after ~20 minutes, step out briefly for calm reading until drowsiness returns.",
        ],
        "evidence_note": "Stimulus control and worry-parking are core behavioral sleep hygiene practices.",
        "duration": "20 min",
    },
    {
        "title": "How Sleep Debt Amplifies Stress & Irritability",
        "category": "explanation",
        "context_domain": "health_sleep_wellbeing",
        "emotions": ["anger", "annoyance", "sadness", "confusion"],
        "summary": "Understand the tight feedback loop between short sleep, mood swings, and patience.",
        "steps": [
            "Too little sleep makes emotional threat centers more reactive while dialing down regulation.",
            "Irritability late in the day is often a physiological energy alert rather than a character flaw.",
            "Even a single consistent wake-time anchor and 20-minute earlier lights-out begin restoring balance.",
        ],
        "evidence_note": "Sleep restriction measurably heightens negative emotional reactivity in experimental studies.",
        "duration": "2 min read",
    },
    # --- Financial & Life Transition ---
    {
        "title": "Steady Financial Stress Triage Checklist",
        "category": "action_plan",
        "context_domain": "financial_life_transition",
        "emotions": ["fear", "nervousness", "sadness", "embarrassment"],
        "summary": "Turn vague money worry into clear visibility and small controllable moves.",
        "steps": [
            "List essential bills and dates for the next 30 days on one calm overview sheet.",
            "Separate urgent must-pays from flexible spending you can pause temporarily.",
            "Identify one concrete action this week (e.g., canceling an unused subscription or calling to ask about a payment plan).",
        ],
        "evidence_note": "Replacing uncertainty with clear numbers reduces rumination around financial stress.",
        "duration": "20 min",
    },
    {
        "title": "Encouragement During Big Life Transitions",
        "category": "encouragement",
        "context_domain": "financial_life_transition",
        "emotions": ["fear", "nervousness", "sadness", "excitement", "confusion"],
        "summary": "Give yourself patience while adapting to a new city, home, routine, or chapter.",
        "steps": [
            "Adjustment takes weeks — feeling awkward or unsettled early on is normal, not a warning sign that you made the wrong choice.",
            "Anchor one tiny familiar habit each day (morning tea, a short walk, a favorite playlist).",
            "Notice small wins as you navigate unfamiliar ground.",
        ],
        "evidence_note": "Routine anchors provide psychological stability during major environmental shifts.",
        "duration": "3 min",
    },
    # --- Positive Reflection ---
    {
        "title": "Savoring & Anchoring a Positive Moment",
        "category": "encouragement",
        "context_domain": "positive_reflection",
        "emotions": ["joy", "pride", "gratitude", "excitement", "relief", "admiration", "love", "optimism"],
        "summary": "Pause long enough to genuinely take in good news, progress, or relief.",
        "steps": [
            "Take 30 seconds to notice how this good moment feels in your body.",
            "Name what effort, choice, or support helped make it happen.",
            "Consider sharing the win with one person who'd be glad to hear it.",
        ],
        "evidence_note": "Intentional savoring prolongs positive affect and strengthens resilience reserves.",
        "duration": "2 min",
    },
    # --- General Emotional Support & Encouragement ---
    {
        "title": "Compassionate Listening & Emotional Validation",
        "category": "emotional_support",
        "context_domain": "general_emotional_difficulty",
        "emotions": ["sadness", "grief", "anger", "fear", "disappointment", "remorse"],
        "summary": "A reminder that you do not have to earn rest or rush into fixing every hard day.",
        "steps": [
            "Allow whatever emotion is present right now to exist without judging yourself for having it.",
            "Lower today's bar to the essentials that truly keep you steady: water, food, a little rest.",
            "If the weight lingers across many days, sharing it with a trusted friend or counselor helps lighten the load.",
        ],
        "evidence_note": "Non-judgmental validation fosters psychological safety and reduces secondary self-blame.",
        "duration": "5 min",
    },
    {
        "title": "5-Minute Gentle Momentum Starter",
        "category": "encouragement",
        "context_domain": "general_emotional_difficulty",
        "emotions": ["sadness", "disappointment", "nervousness", "neutral"],
        "summary": "Use kind, low-pressure encouragement to restart when motivation feels flat.",
        "steps": [
            "Motivation often follows action — pick a task small enough that starting feels almost effortless.",
            "Set a 5-minute timer with full permission to stop when it chimes.",
            "Celebrate completing the start, not perfecting the outcome.",
        ],
        "evidence_note": "Behavioral activation breaks inertia when low mood makes starting feel heavy.",
        "duration": "5 min",
    },
    # --- Professional Support Resources ---
    {
        "title": "How to Access Licensed Counseling & Helplines Safely",
        "category": "professional_resources",
        "context_domain": "general_emotional_difficulty",
        "emotions": ["sadness", "grief", "fear", "nervousness", "despair", "anger"],
        "summary": "Practical steps to connect with a trained mental health professional, campus center, or free helpline.",
        "steps": [
            "For immediate distress, call a free 24/7 confidential line: Tele-MANAS 14416 (India), 988 (US/Canada), or 116 123 (UK).",
            "Students can check their campus counseling center for free or subsidized confidential sessions.",
            "For ongoing therapy, look for licensed psychologists or psychiatrists and prepare 2–3 bullet points about what's been hardest lately.",
            "If the first therapist doesn't feel like the right fit, it is completely okay to try another.",
        ],
        "evidence_note": "Early connection with licensed professionals is safe, confidential, and effective for persistent or acute distress.",
        "duration": "Immediate access",
    },
    {
        "title": "Finding Support for Panic, Persistent Anxiety, or Low Mood",
        "category": "professional_resources",
        "context_domain": "health_sleep_wellbeing",
        "emotions": ["fear", "nervousness", "sadness", "grief"],
        "summary": "Recognize when self-help tools are best paired with clinical mental health care.",
        "steps": [
            "Consider speaking with a clinician if distressing feelings last more than two weeks or disrupt sleep, eating, classes, or work.",
            "A general physician, psychiatrist, or licensed clinical psychologist can evaluate options safely.",
            "Bring a brief note on duration, sleep pattern, and triggers to make your first appointment easier.",
        ],
        "evidence_note": "Stepped-care guidance recommends professional evaluation for persistent or functionally impairing symptoms.",
        "duration": "Reference guide",
    },
]


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create SQLite tables and seed curated knowledge base + app config."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_resources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                context_domain TEXT NOT NULL,
                emotions_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                evidence_note TEXT NOT NULL,
                duration TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        # Privacy-safe feedback table: NO raw user message text is stored!
        cur.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                helpful INTEGER NOT NULL,
                reason TEXT,
                predicted_emotion TEXT,
                context_domain TEXT,
                requirement TEXT,
                reassessed_requirement TEXT,
                resource_id INTEGER,
                consent_given INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY(resource_id) REFERENCES knowledge_resources(id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_preferences (
                client_id TEXT PRIMARY KEY,
                preferred_region TEXT NOT NULL DEFAULT 'India',
                camera_enabled_default INTEGER NOT NULL DEFAULT 0,
                show_pipeline_trace INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS app_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        now = datetime.now(timezone.utc).isoformat()
        for res in CURATED_RESOURCES:
            cur.execute("""
                INSERT INTO knowledge_resources
                    (title, category, context_domain, emotions_json, summary, steps_json, evidence_note, duration, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(title) DO UPDATE SET
                    category=excluded.category,
                    context_domain=excluded.context_domain,
                    emotions_json=excluded.emotions_json,
                    summary=excluded.summary,
                    steps_json=excluded.steps_json,
                    evidence_note=excluded.evidence_note,
                    duration=excluded.duration
            """, (
                res["title"],
                res["category"],
                res["context_domain"],
                json.dumps(res["emotions"]),
                res["summary"],
                json.dumps(res["steps"]),
                res["evidence_note"],
                res["duration"],
                now,
            ))

        configs = {
            "app_version": APP_VERSION,
            "seed_version": SEED_VERSION,
            "store_conversations": "false",
            "save_camera_frames": "false",
        }
        for k, v in configs.items():
            cur.execute("""
                INSERT INTO app_config (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """, (k, v, now))

        conn.commit()
    finally:
        conn.close()


def list_resources(
    category: Optional[str] = None,
    context_domain: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM knowledge_resources WHERE 1=1"
        params: List[Any] = []
        if category:
            query += " AND category = ?"
            params.append(category)
        if context_domain:
            query += " AND context_domain = ?"
            params.append(context_domain)
        query += " ORDER BY id ASC"
        rows = conn.execute(query, params).fetchall()
        return [_row_to_resource(r) for r in rows]
    finally:
        conn.close()


def _row_to_resource(r: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": r["id"],
        "title": r["title"],
        "category": r["category"],
        "context_domain": r["context_domain"],
        "emotions": json.loads(r["emotions_json"]),
        "summary": r["summary"],
        "steps": json.loads(r["steps_json"]),
        "evidence_note": r["evidence_note"],
        "duration": r["duration"],
    }


def record_feedback(
    helpful: bool,
    reason: Optional[str],
    predicted_emotion: Optional[str],
    context_domain: Optional[str],
    requirement: Optional[str],
    reassessed_requirement: Optional[str],
    resource_id: Optional[int],
    consent_given: bool,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    if not consent_given:
        return {"stored": False, "message": "Feedback respected for this session only (not saved to database)."}
    conn = get_connection(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        cur = conn.execute("""
            INSERT INTO feedback
                (helpful, reason, predicted_emotion, context_domain, requirement, reassessed_requirement, resource_id, consent_given, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            1 if helpful else 0,
            reason or "",
            predicted_emotion or "",
            context_domain or "",
            requirement or "",
            reassessed_requirement or "",
            resource_id,
            1,
            now,
        ))
        conn.commit()
        return {"stored": True, "id": cur.lastrowid, "created_at": now}
    finally:
        conn.close()


def get_feedback_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        helpful_cnt = conn.execute("SELECT COUNT(*) FROM feedback WHERE helpful = 1").fetchone()[0]
        by_req = conn.execute("""
            SELECT requirement,
                   COUNT(*) AS total,
                   SUM(helpful) AS helpful_count
            FROM feedback
            WHERE requirement IS NOT NULL AND requirement != ''
            GROUP BY requirement
            ORDER BY total DESC
        """).fetchall()
        by_domain = conn.execute("""
            SELECT context_domain,
                   COUNT(*) AS total,
                   SUM(helpful) AS helpful_count
            FROM feedback
            WHERE context_domain IS NOT NULL AND context_domain != ''
            GROUP BY context_domain
            ORDER BY total DESC
        """).fetchall()
        return {
            "total_feedback": int(total),
            "helpful_count": int(helpful_cnt),
            "unhelpful_count": int(total - helpful_cnt),
            "helpful_rate": round(helpful_cnt / total, 3) if total > 0 else None,
            "by_requirement": [
                {
                    "requirement": r["requirement"],
                    "total": int(r["total"]),
                    "helpful": int(r["helpful_count"] or 0),
                }
                for r in by_req
            ],
            "by_domain": [
                {
                    "context_domain": r["context_domain"],
                    "total": int(r["total"]),
                    "helpful": int(r["helpful_count"] or 0),
                }
                for r in by_domain
            ],
        }
    finally:
        conn.close()


def get_preferences(client_id: str, db_path: Path = DB_PATH) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM user_preferences WHERE client_id = ?", (client_id,)
        ).fetchone()
        if not row:
            return {
                "client_id": client_id,
                "preferred_region": "India",
                "camera_enabled_default": False,
                "show_pipeline_trace": True,
                "stored": False,
            }
        return {
            "client_id": row["client_id"],
            "preferred_region": row["preferred_region"],
            "camera_enabled_default": bool(row["camera_enabled_default"]),
            "show_pipeline_trace": bool(row["show_pipeline_trace"]),
            "updated_at": row["updated_at"],
            "stored": True,
        }
    finally:
        conn.close()


def upsert_preferences(
    client_id: str,
    preferred_region: str = "India",
    show_pipeline_trace: bool = True,
    db_path: Path = DB_PATH,
) -> Dict[str, Any]:
    conn = get_connection(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        # Privacy guarantee: camera_enabled_default is ALWAYS forced to 0 (disabled by default)
        conn.execute("""
            INSERT INTO user_preferences (client_id, preferred_region, camera_enabled_default, show_pipeline_trace, updated_at)
            VALUES (?, ?, 0, ?, ?)
            ON CONFLICT(client_id) DO UPDATE SET
                preferred_region=excluded.preferred_region,
                camera_enabled_default=0,
                show_pipeline_trace=excluded.show_pipeline_trace,
                updated_at=excluded.updated_at
        """, (client_id, preferred_region, 1 if show_pipeline_trace else 0, now))
        conn.commit()
        return get_preferences(client_id, db_path)
    finally:
        conn.close()
