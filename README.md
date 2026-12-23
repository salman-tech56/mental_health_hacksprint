# CalmPath — Emotion-Aware Personalised Mental Health Support System

An end-to-end, genuinely trained AI/ML web application implementing the workflow:

**`DETECT → ASK → UNDERSTAND → CHECK → RETRIEVE → RECOMMEND`**

> **Safety & Non-Diagnostic Notice:** CalmPath provides general emotional support and evidence-informed self-help guidance. It is **not** a medical device, does **not** diagnose psychological conditions, and does **not** replace a licensed psychologist, psychiatrist, or healthcare professional.

---

## Key Features

- **Genuine Multi-Label Emotion Classification** (trained on **GoEmotions**, **DAIR.AI Emotion**, and **EmpatheticDialogues** — zero hardcoded predictions or fabricated accuracy).
- **Separate Context Understanding Module** identifying life situation (`Academic pressure`, `Work-related stress`, `Relationship difficulties`, `Loneliness & social isolation`, `Personal confusion`, `Health, sleep & physical wellbeing`, `Financial & life transition`, `Positive reflection`), main problem, timeframe, intensity, key details, and emotion-situation relationship.
- **Support Requirement Identification Module** trained on a documented, manually labelled 140-row balanced dataset across 7 categories (`encouragement`, `practical_suggestions`, `action_plan`, `explanation`, `clarification`, `emotional_support`, `professional_resources`) with uncertainty thresholding that triggers gentle follow-up questions (`ASK` stage).
- **SQLite Knowledge Base + TF-IDF Hybrid Retrieval** over 28 curated, evidence-informed support resources ranked by TF-IDF cosine similarity + requirement match + context alignment + emotion overlap.
- **Feedback-Driven Reassessment Engine**: marking a suggestion unhelpful lets the user explain why (*too overwhelming*, *too generic*, *want action steps*, *not what I needed*) and triggers real backend reassessment to a different requirement and fresh resource.
- **Independent Safety & Crisis Layer**: high-priority self-harm/safety screening that never relies solely on emotion classifier probabilities, surfacing free 24/7 helplines (Tele-MANAS 14416, Kiran, 988, Samaritans, 112/911/999).
- **Privacy-by-Design**: conversations stay in browser memory only and are **not** stored in SQLite by default. Feedback stores anonymized metadata only (never raw message text).
- **Optional Camera-Based Facial Expression Check-In**: disabled by default, requires explicit consent, uses `getUserMedia`, never saves images/videos, stops camera tracks on disable, displays visible expression strictly separate from text emotion (text always takes priority).

---

## Real Trained Model Evaluation Results

All metrics are produced by [`backend/ml/train_models.py`](backend/ml/train_models.py) and saved in [`backend/models/evaluation_metrics.json`](backend/models/evaluation_metrics.json).

| Model | Dataset | Task | Selected Estimator | Real Held-Out Result |
|---|---|---|---|---|
| **Primary Emotion** | GoEmotions (Google Research) | Multi-label (28 labels) | `OneVsRest LogisticRegression C=2.0 balanced` (dev-tuned per-class thresholds) | Micro-F1 **0.5225**, Macro-F1 **0.4563**, Samples-F1 **0.5323**, Hamming Loss **0.0482** (5,412 test rows) |
| **Benchmark Emotion** | DAIR.AI Emotion (HuggingFace) | Single-label (6 classes) | `CalibratedLinearSVC` | Test Accuracy **88.40%**, Macro-F1 **0.8294**, Weighted-F1 **0.8836** (2,000 test rows) |
| **Nuanced State** | EmpatheticDialogues (Meta) | Single-label (32 states) | `TF-IDF + LogisticRegression C=3.0` | Top-1 Acc **50.49%**, Top-3 Acc **76.87%**, Macro-F1 **0.4967** (2,547 test convs) |
| **Support Requirement** | `support_requirements.csv` (project-authored) | Single-label (7 needs) | `Word(1,2)+Char(3,5) TF-IDF + LogisticRegression` | 5-Fold Stratified CV Acc **62.86%**, Macro-F1 **0.6242** (140 rows) |

### GoEmotions Baseline Comparison (Test Set)

| Model | Micro-F1 | Macro-F1 | Samples-F1 | Hamming Loss |
|---|---|---|---|---|
| ComplementNB (`t=0.50`) | 0.3764 | 0.2032 | 0.3488 | 0.0501 |
| LogisticRegression `C=1.0` (`t=0.50`) | 0.3875 | 0.2040 | 0.2865 | 0.0347 |
| LogisticRegression `C=3.0` (global `t=0.20`) | 0.5557 | 0.4172 | 0.5554 | 0.0390 |
| LogisticRegression `C=3.0` (per-class thresholds) | 0.5543 | 0.4235 | 0.5382 | 0.0377 |
| **LogisticRegression `C=2.0` balanced (selected)** | **0.5225** | **0.4563** | **0.5323** | **0.0482** |

---

## Project Structure

```text
mental_health_hacksprint/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI REST endpoints & CORS
│   │   ├── config.py                # Env vars, paths, privacy defaults
│   │   ├── preprocessing.py         # Shared train/serve text cleaner
│   │   ├── safety.py                # Independent crisis/self-harm screening
│   │   ├── emotion_model.py         # GoEmotions + DAIR.AI + EmpatheticDialogues inference
│   │   ├── context_module.py        # Separate Context Understanding engine
│   │   ├── requirement_module.py    # Support Requirement classifier + reassessment
│   │   ├── database.py              # SQLite schema & CRUD (KB, feedback, prefs)
│   │   ├── knowledge_retrieval.py   # TF-IDF + hybrid SQLite retrieval
│   │   ├── recommendation_engine.py # Full 6-stage orchestrator
│   │   └── camera_module.py         # Optional in-memory CV analysis
│   ├── ml/
│   │   ├── download_datasets.py     # Downloads genuine datasets + SHA-256 manifest
│   │   ├── preprocess_datasets.py   # Cleans, dedups, saves processed splits & stats
│   │   └── train_models.py          # Trains, compares, threshold-tunes & saves models
│   ├── data/
│   │   ├── support_requirements.csv
│   │   └── SUPPORT_REQUIREMENTS_README.md
│   ├── models/                      # Saved .joblib models & evaluation_metrics.json
│   ├── tests/
│   │   └── test_system.py           # Automated pytest suite
│   ├── requirements.txt
│   ├── requirements-camera.txt      # Optional OpenCV + DeepFace (best on Python 3.10-3.12)
│   ├── Dockerfile
│   ├── Procfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api/client.js
│   │   ├── components/
│   │   │   ├── Layout.jsx
│   │   │   ├── CameraPanel.jsx
│   │   │   └── PipelineTrace.jsx
│   │   ├── pages/
│   │   │   ├── HomePage.jsx
│   │   │   ├── ChatPage.jsx
│   │   │   ├── AnalysisPage.jsx
│   │   │   ├── SupportPage.jsx
│   │   │   ├── AboutPage.jsx
│   │   │   └── PrivacyPage.jsx
│   │   └── utils/helpers.js
│   ├── package.json
│   ├── vercel.json
│   └── .env.example
└── render.yaml
```

---

## Local Setup & Execution

### 1. Backend Setup

```powershell
cd backend
pip install -r requirements.txt

# (Optional — already trained models are saved in backend/models/)
python ml/download_datasets.py
python ml/preprocess_datasets.py
python ml/train_models.py

# Run FastAPI server
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs available at `http://127.0.0.1:8000/docs`.

### 2. Optional Camera Expression ML Engine

Server-side facial expression classification requires optional CV dependencies (recommended on Python 3.10–3.12 because TensorFlow wheels for DeepFace may lag on Python 3.13+):

```powershell
pip install -r backend/requirements-camera.txt
```

The browser camera preview and the entire text-based AI/ML system work normally even if these optional packages are not installed; `/api/camera/status` reports runtime availability honestly.

### 3. Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`.

### 4. Automated Testing

```powershell
python -m pytest backend/tests/test_system.py -v
```

---

## Deployment Guide

### Backend on Render
1. Push this repository to GitHub (keep `backend/models/*.joblib` committed or use Git LFS; they are only ~21 MB total).
2. In Render, choose **New → Blueprint** and select this repo — [`render.yaml`](render.yaml) configures Python, build/start commands, health check (`/api/health`), and a 1 GB persistent disk for SQLite (`/var/data/support.db`).
3. Set `CORS_ORIGINS` to your deployed Vercel frontend URL (e.g., `https://calmpath-app.vercel.app`).

### Frontend on Vercel
1. Import the repo into Vercel and set **Root Directory** to `frontend`.
2. Add environment variable `VITE_API_URL=https://your-render-service.onrender.com` (no trailing slash).
3. Deploy — [`frontend/vercel.json`](frontend/vercel.json) handles React Router SPA rewrites automatically.

---

## Honest Limitations

- Classical TF-IDF + linear models are fast, interpretable, and reproducible, though less sensitive to sarcasm or nuanced narrative context than fine-tuned transformers.
- `support_requirements.csv` contains 140 manually authored balanced examples (20/class); out-of-domain messages can have lower confidence and intentionally trigger a clarifying follow-up question.
- Optional camera expression ML depends on `opencv-python` and `deepface`/`fer` being installed in a compatible Python runtime.
- CalmPath is an academic emotional support prototype, never a clinical diagnosis tool.
