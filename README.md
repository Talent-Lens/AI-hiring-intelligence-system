---
title: HireVision
emoji: 🎯
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

<div align="center">

# 🎯 HireVision (Talent-Lens)
### Proof-Verified AI Hiring, Spatial Convergence & Multimodal Interview Intelligence

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React%2019-TypeScript%20%2B%20Vite-61DAFB?style=for-the-badge&logo=react&logoColor=111)](https://react.dev/)
[![Sentence-Transformers](https://img.shields.io/badge/NLP-all--MiniLM--L6--v2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://www.sbert.net/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![OpenAI Whisper](https://img.shields.io/badge/ASR-OpenAI%20Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)](https://github.com/openai/whisper)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20%2F%20HF%20Spaces-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://huggingface.co/spaces)

*From raw resumes and job descriptions to quote-verified skill ranking, automated proctored video/written interviews, and printable executive hiring dossiers.*

</div>

---

## ✨ Why HireVision?

Most applicant tracking tools rely on fragile keyword counts that reward resume stuffing and miss transferable engineering proof. **HireVision** replaces black-box matching with a **4-stage, evidence-backed pipeline**:

1. **Proof-First NLP Evaluation** — Every competency score is grounded in verbatim quotes verified against the candidate's actual resume text (`ZERO_CREDIT` policy for hallucinated or skills-list-only claims), plus fair alias resolution (`Postgres ↔ PostgreSQL`, `K8s ↔ Kubernetes`, `Restful APIs`).
2. **Interactive Spatial Exploration** — Explore candidate rankings on an animated warped-grid fit map, adjust scoring weights (`Coverage`, `Depth`, `Level Fit`, `Legacy Signal`) in real time, toggle **Blind Mode** for PII masking, and persist recruiter shortlists & notes.
3. **Autonomous Proctored Interviews** — Email personalized `/?interview=<token>` interview links directly to candidates. Supports **Camera + Microphone** recording (analyzed across the full `.webm` duration with OpenCV & OpenAI Whisper STT) as well as **Written Mode**.
4. **Calibrated Executive Verdict & Dossier** — Slide a live **Hiring Threshold** bar (`70` default) across a dynamic ridge terrain, inspect per-question transcripts with speaking pace (WPM) and proctoring evidence, and export a print-ready hiring dossier.

---

## 🔄 End-to-End Workflow (`01 · Intake` → `03 · Verdict`)

```mermaid
flowchart LR
    A["01 · Intake<br/>JD + PDF/DOCX/TXT Resumes"] --> B["NLP Engine v2.0<br/>Quote Verification & 55/20/15/10 Score"]
    B --> C["02 · Convergence<br/>Spatial Map · Live Weights · Notes & Shortlist"]
    C -->|"Invite via Email / Link"| D["Candidate Studio (?interview=token)<br/>Camera Preflight · Spoken / Written Q&A"]
    D -->|"Full .webm Analysis"| E["CV & Whisper STT<br/>Multi-Face · Phone · Gaze · WPM"]
    B & E --> F["03 · Verdict<br/>40/40/20 Ridge Terrain · Threshold Bar (70)"]
    F --> G["Reviews Drawer & Printable Dossier PDF"]
```

### Stage Highlights
| Stage | Core Experience & Capabilities |
| :--- | :--- |
| **01 · Intake** | Drag-and-drop multi-resume upload (`.pdf`, `.docx`, `.txt`), quick sample roles, JD sufficiency detection, **Blind Mode** toggle, Recruiter Auth + email OTP **Forgot Password** flow, and built-in interactive **"How it works"** video walkthrough modal. |
| **02 · Convergence** | Animated spatial orbit with four dotted fit rings (`Strong 75+`, `Good 55–75`, `Possible 35–55`, `Weak 15–35`), right-hand NLP proof drawer (`Overview`, `Skills`, `Evidence`, `Notes`), live weight sliders, radar comparison card, CSV export, and single/batch **Invite to interview**. |
| **Candidate Studio** | Token-gated portal (`/?interview=<token>`) with camera & voice noise-calibration preflight, role-tailored technical & scenario questions, Web Speech + OpenAI Whisper transcription, real audio duration WPM calculation, and anti-cheat tab-switch / camera-drop monitoring. |
| **03 · Verdict & Dossier** | Ridge-terrain score chart with live **Hiring Threshold** (`70` default, `50–95` range), auto-seeded demo pool on fresh deployments, explicit `Flagged` integrity badges & `Proctoring` audit tab, persistent `Shortlist / Hold / Reject` & notes in SQLite, **Reviews** drawer, and print/PDF **Candidate Dossier**. |

---

## 📊 Scoring & Proctoring Architecture

### 1. Resume Fit Score Formula (Convergence)
$$\text{Fit Score} = 100 \times \Big(0.55 \times \text{Coverage} + 0.20 \times \text{Depth Quality} + 0.15 \times \text{Level Fit} + 0.10 \times \text{Experience & Legacy Signal}\Big)$$

- **Tier Cutoffs:** `Advance ≥ 75` · `Consider 55–74` · `Hold 35–54` · `Not a Fit < 35` *(plus mandatory unmet-requirement caps and legacy fallback safety caps)*.
- **Quote Verification:** LLM competency claims are checked against normalized resume spans; skills merely listed in bulleted headers receive reduced credit (`MENTIONED_ONLY = 0.40`) compared to project/experience proof (`DIRECT_PROVEN = 1.00`).

### 2. Multi-Factor Hiring Verdict Formula (Verdict)
| Interview Mode | Weight Distribution | Integrity Escalation |
| :--- | :--- | :--- |
| **Camera + Voice** | **40%** Resume NLP + **40%** Spoken Answer + **20%** Visual Confidence | Any verified `FLAGGED` violation (multi-face, phone, camera drop, `2+` tab switches) overrides positive badges to `FLAGGED - HUMAN REVIEW REQUIRED`. |
| **Written Mode** | **55%** Resume NLP + **45%** Written Technical Answer | Tab switches and copy/paste restrictions remain active in the portal. |

### 3. Computer Vision & Speech Safeguards (`CV_Engine`)
- **Multi-Face Detection (`face_detector.py`)**: 4-cascade OpenCV ensemble (`frontalface_default`, `frontalface_alt2`, `frontalface_alt`, and mirrored `profileface`) + primary-face-masked gamma shadow pass + aspect-preserving `720px` frame scaling and up to 36 evenly spaced `.webm` samples.
- **Fair Gaze & Phone Proctoring (`main.py`)**: Allows natural leftward/rightward thinking glances without false flags, while flagging explicit handheld lit/dark phone screens (`detect_phone_with_evidence`), camera absence, and sustained extreme off-screen gaze.
- **Real WPM & Answer Evaluation (`audio_transcriber.py`, `interview_evaluator.py`)**: Probes actual WAV/WebM duration for real WPM calculation and pairs LLM rubric grading with a topicality-gated semantic fallback.

---

## 🏗️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Vite 6, custom Canvas2D visualization engine (`NocturneCanvas`, `VerdictRidgeChart`), responsive CSS design system |
| **Backend API** | Python 3.10+, FastAPI, Uvicorn ASGI, SQLite persistence (`JobStore`), HMAC-signed auth & password reset tokens |
| **NLP & LLM Layer** | `Sentence-Transformers (all-MiniLM-L6-v2)`, `SpaCy (en_core_web_sm)`, Gemini + Groq structured JSON orchestrator with SQLite cache & deterministic fallback |
| **Computer Vision & ASR** | `OpenCV`, `OpenAI Whisper`, `FFmpeg` / `imageio-ffmpeg` |
| **Email & Delivery** | Google Apps Script HTTPS Webhook (`$0`, no custom domain), Brevo, Resend, SendGrid, and SMTP/SSL (`465` / `587`) |
| **Containerization** | Multi-stage Docker (Node 22 frontend build -> Python 3.11-slim with baked `all-MiniLM-L6-v2` & `en_core_web_sm`) |

---

## 📂 Project Structure

```text
AI-hiring-intelligence-system/
├── Backend/
│   ├── main.py                      # FastAPI router: auth, jobs, convergence re-rank, interviews, proctoring
│   ├── auth.py                      # Salted PBKDF2 password hashing, HMAC tokens, OTP reset challenges
│   └── email_sender.py              # HTTPS (Apps Script Webhook, Brevo, Resend, SendGrid) & SMTP/SSL mailer
├── CV_Engine/
│   ├── main.py                      # Aspect-preserving .webm sampler, gaze/posture, phone & multi-face analyzer
│   ├── detection/face_detector.py   # 4-cascade + shadow-boosted multi-face detector & nested NMS
│   ├── audio_transcriber.py         # Whisper ASR, Web Speech preservation & real duration WPM probe
│   └── interview_evaluator.py       # Dynamic question generator, semantic answer grader & verdict engine
├── NLP_Engine/
│   ├── decision/                    # Deterministic scorer, quote verifier, policy caps, confidence & builder
│   ├── jd/                          # Deterministic JD profile, sufficiency scoring & rubric merger
│   ├── jobs/job_store.py            # SQLite store (jobs, candidates, auth users, interviews, demo seeding)
│   ├── llm/                         # Gemini/Groq orchestrator, Pydantic schemas & response cache
│   ├── parsers/                     # PDF, DOCX, TXT extractors & date/tenure parser
│   ├── matcher.py                   # Hybrid rule + semantic matcher
│   ├── skill_db.py & skill_synonyms.py
├── frontend/
│   ├── src/App.tsx                  # Root 3-stage state machine, auth, portal routing & persistence
│   ├── src/components/
│   │   ├── NocturneCanvas.tsx       # Intake eclipse, Convergence warped space, Interview aurora stage
│   │   ├── stages/                  # StageIntake, StageConvergence, StageInterview, StageVerdict, VerdictRidgeChart
│   │   └── modals/                  # Modals (Auth, Invite, Review, Dossier) & HowItWorksModal demo video
│   ├── src/utils/candidateFormat.ts # Safe name formatting, shared isFlagged(), PII masking helpers
│   └── src/styles/nocturne.css      # Night-to-Dawn UI theme & printable Dossier styles
├── config/
│   ├── scoring.yaml & llm.yaml      # Tunable scoring weights, cutoffs & provider retry guardrails
│   └── role_rubrics/                # Role competency rubrics (e.g., sde_intern.yaml, backend_engineer.yaml)
├── static/app/                      # Built Vite production bundle served directly by FastAPI
├── tests/                           # Pytest suites (NLP audit, calibration, CV proctoring, E2E interviews)
├── Dockerfile                       # Hugging Face Spaces / Docker production build (port 7860)
└── requirements.txt                 # Python runtime & ML dependencies
```

---

## ⚡ Local Setup & Development

### Prerequisites
- **Python 3.10+** and **Node.js 18+** (for frontend edits)
- **FFmpeg** (automatically resolved via `imageio-ffmpeg` when available, or system `PATH`)

### 1. Clone & Install Backend
```bash
git clone https://github.com/Talent-Lens/AI-hiring-intelligence-system.git
cd AI-hiring-intelligence-system
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Build Frontend Assets (Optional — Pre-built in `static/app/`)
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Configure `.env`
Copy `.env.example` to `.env` and fill in the keys you need:
```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
USE_LLM_LAYER=true
ENABLE_DECISION_LAYER=true

# Email option A (Local SMTP, e.g. Gmail App Password):
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your_gmail@gmail.com
SMTP_PASS=your_app_password
EMAIL_FROM=HireVision Recruiting <your_gmail@gmail.com>
```

### 4. Run Locally
```bash
uvicorn Backend.main:app --reload --port 8000
```
Open **`http://localhost:8000`** in Chrome or Edge.
*(For frontend hot-reload during UI development, run `npm run dev` inside `frontend/` alongside `uvicorn`.)*

---

## ☁️ Production Deployment (Docker & Hugging Face Spaces — `$0` Setup)

HireVision ships with a multi-stage [Dockerfile](file:///d:/AI-hiring-intelligence-system/Dockerfile) exposing port **`7860`**, pre-baking `all-MiniLM-L6-v2` and `en_core_web_sm` weights into the image for fast cold starts.

```bash
docker build -t hirevision .
docker run -p 7860:7860 --env-file .env hirevision
```

### Sending Emails on Hugging Face Spaces Without a Paid Domain (`$0`)
Cloud containers frequently block outbound SMTP ports (`587`/`465`). [Backend/email_sender.py](file:///d:/AI-hiring-intelligence-system/Backend/email_sender.py) supports HTTPS port `443` delivery out of the box—checked in this order:
1. **Google Apps Script Webhook** *(Recommended `$0` option — no custom domain required, sends from your Gmail)*: set `MAIL_WEBHOOK_URL` and `MAIL_WEBHOOK_SECRET` in **HF Space Secrets**.
2. **Brevo / Resend / SendGrid HTTPS APIs**: set `RESEND_API_KEY`, `BREVO_API_KEY`, or `SENDGRID_API_KEY` + `EMAIL_FROM`.
3. **SMTP / SMTP_SSL Fallback**: `SMTP_HOST`, `SMTP_PORT` (`465` or `587`), `SMTP_USER`, `SMTP_PASS`.

Also add `AUTH_SECRET`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `USE_LLM_LAYER=true`, and `ENABLE_DECISION_LAYER=true` under **Space Settings -> Variables and secrets**.

---

## 🔌 Key API Endpoints

| Area | Endpoint | Purpose |
| :--- | :--- | :--- |
| **Health** | `GET /health`, `GET /api/health` | Instant readiness check (lazy ML warmup keeps cold boots responsive) |
| **Auth** | `POST /auth/signup`, `POST /auth/login`, `GET /auth/me` | Recruiter accounts & session verification |
| **Password Reset** | `POST /auth/forgot-password`, `POST /auth/reset-password` | Email OTP challenge & password recovery |
| **Screening** | `POST /screen-jobs`, `GET /screen-jobs/{job_id}`, `GET /screen-jobs/{job_id}/results` | Async multi-resume NLP evaluation & polling |
| **Convergence** | `PUT /screen-jobs/{job_id}/criteria`, `POST /screen-jobs/{job_id}/reevaluate`, `GET /screen-jobs/{job_id}/export` | Live weight re-ranking, actions & CSV export |
| **Interviews** | `POST /interviews/invite`, `GET /interviews/{token}`, `POST /interviews/{token}/submit` | Email portal invites, serve candidate Q&A & run background CV/Whisper grading |
| **Verdicts** | `GET /interviews/all`, `POST /interviews/seed-demo`, `POST /interviews/{token}/decision` | Fetch interview cohort, seed demos & save `Shortlist / Hold / Reject` + notes |

---

## 🧪 Verification & Test Suites

```bash
# Run CV proctoring, async E2E, NLP audit, calibration, and Phase 5A decision tests
python -m pytest -q tests/test_cv_proctoring.py tests/test_reliability_and_proctoring.py tests/test_cv_contract.py tests/test_async_interview_e2e.py tests/test_nlp_accuracy_audit.py tests/test_phase5a_decision.py

# Frontend TypeScript check & production build
cd frontend
npm run typecheck
npm run build
```

---

## 📄 License

Distributed under the MIT License. See [Docs/NLP_ENGINE.md](Docs/NLP_ENGINE.md) and [Docs/LIMITATIONS.md](Docs/LIMITATIONS.md) for detailed NLP architecture notes and system guardrails.
