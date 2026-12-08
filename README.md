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
### Proof-Verified AI Hiring, Distributed Screening & Multimodal Interview Intelligence

[![Live Space](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=111)](https://huggingface.co/spaces/Prashant-20/Talent-Lens)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React%2019-TypeScript%20%2B%20Vite-61DAFB?style=for-the-badge&logo=react&logoColor=111)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-SQLAlchemy%202.0%20%2B%20Alembic-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.sqlalchemy.org/)
[![Redis + ARQ](https://img.shields.io/badge/Queue%20%26%20Cache-Redis%20%2B%20ARQ%20%2B%20SSE-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://arq-docs.helpmanual.io/)
[![S3 Storage](https://img.shields.io/badge/Storage-S3%20%2F%20Supabase%20%2F%20R2-3ECF8E?style=for-the-badge&logo=amazons3&logoColor=white)](https://boto3.amazonaws.com/)
[![NLP](https://img.shields.io/badge/NLP-all--MiniLM--L6--v2-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://www.sbert.net/)
[![Vision & ASR](https://img.shields.io/badge/CV%20%26%20ASR-MediaPipe%20%2B%20faster--whisper-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://developers.google.com/mediapipe)

*From presigned direct resume uploads and quote-verified semantic ranking to crash-recoverable ARQ screening, proctored multimodal interviews, and executive hiring dossiers.*

[Live Space](https://prashant-20-talent-lens.hf.space) • [Architecture](#%EF%B8%8F-production-architecture) • [Quick Start](#-local-setup--development) • [HF Spaces Deploy](#%EF%B8%8F-one-command-hugging-face-spaces-deployment) • [API Reference](#-api-reference)

</div>

---

## ✨ Why HireVision?

Traditional applicant tracking filters rely on keyword stuffing, synchronous HTTP loops that break under batch load, and unverified LLM scores. **HireVision** pairs deterministic evidence verification with a cloud-ready distributed pipeline:

1. **Proof-First NLP & Chunked Embeddings** — Every competency rating is grounded in verbatim resume spans (`zero_credit` for unverified claims) plus alias normalization (`Postgres ↔ PostgreSQL`, `K8s ↔ Kubernetes`). `compute_semantic_score()` encodes **overlapping resume & JD chunks in batches** rather than truncating long resumes at 256 tokens.
2. **Crash-Safe Distributed Screening (ARQ + Redis + PostgreSQL)** — Candidate evaluations run concurrently under bounded LLM rate limits (`LLM_CONCURRENCY`) and claim rows atomically (`WHERE status = 'pending'`). If a worker restarts mid-batch, startup reconciliation resumes **only** unfinished candidates while streaming live progress over **Server-Sent Events (SSE)**.
3. **Private Direct-to-Object-Storage Uploads & Hardened Auth** — Recruiter endpoints require **PyJWT (`HS256`)** access + refresh tokens with Redis/DB token revocation, strict `ALLOWED_ORIGINS` CORS enforcement in production, streaming size limits, and magic-byte validation. Files upload directly to private S3-compatible buckets (**Supabase Storage S3, Cloudflare R2, Backblaze B2, or local SeaweedFS**) via presigned URLs.
4. **Autonomous Proctored Interviews & Executive Verdict** — Candidates receive tokenized `/?interview=<token>` studio links supporting **Camera + Mic** (full `.webm` sampling with **MediaPipe + OpenCV** and **Groq Whisper API / int8 `faster-whisper`** transcription + real audio WPM probing) or **Written Mode**, culminating in a **40/40/20** ridge-terrain verdict and printable dossier.

---

## 🏗️ Production Architecture

HireVision runs seamlessly in two deployment topologies from a single codebase (`EMBEDDED_WORKER=true` on Hugging Face Spaces, or `EMBEDDED_WORKER=false` across separate `api` and `worker` containers in `docker-compose.yml`):

```mermaid
flowchart TB
    Browser["Recruiter UI & Candidate Studio\n(React 19 + TypeScript + Vite)"]

    Browser -->|"1. Presign request (PyJWT)"| API["FastAPI Backend (:7860)\nAuth · Presign · SSE · Scoring API"]
    Browser -->|"2. Direct PUT (PDF / DOCX / TXT / WebM)"| S3["Private S3 Object Storage\n(Supabase S3 / R2 / B2 / SeaweedFS)"]

    API -->|"3. Create job & pending rows"| PG[("PostgreSQL 16+\nSQLAlchemy 2.0 + Alembic")]
    API -->|"4. Enqueue tasks & SHA-256 TTL cache"| Redis[("Redis 7+ / Upstash rediss://\nARQ Queue · Cache · Pub/Sub")]

    Redis -->|"5. Pull jobs (concurrency-limited)"| Worker["ARQ Background Worker\n(Embedded Subprocess or Standalone Container)"]
    S3 -->|"Fetch resume / interview media"| Worker
    Worker -->|"Atomic claim + score updates"| PG
    Worker -->|"Publish candidate completion"| Redis
    Redis -.->|"SSE /screen-jobs/{id}/events"| API
    API -.->|"Live EventSource progress"| Browser
```

---

## 🔄 End-to-End Hiring Workflow (`01 · Intake` → `03 · Verdict`)

```mermaid
flowchart LR
    A["01 · Intake\nJD + Direct S3 Uploads\nBlind Mode Toggle"] --> B["ARQ + NLP Engine\nChunked MiniLM + Quote Verification\nLive SSE Stream"]
    B --> C["02 · Convergence\nSpatial Orbit Map · Live Weights\nNotes, Shortlist & CSV"]
    C -->|"Email Invite / Link"| D["Candidate Studio (?interview=token)\nMic/Cam Preflight · Spoken or Written Q&A"]
    D -->|"Presigned WebM Upload"| E["CV & Speech Pipeline\nMediaPipe + OpenCV + Whisper STT"]
    B & E --> F["03 · Verdict & Dossier\n40/40/20 Ridge Terrain · Threshold (70)\nPrintable Hiring Dossier"]
```

| Stage | Core Experience & Capabilities |
| :--- | :--- |
| **01 · Intake** | Drag-and-drop multi-resume upload (`.pdf`, `.docx`, `.txt`) via presigned S3 URLs with magic-byte safety checks, sample role presets, JD sufficiency checks, **Blind Mode** PII masking, PyJWT **Sign Up / Login / Forgot Password**, and interactive **How it works** walkthrough modal. |
| **02 · Convergence** | Live **SSE** progress streaming into an animated spatial fit map (`Strong 75+`, `Good 55–75`, `Possible 35–55`, `Weak 15–35`), right-hand proof drawer (`Overview`, `Skills`, `Evidence`, `Notes`), real-time weight re-ranking, comparison radar, CSV export, and single/batch **Invite to interview**. |
| **Candidate Studio** | Tokenized portal (`secrets.token_urlsafe(32)` at `/?interview=<token>`) with camera & voice noise preflight, role-tailored technical questions, presigned `.webm` media upload, **Groq Whisper / `faster-whisper`** transcription, actual audio duration WPM calculation, and tab-switch / camera-drop tracking. |
| **03 · Verdict & Dossier** | Dynamic ridge-terrain chart with tunable **Hiring Threshold** (`70` default, `50–95` range), `Flagged` integrity badges & **Proctoring** audit tab, persistent `Shortlist / Hold / Reject` decisions in PostgreSQL, **Reviews** drawer, and print-ready **Candidate Dossier**. |

---

## 📊 Scoring, NLP & Vision Guardrails

### 1. Resume Fit Score Formula (`config/scoring.yaml`)
$$\text{Fit Score} = 100 \times \Big(0.55 \times \text{Coverage} + 0.20 \times \text{Depth Quality} + 0.15 \times \text{Level Fit} + 0.10 \times \text{Legacy Signal}\Big)$$

- **Recommendation Tier Cutoffs:** `Advance ≥ 75` · `Consider 55–74` · `Hold 35–54` · `Not a Fit < 35` *(plus unmet mandatory requirement caps and sparse-JD confidence caps)*.
- **Chunked Semantic Similarity ([`NLP_Engine/matcher.py`](NLP_Engine/matcher.py)):** Splits long resumes and JDs into overlapping character chunks encoded in batches (`batch_size=32`) with `all-MiniLM-L6-v2` and aggregates top-k cosine alignment (`0.35 * max + 0.65 * mean(top_k)`), preventing late-page skills from being lost to 256-token truncation.
- **Quote Verification (`zero_credit` policy):** LLM competency claims are checked against normalized resume spans so ungrounded claims earn zero credit and skills-list-only mentions receive reduced credit compared to experience/project proof.

### 2. Multi-Factor Verdict & Proctoring (`CV_Engine`)
| Interview Mode | Weight Distribution | Integrity Escalation |
| :--- | :--- | :--- |
| **Camera + Voice** | **40%** Resume NLP + **40%** Spoken Answer + **20%** Visual Confidence | Any verified `FLAGGED` violation (multi-face, phone detection, sustained camera absence, `2+` tab switches) overrides positive status to `FLAGGED - HUMAN REVIEW REQUIRED`. |
| **Written Mode** | **55%** Resume NLP + **45%** Written Technical Answer | Tab-switch and focus monitoring remain enforced in the candidate studio. |

- **Computer Vision ([`CV_Engine/main.py`](CV_Engine/main.py), [`CV_Engine/detection/face_detector.py`](CV_Engine/detection/face_detector.py)):** Uses **MediaPipe FaceMesh** landmarks (and optional MediaPipe TFLite **ObjectDetector** for `"cell phone"` when configured via `CV_OBJECT_DETECTOR_MODEL`) with a multi-cascade **OpenCV** fallback ensemble across sampled `.webm` frames. Explicitly rejects requests lacking uploaded media rather than calling a server webcam (`cv2.VideoCapture(0)`).
- **Speech-to-Text ([`CV_Engine/audio_transcriber.py`](CV_Engine/audio_transcriber.py)):** Uses **Groq Whisper API** first when `GROQ_API_KEY` is configured, with local **`faster-whisper` (`int8`)** fallback (`STT_BACKEND=auto|groq|faster_whisper`) and FFmpeg duration probing for accurate speaking pace (WPM).

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Vite 6, custom Canvas2D visualization (`NocturneCanvas`, `VerdictRidgeChart`), presigned direct uploads & `EventSource` SSE client |
| **API & Auth** | Python 3.10+, FastAPI, Uvicorn ASGI, **PyJWT (`HS256`)** access + refresh tokens, token revocation, PBKDF2 password hashing, strict CORS & magic-byte upload guards |
| **Database & Migrations** | **PostgreSQL** (`asyncpg` + `psycopg`), **SQLAlchemy 2.0**, **Alembic** migrations (with SQLite + `aiosqlite` local fallback for isolated unit tests) |
| **Queue, Cache & Streaming** | **Redis** (`redis` / `rediss://` TLS), **ARQ** async workers, **Redis Pub/Sub** SSE streaming, bounded Redis SHA-256 TTL cache |
| **Object Storage** | **`boto3` S3-compatible client** (Supabase Storage S3, Cloudflare R2, Backblaze B2, AWS S3, or SeaweedFS) + HMAC-signed local object fallback |
| **NLP & LLMs** | `Sentence-Transformers (all-MiniLM-L6-v2)`, `SpaCy (en_core_web_sm)`, Gemini + Groq structured JSON orchestrator with Pydantic validation |
| **Computer Vision & ASR** | `MediaPipe`, `opencv-python-headless`, `faster-whisper (int8)`, Groq Whisper API, `FFmpeg` / `imageio-ffmpeg` |
| **Deployment** | Multi-stage Docker (`Node 22` frontend build → `Python 3.11-slim` CPU PyTorch + pre-baked ML weights), `docker-compose.yml`, HF Spaces scripts |

---

## 📂 Project Structure

```text
AI-hiring-intelligence-system/
├── Backend/
│   ├── main.py                      # FastAPI router: auth, presign, SSE events, jobs, interviews
│   ├── auth.py                      # PyJWT HS256 access/refresh tokens, PBKDF2 hashing, CORS policy
│   ├── storage.py                   # boto3 private S3 storage + presign client + signed local fallback
│   ├── worker.py                    # ARQ async worker tasks, LLM semaphore, crash-safe candidate claims
│   ├── redis_client.py              # Sync/async Redis client (redis:// & Upstash rediss:// TLS) + LRU fallback
│   ├── upload_security.py           # Streaming byte limits & magic-byte MIME validation (PDF/DOCX/TXT/WebM)
│   └── email_sender.py              # HTTPS (Apps Script Webhook, Resend, Brevo, SendGrid) & SMTP mailer
├── NLP_Engine/
│   ├── jobs/
│   │   ├── db_models.py             # SQLAlchemy 2.0 ORM models + owner_user_id + composite indexes
│   │   ├── job_store.py             # Postgres/SQLite persistence, dialect translation & atomic claim updates
│   │   └── job_service.py           # Job orchestration, Redis Pub/Sub progress & startup reconciliation
│   ├── decision/                    # Deterministic scorer, quote verifier, policy caps & dossier builder
│   ├── jd/                          # Deterministic JD profile, sufficiency scoring & rubric merger
│   ├── llm/                         # Gemini/Groq orchestrator, Pydantic schemas & Redis-backed LLM cache
│   ├── parsers/                     # PDF, DOCX, TXT extractors & tenure/date parser
│   └── matcher.py                   # Chunked MiniLM semantic scorer + rule matcher
├── CV_Engine/
│   ├── main.py                      # MediaPipe FaceMesh / ObjectDetector + OpenCV proctoring analyzer
│   ├── detection/face_detector.py   # Multi-cascade OpenCV face detector ensemble & NMS
│   ├── audio_transcriber.py         # Groq Whisper + int8 faster-whisper + FFmpeg duration WPM probe
│   └── interview_evaluator.py       # Dynamic question generator, answer grader & verdict fusion
├── frontend/
│   ├── src/App.tsx                  # Recruiter 4-stage flow, JWT session & candidate portal routing
│   ├── src/services/api.ts          # Auth refresh client, presigned S3 uploader & SSE event consumer
│   ├── src/components/              # NocturneCanvas, StageIntake/Convergence/Interview/Verdict, Modals
│   └── vite.config.ts               # Dev proxy targeting backend port 7860
├── alembic/                         # Database schema migrations & async/sync env loader
├── config/                          # scoring.yaml, llm.yaml & role_rubrics/*.yaml
├── scripts/
│   ├── sync_hf_space_env.py         # Sync .env Secrets & Variables directly to HF Spaces via HfApi
│   └── deploy_hf_space.py           # Clean snapshot deploy to HF Spaces (no legacy Git LFS bloat)
├── static/app/                      # Built Vite production bundle served by FastAPI
├── tests/                           # 240+ pytest tests (architecture, PG recovery, NLP audit, CV, E2E)
├── Dockerfile                       # Multi-stage HF Spaces / production image (port 7860)
├── docker-compose.yml               # Local split stack: api + worker + postgres (5433) + redis + seaweedfs s3
├── entrypoint.sh & start.py         # Runs Alembic migrations & launches API (+ optional embedded worker)
├── .env.example & .dockerignore
└── requirements.txt
```

---

## ⚡ Local Setup & Development

### Option 1: Full Multi-Container Stack with Docker Compose (Recommended)
Starts **5 services** (`api`, `worker`, `postgres`, `redis`, and SeaweedFS `s3`) with split `EMBEDDED_WORKER=false` topology and automatic Alembic migrations:

```powershell
# 1. Copy example config and fill in GEMINI_API_KEY / GROQ_API_KEY (Compose supplies local DB/Redis/S3 defaults)
cp .env.example .env

# 2. Build & start the entire stack
docker compose up -d --build

# 3. Inspect logs (optional)
docker compose logs -f api worker
```
Open **`http://localhost:7860`** in Chrome or Edge.  
*(Compose maps PostgreSQL to host port **`5433`** so it never clashes with any existing local Postgres on `5432`, and uses SeaweedFS on **`9000`** with `S3_PUBLIC_ENDPOINT_URL=http://localhost:9000` for direct browser uploads.)*

To stop cleanly later:
```powershell
docker compose down
```

---

### Option 2: Direct Python Virtualenv (Single-Process Mode)
Runs the FastAPI server + embedded ARQ worker (`EMBEDDED_WORKER=true`) locally using `.env`:

```powershell
# 1. Create & activate virtualenv
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

# 2. Install CPU dependencies & NLP models
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Build frontend assets (optional — static/app is already pre-built)
cd frontend; npm install; npm run build; cd ..

# 4. Run database migrations & launch on port 7860
python -m alembic upgrade head
python start.py
```
Open **`http://localhost:7860`** *(or run `cd frontend; npm run dev` for Vite HMR on `http://localhost:5173`, which proxies API calls directly to `:7860`)*.

---

### Key Environment Variables ([`.env.example`](.env.example))
| Variable | Purpose | Production / HF Spaces Tip |
| :--- | :--- | :--- |
| `ENV` | `development` \| `production` | Must be `production` on public deployments; enforces strict JWT & CORS checks and disables `/interviews/seed-demo`. |
| `AUTH_SECRET` | `HS256` signing secret (≥ 16 chars) | Generate via `python -c "import secrets; print(secrets.token_urlsafe(48))"`. |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins | Never `*` in production; e.g. `https://<user>-<space>.hf.space`. |
| `DATABASE_URL` | PostgreSQL connection URI | `postgresql://` or `postgresql+asyncpg://`. On Supabase, use the **Session Pooler** (IPv4-compatible) rather than Direct IPv6. |
| `REDIS_URL` | Redis / Upstash TLS URI | Supports `redis://` and `rediss://` (Upstash free tier requires no credit card). |
| `EMBEDDED_WORKER` | `true` \| `false` | `true` on single-container HF Spaces; `false` in `docker-compose.yml`. |
| `S3_*` | `S3_ENDPOINT_URL`, `S3_PUBLIC_ENDPOINT_URL`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_USE_SSL` | Works with **Supabase Storage S3**, **Backblaze B2**, **Cloudflare R2**, **AWS S3**, or local **SeaweedFS**. Falls back to signed local object store when unset. |
| `GEMINI_API_KEY`, `GROQ_API_KEY` | Structured NLP & Groq Whisper STT | Falls back cleanly to deterministic scoring + local `faster-whisper` (`int8`) if rate-limited or offline. |
| `MAIL_WEBHOOK_*` / `RESEND_API_KEY` / `SMTP_*` | Transactional interview invite & OTP emails | Prefer HTTPS delivery (`MAIL_WEBHOOK_URL`, `RESEND_API_KEY`, or `BREVO_API_KEY`) on hosts that block outbound SMTP `587`. |

---

## ☁️ One-Command Hugging Face Spaces Deployment

HireVision ships with [Dockerfile](Dockerfile) (`HF_HUB_DISABLE_XET=1`, CPU PyTorch, baked `en_core_web_sm` and `all-MiniLM-L6-v2` weights on port `7860`) plus two automation scripts so you never have to copy secrets manually or fight legacy Git LFS history:

```powershell
# 1. Sync Variables & Secrets from .env to your HF Space (auto-sets ALLOWED_ORIGINS & EMBEDDED_WORKER=true)
python scripts/sync_hf_space_env.py            # Dry-run preview (secrets masked)
python scripts/sync_hf_space_env.py --apply    # Push Variables & Secrets to HF Space

# 2. Deploy a clean snapshot without .env, caches, or legacy Git LFS history
python scripts/deploy_hf_space.py              # Dry-run file count & size check
python scripts/deploy_hf_space.py --apply      # Upload snapshot commit to HF Space
```

*(Both scripts default to **dry-run** and auto-detect the target Space + token from the `hfspace` git remote or local HF CLI cache, or accept `--space owner/name` and `--token hf_...`.)*

---

## 🔌 API Reference

| Area | Endpoints | Auth Scope & Behavior |
| :--- | :--- | :--- |
| **Health & SPA** | `GET /`, `GET /health`, `GET /api/health` | Public; serves built React bundle & instant health probe |
| **Authentication** | `POST /auth/signup`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, `POST /auth/forgot-password`, `POST /auth/reset-password` | Public auth routes + Bearer revocation & OTP recovery |
| **Direct Uploads** | `POST /uploads/presign`, `POST /interviews/{token}/presign`, `PUT /uploads/local-put` | Recruiter JWT or candidate token; signed S3/local upload URLs |
| **Screening & SSE** | `POST /screen-jobs`, `GET /screen-jobs/{job_id}`, `GET /screen-jobs/{job_id}/events`, `GET /screen-jobs/{job_id}/results`, `POST /screen-jobs/{job_id}/cancel` | Recruiter JWT + owner isolation; ARQ execution + live SSE stream |
| **Convergence** | `GET/PUT /screen-jobs/{job_id}/criteria`, `POST /screen-jobs/{job_id}/actions`, `POST /screen-jobs/{job_id}/compare`, `POST /screen-jobs/{job_id}/reevaluate`, `GET /screen-jobs/{job_id}/export` | Recruiter JWT; dynamic weights, shortlist notes & CSV export |
| **Interviews** | `POST /interviews/invite`, `GET /interviews/all`, `GET /interviews/job/{job_id}`, `POST /interviews/{token}/decision`, `POST /interviews/seed-demo` | Recruiter JWT (`seed-demo` strictly gated to `ENV=development`) |
| **Candidate Portal** | `GET /interviews/{token}`, `POST /interviews/{token}/submit` | Scoped by high-entropy URL-safe candidate interview token |
| **Sync Analysis** | `POST /process`, `POST /resume-scoring/`, `POST /analyze-video-interview/`, `POST /final-score/` | Recruiter JWT; validated direct evaluation endpoints |

---

## 🧪 Verification & Test Suites

```powershell
# Run full backend verification suite (auth, Alembic, S3 presign, Redis/ARQ crash recovery, NLP, CV, sync/deploy scripts)
.\.venv\Scripts\python.exe -m pytest -q

# Frontend TypeScript check & production Vite build
cd frontend
npm run typecheck
npm run build
```

---

## 📄 Documentation & License

Distributed under the MIT License. See [Docs/NLP_ENGINE.md](Docs/NLP_ENGINE.md), [Docs/PRIVACY.md](Docs/PRIVACY.md), [Docs/LIMITATIONS.md](Docs/LIMITATIONS.md), and [Docs/RUNBOOK.md](Docs/RUNBOOK.md) for deep technical details and operational runbooks.
