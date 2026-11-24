# HireVision Production Operations Runbook

## 1. System Requirements & Environment

- **Python Version**: Python 3.9+ (Windows, Linux, or macOS)
- **Frameworks**: FastAPI, Uvicorn, Pydantic V2, PyTest
- **Data Persistence**: SQLite (`cache/jobs.db`, `cache/llm_cache.db`)
- **Port**: Default port `8000`

### Environment Configuration (`.env`)
```bash
# LLM Provider Credentials
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# Optional Storage Paths
RESUME_UPLOAD_FOLDER=uploads/resumes
VIDEO_UPLOAD_FOLDER=uploads/recordings
CACHE_DIR=cache
```

---

## 2. Service Management

### Starting the Server
```powershell
# Start FastAPI backend with automatic reloading
uvicorn Backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Health Check Endpoint
```bash
curl http://localhost:8000/health
# Expected Response: {"status": "ok"}
```

---

## 3. Asynchronous Bulk Screening Jobs

### Submitting a Job
```bash
curl -X POST http://localhost:8000/screen-jobs \
  -F "job_text=Senior Backend Engineer with Python and PostgreSQL" \
  -F "blind_mode=false" \
  -F "files=@uploads/resumes/candidate_01.pdf" \
  -F "files=@uploads/resumes/candidate_02.docx"
```
Response:
```json
{
  "job_id": "job_20261124_114500_abc123",
  "status": "queued",
  "total_candidates": 2
}
```

### Inspecting Job Status & Results
```bash
# Check progress
curl http://localhost:8000/screen-jobs/job_20261124_114500_abc123

# Fetch ranked candidates
curl http://localhost:8000/screen-jobs/job_20261124_114500_abc123/results
```

### Criteria Re-Ranking (Zero LLM Provider Calls)
```bash
curl -X PUT http://localhost:8000/screen-jobs/job_20261124_114500_abc123/criteria \
  -H "Content-Type: application/json" \
  -d '[
    {"name": "Python", "importance": "must", "weight": 1.5},
    {"name": "PostgreSQL", "importance": "should", "weight": 1.0}
  ]'
```

### Downloading Triage Leaderboard as CSV
```bash
curl http://localhost:8000/screen-jobs/job_20261124_114500_abc123/export -o triage_leaderboard.csv
```

---

## 4. Troubleshooting & Fallback Behaviors

### 1. Rate Limiting (HTTP 429) / Quota Exhaustion
- **Behavior**: The `LLMOrchestrator` automatically handles rate limits with exponential backoff and failover from primary to fallback provider.
- **Exhaustion**: If all providers fail or quotas are exceeded, the engine seamlessly logs the incident and returns a deterministic rule-based legacy evaluation fallback with the flag `legacy_fallback_triggered`. The user never encounters unhandled 500 errors.

### 2. Privacy Assertion Failures
- **Behavior**: If unredacted PII is detected in a prompt payload, the runtime privacy validator blocks the outbound request immediately, recording an audit log and using rule-based scoring.

### 3. Parse Failures
- **Behavior**: Corrupted, scanned, or password-protected files are caught by `process_resumes` and recorded under `parse_failures` with detailed error descriptions.
