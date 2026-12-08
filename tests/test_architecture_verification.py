import asyncio
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import fakeredis
import fakeredis.aioredis as fakeredis_async
import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from Backend.auth import (
    create_access_token,
    create_refresh_token,
    validate_production_security,
    verify_access_token,
    verify_refresh_token,
)
from Backend.main import app
from Backend.redis_client import set_redis_clients_for_tests
from Backend.storage import StorageService
from Backend.worker import run_screen_job_task
from CV_Engine.audio_transcriber import transcribe_audio_file
from NLP_Engine.core.pii_redactor import PIIRedactor
from NLP_Engine.evaluation.candidate_evaluator import assert_privacy_guaranteed
from NLP_Engine.jobs.job_service import JobService
from NLP_Engine.jobs.job_store import JobStore, to_async_database_url, to_sync_database_url
from NLP_Engine.llm.cache import LLMCache
from NLP_Engine.matcher import compute_semantic_score


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    store = JobStore(db_path=tmp_path / "arch_test.db")
    service = JobService(store=store)
    storage = StorageService(local_root=tmp_path / "objects")

    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())

    server = fakeredis.FakeServer()
    fake_sync = fakeredis.FakeRedis(server=server, decode_responses=True)
    fake_async = fakeredis_async.FakeRedis(server=server, decode_responses=True)
    set_redis_clients_for_tests(fake_sync, fake_async)

    monkeypatch.setattr("Backend.main.job_service", service)
    monkeypatch.setattr("Backend.main.get_storage_service", lambda: storage)
    monkeypatch.setattr("NLP_Engine.jobs.job_service.get_storage_service", lambda: storage)
    monkeypatch.setenv("DISABLE_ARQ_ENQUEUE", "1")
    monkeypatch.setenv("USE_LLM_LAYER", "false")

    yield TestClient(app), store, service, storage, fake_sync

    set_redis_clients_for_tests(None, None)


def _register_user(client: TestClient, email: str, name: str = "Recruiter") -> dict:
    r = client.post(
        "/auth/signup",
        json={"name": name, "email": email, "company": "TestCorp", "password": "strongpassword123"},
    )
    assert r.status_code == 200
    return r.json()


# =============================================================================
# 1. SECURITY & AUTHENTICATION SUITE
# =============================================================================

def test_unauthenticated_recruiter_endpoints_return_401(isolated_env):
    client, _store, _service, _storage, _redis = isolated_env

    endpoints = [
        ("POST", "/resume-scoring/"),
        ("POST", "/process"),
        ("POST", "/screen-jobs"),
        ("GET", "/screen-jobs/job_fake"),
        ("GET", "/screen-jobs/job_fake/results"),
        ("GET", "/screen-jobs/job_fake/events"),
        ("POST", "/screen-jobs/job_fake/cancel"),
        ("POST", "/uploads/presign"),
        ("POST", "/interviews/invite"),
        ("GET", "/interviews/all"),
        ("GET", "/interviews/job/job_fake"),
        ("POST", "/interviews/fake_tok/decision"),
        ("POST", "/interviews/seed-demo"),
        ("POST", "/analyze-video-interview/"),
        ("POST", "/final-score/?nlp_score=0.8&confidence_score=80"),
    ]
    for method, path in endpoints:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"Expected 401 for {method} {path}, got {resp.status_code}"


def test_cross_tenant_isolation_and_jwt_hardening(isolated_env):
    client, _store, _service, _storage, _redis = isolated_env

    u1 = _register_user(client, "alice@corp1.com", "Alice")
    u2 = _register_user(client, "bob@corp2.com", "Bob")
    h1 = {"Authorization": f"Bearer {u1['token']}"}
    h2 = {"Authorization": f"Bearer {u2['token']}"}

    # Alice creates a screening job
    r_job = client.post(
        "/screen-jobs",
        data={"job_text": "Senior Python Engineer with FastAPI and PostgreSQL"},
        files=[("files", ("alice_cand.txt", io.BytesIO(b"Experienced Python FastAPI developer"), "text/plain"))],
        headers=h1,
    )
    assert r_job.status_code == 200
    job_id = r_job.json()["job_id"]

    # Bob cannot read, stream, or cancel Alice's job (403 Forbidden)
    assert client.get(f"/screen-jobs/{job_id}", headers=h2).status_code == 403
    assert client.get(f"/screen-jobs/{job_id}/results", headers=h2).status_code == 403
    assert client.get(f"/screen-jobs/{job_id}/events", headers=h2).status_code == 403
    assert client.post(f"/screen-jobs/{job_id}/cancel", headers=h2).status_code == 403

    # Alice creates an interview invite; Bob cannot see it or submit recruiter decision
    r_inv = client.post(
        "/interviews/invite",
        json={
            "job_id": job_id,
            "candidate_id": "cand_001",
            "candidate_name": "Candidate One",
            "role_title": "Backend Engineer",
            "jd_text": "Python FastAPI",
        },
        headers=h1,
    )
    assert r_inv.status_code == 200
    iv_tok = r_inv.json()["token"]
    assert len(iv_tok) >= 32
    assert client.post(f"/interviews/{iv_tok}/decision", json={"decision": "reject"}, headers=h2).status_code == 403
    assert len(client.get("/interviews/all", headers=h2).json()["interviews"]) == 0
    assert len(client.get("/interviews/all", headers=h1).json()["interviews"]) == 1

    # Expired / tampered / wrong-type JWT checks
    expired = create_access_token(u1["user"], ttl_seconds=-10)
    assert verify_access_token(expired) is None
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {u1['refresh_token']}"}).status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer tampered.jwt.token"}).status_code == 401

    # Refresh rotation & reuse rejection
    old_rt = u1["refresh_token"]
    r_ref = client.post("/auth/refresh", json={"refresh_token": old_rt})
    assert r_ref.status_code == 200
    new_access = r_ref.json()["token"]
    new_rt = r_ref.json()["refresh_token"]
    assert new_rt != old_rt
    assert verify_refresh_token(old_rt) is None
    assert client.post("/auth/refresh", json={"refresh_token": old_rt}).status_code == 401

    # Logout revokes active access token
    r_lo = client.post("/auth/logout", json={"refresh_token": new_rt}, headers={"Authorization": f"Bearer {new_access}"})
    assert r_lo.status_code == 200
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {new_access}"}).status_code == 401


def test_production_fail_fast_and_seed_demo_blocked(isolated_env, monkeypatch):
    client, _store, _service, _storage, _redis = isolated_env
    u1 = _register_user(client, "prod_check@corp.com")
    h1 = {"Authorization": f"Bearer {u1['token']}"}

    monkeypatch.setenv("ENV", "production")
    monkeypatch.delenv("AUTH_SECRET", raising=False)
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com")
    with pytest.raises(RuntimeError, match="AUTH_SECRET"):
        validate_production_security()

    monkeypatch.setenv("AUTH_SECRET", "super_secure_production_secret_key_12345")
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="ALLOWED_ORIGINS"):
        validate_production_security()

    monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com")
    validate_production_security()
    # Re-issue token using the configured production AUTH_SECRET and verify seed-demo is blocked (403)
    u_prod = _register_user(client, "prod_user2@corp.com")
    h_prod = {"Authorization": f"Bearer {u_prod['token']}"}
    assert client.post("/interviews/seed-demo", headers=h_prod).status_code == 403


def test_upload_security_rejects_traversal_oversize_spoofed_mime_and_webcam(isolated_env, monkeypatch):
    client, _store, _service, _storage, _redis = isolated_env
    u1 = _register_user(client, "sec_upload@corp.com")
    h1 = {"Authorization": f"Bearer {u1['token']}"}

    # Path traversal rejected
    r_trav = client.post(
        "/uploads/presign",
        json={"filename": "../../etc/passwd.pdf", "purpose": "resume", "size_bytes": 100},
        headers=h1,
    )
    assert r_trav.status_code == 400

    # Spoofed PDF magic bytes (ZIP disguised as .pdf) rejected with 415
    r_spoof_pdf = client.post(
        "/screen-jobs",
        data={"job_text": "Backend Engineer"},
        files=[("files", ("fake.pdf", io.BytesIO(b"PK\x03\x04not-a-pdf"), "application/pdf"))],
        headers=h1,
    )
    assert r_spoof_pdf.status_code == 415

    # Spoofed TXT (PDF header renamed .txt) rejected with 415
    r_spoof_txt = client.post(
        "/screen-jobs",
        data={"job_text": "Backend Engineer"},
        files=[("files", ("fake.txt", io.BytesIO(b"%PDF-1.5\nfake"), "text/plain"))],
        headers=h1,
    )
    assert r_spoof_txt.status_code == 415

    # Oversized upload rejected with 413
    monkeypatch.setenv("MAX_RESUME_UPLOAD_BYTES", "1024")
    r_big = client.post(
        "/screen-jobs",
        data={"job_text": "Backend Engineer"},
        files=[("files", ("big.txt", io.BytesIO(b"A" * 2048), "text/plain"))],
        headers=h1,
    )
    assert r_big.status_code == 413

    # Non-written video interview without file returns 400 (never attempts server webcam VideoCapture(0))
    r_cam = client.post(
        "/analyze-video-interview/",
        data={"is_written": "false", "question_text": "Explain Redis"},
        headers=h1,
    )
    assert r_cam.status_code == 400


# =============================================================================
# 2. ALEMBIC MIGRATIONS & POSTGRESQL DIALECT TRANSLATION
# =============================================================================

def test_alembic_upgrade_downgrade_and_postgres_urls(tmp_path, monkeypatch):
    db_file = tmp_path / "alembic_verify.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")

    cfg = AlembicConfig("alembic.ini")
    alembic_command.upgrade(cfg, "head")

    store = JobStore(database_url=f"sqlite:///{db_file.as_posix()}")
    insp = inspect(store.engine)
    tables = set(insp.get_table_names())
    assert {"users", "jobs", "job_candidates", "rubric_templates", "audit_logs", "interviews", "revoked_tokens"}.issubset(tables)
    idx_names = {idx["name"] for idx in insp.get_indexes("job_candidates")}
    assert "ix_job_candidates_job_status" in idx_names

    alembic_command.downgrade(cfg, "base")
    insp_after = inspect(store.engine)
    assert "job_candidates" not in set(insp_after.get_table_names())

    alembic_command.upgrade(cfg, "head")
    assert "job_candidates" in set(inspect(store.engine).get_table_names())

    assert to_sync_database_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert to_async_database_url("postgresql://u:p@h:5432/db?sslmode=require") == "postgresql+asyncpg://u:p@h:5432/db?ssl=require"


# =============================================================================
# 3. PRESIGNED STORAGE FLOW & S3 CLIENT CONFIGURATION
# =============================================================================

def test_presigned_upload_and_screen_job_flow(isolated_env, monkeypatch):
    client, store, _service, storage, _redis = isolated_env
    u1 = _register_user(client, "presign@corp.com")
    h1 = {"Authorization": f"Bearer {u1['token']}"}

    resume_bytes = b"Experienced Backend Engineer with Python, FastAPI, PostgreSQL, and Redis for 4 years."
    r_pre = client.post(
        "/uploads/presign",
        json={"filename": "cand_presign.txt", "purpose": "resume", "size_bytes": len(resume_bytes)},
        headers=h1,
    )
    assert r_pre.status_code == 200
    pre = r_pre.json()
    assert pre["mode"] == "local"
    assert pre["storage_key"].startswith("resumes/")

    # Strip scheme/host so TestClient hits local-put directly
    rel_url = "/" + pre["upload_url"].split("/", 3)[3]
    r_put = client.put(rel_url, content=resume_bytes, headers={"Content-Type": "text/plain"})
    assert r_put.status_code == 200
    assert storage.exists(pre["storage_key"])

    r_job = client.post(
        "/screen-jobs",
        json={
            "job_text": "Backend Engineer requiring Python, FastAPI, PostgreSQL, Redis",
            "storage_keys": [{"storage_key": pre["storage_key"], "filename": "cand_presign.txt"}],
            "blind_mode": False,
        },
        headers=h1,
    )
    assert r_job.status_code == 200
    job_id = r_job.json()["job_id"]
    cands = store.get_candidates(job_id)
    assert len(cands) == 1
    assert cands[0]["storage_key"] == pre["storage_key"]

    # Also verify S3 presigned URL delegation when S3 env vars are set
    monkeypatch.setenv("S3_BUCKET", "my-private-bucket")
    monkeypatch.setenv("S3_ACCESS_KEY", "test_ak")
    monkeypatch.setenv("S3_SECRET_KEY", "test_sk")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://r2.example.com")
    s3_storage = StorageService(local_root=storage.local_root)
    fake_boto = MagicMock()
    fake_boto.generate_presigned_url.return_value = "https://r2.example.com/my-private-bucket/signed-put"
    with patch.object(s3_storage, "_client", return_value=fake_boto):
        s3_pre = s3_storage.create_presigned_upload("resumes/u1/test.pdf", "application/pdf")
        assert s3_pre["mode"] == "s3"
        assert s3_pre["upload_url"].startswith("https://r2.example.com/")


# =============================================================================
# 4. REDIS CACHE, 100-RESUME CRASH RECOVERY, & SSE STREAMING
# =============================================================================

def test_redis_llm_cache_and_100_resume_crash_recovery(isolated_env):
    client, store, service, _storage, fake_redis = isolated_env
    u1 = _register_user(client, "crash_rec@corp.com")
    h1 = {"Authorization": f"Bearer {u1['token']}"}

    # Verify LLMCache uses Redis (never SQLite) when Redis client is active
    cache = LLMCache(default_ttl_seconds=3600)
    assert cache._mode() == "redis"
    k = LLMCache.compute_key("eval", "v1", "v1", "resume prompt", provider="gemini")
    cache.set(k, "eval", "gemini-flash", {"score": 90}, provider="gemini")
    assert fake_redis.get(f"llm_cache:{k}") is not None
    assert cache.get(k, caller_provider="gemini")[0]["score"] == 90

    # Create a 100-resume job WITHOUT auto-running all 100 yet
    jd_text = "Backend Software Engineer requiring Python, FastAPI, PostgreSQL, Redis, Docker."
    file_paths = []
    temp_dir = Path(store.db_path).parent / "resumes_100"
    temp_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 101):
        p = temp_dir / f"cand_{idx:03d}.txt"
        p.write_text(
            f"Candidate {idx}\nExperience (2021 - 2025): Built Python FastAPI services with PostgreSQL and Redis.",
            encoding="utf-8",
        )
        file_paths.append(str(p))

    job_id = service.create_screen_job(
        jd_text=jd_text,
        file_paths=file_paths,
        owner_user_id=u1["user"]["id"],
        enqueue=False,
    )

    # Phase A: Process first 40 candidates cleanly before simulated crash
    for idx in range(1, 41):
        res = service.process_single_candidate(job_id, f"cand_{idx:03d}")
        assert res["status"] == "completed"

    # Simulate 2 candidates stuck mid-flight in 'processing' when server crashed
    store.claim_pending_candidate(job_id, "cand_041")
    store.claim_pending_candidate(job_id, "cand_042")
    assert store.get_job(job_id)["completed_resumes"] == 40

    # Phase B: Recover via ARQ task with a spy on match_resume_to_job
    from NLP_Engine.matcher import match_resume_to_job as real_match

    processed_call_count = 0

    def spy_match(job_data, resume_data, **kwargs):
        nonlocal processed_call_count
        processed_call_count += 1
        return real_match(job_data, resume_data, **kwargs)

    with patch("NLP_Engine.jobs.job_service.match_resume_to_job", side_effect=spy_match):
        asyncio.run(run_screen_job_task({"job_service": service}, job_id))

    # Assert ONLY the remaining 60 candidates (41..100) were processed; first 40 were NEVER re-run!
    assert processed_call_count == 60
    final_job = store.get_job(job_id)
    assert final_job["status"] == "completed"
    assert final_job["completed_resumes"] == 100
    assert final_job["progress"] == 1.0
    assert final_job["pool_summary"]["total_candidates"] == 100

    # SSE endpoint emits valid snapshot/completed data frame for finished job
    sse_resp = client.get(f"/screen-jobs/{job_id}/events", headers=h1)
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]
    assert '"status": "completed"' in sse_resp.text


def test_live_sse_pubsub_streams_candidate_progress_and_completion(isolated_env):
    client, store, service, _storage, fake_redis = isolated_env
    u1 = _register_user(client, "sse_live@corp.com")
    h1 = {"Authorization": f"Bearer {u1['token']}"}

    temp_dir = Path(store.db_path).parent / "sse_resumes"
    temp_dir.mkdir(parents=True, exist_ok=True)
    p1 = temp_dir / "c1.txt"
    p1.write_text("Backend Python Engineer with FastAPI and PostgreSQL", encoding="utf-8")

    job_id = service.create_screen_job(
        jd_text="Backend Python Engineer with FastAPI and PostgreSQL",
        file_paths=[str(p1)],
        owner_user_id=u1["user"]["id"],
        enqueue=False,
    )

    import threading
    import time

    def _finish_soon():
        time.sleep(0.15)
        service.process_single_candidate(job_id, "cand_001")
        service.finalize_screen_job(job_id)

    t = threading.Thread(target=_finish_soon, daemon=True)
    t.start()

    sse_resp = client.get(f"/screen-jobs/{job_id}/events", headers=h1)
    t.join(timeout=5)
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]
    assert '"event": "snapshot"' in sse_resp.text
    assert "job_completed" in sse_resp.text or '"status": "completed"' in sse_resp.text


# =============================================================================
# 5. CHUNKED SEMANTIC SCORING (>256 TOKENS), STT, & PRIVACY ASSERTION
# =============================================================================

def test_chunked_semantic_score_captures_page2_content(isolated_env):
    jd = "Senior Backend Systems Engineer building high-throughput Python FastAPI microservices, PostgreSQL query tuning, and Redis distributed caching."
    filler_page1 = " ".join(
        ["Completed general high school coursework, intramural sports coordination, campus event volunteering, and basic office spreadsheet scheduling."]
        * 28
    )  # ~420 words (>256 token limit of MiniLM)
    matching_page2 = (
        "Senior Backend Engineer (2021-2025): Architected Python FastAPI microservices handling 20k RPS, "
        "optimized PostgreSQL indexes, and built Redis distributed locking and Pub/Sub pipelines."
    )
    unrelated_page2 = (
        "Retail Store Associate (2021-2025): Managed store inventory, point-of-sale cash registers, "
        "customer checkout assistance, and seasonal window merchandising."
    )

    score_match_p2 = compute_semantic_score(jd, f"{filler_page1}\n\n{matching_page2}")
    score_unrel_p2 = compute_semantic_score(jd, f"{filler_page1}\n\n{unrelated_page2}")
    assert score_match_p2 > score_unrel_p2 + 0.12


def test_stt_groq_and_privacy_assertion(tmp_path, monkeypatch):
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00")

    class FakeHttpResp:
        status_code = 200

        def json(self):
            return {"text": "We used Redis distributed locks with PostgreSQL transactions."}

    monkeypatch.setenv("GROQ_API_KEY", "fake_groq_key")
    monkeypatch.setenv("STT_BACKEND", "groq")
    with patch("CV_Engine.audio_transcriber.httpx.post", return_value=FakeHttpResp()):
        res = transcribe_audio_file(str(audio_file))
    assert res["stt_source"] == "groq_whisper"
    assert "Redis distributed locks" in res["transcript"]

    # Privacy assertion test
    raw_resume = "Priya Sharma\npriya.sharma@example.com\n+91-9876543210\nBuilt FastAPI APIs."
    redacted, mapping = PIIRedactor.redact(raw_resume, filename="Priya_Sharma_Resume.pdf")
    assert_privacy_guaranteed(redacted, mapping)
    with pytest.raises(RuntimeError, match="Privacy Violation"):
        assert_privacy_guaranteed(raw_resume, mapping)
