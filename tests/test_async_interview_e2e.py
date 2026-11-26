from fastapi.testclient import TestClient
from Backend.main import app, job_service
from NLP_Engine.jobs.job_store import JobStore


def test_async_interview_invite_portal_submit_and_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(job_service, "store", JobStore(db_path=tmp_path / "test_interviews.db"))
    client = TestClient(app)

    # 1. Recruiter invites shortlisted candidate
    invite_payload = {
        "job_id": "test_e2e_job",
        "candidate_id": "cand_e2e_1",
        "candidate_name": "Preeti Test",
        "candidate_email": "preeti@example.com",
        "role_title": "Software Development Engineer Intern",
        "jd_text": "SDE Intern: Python, FastAPI, PostgreSQL, Redis, System Design, Testing.",
        "deadline_hours": 48,
        "nlp_result": {
            "fit_score": 88.0,
            "final_score": 0.88,
            "score_source": "fit_score",
            "nlp_tier": "advance",
            "nlp_confidence_label": "medium",
            "decision": {
                "recommendation": "advance",
                "confidence_label": "medium",
                "strengths": [{"competency_name": "Backend APIs"}],
                "concerns": [{"competency_name": "Distributed Caching"}],
                "competency_evaluations": [
                    {
                        "name": "Backend APIs",
                        "match_level": "strong",
                        "depth": 3,
                        "evidence_quote": "Built FastAPI backend with 28 REST endpoints",
                        "quote_verified": True,
                    },
                    {
                        "name": "Distributed Caching",
                        "match_level": "partial",
                        "depth": 1,
                        "evidence_quote": "",
                        "quote_verified": False,
                    },
                ],
            },
        },
    }
    r_inv = client.post("/interviews/invite", json=invite_payload)
    assert r_inv.status_code == 200
    d_inv = r_inv.json()
    token = d_inv["token"]
    assert d_inv["status"] == "invited"
    assert len(d_inv["questions"]) >= 3
    assert f"/?interview={token}" in d_inv["invite_url"]

    # 2. Candidate opens portal (must NOT expose recruiter fit_score or tiers)
    r_get = client.get(f"/interviews/{token}")
    assert r_get.status_code == 200
    d_get = r_get.json()
    assert d_get["token"] == token
    assert "fit_score" not in d_get
    assert "nlp_snapshot" not in d_get
    assert len(d_get["questions"]) == len(d_inv["questions"])

    # 3. Candidate submits multi-question answers
    transcripts = [
        "I used Redis SET NX EX locks with TTL and idempotency keys to prevent duplicate dispatches under concurrency.",
        "In my FastAPI project, I designed Pydantic schemas, connection pooling, and 219 automated Pytest and Vitest tests.",
        "I break down ambiguous tasks into milestones, define acceptance criteria, and write integration tests first.",
        "I caught a CORS and fail-open scoring bug in review and added fail-closed checks with regression tests.",
    ][: len(d_get["questions"])]
    import json

    r_sub = client.post(
        f"/interviews/{token}/submit",
        data={"is_written": "true", "transcripts_json": json.dumps(transcripts)},
    )
    assert r_sub.status_code == 200
    d_sub = r_sub.json()
    assert d_sub["status"] == "completed"
    assert len(d_sub["responses"]) == len(d_get["questions"])
    assert "final_hiring_score" in d_sub["final_verdict"]
    assert "pre_interview_nlp_score" in d_sub["final_verdict"]

    # 4. Recruiter lists job interviews and saves final decision
    r_list = client.get("/interviews/job/test_e2e_job")
    assert r_list.status_code == 200
    assert any(iv["token"] == token and iv["status"] == "completed" for iv in r_list.json()["interviews"])

    r_dec = client.post(
        f"/interviews/{token}/decision",
        json={"decision": "proceed", "notes": "Strong technical depth verified."},
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["recruiter_decision"] == "proceed"


def test_recruiter_auth_signup_login_and_me(tmp_path, monkeypatch):
    monkeypatch.setattr(job_service, "store", JobStore(db_path=tmp_path / "test_auth.db"))
    client = TestClient(app)

    # 1. Signup
    r_su = client.post(
        "/auth/signup",
        json={"name": "Pranjal", "email": "hirevision1803@gmail.com", "company": "HireVision", "password": "secret123"},
    )
    assert r_su.status_code == 200
    tok = r_su.json()["token"]
    assert r_su.json()["user"]["email"] == "hirevision1803@gmail.com"

    # 2. Duplicate signup rejected
    r_dup = client.post(
        "/auth/signup",
        json={"name": "Pranjal", "email": "hirevision1803@gmail.com", "company": "HireVision", "password": "secret123"},
    )
    assert r_dup.status_code == 409

    # 3. Wrong password rejected
    r_bad = client.post("/auth/login", json={"email": "hirevision1803@gmail.com", "password": "wrong"})
    assert r_bad.status_code == 401

    # 4. Login + /auth/me
    r_li = client.post("/auth/login", json={"email": "hirevision1803@gmail.com", "password": "secret123"})
    assert r_li.status_code == 200
    tok2 = r_li.json()["token"]

    r_me = client.get("/auth/me", headers={"Authorization": f"Bearer {tok2}"})
    assert r_me.status_code == 200
    assert r_me.json()["user"]["name"] == "Pranjal"
