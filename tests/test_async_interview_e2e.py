import json
from fastapi.testclient import TestClient

from Backend.main import app, job_service
from NLP_Engine.jobs.job_store import JobStore


def _signup_headers(client: TestClient, email: str = "e2e_recruiter@hirevision.test") -> tuple:
    r = client.post(
        "/auth/signup",
        json={"name": "E2E Recruiter", "email": email, "company": "HireVision", "password": "password123"},
    )
    assert r.status_code == 200
    body = r.json()
    return {"Authorization": f"Bearer {body['token']}"}, body["user"]


def test_async_interview_invite_portal_submit_and_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(job_service, "store", JobStore(db_path=tmp_path / "test_interviews.db"))
    client = TestClient(app)
    headers, _user = _signup_headers(client)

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
    r_inv = client.post("/interviews/invite", json=invite_payload, headers=headers)
    assert r_inv.status_code == 200
    d_inv = r_inv.json()
    token = d_inv["token"]
    assert len(token) >= 32
    assert d_inv["status"] == "invited"
    assert len(d_inv["questions"]) >= 3
    assert f"/?interview={token}" in d_inv["invite_url"]

    # Candidate opens portal using only the cryptographic interview token
    r_get = client.get(f"/interviews/{token}")
    assert r_get.status_code == 200
    d_get = r_get.json()
    assert d_get["token"] == token
    assert "fit_score" not in d_get
    assert "nlp_snapshot" not in d_get
    assert len(d_get["questions"]) == len(d_inv["questions"])

    transcripts = [
        "I used Redis SET NX EX locks with TTL and idempotency keys to prevent duplicate dispatches under concurrency.",
        "In my FastAPI project, I designed Pydantic schemas, connection pooling, and 219 automated Pytest and Vitest tests.",
        "I break down ambiguous tasks into milestones, define acceptance criteria, and write integration tests first.",
        "I caught a CORS and fail-open scoring bug in review and added fail-closed checks with regression tests.",
    ][: len(d_get["questions"])]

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

    r_list = client.get("/interviews/job/test_e2e_job", headers=headers)
    assert r_list.status_code == 200
    assert any(iv["token"] == token and iv["status"] == "completed" for iv in r_list.json()["interviews"])

    r_dec = client.post(
        f"/interviews/{token}/decision",
        json={"decision": "proceed", "notes": "Strong technical depth verified."},
        headers=headers,
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["recruiter_decision"] == "proceed"


def test_recruiter_auth_signup_login_and_me(tmp_path, monkeypatch):
    monkeypatch.setattr(job_service, "store", JobStore(db_path=tmp_path / "test_auth.db"))
    client = TestClient(app)

    r_su = client.post(
        "/auth/signup",
        json={"name": "Pranjal", "email": "hirevision1803@gmail.com", "company": "HireVision", "password": "secret123"},
    )
    assert r_su.status_code == 200
    assert r_su.json()["token"]
    assert r_su.json()["refresh_token"]
    assert r_su.json()["user"]["email"] == "hirevision1803@gmail.com"

    r_dup = client.post(
        "/auth/signup",
        json={"name": "Pranjal", "email": "hirevision1803@gmail.com", "company": "HireVision", "password": "secret123"},
    )
    assert r_dup.status_code == 409

    r_bad = client.post("/auth/login", json={"email": "hirevision1803@gmail.com", "password": "wrong"})
    assert r_bad.status_code == 401

    r_li = client.post("/auth/login", json={"email": "hirevision1803@gmail.com", "password": "secret123"})
    assert r_li.status_code == 200
    tok2 = r_li.json()["token"]

    r_me = client.get("/auth/me", headers={"Authorization": f"Bearer {tok2}"})
    assert r_me.status_code == 200
    assert r_me.json()["user"]["name"] == "Pranjal"

    monkeypatch.setattr(
        "Backend.main.send_transactional_email",
        lambda **kwargs: {"sent": False, "provider": "none", "error": None},
    )
    r_fp = client.post("/auth/forgot-password", json={"email": "hirevision1803@gmail.com"})
    assert r_fp.status_code == 200
    d_fp = r_fp.json()
    assert d_fp["challenge_token"]
    assert d_fp["dev_preview_code"]

    r_rp = client.post(
        "/auth/reset-password",
        json={
            "email": "hirevision1803@gmail.com",
            "code": d_fp["dev_preview_code"],
            "challenge_token": d_fp["challenge_token"],
            "new_password": "newsecret456",
        },
    )
    assert r_rp.status_code == 200
    assert r_rp.json()["token"]

    r_new_li = client.post("/auth/login", json={"email": "hirevision1803@gmail.com", "password": "newsecret456"})
    assert r_new_li.status_code == 200


def test_demo_interviews_seed_and_invite_notes_persistence(tmp_path, monkeypatch):
    store = JobStore(db_path=tmp_path / "test_demo_seed.db")
    monkeypatch.setattr(job_service, "store", store)
    client = TestClient(app)
    headers, user = _signup_headers(client, email="seed_owner@hirevision.test")

    seeded = store.seed_demo_interviews_if_empty(owner_user_id=user["id"])
    assert seeded == 4
    r_all = client.get("/interviews/all", headers=headers)
    assert r_all.status_code == 200
    assert len(r_all.json()["interviews"]) == 4

    r_inv = client.post(
        "/interviews/invite",
        json={
            "candidate_id": "cand_note_1",
            "candidate_name": "Test Notes Candidate",
            "role_title": "Backend Engineer",
            "jd_text": "Python and FastAPI",
            "recruiter_notes": "Check Redis concurrency depth.",
            "convergence_action": "shortlist",
        },
        headers=headers,
    )
    assert r_inv.status_code == 200
    tok = r_inv.json()["token"]
    saved = store.get_interview_by_token(tok)
    assert saved["recruiter_notes"] == "Check Redis concurrency depth."
    assert saved["recruiter_decision"] == "shortlist"
    assert saved["nlp_snapshot"]["convergence_notes"] == "Check Redis concurrency depth."


def test_apps_script_webhook_email_delivery(monkeypatch):
    from Backend.email_sender import send_transactional_email

    captured = {}

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def json(self):
            return self._body

    def fake_post(url, json=None, headers=None, follow_redirects=False, timeout=0):
        captured["url"] = url
        captured["json"] = json
        captured["follow_redirects"] = follow_redirects
        return FakeResp(200, {"ok": True})

    monkeypatch.setenv("MAIL_WEBHOOK_URL", "https://script.google.com/macros/s/fake/exec")
    monkeypatch.setenv("MAIL_WEBHOOK_SECRET", "top_secret_123")
    monkeypatch.setattr("Backend.email_sender.httpx.post", fake_post)

    res = send_transactional_email(
        to_email="candidate@example.com",
        subject="Interview Invite",
        body_text="Open link",
        html_body="<p>Open link</p>",
    )
    assert res == {"sent": True, "provider": "apps_script_webhook", "error": None}
    assert captured["follow_redirects"] is True
    assert captured["json"]["secret"] == "top_secret_123"
    assert captured["json"]["to"] == "candidate@example.com"


def test_webhook_html_response_rejected_and_falls_back_to_smtp(monkeypatch):
    from Backend.email_sender import send_transactional_email

    class HtmlResp:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        text = "<!DOCTYPE html><html><title>Sign in - Google Accounts</title></html>"

        def json(self):
            raise ValueError("Not JSON")

    monkeypatch.setenv("MAIL_WEBHOOK_URL", "https://script.google.com/macros/s/fake/exec")
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "recruiter@gmail.com")
    monkeypatch.setenv("SMTP_PASS", "app-pass")
    monkeypatch.setattr("Backend.email_sender.httpx.post", lambda *a, **kw: HtmlResp())

    smtp_called = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            smtp_called["host"] = host
            smtp_called["port"] = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            smtp_called["tls"] = True

        def login(self, user, pw):
            smtp_called["user"] = user

        def send_message(self, msg):
            smtp_called["to"] = msg["To"]

    monkeypatch.setattr("Backend.email_sender.smtplib.SMTP", FakeSMTP)
    res = send_transactional_email(
        to_email="cand@example.com",
        subject="Invite",
        body_text="Hello",
    )
    assert res == {"sent": True, "provider": "smtp", "error": None}
    assert smtp_called["to"] == "cand@example.com"


def test_webhook_html_failure_surfaces_error_without_smtp(monkeypatch):
    from Backend.email_sender import send_transactional_email

    class HtmlResp:
        status_code = 200
        headers = {"content-type": "text/html"}
        text = "<html>Script error</html>"

        def json(self):
            raise ValueError("Not JSON")

    for var in ("RESEND_API_KEY", "BREVO_API_KEY", "SENDGRID_API_KEY", "SMTP_HOST", "SMTP_USER", "SMTP_PASS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MAIL_WEBHOOK_URL", "https://script.google.com/macros/s/fake/exec")
    monkeypatch.setattr("Backend.email_sender.httpx.post", lambda *a, **kw: HtmlResp())

    res = send_transactional_email(to_email="cand@example.com", subject="Invite", body_text="Hello")
    assert res["sent"] is False
    assert "HTML instead of JSON" in (res["error"] or "")


def test_email_provider_override_and_webhook_unauthorized_rejection(monkeypatch):
    from Backend.email_sender import send_transactional_email

    class UnauthJsonResp:
        status_code = 200
        headers = {"content-type": "application/json"}
        text = '{"status": "unauthorized"}'

        def json(self):
            return {"status": "unauthorized"}

    for var in ("RESEND_API_KEY", "BREVO_API_KEY", "SENDGRID_API_KEY", "SMTP_HOST", "SMTP_USER", "SMTP_PASS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MAIL_WEBHOOK_URL", "https://script.google.com/macros/s/fake/exec")
    monkeypatch.setenv("EMAIL_PROVIDER", "auto")
    monkeypatch.setattr("Backend.email_sender.httpx.post", lambda *a, **kw: UnauthJsonResp())

    res = send_transactional_email(to_email="cand@example.com", subject="Invite", body_text="Hello")
    assert res["sent"] is False
    assert "unauthorized" in (res["error"] or "").lower()

    # EMAIL_PROVIDER=smtp bypasses webhook completely
    monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "recruiter@gmail.com")
    monkeypatch.setenv("SMTP_PASS", "app-pass")

    smtp_sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            smtp_sent["host"] = host

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            pass

        def login(self, user, pw):
            smtp_sent["user"] = user

        def send_message(self, msg):
            smtp_sent["to"] = msg["To"]

    monkeypatch.setattr("Backend.email_sender.smtplib.SMTP", FakeSMTP)
    res_smtp = send_transactional_email(to_email="cand@example.com", subject="Invite", body_text="Hello")
    assert res_smtp == {"sent": True, "provider": "smtp", "error": None}
    assert smtp_sent["to"] == "cand@example.com"


def test_generate_interview_questions_uses_pii_redact(monkeypatch):
    from unittest.mock import MagicMock, patch
    from CV_Engine.interview_evaluator import generate_interview_questions
    from NLP_Engine.core.pii_redactor import EMAIL_REGEX

    m = EMAIL_REGEX.search("Header | prashanttomar7582@gmail.com|github.com/user")
    assert m is not None and m.group(0) == "prashanttomar7582@gmail.com"

    mock_orch = MagicMock()
    mock_orch.execute_structured.return_value = (None, {})
    monkeypatch.setenv("USE_LLM_LAYER", "true")

    with patch("NLP_Engine.llm.orchestrator.LLMOrchestrator", return_value=mock_orch):
        qs = generate_interview_questions(
            jd_text="Contact john@acme.com for FastAPI backend role",
            candidate_decision={"competency_evaluations": [{"name": "FastAPI", "match_level": "strong", "evidence_quote": "Built APIs"}]},
            num_questions=3,
        )
    assert len(qs) == 3
    sent_prompt = mock_orch.execute_structured.call_args.kwargs["prompt"]
    assert "john@acme.com" not in sent_prompt


def test_candidate_evaluator_handles_long_raw_text_without_oserror(monkeypatch):
    from pathlib import Path
    from unittest.mock import MagicMock
    from NLP_Engine.evaluation.candidate_evaluator import _resolve_existing_file, evaluate_candidate
    from NLP_Engine.jd.jd_profile import build_deterministic_profile

    monkeypatch.setenv("USE_LLM_LAYER", "true")
    long_resume = "Jane Doe\nBackend Engineer Python FastAPI PostgreSQL Redis\n" * 40
    assert len(long_resume) > 1000
    assert _resolve_existing_file(long_resume) is None

    orig_exists = Path.exists

    def fake_exists(self):
        if len(str(self)) > 200:
            raise OSError(36, "File name too long")
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    assert _resolve_existing_file("x" * 250) is None

    mock_orch = MagicMock()
    mock_orch.execute_structured.side_effect = RuntimeError("mock_stop")

    jd_prof = build_deterministic_profile("Hiring Python FastAPI Backend Engineer")
    res = evaluate_candidate(long_resume, [], jd_prof, orchestrator=mock_orch)
    assert res.engine_mode == "legacy"
