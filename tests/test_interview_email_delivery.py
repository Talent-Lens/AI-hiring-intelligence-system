import logging
import socket
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from Backend.email_sender import (
    build_invite_email_html,
    build_invite_email_text,
    mask_email,
    send_interview_invite_email,
    send_transactional_email,
)
try:
    from NLP_Engine.jobs.job_store import JobStore
except ModuleNotFoundError:
    import importlib.util
    import sys
    import types

    # Local dev env without boto3: load db_models and job_store without triggering JobService -> Backend.storage
    pkg = types.ModuleType("NLP_Engine.jobs")
    pkg.__path__ = [str(Path(__file__).resolve().parent.parent / "NLP_Engine" / "jobs")]
    sys.modules.setdefault("NLP_Engine.jobs", pkg)
    spec_m = importlib.util.spec_from_file_location(
        "NLP_Engine.jobs.db_models",
        Path(__file__).resolve().parent.parent / "NLP_Engine" / "jobs" / "db_models.py",
    )
    mod_m = importlib.util.module_from_spec(spec_m)
    sys.modules["NLP_Engine.jobs.db_models"] = mod_m
    spec_m.loader.exec_module(mod_m)
    spec_s = importlib.util.spec_from_file_location(
        "NLP_Engine.jobs.job_store",
        Path(__file__).resolve().parent.parent / "NLP_Engine" / "jobs" / "job_store.py",
    )
    mod_s = importlib.util.module_from_spec(spec_s)
    sys.modules["NLP_Engine.jobs.job_store"] = mod_s
    spec_s.loader.exec_module(mod_s)
    JobStore = mod_s.JobStore


def test_repro_smtp_blocked_logs_masked_recipient_and_error(monkeypatch, caplog):
    """Reproduces production failure: only SMTP_* configured on a host blocking port 587."""
    for var in ("MAIL_WEBHOOK_URL", "RESEND_API_KEY", "BREVO_API_KEY", "SENDGRID_API_KEY", "EMAIL_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "recruiter@hirevision.example")
    monkeypatch.setenv("SMTP_PASS", "super-secret-app-password")
    monkeypatch.setenv("EMAIL_FROM", "HireVision <recruiter@hirevision.example>")

    def blocked_smtp(*args, **kwargs):
        raise OSError(101, "Network is unreachable")

    monkeypatch.setattr("Backend.email_sender.smtplib.SMTP", blocked_smtp)
    monkeypatch.setattr("Backend.email_sender.time.sleep", lambda *_a, **_kw: None)

    with caplog.at_level(logging.WARNING, logger="hirevision.email"):
        res = send_interview_invite_email(
            to_email="candidate.alice@example.com",
            subject="Interview Invitation: Backend Engineer",
            body_text="Invite link",
            interview_id="tok_1234567890",
        )

    assert res["sent"] is False
    assert res["provider"] == "smtp"
    assert "Network is unreachable" in (res["error"] or "")
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "tok_1234" in log_text
    assert "ca***@example.com" in log_text
    assert "candidate.alice@example.com" not in log_text
    assert "super-secret-app-password" not in log_text


def test_transient_http_503_retries_with_backoff(monkeypatch):
    """Transient 503/timeout from provider should retry with backoff and succeed."""
    for var in ("MAIL_WEBHOOK_URL", "BREVO_API_KEY", "SENDGRID_API_KEY", "SMTP_HOST", "SMTP_USER", "SMTP_PASS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RESEND_API_KEY", "re_test_123")
    monkeypatch.setenv("EMAIL_FROM", "noreply@hirevision.example")

    calls = {"n": 0}
    sleeps = []

    class Resp:
        def __init__(self, code, text):
            self.status_code = code
            self.text = text

    def flaky_post(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            return Resp(503, "Service Unavailable")
        return Resp(201, '{"id": "email_123"}')

    monkeypatch.setattr("Backend.email_sender.httpx.post", flaky_post)
    monkeypatch.setattr("Backend.email_sender.time.sleep", lambda s: sleeps.append(s))

    res = send_transactional_email(
        to_email="bob@example.com",
        subject="Interview Invitation",
        body_text="Hello Bob",
        interview_id="tok_retry_1",
    )
    assert res["sent"] is True
    assert res["provider"] == "resend"
    assert calls["n"] == 3
    assert len(sleeps) == 2


def test_empty_email_from_falls_back_to_smtp_user(monkeypatch):
    """If EMAIL_FROM is set to empty string, fallback to SMTP_USER instead of ''."""
    for var in ("MAIL_WEBHOOK_URL", "RESEND_API_KEY", "BREVO_API_KEY", "SENDGRID_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("EMAIL_FROM", "   ")
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "sender@hirevision.example")
    monkeypatch.setenv("SMTP_PASS", "app-pass")

    captured = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout=15):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            pass

        def login(self, user, pw):
            pass

        def send_message(self, msg):
            captured["from"] = msg["From"]

    monkeypatch.setattr("Backend.email_sender.smtplib.SMTP", FakeSMTP)
    res = send_transactional_email(to_email="cand@example.com", subject="Test", body_text="Body")
    assert res["sent"] is True
    assert captured["from"] == "sender@hirevision.example"


def test_interview_record_persists_email_status_and_lists_unsent(tmp_path: Path):
    store = JobStore(db_path=tmp_path / "email_status.db")
    store.create_interview(
        token="tok_failed_1",
        job_id="job_1",
        candidate_id="cand_1",
        candidate_name="Alice",
        candidate_email="alice@example.com",
        role_title="Backend Engineer",
        jd_text="Python FastAPI",
        questions=["Q1?"],
        deadline_iso="2026-12-12 12:00",
    )
    store.update_interview_email_status(
        token="tok_failed_1",
        email_status="failed",
        email_provider="smtp",
        email_error="[Errno 101] Network is unreachable",
    )

    store.create_interview(
        token="tok_sent_1",
        job_id="job_1",
        candidate_id="cand_2",
        candidate_name="Bob",
        candidate_email="bob@example.com",
        role_title="Backend Engineer",
        jd_text="Python FastAPI",
        questions=["Q1?"],
        deadline_iso="2026-12-12 12:00",
    )
    store.update_interview_email_status(
        token="tok_sent_1",
        email_status="sent",
        email_provider="resend",
        email_error=None,
    )

    failed_rec = store.get_interview_by_token("tok_failed_1")
    assert failed_rec["email_status"] == "failed"
    assert failed_rec["email_provider"] == "smtp"
    assert "Network is unreachable" in failed_rec["email_error"]
    assert failed_rec["email_sent_at"] is None

    sent_rec = store.get_interview_by_token("tok_sent_1")
    assert sent_rec["email_status"] == "sent"
    assert sent_rec["email_sent_at"] is not None

    unsent = store.list_unsent_interviews()
    tokens = [u["token"] for u in unsent]
    assert "tok_failed_1" in tokens
    assert "tok_sent_1" not in tokens


def test_local_smtp_sandbox_delivery(monkeypatch):
    """End-to-end delivery against an in-process local SMTP sandbox server."""
    received = {"data": b""}
    ready = threading.Event()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def handle_smtp():
        ready.set()
        conn, _ = srv.accept()
        with conn:
            conn.sendall(b"220 sandbox.local ESMTP\r\n")
            in_data = False
            buf = b""
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                if in_data:
                    if b"\r\n.\r\n" in buf:
                        received["data"] = buf.split(b"\r\n.\r\n", 1)[0]
                        conn.sendall(b"250 2.0.0 OK queued\r\n")
                        in_data = False
                        buf = b""
                    continue
                while b"\r\n" in buf:
                    line, buf = buf.split(b"\r\n", 1)
                    cmd = line.decode("utf-8", errors="replace").upper()
                    if cmd.startswith("EHLO") or cmd.startswith("HELO"):
                        conn.sendall(b"250-sandbox.local\r\n250 AUTH PLAIN\r\n")
                    elif cmd.startswith("AUTH"):
                        conn.sendall(b"235 2.7.0 Authentication successful\r\n")
                    elif cmd.startswith("MAIL FROM") or cmd.startswith("RCPT TO"):
                        conn.sendall(b"250 2.1.0 OK\r\n")
                    elif cmd == "DATA":
                        conn.sendall(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                        in_data = True
                        break
                    elif cmd == "QUIT":
                        conn.sendall(b"221 Bye\r\n")
                        return
        srv.close()

    t = threading.Thread(target=handle_smtp, daemon=True)
    t.start()
    ready.wait(timeout=2)

    for var in ("MAIL_WEBHOOK_URL", "RESEND_API_KEY", "BREVO_API_KEY", "SENDGRID_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("EMAIL_PROVIDER", "smtp")
    monkeypatch.setenv("SMTP_HOST", "127.0.0.1")
    monkeypatch.setenv("SMTP_PORT", str(port))
    monkeypatch.setenv("SMTP_USER", "sandbox@hirevision.local")
    monkeypatch.setenv("SMTP_PASS", "sandbox-pass")
    monkeypatch.setenv("EMAIL_FROM", "HireVision <sandbox@hirevision.local>")
    monkeypatch.setenv("SMTP_USE_TLS", "false")

    body_text = build_invite_email_text("Alice", "Backend Engineer", "https://app.test/?interview=tok_abc", "2026-12-12 12:00", 4)
    body_html = build_invite_email_html("Alice", "Backend Engineer", "https://app.test/?interview=tok_abc", "2026-12-12 12:00", 4)
    res = send_interview_invite_email(
        to_email="alice@sandbox.test",
        subject="Interview Invitation: Backend Engineer",
        body_text=body_text,
        html_body=body_html,
        interview_id="tok_abc",
    )
    t.join(timeout=3)

    assert res == {"sent": True, "provider": "smtp", "error": None}
    raw_msg = received["data"].decode("utf-8", errors="replace")
    assert "To: alice@sandbox.test" in raw_msg
    assert "Subject: Interview Invitation: Backend Engineer" in raw_msg
    assert "https://app.test/?interview=tok_abc" in raw_msg


def test_recover_missed_invites_dry_run_and_apply(tmp_path: Path, monkeypatch):
    from scripts.resend_missed_invites import recover_missed_invites

    store = JobStore(db_path=tmp_path / "recover.db")
    store.create_interview(
        token="tok_miss_1",
        job_id="job_1",
        candidate_id="c1",
        candidate_name="Alice",
        candidate_email="alice@example.com",
        role_title="SDE",
        jd_text="Python",
        questions=["Q1?"],
        deadline_iso="2026-12-12 12:00",
    )
    store.create_interview(
        token="tok_no_email",
        job_id="job_1",
        candidate_id="c2",
        candidate_name="NoEmail",
        candidate_email=None,
        role_title="SDE",
        jd_text="Python",
        questions=["Q1?"],
        deadline_iso="2026-12-12 12:00",
    )

    sent_calls = []

    def fake_send(**kwargs):
        sent_calls.append(kwargs)
        return {"sent": True, "provider": "resend", "error": None}

    monkeypatch.setattr("scripts.resend_missed_invites.send_interview_invite_email", fake_send)

    dry = recover_missed_invites(store, base_url="https://app.test", apply=False)
    assert dry["dry_run"] is True
    assert dry["total_unsent"] == 2
    assert dry["eligible"] == 1
    assert dry["skipped_no_email"] == 1
    assert dry["resent"] == 0
    assert len(sent_calls) == 0

    applied = recover_missed_invites(store, base_url="https://app.test", apply=True)
    assert applied["dry_run"] is False
    assert applied["resent"] == 1
    assert applied["failed"] == 0
    assert len(sent_calls) == 1
    assert "https://app.test/?interview=tok_miss_1" in sent_calls[0]["body_text"]

    updated = store.get_interview_by_token("tok_miss_1")
    assert updated["email_status"] == "sent"
    assert updated["email_provider"] == "resend"

