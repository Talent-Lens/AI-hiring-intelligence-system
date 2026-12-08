import io
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from Backend.main import app
from NLP_Engine.jobs.job_store import JobStore
from NLP_Engine.jobs.job_service import JobService
from CV_Engine.interview_evaluator import calculate_multifactor_verdict
from main import process_resumes

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
JD_PATH = FIXTURES_DIR / "jds" / "backend_engineer.txt"
RESUME_PATH = FIXTURES_DIR / "resumes" / "synthetic_strong_backend.txt"


@pytest.fixture
def client(tmp_path):
    test_db = tmp_path / "test_jobs.db"
    store = JobStore(db_path=test_db)
    service = JobService(store=store)

    with patch("Backend.main.job_service", service):
        c = TestClient(app)
        yield c


@pytest.fixture
def auth_headers(client):
    res = client.post(
        "/auth/signup",
        json={
            "name": "Test Recruiter",
            "email": "recruiter@hirevision.test",
            "company": "HireVision",
            "password": "password123",
        },
    )
    assert res.status_code == 200
    token = res.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_job_lifecycle_and_results(client, auth_headers):
    jd_content = JD_PATH.read_text(encoding="utf-8")
    resume_bytes = RESUME_PATH.read_bytes()

    files = [("files", ("synthetic_strong_backend.txt", io.BytesIO(resume_bytes), "text/plain"))]
    data = {"job_text": jd_content, "blind_mode": "false"}

    response = client.post("/screen-jobs", data=data, files=files, headers=auth_headers)
    assert response.status_code == 200
    res_json = response.json()
    assert "job_id" in res_json
    job_id = res_json["job_id"]
    assert res_json["status"] == "queued"

    status_resp = client.get(f"/screen-jobs/{job_id}", headers=auth_headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["job_id"] == job_id

    cancel_resp = client.post(f"/screen-jobs/{job_id}/cancel", headers=auth_headers)
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "cancelled"


def test_criteria_rerank_without_llm_calls(tmp_path):
    test_db = tmp_path / "test_rerank.db"
    store = JobStore(db_path=test_db)
    service = JobService(store=store)

    job_id = "test_job_rerank"
    store.create_job(
        job_id=job_id,
        title="Backend Engineer",
        jd_text="Backend Software Engineer with Python",
        hiring_brief=None,
        total_resumes=1,
        criteria=[{"name": "Python", "importance": "must", "weight": 1.0}],
    )

    store.add_candidate(
        job_id=job_id,
        candidate_id="cand_001",
        filename="resume.txt",
        resume_hash="hash123",
        raw_text="Experienced Python backend developer",
        status="completed",
    )

    mock_result = {
        "candidate_id": "cand_001",
        "filename": "resume.txt",
        "final_score": 0.85,
        "fit_score": 85.0,
        "tenure_years": 4.0,
        "decision": {
            "fit_score": 85.0,
            "recommendation": "advance",
            "score_components": {"coverage": 0.9, "depth_quality": 0.8, "level_fit": 0.85, "legacy_signal": 0.75},
        },
    }
    store.update_candidate_result(job_id, "cand_001", status="completed", result=mock_result)

    mock_eval = MagicMock()
    with patch("NLP_Engine.jobs.job_service.evaluate_candidate", mock_eval):
        res = service.reevaluate_criteria(job_id, [{"name": "Python", "importance": "nice", "weight": 0.5}])
        assert res["status"] == "success"
        assert mock_eval.call_count == 0


def test_blind_mode_leak_scan(client, auth_headers):
    jd_content = "Software Engineer"
    resume_text = "John Doe\nEmail: john.doe@example.com\nPhone: +1-555-123-4567\nExperience: Python Developer at Google"

    files = [("files", ("John_Doe_Resume.txt", io.BytesIO(resume_text.encode("utf-8")), "text/plain"))]
    data = {"job_text": jd_content, "blind_mode": "true"}

    response = client.post("/screen-jobs", data=data, files=files, headers=auth_headers)
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    res_resp = client.get(f"/screen-jobs/{job_id}/results?blind_mode=true", headers=auth_headers)
    assert res_resp.status_code == 200
    res_json_str = json.dumps(res_resp.json())

    assert "John Doe" not in res_json_str
    assert "John_Doe_Resume" not in res_json_str


def test_recruiter_action_and_csv_export(client, auth_headers):
    jd_content = "Software Engineer"
    resume_text = "Python engineer with FastAPI"

    files = [("files", ("cand_resume.txt", io.BytesIO(resume_text.encode("utf-8")), "text/plain"))]
    data = {"job_text": jd_content}

    response = client.post("/screen-jobs", data=data, files=files, headers=auth_headers)
    job_id = response.json()["job_id"]

    act_resp = client.post(
        f"/screen-jobs/{job_id}/actions",
        json={
            "candidate_id": "cand_001",
            "action": "shortlist",
            "reason_tag": "strong_technical_evidence",
            "notes": "Verified backend depth.",
        },
        headers=auth_headers,
    )
    assert act_resp.status_code == 200
    assert act_resp.json()["status"] == "success"

    export_resp = client.get(f"/screen-jobs/{job_id}/export", headers=auth_headers)
    assert export_resp.status_code == 200
    assert "text/csv" in export_resp.headers["content-type"]
    assert "rank,candidate_id,display_name,tier" in export_resp.text


def test_cv_handoff_overrides_addendum_b5():
    v_inelig = calculate_multifactor_verdict(
        resume_nlp_score=0.95,
        spoken_answer_score=0.90,
        visual_confidence_score=90.0,
        nlp_tier="not_eligible",
    )
    assert v_inelig["verdict"] == "NOT ELIGIBLE - REJECT"
    assert v_inelig["verdict_badge"] == "not_eligible"
    assert "failed mandatory job eligibility" in v_inelig["recommendation"]

    v_low_conf = calculate_multifactor_verdict(
        resume_nlp_score=0.80,
        spoken_answer_score=0.80,
        visual_confidence_score=80.0,
        nlp_tier="advance",
        nlp_confidence_label="low",
    )
    assert v_low_conf["needs_human_review"] is True
    assert "NEEDS HUMAN REVIEW" in v_low_conf["recommendation"]

    v_legacy = calculate_multifactor_verdict(
        resume_nlp_score=0.80,
        spoken_answer_score=0.80,
        visual_confidence_score=80.0,
        score_source="legacy",
    )
    assert v_legacy["needs_human_review"] is True
    assert "rule-based legacy scoring fallback" in v_legacy["recommendation"]

    v_compat = calculate_multifactor_verdict(
        resume_nlp_score=0.80,
        spoken_answer_score=0.80,
        visual_confidence_score=80.0,
    )
    assert v_compat["needs_human_review"] is False
    assert v_compat["verdict"] == "STRONG HIRE"


def test_final_score_policy_auto_and_mixed_pool(tmp_path):
    jd_text = JD_PATH.read_text(encoding="utf-8")

    results = process_resumes(jd_text, [str(RESUME_PATH)], use_llm=False)
    assert len(results) == 1
    cand = results[0]
    assert "fit_score" in cand
    assert "legacy_final_score" in cand
    assert cand["score_source"] == "legacy"
    assert cand["final_score"] == cand["legacy_final_score"]
