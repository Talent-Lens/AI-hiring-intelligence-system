from unittest.mock import patch

import numpy as np

from CV_Engine.interview_evaluator import calculate_multifactor_verdict
from CV_Engine.main import analyze_camera, detect_phone_with_evidence
from NLP_Engine.decision.competency_classifier import (
    EvidenceClassification,
    derive_skill_buckets,
)
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.matcher import match_resume_to_job
from NLP_Engine.skill_similarity import find_semantic_skill_matches


def test_natural_sideways_gaze_not_flagged_as_cheating():
    """Natural sideways thinking/reading glances should remain VERIFIED, not cheating."""
    frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(8)]

    class SidewaysDetector:
        def detect_faces(self, frame):
            # Face centered at (100, 60, 100, 100)
            return [(100, 60, 100, 100)], frame[:, :, 0]

        def detect_eyes(self, _face_gray):
            # Midpoint shifted ~26px left of center (50): inside natural_tol (~28px)
            return [(12, 28, 18, 16), (22, 28, 18, 16)]

    with patch("CV_Engine.main.FaceDetector", return_value=SidewaysDetector()), patch(
        "CV_Engine.main.detect_phone_with_evidence", return_value=(False, None)
    ):
        res = analyze_camera(video_source=frames)

    assert res["integrity_status"] == "VERIFIED"
    assert res["proctoring_flags"] == ["Clean session"]
    assert res["proctoring_evidence"] == []
    assert res["head_posture_score"] >= 85.0
    assert res["confidence_score"] > 0.0


def test_missed_eyes_do_not_trigger_false_downward_gaze():
    """If a face is detected but glasses/blinking hide eyes, downward_gaze_pct must stay 0."""
    frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(6)]

    class GlassesNoEyeDetector:
        def detect_faces(self, frame):
            return [(90, 50, 110, 110)], frame[:, :, 0]

        def detect_eyes(self, _face_gray):
            return []

    with patch("CV_Engine.main.FaceDetector", return_value=GlassesNoEyeDetector()), patch(
        "CV_Engine.main.detect_phone_with_evidence", return_value=(False, None)
    ):
        res = analyze_camera(video_source=frames)

    assert res["downward_gaze_pct"] == 0.0
    assert res["integrity_status"] == "VERIFIED"
    assert res["proctoring_flags"] == ["Clean session"]


def test_multi_face_and_tilted_phone_populate_verified_proctoring_evidence():
    """Both tilted dark-screen phones and multiple distinct faces produce verified reasons."""
    frame = np.full((360, 480, 3), 220, dtype=np.uint8)
    # Draw a dark matte smartphone rotated ~18 degrees away from border and outside any face box
    rect = ((360.0, 210.0), (54.0, 104.0), 18.0)
    import cv2

    box = np.intp(cv2.boxPoints(rect))
    cv2.fillPoly(frame, [box], (24, 24, 28))

    detected, ev = detect_phone_with_evidence(frame, faces=[(60, 60, 110, 110)])
    assert detected is True
    assert ev is not None
    assert ev["signature"] == "dark_device"

    frames = [frame.copy() for _ in range(6)]

    class DualFaceDetector:
        def detect_faces(self, frame):
            return [(50, 50, 95, 95), (210, 60, 90, 90)], frame[:, :, 0]

        def detect_eyes(self, _face_gray):
            return [(20, 25, 16, 14), (55, 25, 16, 14)]

    with patch("CV_Engine.main.FaceDetector", return_value=DualFaceDetector()):
        res = analyze_camera(video_source=frames)

    assert res["multi_face_detected"] is True
    assert res["phone_detected"] is True
    assert res["integrity_status"] == "FLAGGED"
    codes = {item["code"] for item in res["proctoring_evidence"]}
    assert "multi_face_detected" in codes
    assert "phone_detected" in codes
    for item in res["proctoring_evidence"]:
        assert item["verified_reason"]
        assert item["frames_observed"] >= 2

    verdict = calculate_multifactor_verdict(
        resume_nlp_score=0.80,
        spoken_answer_score=0.75,
        visual_confidence_score=res["confidence_score"],
        cv_metrics=res,
        is_written_mode=False,
    )
    assert verdict["integrity_status"] == "FLAGGED"
    assert len(verdict["proctoring_evidence"]) >= 2


def test_matcher_and_buckets_never_place_evidenced_skill_in_missing():
    """Skills proved or matched via aliases must never also appear in missing lists."""
    job_data = {
        "text": (
            "Software Engineer role requiring Python, PostgreSQL, REST APIs, and Docker. "
            "Must have hands-on API experience."
        ),
        "skill_weights": {"python": 3, "postgresql": 3, "rest api": 2, "docker": 2},
        "role_level": "mid",
    }
    resume_data = {
        "text": (
            "Experience\n"
            "Software Developer (2022 - 2025)\n"
            "Built Python services with Postgres database and RESTful backend APIs.\n"
        ),
        "skills": ["python", "postgres", "rest"],
        "total_experience": 3.0,
        "experience_source": "calculated",
    }

    fast_res = match_resume_to_job(job_data, resume_data, fast_mode=True)
    full_res = match_resume_to_job(job_data, resume_data, fast_mode=False)

    assert fast_res["final_score"] == full_res["final_score"]
    assert fast_res["matched_required"] == full_res["matched_required"]
    assert fast_res["missing_required"] == full_res["missing_required"]
    assert fast_res["missing_skills"] == full_res["missing_skills"]

    evidenced = {s.lower() for s in fast_res["skill_evidence"].keys()} | {
        s.lower() for s in fast_res["matched_required"]
    }
    assert evidenced.isdisjoint({s.lower() for s in fast_res["missing_required"]})
    assert evidenced.isdisjoint({s.lower() for s in fast_res["missing_skills"]})

    # Verify derive_skill_buckets enforces canonical alias disjointness too
    canonical_items = [
        {
            "name": "postgres",
            "importance": "must",
            "classification": EvidenceClassification.DIRECT_PROVEN.value,
            "evidence_quote": "Built Python services with Postgres database",
            "source": "stated",
        },
        {
            "name": "postgresql",
            "importance": "must",
            "classification": EvidenceClassification.NOT_EVIDENCED.value,
            "evidence_quote": "",
            "source": "stated",
        },
    ]
    buckets = derive_skill_buckets(canonical_items)
    assert "postgres" in [k.lower() for k in buckets["demonstrated_skills"].keys()]
    assert "postgresql" not in [m.lower() for m in buckets["missing_required"]]


def test_build_decision_emits_grounded_score_explanation():
    """Recruiter-facing CandidateDecision must explain the exact arithmetic score."""
    jd_profile = {
        "title": "Backend Engineer",
        "seniority": "mid",
        "jd_sufficiency_score": 85.0,
        "eligibility_constraints": [],
    }
    merged = [
        {"name": "python", "importance": "must", "source": "stated"},
        {"name": "fastapi", "importance": "must", "source": "stated"},
        {"name": "docker", "importance": "should", "source": "stated"},
    ]
    resume_facts = ResumeFacts(
        total_experience=2.0,
        tenure_source="calculated",
        raw_text="Built FastAPI services in Python (2022 - 2024).",
    )
    legacy_res = {
        "skill_coverage": 0.75,
        "semantic_score": 0.68,
        "final_score": 0.72,
        "total_experience": 2.0,
        "demonstrated_skills": {"python": "Built FastAPI services", "fastapi": "Built FastAPI services"},
        "mentioned_only_skills": {},
        "missing_required": ["docker"],
    }
    decision = build_decision(
        jd_profile=jd_profile,
        merged_competencies=merged,
        candidate_evaluation=None,
        resume_facts=resume_facts,
        legacy_result=legacy_res,
        engine_mode="legacy",
    )
    assert decision.score_explanation
    assert f"{decision.fit_score:.1f}/100" in decision.score_explanation or f"{int(round(decision.fit_score))}/100" in decision.score_explanation
    assert "Coverage" in decision.score_explanation


def test_semantic_skill_matches_batched_smoke():
    matches = find_semantic_skill_matches(["postgresql", "kubernetes"], ["postgres", "docker"])
    assert isinstance(matches, dict)


def test_webm_negative_frame_count_still_samples_full_video_and_detects_late_multiface(tmp_path):
    """Simulates OpenCV .webm negative CAP_PROP_FRAME_COUNT where 2nd person appears after frame 24."""
    from CV_Engine.main import _iter_video_frames

    dummy_file = tmp_path / "late_multiface.webm"
    dummy_file.write_bytes(b"webm")

    total = 120
    # Tag frame index in pixel[0, 0, 0] so we verify uniform coverage from start to end
    seq = []
    for i in range(total):
        fr = np.zeros((120, 160, 3), dtype=np.uint8)
        fr[0, 0, 0] = i
        seq.append(fr)

    class FakeWebmCapture:
        def __init__(self, _path):
            self.idx = 0

        def isOpened(self):
            return True

        def get(self, _prop):
            # INT64_MIN sentinel commonly returned by OpenCV for MediaRecorder .webm streams
            return -9.223372036854776e18

        def grab(self):
            if self.idx >= len(seq):
                return False
            self.idx += 1
            return True

        def read(self):
            if self.idx >= len(seq):
                return False, None
            fr = seq[self.idx]
            self.idx += 1
            return True, fr

        def release(self):
            pass

    with patch("CV_Engine.main.cv2.VideoCapture", side_effect=FakeWebmCapture):
        sampled = list(_iter_video_frames(str(dummy_file), max_samples=24))

    assert len(sampled) == 24
    indices = [int(fr[0, 0, 0]) for fr in sampled]
    assert indices[0] == 0
    assert indices[-1] >= 115  # covers the end of the recording, not just the first 24 frames!
    assert any(idx >= 60 for idx in indices)


def test_backend_imports_lazily_without_blocking_on_heavy_models():
    """Importing Backend.main must not eagerly load SentenceTransformer or SpaCy before serving /health."""
    import subprocess
    import sys

    code = (
        "import os; os.environ['HV_SKIP_STARTUP_WARMUP']='1'; "
        "import Backend.main, NLP_Engine.model_singleton as ms; "
        "assert ms._model is None and ms._spacy_nlp is None, (ms._model, ms._spacy_nlp); "
        "from fastapi.testclient import TestClient; "
        "c = TestClient(Backend.main.app); "
        "assert c.get('/health').json() == {'status': 'ok'}"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
