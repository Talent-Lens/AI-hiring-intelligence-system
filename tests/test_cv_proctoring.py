"""Tests for CV Engine anti-cheating proctoring: multi-face, explicit phone on screen, tab switching, and verdict flagging."""
import cv2
import numpy as np
import pytest

from CV_Engine.main import analyze_camera, detect_phone_in_frame
from CV_Engine.interview_evaluator import calculate_multifactor_verdict


def _make_clean_frame():
    """Creates a neutral 640x480 BGR frame with no phone or multiple faces."""
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    # Soft gradient background
    frame[:, :] = (115, 120, 125)
    return frame


def _draw_phone_on_frame(frame, lit=True):
    """Draws a realistic smartphone (portrait 9:18 bezel + screen) onto a copy of frame."""
    img = frame.copy()
    # Phone outer body: 90x180 (aspect 0.50, area = 16200 / 307200 = 5.3% of frame)
    x1, y1, x2, y2 = 460, 180, 550, 360
    if lit:
        # Dark outer bezel + bright lit screen inside
        cv2.rectangle(img, (x1, y1), (x2, y2), (25, 25, 28), -1)
        cv2.rectangle(img, (x1 + 5, y1 + 10), (x2 - 5, y2 - 10), (235, 240, 245), -1)
        # Simulated text lines on phone screen
        for row in range(y1 + 25, y2 - 25, 16):
            cv2.line(img, (x1 + 12, row), (x2 - 16, row), (90, 95, 105), 2)
    else:
        # Dark off-screen phone slab
        cv2.rectangle(img, (x1, y1), (x2, y2), (28, 30, 34), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 185), 2)
    return img


def test_explicit_phone_detection_lit_and_dark():
    clean = _make_clean_frame()
    assert detect_phone_in_frame(clean) is False

    lit_phone = _draw_phone_on_frame(clean, lit=True)
    assert detect_phone_in_frame(lit_phone) is True

    dark_phone = _draw_phone_on_frame(clean, lit=False)
    assert detect_phone_in_frame(dark_phone) is True


def test_analyze_camera_flags_phone_on_screen():
    clean = _make_clean_frame()
    frames = [_draw_phone_on_frame(clean, lit=True) for _ in range(4)]
    res = analyze_camera(video_source=frames)
    assert res["phone_detected"] is True
    assert res["integrity_status"] == "FLAGGED"
    assert any("Mobile phone" in f for f in res["proctoring_flags"])


def test_analyze_camera_flags_multiple_faces(monkeypatch):
    """Verifies multi-face detection triggers FLAGGED integrity status."""
    from CV_Engine.detection.face_detector import FaceDetector

    def fake_detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Simulate two distinct faces in frame
        faces = np.array([[100, 100, 110, 110], [360, 110, 105, 105]])
        return faces, gray

    def fake_detect_eyes(self, gray_face_region):
        return np.array([[22, 30, 20, 16], [62, 30, 20, 16]])

    monkeypatch.setattr(FaceDetector, "detect_faces", fake_detect_faces)
    monkeypatch.setattr(FaceDetector, "detect_eyes", fake_detect_eyes)

    frames = [_make_clean_frame() for _ in range(4)]
    res = analyze_camera(video_source=frames)
    assert res["multi_face_detected"] is True
    assert res["integrity_status"] == "FLAGGED"
    assert any("Multiple faces detected" in f for f in res["proctoring_flags"])


def test_verdict_flags_tab_switches_and_cheating():
    cv_flagged = {
        "integrity_status": "FLAGGED",
        "multi_face_detected": True,
        "phone_detected": True,
        "tab_switches": 3,
        "camera_drops": 0,
        "proctoring_flags": [
            "Multiple faces detected (possible assistance)",
            "Mobile phone / secondary device detected on screen",
            "Tab switch / window blur detected (3x)",
        ],
    }
    verdict = calculate_multifactor_verdict(
        resume_nlp_score=0.90,
        spoken_answer_score=0.88,
        visual_confidence_score=85.0,
        cv_metrics=cv_flagged,
    )
    assert verdict["integrity_flagged"] is True
    assert verdict["integrity_status"] == "FLAGGED"
    assert verdict["needs_human_review"] is True
    assert verdict["verdict"] == "FLAGGED - HUMAN REVIEW REQUIRED"
    assert "INTEGRITY ALERT" in verdict["recommendation"]

    # Tab switch alone (>=2) should also flag even if CV was otherwise clean
    verdict_tabs = calculate_multifactor_verdict(
        resume_nlp_score=0.85,
        spoken_answer_score=0.85,
        visual_confidence_score=85.0,
        cv_metrics={
            "integrity_status": "REVIEW_RECOMMENDED",
            "tab_switches": 2,
            "proctoring_flags": ["Tab switch / window blur detected (2x)"],
        },
    )
    assert verdict_tabs["integrity_flagged"] is True
    assert verdict_tabs["needs_human_review"] is True


def test_honest_candidate_slight_leftward_gaze_not_flagged(monkeypatch):
    """Negative control: honest candidate reading prompt slightly leftward must stay VERIFIED."""
    from CV_Engine.detection.face_detector import FaceDetector

    def fake_detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Single face centered at x=220..360 (w=140)
        faces = np.array([[220, 140, 140, 140]])
        return faces, gray

    def fake_detect_eyes(self, gray_face_region):
        # Eyes shifted ~18px left of face center (reading prompt on left column)
        # Center of face w=140 is 70; eye_mid_x = (32 + 72)//2 = 52 (diff = -18, within +/-25 tolerance)
        return np.array([[22, 42, 20, 16], [62, 42, 20, 16]])

    monkeypatch.setattr(FaceDetector, "detect_faces", fake_detect_faces)
    monkeypatch.setattr(FaceDetector, "detect_eyes", fake_detect_eyes)

    # Frame with a subtle window/wall border at the outer edge (must NOT trigger phone detection)
    frame = _make_clean_frame()
    cv2.rectangle(frame, (0, 0), (140, 260), (220, 220, 220), 2)
    frames = [frame.copy() for _ in range(6)]

    res = analyze_camera(video_source=frames)
    assert res["multi_face_detected"] is False
    assert res["phone_detected"] is False
    assert res["integrity_status"] == "VERIFIED"
    assert res["proctoring_flags"] == ["Clean session"]

