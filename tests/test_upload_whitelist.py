import os
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch

from NLP_Engine.utils import extract_text_from_file, UnsupportedFileType
from NLP_Engine.matcher import compute_semantic_score, match_resume_to_job
from main import process_resumes


def test_wav_bytes_rejected(tmp_path):
    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00")
    with pytest.raises(UnsupportedFileType, match="Unsupported file type"):
        extract_text_from_file(str(wav_file))


def test_webm_bytes_rejected(tmp_path):
    webm_file = tmp_path / "sample.webm"
    webm_file.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01")
    with pytest.raises(UnsupportedFileType, match="Unsupported file type"):
        extract_text_from_file(str(webm_file))


def test_pdf_renamed_to_txt_rejected(tmp_path):
    fake_txt = tmp_path / "resume.txt"
    fake_txt.write_bytes(b"%PDF-1.4\n%binary header bytes\nfake content")
    with pytest.raises(UnsupportedFileType, match="PDF binary signature"):
        extract_text_from_file(str(fake_txt))


def test_docx_renamed_to_pdf_rejected(tmp_path):
    fake_pdf = tmp_path / "resume.pdf"
    fake_pdf.write_bytes(b"PK\x03\x04\x14\x00\x00\x00zip content")
    with pytest.raises(UnsupportedFileType, match="lacks PDF magic bytes"):
        extract_text_from_file(str(fake_pdf))


def test_high_non_printable_ratio_rejected(tmp_path):
    unparseable = tmp_path / "binary_garbage.txt"
    # Create text with heavy share of non-printable bytes
    content = "Hello world " + "".join(chr(i) for i in range(1, 9)) * 50
    unparseable.write_text(content, encoding="utf-8")
    with pytest.raises(UnsupportedFileType, match="non-printable character ratio"):
        extract_text_from_file(str(unparseable))


def test_semantic_score_clamped_mocked_negative_cosine():
    with patch("NLP_Engine.matcher.cosine_similarity", return_value=[[-0.2]]):
        score = compute_semantic_score("Python backend engineer", "Experience with Django")
        assert score == 0.0

    # Also test match_resume_to_job clamping
    job_data = {
        "text": "Senior Python Backend Developer with FastAPI and PostgreSQL",
        "required_skills": ["python", "fastapi", "postgresql"],
        "mandatory_skills": ["python"],
        "skill_weights": {"python": 3, "fastapi": 2, "postgresql": 2},
        "role_level": "senior"
    }
    resume_data = {
        "text": "Completely unrelated text with zero overlap",
        "skills": [],
        "skill_evidence": {},
        "total_experience": 0.0
    }
    with patch("NLP_Engine.matcher.compute_semantic_score", return_value=0.0):
        res = match_resume_to_job(job_data, resume_data)
        assert 0.0 <= res["semantic_score"] <= 1.0
        assert res["semantic_score"] == 0.0
        assert 0.0 <= res["base_score"] <= 1.0
        assert 0.0 <= res["final_score"] <= 1.0


def test_process_resumes_unsupported_file_records_parse_failure(tmp_path):
    wav_path = tmp_path / "interview_audio.wav"
    wav_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

    results, pool = process_resumes(
        job_text="Backend Engineer with Python and PostgreSQL",
        resume_files=[str(wav_path)],
        use_llm=False,
        return_pool=True
    )
    assert len(results) == 0
    assert pool["parse_failure_count"] >= 1
    assert any("interview_audio.wav" in str(pf) for pf in pool.get("parse_failures", []))
