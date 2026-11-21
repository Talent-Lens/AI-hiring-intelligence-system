# tests/test_phase4_7_layout_and_precision.py
import os
import pytest
import fitz
from datetime import datetime
from pathlib import Path

from NLP_Engine.utils import extract_text_from_file, extract_text_from_pdf
from NLP_Engine.experience_extractor import calculate_total_experience, split_resume_into_sections
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.sufficiency import compute_jd_sufficiency
from NLP_Engine.job_parser import build_job_data


def test_synthetic_two_column_pdf_layout_extraction(tmp_path):
    """
    A synthetic two-column PDF must be detected as multi_column layout
    and read top-to-bottom, left column first, before concatenating right column.
    """
    pdf_path = tmp_path / "synthetic_two_col.pdf"
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)

    # Left Column: x0=50, x1=200
    page.insert_text(fitz.Point(50, 50), "ATTICUS HAWTHORN\nContact: atticus@example.com", fontsize=11)
    page.insert_text(fitz.Point(50, 150), "EDUCATION\nBachelor of Science in CS\n2013 - 2017", fontsize=11)
    page.insert_text(fitz.Point(50, 300), "SKILLS\nPython, PyTorch, Docker", fontsize=11)

    # Right Column: x0=260, x1=550
    page.insert_text(fitz.Point(260, 50), "WORK EXPERIENCE", fontsize=12)
    page.insert_text(fitz.Point(260, 80), "Machine Learning Architect - Hulu\n2019 - Present\nBuilt video recommendation models.", fontsize=11)
    page.insert_text(fitz.Point(260, 200), "Junior ML Engineer - ServiceNow\n2017 - 2019\nDeveloped chatbot NLP models.", fontsize=11)

    doc.save(str(pdf_path))
    doc.close()

    text, layout = extract_text_from_pdf(str(pdf_path), return_layout=True)
    assert layout == "multi_column"

    # Education must appear before Work Experience in the concatenated text
    edu_pos = text.find("EDUCATION")
    exp_pos = text.find("WORK EXPERIENCE")
    assert edu_pos != -1
    assert exp_pos != -1
    assert edu_pos < exp_pos, "Left column (EDUCATION) must precede right column (WORK EXPERIENCE)"

    # Section splitting must correctly place Hulu and ServiceNow under EXPERIENCE
    sections = split_resume_into_sections(text)
    assert "EXPERIENCE" in sections
    assert "2019 - Present" in sections["EXPERIENCE"]
    assert "2017 - 2019" in sections["EXPERIENCE"]


def test_single_column_pdf_layout_extraction():
    """Single-column resumes must be detected as single_column and produce unchanged text."""
    pdf_path = "tests/fixtures/resumes/synthetic_single_column.pdf"
    assert os.path.exists(pdf_path)
    text, layout = extract_text_from_pdf(pdf_path, return_layout=True)
    assert layout == "single_column"
    assert "Alex Morgan" in text


def test_year_only_date_precision_bounded_range(monkeypatch):
    """
    Year-only ranges like '2016 - 2017' must not assume Jan-Dec.
    Min duration ~2 mos (0.2 yr), Max ~24 mos (2.0 yr), Midpoint = 1.1 yr.
    """
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "WORK EXPERIENCE\n"
        "Machine Learning Intern - Illumina\n"
        "2016 - 2017\n"
        "Developed bioinformatics data pipelines."
    )
    res = calculate_total_experience(text)
    assert res["year_only_dates"] is True
    assert res["years_min"] == 0.2
    assert res["years_max"] == 2.0
    assert res["years"] == 1.1
    assert res["tenure_range_years"] == [0.2, 2.0]
    assert res["source"] == "calculated"


def test_year_only_date_precision_present_end(monkeypatch):
    """
    Year-only range with 'current/present' end uses the frozen reference date.
    '2019 - current' at reference 2026-11:
    Max = 95 mos (7.9 yr), Min = 84 mos (7.0 yr), Midpoint = 7.5 yr.
    """
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "WORK EXPERIENCE\n"
        "ML Architect - Hulu\n"
        "2019 - current\n"
    )
    res = calculate_total_experience(text)
    assert res["year_only_dates"] is True
    assert res["years_min"] == 7.0
    assert res["years_max"] == 7.9
    assert res["years"] == 7.5
    assert res["tenure_range_years"] == [7.0, 7.9]


def test_exact_month_dates_have_exact_tenure(monkeypatch):
    """Dates with explicit months must have year_only_dates = False and identical min/max."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "WORK EXPERIENCE\n"
        "Software Engineer - Tech Corp (Jan 2024 - Dec 2024)\n"
    )
    res = calculate_total_experience(text)
    assert res["year_only_dates"] is False
    assert res["years"] == 1.0
    assert res["years_min"] == 1.0
    assert res["years_max"] == 1.0
    assert res["tenure_range_years"] == [1.0, 1.0]


def test_backend_jd_sufficiency_reason_lists_all_competencies():
    """Sufficiency reason text must list all concrete tech stack matches without premature truncation."""
    with open("tests/fixtures/jds/backend_engineer.txt", "r", encoding="utf-8") as f:
        jd_text = f.read()

    job_data = build_job_data(jd_text)
    concrete_count = len(job_data.get("required_skills", []))
    score, reason = compute_jd_sufficiency(jd_text, concrete_skill_count=concrete_count)

    assert score == 90
    for skill in ["python", "fastapi", "django", "postgresql", "redis", "docker", "ci/cd", "git"]:
        assert skill in reason.lower(), f"Expected skill '{skill}' to be listed in sufficiency reason: {reason}"
