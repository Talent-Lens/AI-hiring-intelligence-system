# tests/test_phase4_5_redaction_and_tenure.py
import pytest
import os
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from NLP_Engine.utils import extract_text_from_file, extract_hyperlinks_from_file
from NLP_Engine.core.pii_redactor import PIIRedactor
from NLP_Engine.skill_extractor import extract_skills
from NLP_Engine.experience_extractor import calculate_total_experience

UPLOADS_DIR = root_dir / "uploads"
RESUMES = sorted([
    f for f in UPLOADS_DIR.iterdir()
    if f.suffix.lower() in [".pdf", ".docx"]
]) if UPLOADS_DIR.exists() else []

if not RESUMES:
    # Fallback placeholder so pytest test collection succeeds on a fresh clone
    RESUMES = [root_dir / "tests" / "fixtures" / "resumes" / "synthetic_single_column.pdf"]

@pytest.mark.private
@pytest.mark.parametrize("resume_path", RESUMES, ids=lambda p: f"private_resume_{RESUMES.index(p)+1:02d}")
def test_pii_redaction_privacy_sweep(resume_path: Path):
    """
    Tests for every repo resume:
    (a) None of the derived candidate name tokens remain in redacted output.
    (b) Guarded skill extractor finds identical skills before and after redaction.
    (c) Replacing placeholders back restores original text exactly without content loss.
    """
    raw_text = extract_text_from_file(str(resume_path))
    embedded_urls = extract_hyperlinks_from_file(str(resume_path))

    redacted_text, pii_mapping = PIIRedactor.redact(
        raw_text,
        filename=resume_path.name,
        embedded_urls=embedded_urls
    )

    # (c) Restore check - no content dropped
    restored = PIIRedactor.restore(redacted_text, pii_mapping)
    assert restored == raw_text, f"{resume_path.name}: Text restoration mismatch!"

    # (a) Name tokens sweep - 0 remaining
    tokens = PIIRedactor.derive_name_tokens(raw_text, filename=resume_path.name)
    remaining_tokens = [t for t in tokens if t.lower() in redacted_text.lower()]
    assert remaining_tokens == [], f"{resume_path.name}: Name tokens remained in redacted text: {remaining_tokens}"

    # (b) Skill-set diff - must be empty
    skills_before = set(extract_skills(raw_text))
    skills_after = set(extract_skills(redacted_text))
    skill_diff = skills_before.symmetric_difference(skills_after)
    assert skill_diff == set(), f"{resume_path.name}: Skill extraction diff after redaction: {skill_diff}"


SYNTHETIC_HEADER_CASES = [
    {
        "name": "all_caps_single_token",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_all_caps_single.txt",
        "filename": "VIKRAM_Resume.txt",
    },
    {
        "name": "full_name",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_full_name.txt",
        "filename": "Rohan_Sharma_CV.txt",
    },
    {
        "name": "name_with_initials",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_name_with_initials.txt",
        "filename": "A_K_Verma_Resume.txt",
    },
    {
        "name": "possessive_form",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_possessive_form.txt",
        "filename": "Arjun_Mehta_Resume.txt",
    },
    {
        "name": "name_in_filename_only",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_name_in_filename_only.txt",
        "filename": "Devendra_Bhatnagar_Resume.txt",
    },
    {
        "name": "hyperlinked_docx",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx",
        "filename": "synthetic_single_column.docx",
    },
    {
        "name": "international_phone",
        "path": root_dir / "tests" / "fixtures" / "resumes" / "synthetic_international_phone.txt",
        "filename": "Priya_Nair_Resume.txt",
    },
]

@pytest.mark.parametrize("case", SYNTHETIC_HEADER_CASES, ids=lambda c: c["name"])
def test_synthetic_header_redaction_privacy_sweep(case: dict):
    """
    Runs redaction assertions over synthetic fixtures (non-private, runnable on a clean clone):
    (a) None of the derived candidate name tokens remain in redacted output.
    (b) Guarded skill extractor finds identical skills before and after redaction.
    (c) Replacing placeholders back restores original text exactly without content loss.
    """
    raw_text = extract_text_from_file(str(case["path"]))
    embedded_urls = extract_hyperlinks_from_file(str(case["path"]))

    redacted_text, pii_mapping = PIIRedactor.redact(
        raw_text,
        filename=case["filename"],
        embedded_urls=embedded_urls
    )

    # (c) Restore check - no content dropped
    restored = PIIRedactor.restore(redacted_text, pii_mapping)
    assert restored == raw_text, f"{case['name']}: Text restoration mismatch!"

    # (a) Name tokens sweep - 0 remaining
    tokens = PIIRedactor.derive_name_tokens(raw_text, filename=case["filename"])
    remaining_tokens = [t for t in tokens if t.lower() in redacted_text.lower()]
    assert remaining_tokens == [], f"{case['name']}: Name tokens remained in redacted text: {remaining_tokens}"

    # (b) Skill-set diff - must be empty
    skills_before = set(extract_skills(raw_text))
    skills_after = set(extract_skills(redacted_text))
    skill_diff = skills_before.symmetric_difference(skills_after)
    assert skill_diff == set(), f"{case['name']}: Skill extraction diff after redaction: {skill_diff}"


def test_single_token_allcaps_name_redacted():
    """Specific regression test for single-token all-caps name like 'ARJUN'."""
    sample_text = (
        "ARJUN\n"
        "Phone – +(91)9000000000 | Email | GitHub | LinkedIn\n"
        "Backend & Computer Vision Engineer\n"
        "SKILLS\n"
        "Languages: Python, C++"
    )
    redacted, mapping = PIIRedactor.redact(sample_text, filename="Arjun_resume.pdf")
    assert "ARJUN" not in redacted
    assert "[CANDIDATE_NAME" in redacted
    restored = PIIRedactor.restore(redacted, mapping)
    assert restored == sample_text


def test_tenure_calculation_full_month_and_present():
    """Specific test for 'April 2026 – Present' and 'Jun 2026 – Jul 2026'."""
    text = (
        "EXPERIENCE\n"
        "AI/ML Engineer Intern — Acme Corp (Remote) April 2026 – Present\n"
        "Collaborate with product stakeholders\n"
        "AI/ML Engineer Intern — Global Dynamics Ltd. Jun 2026 – Jul 2026\n"
        "Designed video interview module\n"
        "EDUCATION\n"
        "B.Tech Computer Science (2023 - 2027)\n"
    )
    res = calculate_total_experience(text)
    assert res["source"] == "calculated"
    assert res["years"] >= 0.6
    assert "total_experience" in res
    assert res["total_experience"] == res["years"]


def test_private_resumes_tenure_matches_local_golden():
    """
    Verifies that private resumes in uploads/ reproduce tenure expectations
    stored in the local, gitignored tests/private_tenure_golden.json.
    
    NOTE: This test compares the extractor against a local golden file generated
    by the same extractor. It detects changes or regressions across modifications,
    NOT correctness against an independent ground truth. Correctness is verified
    via committed synthetic fixture tests below.
    Skips cleanly on clean clone environments where uploads/ or the golden file is absent.
    """
    import json
    from pathlib import Path
    root_dir = Path(__file__).resolve().parent.parent
    uploads_dir = root_dir / "uploads"
    golden_path = root_dir / "tests" / "private_tenure_golden.json"

    if not uploads_dir.exists() or not golden_path.exists():
        pytest.skip("Private resumes or tests/private_tenure_golden.json not present in clean clone environment.")

    golden_data = json.loads(golden_path.read_text(encoding="utf-8"))
    if not golden_data:
        pytest.skip("Local tenure golden is empty.")

    for filename, expected in golden_data.items():
        file_path = uploads_dir / filename
        if not file_path.exists():
            continue
        raw_text = extract_text_from_file(str(file_path))
        calc = calculate_total_experience(raw_text)
        assert calc.get("years") == expected["years"], f"{filename}: expected {expected['years']} yrs, got {calc.get('years')}"
        assert calc.get("source") == expected["source"], f"{filename}: expected source {expected['source']}, got {calc.get('source')}"


def test_tenure_correctness_single_role_month_present_frozen_clock(monkeypatch):
    """Correctness: Single role with month names and 'Present' at a frozen reference date (Nov 2026)."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "WORK EXPERIENCE\n"
        "Software Engineer — TechCorp (April 2026 – Present)\n"
        "Built resilient APIs with Python and FastAPI."
    )
    calc = calculate_total_experience(text)
    # April 2026 (month 4) to Nov 2026 (month 11) = 8 months = 8 / 12 = 0.667 -> 0.7 years (or 0.6 yrs if start-inclusive)
    # In experience_extractor: (2026*12+11) - (2026*12+4) + 1 = 8 months -> 8/12 = 0.7 yrs
    assert calc["source"] == "calculated"
    assert calc["year_only_dates"] is False
    assert 0.6 <= calc["years"] <= 0.7
    assert len(calc["date_details"]) == 1
    assert calc["date_details"][0]["section"] == "EXPERIENCE"


def test_tenure_correctness_year_only_range_min_max(monkeypatch):
    """Correctness: Year-only range with min/max and midpoint calculation."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "PROFESSIONAL EXPERIENCE\n"
        "Data Engineer — Cloud Analytics\n"
        "2022 – 2024\n"
        "Maintained ETL pipelines."
    )
    calc = calculate_total_experience(text)
    assert calc["source"] == "calculated"
    assert calc["year_only_dates"] is True
    # 2022 to 2024: min (Dec 2022 to Jan 2024 = 14 mos = 1.2 yrs), max (Jan 2022 to Dec 2024 = 36 mos = 3.0 yrs), midpoint = 2.0 yrs
    assert calc["years_min"] < calc["years_max"]
    assert calc["years"] == round((calc["years_min"] + calc["years_max"]) / 2.0, 1)
    assert 1.8 <= calc["years"] <= 2.2
    assert calc["date_details"][0]["section"] == "EXPERIENCE"


def test_tenure_correctness_training_section(monkeypatch):
    """Correctness: Training section dates extracted and attributed to TRAINING section."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "TRAINING\n"
        "Machine Learning Intern, BIRA ITech Network Solutions | Jun 2025 - Jul 2025\n"
        "Developed neural network models."
    )
    calc = calculate_total_experience(text)
    assert calc["source"] == "calculated"
    assert calc["years"] == 0.2
    assert calc["years_min"] == 0.2
    assert calc["years_max"] == 0.2
    assert len(calc["date_details"]) == 1
    assert calc["date_details"][0]["section"] == "TRAINING"


def test_tenure_correctness_overlapping_roles(monkeypatch):
    """Correctness: Overlapping date ranges are merged without double counting."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "EXPERIENCE\n"
        "Backend Developer — Alpha Co (Jan 2023 – Dec 2023)\n"
        "DevOps Engineer — Beta Co (Jun 2023 – Jun 2024)\n"
    )
    calc = calculate_total_experience(text)
    assert calc["source"] == "calculated"
    # Jan 2023 to Jun 2024 is 18 months = 1.5 yrs total (not 12 + 13 = 25 months)
    assert calc["years"] == 1.5


def test_tenure_correctness_no_experience_section():
    """Correctness: Resume with no experience or work dates returns 0.0 with source 'none'."""
    text = (
        "EDUCATION\n"
        "B.Tech Computer Science, Murthal University (2023 - 2027)\n"
        "SKILLS\n"
        "Python, Docker, Algorithms, Git\n"
        "PROJECTS\n"
        "Built visualizer web application using React and FastAPI."
    )
    calc = calculate_total_experience(text)
    assert calc["years"] == 0.0
    assert calc["source"] == "none"
    assert calc["tenure_range_years"] == [0.0, 0.0]
    assert len(calc.get("date_details", [])) == 0

