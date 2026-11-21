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

