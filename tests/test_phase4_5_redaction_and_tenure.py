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
@pytest.mark.parametrize("resume_path", RESUMES, ids=lambda p: p.name)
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
