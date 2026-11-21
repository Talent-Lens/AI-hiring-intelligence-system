# tests/test_phase4_6_tenure_and_jd.py
import os
import glob
import pytest
from datetime import datetime
from NLP_Engine.experience_extractor import calculate_total_experience, get_reference_date
from NLP_Engine.evaluation.candidate_evaluator import extract_text_from_source, assert_privacy_guaranteed
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.job_parser import build_job_data


def test_tenure_no_experience_returns_zero():
    """Resume with no dated work experience and no claimed experience must return 0.0 with source 'none'."""
    text = "John Doe\nSummary: Passionate student eager to learn.\nSkills: Python, C++"
    result = calculate_total_experience(text)
    assert result["years"] == 0.0
    assert result["total_experience"] == 0.0
    assert result["source"] == "none"
    assert result["year_only_dates"] is False


@pytest.mark.private
def test_tenure_trainee_section_counted_from_upload(monkeypatch):
    """Trainee section 'Machine Learning Trainee (Jun 2025 - Jul 2025)' must count (~0.2 yr / 2 months)."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    # Discover matching resume in uploads/ by content without hardcoding candidate name
    pdf_candidates = [p for p in glob.glob("uploads/*.pdf") if os.path.exists(p) and "trainee" in extract_text_from_source(p).lower()]
    if pdf_candidates:
        text = extract_text_from_source(pdf_candidates[0])
        result = calculate_total_experience(text)
        assert result["years"] == 0.2
        assert result["source"] == "calculated"
        assert result["year_only_dates"] is False
    else:
        # Fallback to direct synthetic text
        text = "TRAINING / EXPERIENCE\nMachine Learning Trainee (Jun 2025 - Jul 2025)\n"
        result = calculate_total_experience(text)
        assert result["years"] == 0.2


def test_tenure_overlapping_ranges_merged(monkeypatch):
    """Overlapping job ranges must be merged properly rather than double-counted."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "WORK EXPERIENCE\n"
        "Software Engineer - Tech Corp (Jan 2024 - Dec 2024)\n"
        "Backend Consultant - Startup (Jun 2024 - May 2025)\n"
    )
    # Jan 2024 to May 2025 inclusive: 17 months -> 1.4 years
    result = calculate_total_experience(text)
    assert result["years"] == 1.4
    assert result["source"] == "calculated"


def test_tenure_year_only_convention(monkeypatch):
    """Year-only dates compute bounded uncertainty range and set midpoint (Phase 4.7 precision)."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2026-11-21")
    text = (
        "WORK EXPERIENCE\n"
        "Data Engineer - Corp Inc\n"
        "2020 - 2022\n"
    )
    # 2020 - 2022: min Dec 2020 to Jan 2022 = 14 mo (1.2 yr); max Jan 2020 to Dec 2022 = 36 mo (3.0 yr); midpoint = 2.1 yr
    result = calculate_total_experience(text)
    assert result["years"] == 2.1
    assert result["tenure_range_years"] == [1.2, 3.0]
    assert result["source"] == "calculated"
    assert result["year_only_dates"] is True


def test_tenure_frozen_reference_date(monkeypatch):
    """Injectable HIREVISION_REFERENCE_DATE must freeze current date for tenure calculation."""
    monkeypatch.setenv("HIREVISION_REFERENCE_DATE", "2025-06-15")
    ref_dt = get_reference_date()
    assert ref_dt.year == 2025
    assert ref_dt.month == 6

    text = (
        "WORK EXPERIENCE\n"
        "Software Engineer (Jan 2025 - Present)\n"
    )
    # Jan 2025 to June 2025 = 6 months = 0.5 years
    result = calculate_total_experience(text)
    assert result["years"] == 0.5
    assert result["source"] == "calculated"


def test_backend_jd_no_competency_loss():
    """All 8 concrete skills in backend_engineer.txt must end up as stated, alternative, or dropped with reason."""
    jd_path = "tests/fixtures/jds/backend_engineer.txt"
    assert os.path.exists(jd_path)
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    job_data = build_job_data(jd_text)
    concrete_skills = job_data.get("required_skills", [])
    assert len(concrete_skills) == 8  # python, fastapi, django, postgresql, redis, git, docker, ci/cd

    profile = build_deterministic_profile(jd_text)

    accounted_skills = set()
    for comp in profile.stated_competencies:
        accounted_skills.add(comp.name.lower())
        for alt in comp.acceptable_alternatives:
            accounted_skills.add(alt.lower())

    for alt_item in profile.alternatives:
        accounted_skills.add(alt_item["name"].lower())
        for alt in alt_item.get("alternatives", []):
            accounted_skills.add(alt.lower())

    for dropped in profile.dropped_with_reason:
        accounted_skills.add(dropped["name"].lower())

    for skill in concrete_skills:
        assert skill.lower() in accounted_skills, f"Skill '{skill}' silently disappeared from JD profile!"

    # In backend_engineer.txt, all lines use 'and', so NONE should be grouped into alternatives
    # 8 technical skills + 2 concept phrases (microservices, rest api) promoted to stated competencies in Phase 4.12
    assert len(profile.stated_competencies) == 10
    assert len(profile.alternatives) == 0


def test_alternative_grouping_only_on_or_keyword():
    """Skills listed with 'and' are never merged, while skills listed with 'or' can be grouped."""
    jd_and = "Requirements:\n- Proficiency in Python and Go\n"
    profile_and = build_deterministic_profile(jd_and)
    assert len(profile_and.stated_competencies) == 2

    jd_or = "Requirements:\n- Proficiency in Python or Go\n"
    profile_or = build_deterministic_profile(jd_or)
    # When 'or' is used, one is stated and the other is acceptable alternative
    assert len(profile_or.stated_competencies) == 1
    stated_names = [c.name.lower() for c in profile_or.stated_competencies]
    all_alts = [a.lower() for c in profile_or.stated_competencies for a in c.acceptable_alternatives]
    assert ("go" in stated_names and "python" in all_alts) or ("python" in stated_names and "go" in all_alts)
    assert len(profile_or.alternatives) == 1


def test_privacy_assertion_guard_detects_unredacted_pii():
    """Privacy assertion must raise RuntimeError when unredacted candidate email, phone, or name is present."""
    clean_prompt = "CANDIDATE RESUME:\n[CANDIDATE_NAME] is a software engineer. Email: [EMAIL_1]"
    clean_mapping = {"[CANDIDATE_NAME]": "Alice Bob", "[EMAIL_1]": "alice@example.com"}
    # Should not raise
    assert_privacy_guaranteed(clean_prompt, clean_mapping)

    # Leaked email
    leaked_email_prompt = "CANDIDATE RESUME:\nAlice is at alice@example.com."
    with pytest.raises(RuntimeError, match="Unredacted email"):
        assert_privacy_guaranteed(leaked_email_prompt, clean_mapping)

    # Leaked phone
    leaked_phone_prompt = "CANDIDATE RESUME:\nAlice call +1-555-123-4567."
    with pytest.raises(RuntimeError, match="Unredacted phone"):
        assert_privacy_guaranteed(leaked_phone_prompt, clean_mapping)

    # Leaked candidate name token
    leaked_name_prompt = "CANDIDATE RESUME:\nAlice Bob is a software engineer."
    with pytest.raises(RuntimeError, match="Unredacted sensitive token"):
        assert_privacy_guaranteed(leaked_name_prompt, clean_mapping)
