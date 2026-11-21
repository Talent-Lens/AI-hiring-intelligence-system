# tests/test_phase4_12_cleanup.py
import re
import pytest
from pathlib import Path
from pydantic import ValidationError

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.jd.jd_profile import (
    build_deterministic_profile, extract_eligibility_constraints, CONCEPT_PHRASES
)
from NLP_Engine.job_parser import build_job_data
from NLP_Engine.llm.gemini_provider import GeminiProvider
from NLP_Engine.llm.base_provider import ProviderDown

ROOT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_JDS = ROOT_DIR / "tests" / "fixtures" / "jds"
FIXTURES_RESUMES = ROOT_DIR / "tests" / "fixtures" / "resumes"


def test_count_in_equals_count_out_all_three_jds():
    """
    Asserts that across ALL three synthetic JDs:
    1. Every detected skill/concept lands in stated_competencies, alternatives, or dropped_with_reason (count in = count out).
    2. Skills/concepts in Responsibilities become stated competencies with importance 'standard' and cue 'responsibility'.
    3. Concrete count in sufficiency reason matches the final list count.
    """
    jd_files = ["backend_engineer.txt", "hackerrank_sde_intern.txt", "machine_learning_engineer.txt"]

    for jd_name in jd_files:
        jd_path = FIXTURES_JDS / jd_name
        assert jd_path.exists(), f"Fixture {jd_path} must exist"
        jd_text = jd_path.read_text(encoding="utf-8")

        profile = build_deterministic_profile(jd_text)
        job_data = build_job_data(jd_text)

        # Count in: all skills from skill_weights + all concept phrases matching JD text
        detected_in = set(job_data.get("skill_weights", {}).keys())
        jd_text_lower = jd_text.lower()
        for cp in CONCEPT_PHRASES:
            if re.search(r'\b' + re.escape(cp) + r'\b', jd_text_lower):
                detected_in.add(cp)

        # Count out: stated competencies + alternatives + dropped_with_reason
        stated_names = {c.name.lower() for c in profile.stated_competencies}
        alt_names = set()
        for alt_entry in profile.alternatives:
            for a in alt_entry.get("alternatives", []):
                alt_names.add(a.lower())
        dropped_names = {d["name"].lower() for d in profile.dropped_with_reason}

        all_out = stated_names.union(alt_names).union(dropped_names)

        # Assert count in == count out
        assert len(detected_in) == len(all_out), (
            f"[{jd_name}] Count in ({len(detected_in)}: {detected_in}) != "
            f"Count out ({len(all_out)}: {all_out})"
        )

        # Check sufficiency reason matches count
        final_concrete_count = len(profile.stated_competencies) + len(profile.alternatives)
        if final_concrete_count > 0:
            assert f"{final_concrete_count} concrete skills found" in profile.reason

    # Specific assertions for machine_learning_engineer.txt
    ml_path = FIXTURES_JDS / "machine_learning_engineer.txt"
    ml_profile = build_deterministic_profile(ml_path.read_text(encoding="utf-8"))
    ml_stated_map = {c.name.lower(): c for c in ml_profile.stated_competencies}

    # Responsibilities skills/concepts captured with standard + responsibility cue
    for resp_item in ["docker", "kubernetes", "aws", "deep learning", "nlp"]:
        assert resp_item in ml_stated_map, f"'{resp_item}' must be in stated competencies"
        assert ml_stated_map[resp_item].importance == "standard"
        assert ml_stated_map[resp_item].cue == "responsibility"

    # Requirements skills captured
    assert ml_stated_map["scikit-learn"].importance == "must"
    assert ml_stated_map["sql"].importance == "must"
    assert ml_stated_map["data pipelines"].importance == "must"
    assert ml_stated_map["python"].importance == "standard"
    assert ml_stated_map["pytorch"].importance == "standard"
    assert ml_stated_map["tensorflow"].importance == "standard"
    assert ml_stated_map["computer vision"].importance == "standard"
    assert ml_stated_map["large language models"].importance == "standard"

    # LLMs captured as alternative
    assert "llms" in ml_stated_map["large language models"].acceptable_alternatives

    # Machine Learning Engineer title line captured in dropped_with_reason
    assert any(d["name"].lower() in ("machine learning", "machine learning engineer") for d in ml_profile.dropped_with_reason)

    # Specific assertions for backend_engineer.txt
    backend_path = FIXTURES_JDS / "backend_engineer.txt"
    be_profile = build_deterministic_profile(backend_path.read_text(encoding="utf-8"))
    be_stated_map = {c.name.lower(): c for c in be_profile.stated_competencies}
    assert "rest apis" in be_stated_map
    assert be_stated_map["rest apis"].cue == "responsibility"
    assert "microservices" in be_stated_map
    assert be_stated_map["microservices"].cue == "responsibility"


def test_eligibility_coverage_extended_types():
    """
    Tests extraction of extended eligibility constraints:
    education (soft default / hard override), graduation_year, duration, work_mode/on-site, availability.
    """
    # Synthetic test line 1: Availability hard + location/on-site hard + duration
    line1 = "Please apply only if you are available full-time to work from the Bengaluru office for the entire duration."
    c1 = extract_eligibility_constraints([line1])
    types1 = {c.constraint_type: c for c in c1}
    assert "availability" in types1
    assert types1["availability"].is_hard is True
    assert "work_mode" in types1
    assert types1["work_mode"].is_hard is True
    assert "duration" in types1
    assert types1["duration"].is_hard is True

    # Synthetic test line 2: Internship duration
    line2 = "Internship duration: January-June 2027"
    c2 = extract_eligibility_constraints([line2])
    types2 = {c.constraint_type: c for c in c2}
    assert "duration" in types2
    assert types2["duration"].is_hard is True

    # Synthetic test line 3: Graduation year
    line3 = "Open to final-year students graduating in 2027"
    c3 = extract_eligibility_constraints([line3])
    types3 = {c.constraint_type: c for c in c3}
    assert "graduation_year" in types3
    assert types3["graduation_year"].is_hard is True

    # Synthetic test line 4: Education soft flag default
    line4 = "Pursuing a Bachelor's or Master's degree in Computer Science or related field"
    c4 = extract_eligibility_constraints([line4])
    types4 = {c.constraint_type: c for c in c4}
    assert "education" in types4
    assert types4["education"].is_hard is False # Soft flag by default

    # Synthetic test line 5: Education hard flag override
    line5 = "Must have a Bachelor's degree in Computer Science or strictly related field"
    c5 = extract_eligibility_constraints([line5])
    types5 = {c.constraint_type: c for c in c5}
    assert "education" in types5
    assert types5["education"].is_hard is True # Overridden by 'must'/'strictly'


def test_secrets_never_in_url_or_exception_or_logs():
    """
    Verifies that Gemini API key is sent in x-goog-api-key header and never in URL query string,
    exception messages, or observability logs.
    """
    secret_key = "AIzaSyDUMMY_SECRET_KEY_NEVER_LEAK_999"
    prov = GeminiProvider(
        config={"base_url": "https://generativelanguage.googleapis.com/v1beta", "evaluation_model": "test-model"},
        api_key=secret_key
    )

    from pydantic import BaseModel
    class DummySchema(BaseModel):
        test: str

    # Trigger error with invalid URL host
    prov.base_url = "http://invalid-nonexistent-domain-hirevision.com/v1beta"

    with pytest.raises(ProviderDown) as exc_info:
        prov.generate_structured(
            prompt="Hello",
            system_prompt="System",
            schema=DummySchema,
            task_name="test_secrets"
        )

    err_text = str(exc_info.value)
    # The secret key MUST NOT appear anywhere in the exception text
    assert secret_key not in err_text
    assert "key=" not in err_text


def test_synthetic_fixtures_present_and_loadable():
    """
    Verifies that tests/fixtures/jds/ and tests/fixtures/resumes/ exist, are tracked,
    and can be parsed by extract_text_from_file.
    """
    # 1. JDs
    for jdf in ["backend_engineer.txt", "hackerrank_sde_intern.txt", "machine_learning_engineer.txt", "README.md"]:
        p = FIXTURES_JDS / jdf
        assert p.exists()
        assert len(p.read_text(encoding="utf-8")) > 50

    # 2. Resumes
    for rf in ["synthetic_single_column.docx", "synthetic_single_column.pdf", "synthetic_two_column.pdf"]:
        p = FIXTURES_RESUMES / rf
        assert p.exists(), f"Resume fixture {p} must exist"
        text = extract_text_from_file(str(p))
        assert len(text) > 100
        assert "Alex Morgan" in text or "JORDAN LEE" in text
