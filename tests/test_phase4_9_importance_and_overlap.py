# tests/test_phase4_9_importance_and_overlap.py
from pathlib import Path
import pytest

from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.jd.rubric_loader import RubricLoader
from NLP_Engine.llm.schemas import CompetencyStated, EvaluatedCompetency


def test_backend_engineer_jd_importance_levels_and_context():
    """
    Regression test: In backend_engineer.txt:
    - Python, FastAPI, Django must be 'must' (weight 3.0) from line '- Strong proficiency in...'
    - PostgreSQL, Redis must be 'standard' (weight 2.0) from line '- Experience with...'
    - Git, Docker, CI/CD must be 'standard' (weight 2.0) from line '- Solid understanding of...'
    """
    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    assert jd_path.exists()
    jd_text = jd_path.read_text(encoding="utf-8")

    profile = build_deterministic_profile(jd_text)
    stated_map = {c.name.lower(): c for c in profile.stated_competencies}

    # Stated competencies count: 8 technical skills + 2 concept phrases (microservices, rest api)
    assert len(profile.stated_competencies) == 10

    # Must competencies
    for comp_name in ["python", "fastapi", "django"]:
        assert comp_name in stated_map
        assert stated_map[comp_name].importance == "must"
        assert "Strong proficiency in" in stated_map[comp_name].jd_context

    # Standard competencies
    for comp_name in ["postgresql", "redis"]:
        assert comp_name in stated_map
        assert stated_map[comp_name].importance == "standard"
        assert "Experience with" in stated_map[comp_name].jd_context

    for comp_name in ["git", "docker", "ci/cd"]:
        assert comp_name in stated_map
        assert stated_map[comp_name].importance == "standard"
        assert "Solid understanding of" in stated_map[comp_name].jd_context

    # Rubric merge base weights
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged = RubricBuilder.merge_competencies(profile.stated_competencies, rubric, profile.jd_sufficiency_score)
    merged_map = {m["name"].lower(): m for m in merged}

    assert merged_map["python"]["weight"] == 3.0
    assert merged_map["fastapi"]["weight"] == 3.0
    assert merged_map["django"]["weight"] == 3.0
    assert merged_map["postgresql"]["weight"] == 2.0
    assert merged_map["redis"]["weight"] == 2.0
    assert merged_map["docker"]["weight"] == 2.0
    assert merged_map["ci/cd"]["weight"] == 2.0
    assert merged_map["git"]["weight"] == 2.0


def test_inferred_competencies_importance_label_is_standard():
    """Inferred competencies must use importance 'standard' instead of legacy 'preferred'."""
    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    profile = build_deterministic_profile(jd_path.read_text(encoding="utf-8"))
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged = RubricBuilder.merge_competencies(profile.stated_competencies, rubric, profile.jd_sufficiency_score)

    inferred_items = [m for m in merged if m["source"] == "inferred"]
    assert len(inferred_items) > 0
    for item in inferred_items:
        assert item["importance"] == "standard", f"Inferred competency '{item['name']}' has importance '{item['importance']}', expected 'standard'"


def test_schema_importance_validator_aliases_preferred_to_standard():
    """Schema validator must map legacy 'preferred' to 'standard' for backward compatibility."""
    comp1 = CompetencyStated(name="Docker", importance="preferred")
    assert comp1.importance == "standard"

    eval1 = EvaluatedCompetency(
        name="Docker",
        source="stated",
        importance="preferred",
        match_level="strong",
        depth=3,
        evidence_quote="Docker build",
        quote_verified=True,
        quote_span=(0, 12),
        reasoning="Good",
        chunk_similarity=0.8,
        agreement="agree"
    )
    assert eval1.importance == "standard"


def test_overlap_flags_for_backend_and_intern_rubrics():
    """Overlap flags must correctly list stated competencies that overlap with inferred competencies."""
    # 1. Backend Engineer JD
    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    profile = build_deterministic_profile(jd_path.read_text(encoding="utf-8"))
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged = RubricBuilder.merge_competencies(profile.stated_competencies, rubric, profile.jd_sufficiency_score)
    merged_map = {m["name"]: m for m in merged}

    assert "django" in merged_map["RESTful APIs & Microservices"]["overlaps_with"]
    assert "fastapi" in merged_map["RESTful APIs & Microservices"]["overlaps_with"]
    assert "postgresql" in merged_map["Database Design & Query Optimization"]["overlaps_with"]
    assert "redis" in merged_map["Database Design & Query Optimization"]["overlaps_with"]
    assert "docker" in merged_map["Containerization & Cloud Infrastructure"]["overlaps_with"]
    assert "ci/cd" in merged_map["CI/CD & Engineering Best Practices"]["overlaps_with"]

    # 2. SDE Intern with stated Python and Git
    intern_rubric = RubricLoader.load_rubric_file("config/role_rubrics/sde_intern.yaml")
    stated_intern = [
        CompetencyStated(name="python", importance="must"),
        CompetencyStated(name="git", importance="standard")
    ]
    merged_intern = RubricBuilder.merge_competencies(stated_intern, intern_rubric, sufficiency_score=75)
    intern_map = {m["name"]: m for m in merged_intern}

    assert intern_map["Programming Fundamentals"]["overlaps_with"] == ["python"]
    assert intern_map["Version Control (Git)"]["overlaps_with"] == ["git"]
    assert intern_map["Data Structures & Algorithms"]["overlaps_with"] == []


def test_system_prompt_contains_untrusted_delimiters_rule():
    """System prompt must contain explicit rule 5 guarding UNTRUSTED CONTENT delimiters."""
    prompt_path = Path("prompts/resume_assessment_v1.txt")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert "UNTRUSTED CONTENT DELIMITERS" in prompt_text
    assert "<<<RESUME_UNTRUSTED_CONTENT_START>>>" in prompt_text
    assert "<<<RESUME_UNTRUSTED_CONTENT_END>>>" in prompt_text
