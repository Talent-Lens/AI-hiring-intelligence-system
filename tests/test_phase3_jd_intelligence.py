# tests/test_phase3_jd_intelligence.py
import pytest
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from NLP_Engine.llm.schemas import JDProfile, CompetencyStated, EligibilityConstraint
from NLP_Engine.llm.base_provider import LLMProvider, ProviderDown
from NLP_Engine.core.jd_segmenter import segment_jd, segment_jd_llm
from NLP_Engine.jd.jd_profile import build_jd_profile, verify_anti_hallucination, build_deterministic_profile
from NLP_Engine.jd.rubric_loader import RubricLoader, RoleRubric
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.jd.sufficiency import compute_jd_sufficiency
from NLP_Engine.llm.orchestrator import LLMOrchestrator
from pydantic import ValidationError

HACKERRANK_JD = (
    "Software Engineering Intern\n"
    "About the role:\n"
    "Join our engineering team for a 6-month internship. You will go make a real difference building user-facing products. "
    "We offer top tier benefits, full dental coverage, vision insurance, wellness stipends, and commuter benefits.\n"
    "Responsibilities:\n"
    "- Collaborate with engineers to design, build, and deploy web services\n"
    "- Write clean and maintainable code\n"
    "Requirements:\n"
    "- Pursuing a Bachelor's or Master's degree in Computer Science or related field\n"
    "- Basic understanding of programming concepts\n"
    "- Location: Remote or Bangalore office\n"
    "- Availability: Must be available full-time for 6 months"
)

BACKEND_JD = (
    "Backend Software Engineer\n"
    "Responsibilities:\n"
    "- Design, develop, and scale REST APIs and microservices\n"
    "- Optimize database queries and schema designs\n"
    "Requirements:\n"
    "- Strong proficiency in Python, FastAPI, and Django\n"
    "- Experience with PostgreSQL, Redis, and message queues\n"
    "- Solid understanding of Git, Docker, and CI/CD pipelines"
)

class MockJDProvider(LLMProvider):
    def __init__(self, name: str, mock_data: dict):
        super().__init__(name, {})
        self.mock_data = mock_data
        self.call_count = 0

    def generate_structured(self, prompt, system_prompt, schema, task_name, model_override=None):
        self.call_count += 1
        obj = schema.model_validate(self.mock_data)
        usage = {
            "latency_ms": 15.0,
            "input_tokens": 150,
            "output_tokens": 80,
            "model": f"{self.name}-model",
            "provider": self.name
        }
        return obj, usage


def test_hackerrank_sde_intern_jd_intelligence(tmp_path):
    """Test generic HackerRank SDE Intern JD: sufficiency < 40, intern rubric, inferred competencies dominate."""
    suff_score, suff_reason = compute_jd_sufficiency(HACKERRANK_JD, concrete_skill_count=0)
    assert suff_score < 40, f"Sufficiency score was {suff_score}, expected < 40"

    seg = segment_jd(HACKERRANK_JD)
    assert seg["role_level"] == "intern"
    assert len(seg["logistics_lines"]) >= 2  # Location and Availability

    rubric = RubricBuilder.select_rubric(
        role_family="backend",
        seniority="intern",
        title="Software Engineering Intern"
    )
    assert rubric.rubric_id == "sde_intern"
    assert rubric.seniority == "intern"

    merged = RubricBuilder.merge_competencies(
        stated_competencies=[],
        rubric=rubric,
        sufficiency_score=suff_score
    )

    # Inferred competencies dominate with source tagged "inferred"
    assert len(merged) > 0
    for comp in merged:
        assert comp["source"] == "inferred"
        assert comp["weight"] > 0


def test_technical_backend_jd_intelligence():
    """Test comprehensive backend JD: sufficiency >= 70, stated competencies dominate."""
    suff_score, suff_reason = compute_jd_sufficiency(BACKEND_JD, concrete_skill_count=6)
    assert suff_score >= 70, f"Sufficiency score was {suff_score}, expected >= 70"

    stated = [
        CompetencyStated(name="Python", category="technical", importance="must", source="stated"),
        CompetencyStated(name="FastAPI", category="technical", importance="must", source="stated"),
        CompetencyStated(name="PostgreSQL", category="technical", importance="standard", source="stated")
    ]
    rubric = RubricBuilder.select_rubric(role_family="backend", seniority="mid", title="Backend Software Engineer")
    assert rubric.rubric_id == "backend_engineer"

    merged = RubricBuilder.merge_competencies(
        stated_competencies=stated,
        rubric=rubric,
        sufficiency_score=suff_score
    )

    stated_items = [c for c in merged if c["source"] == "stated"]
    inferred_items = [c for c in merged if c["source"] == "inferred"]
    assert len(stated_items) == 3
    # Stated weights dominate (e.g. 2.0, 1.5) compared to downweighted inferred items
    for s in stated_items:
        assert s["weight"] >= 1.5
    for inf in inferred_items:
        assert inf["weight"] <= 0.35


def test_mixed_logistics_and_skill_line_clause_split():
    """Test that clause-level segmenter properly handles a line containing both location and technical skill."""
    mixed_text = (
        "Job Opportunity:\n"
        "Work from our Bengaluru office; strong Python and SQL required.\n"
        "Full dental and vision insurance provided."
    )
    seg = segment_jd(mixed_text)
    # Location clause captured in logistics
    assert any("bengaluru office" in l.lower() for l in seg["logistics_lines"])
    # Technical clause preserved in competency text
    assert "strong python and sql required" in seg["competency_text"].lower() or "python" in seg["competency_text"].lower()


def test_llm_unavailable_deterministic_fallback():
    """Test that when LLM is unavailable, deterministic path returns sufficiency and rubric with no exception."""
    profile = build_deterministic_profile(BACKEND_JD)
    assert profile.title == "Backend Software Engineer"
    assert profile.role_family == "backend"
    assert profile.jd_sufficiency_score > 0

    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    assert rubric is not None
    assert rubric.rubric_id in ("backend_engineer", "generic_fallback")


def test_anti_hallucination_filter():
    """Test that LLM hallucinating requirements not present in JD text is filtered out."""
    jd_snippet = "Looking for a Python developer with experience in Django and PostgreSQL."
    raw_profile = JDProfile(
        title="Python Developer",
        role_family="backend",
        seniority="mid",
        stated_competencies=[
            CompetencyStated(name="Python", category="technical", importance="must", source="stated"),
            CompetencyStated(name="Django", category="technical", importance="must", source="stated"),
            # Hallucinated competency:
            CompetencyStated(name="Kubernetes", category="technical", importance="must", source="stated"),
            CompetencyStated(name="Quantum Computing", category="technical", importance="must", source="stated")
        ],
        eligibility_constraints=[],
        jd_sufficiency_score=75,
        reason="Good technical spec"
    )

    verified = verify_anti_hallucination(raw_profile, jd_snippet)
    names = [c.name for c in verified.stated_competencies]
    assert "Python" in names
    assert "Django" in names
    assert "Kubernetes" not in names
    assert "Quantum Computing" not in names


def test_cache_hit_and_prompt_version_miss(tmp_path):
    """Test SQLite cache hits on identical JD and misses on prompt version change."""
    mock_data = {
        "title": "Backend Engineer",
        "role_family": "backend",
        "seniority": "mid",
        "stated_competencies": [
            {"name": "Python", "category": "technical", "importance": "must", "acceptable_alternatives": [], "source": "stated"}
        ],
        "eligibility_constraints": [],
        "jd_sufficiency_score": 85,
        "reason": "Clear backend role"
    }
    mock_prov = MockJDProvider("gemini_mock", mock_data)
    orchestrator = LLMOrchestrator(providers=[mock_prov])
    orchestrator.cache.db_path = str(tmp_path / "jd_cache.db")
    orchestrator.cache._ensure_table()

    res1, u1 = orchestrator.execute_structured(
        prompt="JD 1 text",
        system_prompt="",
        schema=JDProfile,
        task_name="jd_profile",
        prompt_version="v1.0"
    )
    assert u1["cache_hit"] is False
    assert mock_prov.call_count == 1

    # Second call: hit
    res2, u2 = orchestrator.execute_structured(
        prompt="JD 1 text",
        system_prompt="",
        schema=JDProfile,
        task_name="jd_profile",
        prompt_version="v1.0"
    )
    assert u2["cache_hit"] is True
    assert mock_prov.call_count == 1

    # Third call with v2.0: miss
    res3, u3 = orchestrator.execute_structured(
        prompt="JD 1 text",
        system_prompt="",
        schema=JDProfile,
        task_name="jd_profile",
        prompt_version="v2.0"
    )
    assert u3["cache_hit"] is False
    assert mock_prov.call_count == 2


def test_rubric_yaml_validation_catches_malformed(tmp_path):
    """Test that malformed rubric YAML triggers a ValidationError."""
    malformed_yaml = tmp_path / "bad_rubric.yaml"
    malformed_yaml.write_text("invalid_rubric: missing_required_fields\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        RubricLoader.load_rubric_file(malformed_yaml)


def test_go_verb_in_narrative_contributes_zero_to_sufficiency():
    """Regression test: 'You will go make a real difference' must contribute 0 to sufficiency."""
    text_with_go_verb = (
        "Engineering Role\n"
        "About the role:\n"
        "You will go make a real difference building products."
    )
    score, reason = compute_jd_sufficiency(text_with_go_verb, concrete_skill_count=0)
    assert "go" not in reason.lower()
    assert "no concrete tech stack named" in reason.lower()


def test_controlled_role_families_consistency():
    """Test that role families adhere to config/role_families.yaml and sde_intern matches general_swe."""
    import yaml
    families_path = root_dir / "config" / "role_families.yaml"
    with open(families_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    controlled_families = set(data["role_families"])

    all_rubrics = RubricLoader.load_all_rubrics()
    for rubric in all_rubrics.values():
        assert rubric.role_family in controlled_families, f"Rubric {rubric.rubric_id} has invalid role_family: {rubric.role_family}"

    # Verify sde_intern rubric family
    assert all_rubrics["sde_intern"].role_family == "general_swe"


def test_importance_mapping_with_preferred_section():
    """Test JD with explicit Requirements and Preferred sections maps must vs standard/nice correctly."""
    from NLP_Engine.job_parser import build_job_data
    jd_text = (
        "Software Engineer\n"
        "Requirements:\n"
        "- Strong Python and SQL required\n"
        "Preferred Qualifications:\n"
        "- Experience with Docker and Redis is a plus\n"
    )
    job_data = build_job_data(jd_text)
    profile = build_deterministic_profile(jd_text)

    must_competencies = {c.name.lower() for c in profile.stated_competencies if c.importance == "must"}
    standard_or_nice = {c.name.lower() for c in profile.stated_competencies if c.importance in ("standard", "nice")}

    assert "python" in must_competencies or "sql" in must_competencies
    assert "docker" in standard_or_nice or "redis" in standard_or_nice

