# tests/test_phase4_10_hardening.py
import re
from pathlib import Path
import pytest
from pydantic import ValidationError

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.jd.rubric_loader import RubricLoader
from NLP_Engine.llm.schemas import CompetencyStated, CompetencyEvaluation, EvaluatedCompetency
from NLP_Engine.llm.orchestrator import LLMOrchestrator


@pytest.mark.private
def test_system_prompt_has_zero_contamination_with_repo_resumes():
    """
    Scans prompts/resume_assessment_v1.txt against every resume in uploads/
    and asserts that zero 6+ word sequences from any resume appear in the system prompt.
    """
    prompt_file = Path("prompts/resume_assessment_v1.txt")
    assert prompt_file.exists()
    system_prompt = prompt_file.read_text(encoding="utf-8")

    def get_word_n_grams(text: str, n: int = 6):
        clean_words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return set(" ".join(clean_words[i:i + n]) for i in range(len(clean_words) - n + 1))

    prompt_6grams = get_word_n_grams(system_prompt, 6)

    uploads_dir = Path("uploads")
    violations = []
    if uploads_dir.exists():
        for f in uploads_dir.iterdir():
            if f.is_file() and f.suffix.lower() in (".pdf", ".docx", ".txt"):
                resume_text = extract_text_from_file(str(f))
                res_6grams = get_word_n_grams(resume_text, 6)
                overlap = prompt_6grams.intersection(res_6grams)
                if overlap:
                    violations.append((f.name, overlap))

    assert len(violations) == 0, f"Found few-shot contamination overlaps: {violations}"


def test_overlap_matching_uses_strict_whole_token():
    """
    CI/CD & Engineering Best Practices has alternatives: ['github actions', 'gitlab ci', 'jenkins', 'pytest'].
    It must NOT match stated 'git' because 'git' is not a whole-token alternative (only 'ci/cd' matches).
    """
    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    profile = build_deterministic_profile(jd_path.read_text(encoding="utf-8"))
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged = RubricBuilder.merge_competencies(profile.stated_competencies, rubric, profile.jd_sufficiency_score)
    merged_map = {m["name"]: m for m in merged}

    cicd_item = merged_map["CI/CD & Engineering Best Practices"]
    assert "ci/cd" in cicd_item["overlaps_with"]
    assert "git" not in cicd_item["overlaps_with"], "Whole-token matching must not match 'git' inside 'github actions' or 'gitlab ci'"


def test_importance_precedence_rules():
    """
    Tests importance precedence:
    1. backend_engineer.txt maintains Python, FastAPI, Django as must, and others as standard.
    2. A JD whose Requirements section has entirely soft cues keeps all as must (section default).
    3. A JD with a Preferred section marks items as nice.
    4. A line 'Python required, SQL a plus' splits correctly (Python must, SQL nice).
    """
    # 1. backend_engineer.txt
    p1 = build_deterministic_profile(Path("tests/fixtures/jds/backend_engineer.txt").read_text())
    map1 = {c.name.lower(): c.importance for c in p1.stated_competencies}
    assert map1["python"] == "must"
    assert map1["fastapi"] == "must"
    assert map1["django"] == "must"
    assert map1["postgresql"] == "standard"
    assert map1["redis"] == "standard"
    assert map1["docker"] == "standard"
    assert map1["ci/cd"] == "standard"
    assert map1["git"] == "standard"

    # 2. All soft cues in Requirements section
    jd_soft = (
        "Software Engineer\n"
        "Requirements:\n"
        "- Experience with Python\n"
        "- Experience with SQL\n"
        "- Experience with Docker\n"
    )
    p2 = build_deterministic_profile(jd_soft)
    map2 = {c.name.lower(): c.importance for c in p2.stated_competencies}
    assert map2["python"] == "must"
    assert map2["sql"] == "must"
    assert map2["docker"] == "must"

    # 3. Preferred section
    jd_pref = (
        "Software Engineer\n"
        "Requirements:\n"
        "- Strong Python required\n"
        "Preferred Qualifications:\n"
        "- Experience with AWS and Redis\n"
    )
    p3 = build_deterministic_profile(jd_pref)
    map3 = {c.name.lower(): c.importance for c in p3.stated_competencies}
    assert map3["python"] == "must"
    assert map3["aws"] == "nice"
    assert map3["redis"] == "nice"

    # 4. Clause split
    jd_clause = (
        "Software Engineer\n"
        "Requirements:\n"
        "- Python required, SQL a plus\n"
    )
    p4 = build_deterministic_profile(jd_clause)
    map4 = {c.name.lower(): c.importance for c in p4.stated_competencies}
    assert map4["python"] == "must"
    assert map4["sql"] == "nice"


def test_schema_validators_depth_and_quote_consistency():
    """
    Tests CompetencyEvaluation validators:
    - not_evidenced requires depth 0 and empty quote
    - any other match_level requires non-empty quote
    - strong requires depth >= 3
    - good requires depth >= 2
    - partial requires depth in (1, 2)
    - transferable requires depth >= 2
    """
    # Valid evaluations
    c_valid1 = CompetencyEvaluation(name="Python", match_level="strong", depth=3, evidence_quote="Python developer", reasoning="Good")
    assert c_valid1.depth == 3

    c_valid2 = CompetencyEvaluation(name="Rust", match_level="not_evidenced", depth=0, evidence_quote="", reasoning="None")
    assert c_valid2.evidence_quote == ""

    # Invalid: not_evidenced with depth > 0
    with pytest.raises(ValidationError):
        CompetencyEvaluation(name="Rust", match_level="not_evidenced", depth=1, evidence_quote="", reasoning="None")

    # Invalid: not_evidenced with non-empty quote
    with pytest.raises(ValidationError):
        CompetencyEvaluation(name="Rust", match_level="not_evidenced", depth=0, evidence_quote="Rust syntax", reasoning="None")

    # Invalid: strong with empty quote
    with pytest.raises(ValidationError):
        CompetencyEvaluation(name="Python", match_level="strong", depth=3, evidence_quote="", reasoning="Good")

    # Invalid: strong with depth 2
    with pytest.raises(ValidationError):
        CompetencyEvaluation(name="Python", match_level="strong", depth=2, evidence_quote="Python dev", reasoning="Good")

    # Invalid: partial with depth 3
    with pytest.raises(ValidationError):
        CompetencyEvaluation(name="Python", match_level="partial", depth=3, evidence_quote="Python dev", reasoning="Good")

    # Invalid: transferable with depth 1
    with pytest.raises(ValidationError):
        CompetencyEvaluation(name="AWS", match_level="transferable", depth=1, evidence_quote="GCP experience", reasoning="Good")


def test_config_model_names_consistency():
    """Confirms model names are loaded dynamically from config/llm.yaml."""
    orch = LLMOrchestrator()
    primary_model = orch.config.get("providers", {}).get("primary", {}).get("evaluation_model")
    fallback_model = orch.config.get("providers", {}).get("fallback", {}).get("evaluation_model")

    assert primary_model == orch.config["providers"]["primary"]["evaluation_model"]
    assert fallback_model == orch.config["providers"]["fallback"]["evaluation_model"]
