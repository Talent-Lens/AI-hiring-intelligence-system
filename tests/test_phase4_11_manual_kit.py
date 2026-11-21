# tests/test_phase4_11_manual_kit.py
import re
import json
import pytest
from pathlib import Path
from pydantic import BaseModel, ConfigDict, ValidationError

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.llm.schemas import ResumeAssessment, CompetencyEvaluation
from NLP_Engine.llm.base_provider import ModelNotFound, LLMProvider
from NLP_Engine.llm.orchestrator import LLMOrchestrator
from scripts.ingest_llm_output import ingest_llm_output, strip_markdown_fences_and_prose

ROOT_DIR = Path(__file__).resolve().parent.parent

def test_system_prompt_json_examples_schema_conformance():
    """
    Parses every JSON example in prompts/resume_assessment_v1.txt against ResumeAssessment
    and CompetencyEvaluation, failing if any unknown fields exist (extra='forbid').
    """
    prompt_file = ROOT_DIR / "prompts" / "resume_assessment_v1.txt"
    assert prompt_file.exists()
    content = prompt_file.read_text(encoding="utf-8")

    # 1. Test full ResumeAssessment JSON block
    full_json_match = re.search(r"```json\s*([\s\S]*?)\s*```", content)
    assert full_json_match is not None, "Full ResumeAssessment example block missing in system prompt"
    full_json_str = full_json_match.group(1).strip()
    full_data = json.loads(full_json_str)

    class StrictResumeAssessment(ResumeAssessment):
        model_config = ConfigDict(extra="forbid")

    validated_assessment = StrictResumeAssessment.model_validate(full_data)
    assert len(validated_assessment.competency_evaluations) == 2
    assert validated_assessment.resume_profile.roles[0].company == "Krypton Dynamics"

    # 2. Test individual few-shot JSON blocks
    # Match standalone {...} blocks following Example labels
    json_blocks = re.findall(r"(?m)^\{\s*\n\s*\"name\":[\s\S]*?\n\}", content)
    assert len(json_blocks) == 4, f"Expected 4 few-shot evaluation blocks, found {len(json_blocks)}"

    class StrictCompetencyEvaluation(CompetencyEvaluation):
        model_config = ConfigDict(extra="forbid")

    for block in json_blocks:
        comp_dict = json.loads(block)
        # Asserts no unknown fields (such as competency_id)
        assert "competency_id" not in comp_dict
        assert "name" in comp_dict
        assert "match_level" in comp_dict
        assert "depth" in comp_dict
        assert "evidence_quote" in comp_dict
        assert "reasoning" in comp_dict
        evaluated = StrictCompetencyEvaluation.model_validate(comp_dict)
        assert evaluated.name != ""

@pytest.mark.private
def test_system_prompt_has_zero_contamination_v1_3():
    """Scans system prompt against all resumes in uploads/ to ensure zero 6-gram contamination."""
    prompt_file = ROOT_DIR / "prompts" / "resume_assessment_v1.txt"
    system_prompt = prompt_file.read_text(encoding="utf-8")

    def get_word_n_grams(text: str, n: int = 6):
        clean_words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        return set(" ".join(clean_words[i:i + n]) for i in range(len(clean_words) - n + 1))

    prompt_6grams = get_word_n_grams(system_prompt, 6)
    uploads_dir = ROOT_DIR / "uploads"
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

def test_ingest_valid_json_accepted(tmp_path):
    """Verifies that a well-formed JSON file is parsed, validated, and verified."""
    resume_path = ROOT_DIR / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

    valid_payload = {
        "resume_profile": {
            "education": ["Bachelor of Science in Computer Science — Washington State University"],
            "roles": [],
            "projects": [],
            "technologies": ["Python", "FastAPI"],
            "level_signals": ["Senior Software Engineer"]
        },
        "competency_evaluations": [
            {
                "name": "Python",
                "match_level": "strong",
                "depth": 3,
                "evidence_quote": "Architected high-throughput REST APIs using Python, FastAPI, and Redis caching for 50,000 active users.",
                "reasoning": "Evidenced in candidate profile"
            },
            {
                "name": "Docker",
                "match_level": "not_evidenced",
                "depth": 0,
                "evidence_quote": "",
                "reasoning": "No docker experience mentioned"
            }
        ]
    }

    json_file = tmp_path / "valid_model_reply.json"
    json_file.write_text(json.dumps(valid_payload), encoding="utf-8")

    res = ingest_llm_output(str(resume_path), str(jd_path), str(json_file))
    assert res["verification_pass_rate"] == 1.0
    assert len(res["rows"]) == 2

def test_ingest_json_wrapped_in_markdown_fences_and_prose(tmp_path):
    """Verifies stripping markdown fences and surrounding chat prose."""
    resume_path = ROOT_DIR / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

    wrapped_content = (
        "Here is the evaluation you requested:\n\n"
        "```json\n"
        "{\n"
        '  "resume_profile": {\n'
        '    "education": ["Computer Science"],\n'
        '    "roles": [],\n'
        '    "projects": [],\n'
        '    "technologies": ["Python"]\n'
        "  },\n"
        '  "competency_evaluations": [\n'
        "    {\n"
        '      "name": "Python",\n'
        '      "match_level": "good",\n'
        '      "depth": 2,\n'
        '      "evidence_quote": "Architected high-throughput REST APIs using Python, FastAPI, and Redis caching for 50,000 active users.",\n'
        '      "reasoning": "Present in skills"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n\n"
        "I hope this helps your evaluation!"
    )

    json_file = tmp_path / "wrapped_reply.json"
    json_file.write_text(wrapped_content, encoding="utf-8")

    res = ingest_llm_output(str(resume_path), str(jd_path), str(json_file))
    assert len(res["rows"]) == 1
    assert res["rows"][0]["competency"] == "Python"
    assert res["rows"][0]["verified"] is True

def test_ingest_fake_quote_flagged_and_downgraded(tmp_path):
    """Verifies that an unverified / hallucinated quote is downgraded and recorded in flags."""
    resume_path = ROOT_DIR / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

    payload_with_fake_quote = {
        "resume_profile": {
            "education": [],
            "roles": [],
            "projects": [],
            "technologies": []
        },
        "competency_evaluations": [
            {
                "name": "Django",
                "match_level": "strong",
                "depth": 3,
                "evidence_quote": "Architected Mars Rover flight controllers using Django in 1995",
                "reasoning": "Fake quote not present in resume"
            }
        ]
    }

    json_file = tmp_path / "fake_quote.json"
    json_file.write_text(json.dumps(payload_with_fake_quote), encoding="utf-8")

    res = ingest_llm_output(str(resume_path), str(jd_path), str(json_file))
    assert res["verification_pass_rate"] == 0.0
    # Down from strong to good, depth 3 to 2
    assert res["rows"][0]["rating"] == "good"
    assert res["rows"][0]["depth"] == 2
    assert res["rows"][0]["verified"] is False
    assert "unverified_quote_downgrades" in res["flags"]

def test_ingest_invalid_enum_or_missing_field_rejected(tmp_path):
    """Verifies that schema violations (bad enum or missing required fields) raise clear errors."""
    resume_path = ROOT_DIR / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

    bad_enum_payload = {
        "resume_profile": {"technologies": []},
        "competency_evaluations": [
            {
                "name": "Python",
                "match_level": "legendary_expert", # Invalid enum value
                "depth": 4,
                "evidence_quote": "Python",
                "reasoning": "Invalid enum"
            }
        ]
    }

    json_file = tmp_path / "bad_enum.json"
    json_file.write_text(json.dumps(bad_enum_payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Schema Validation Failure"):
        ingest_llm_output(str(resume_path), str(jd_path), str(json_file))

def test_ingest_truncated_json_rejected(tmp_path):
    """Verifies that truncated JSON raises ValueError."""
    resume_path = ROOT_DIR / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

    truncated_content = '{\n  "resume_profile": {\n    "education": ["Computer Sci'
    json_file = tmp_path / "truncated.json"
    json_file.write_text(truncated_content, encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        ingest_llm_output(str(resume_path), str(jd_path), str(json_file))

def test_ingest_quote_with_redaction_restoration(tmp_path):
    """
    Verifies that a quote referencing a redacted placeholder [CANDIDATE_NAME_1]
    is un-redacted back to original candidate text during quote verification.
    """
    resume_path = ROOT_DIR / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

    payload_with_placeholder = {
        "resume_profile": {"technologies": []},
        "competency_evaluations": [
            {
                "name": "Python",
                "match_level": "good",
                "depth": 2,
                # Model references the placeholder as seen in the redacted prompt
                "evidence_quote": "[CANDIDATE_NAME] Email: alex.morgan.synth@example.com",
                "reasoning": "Header references candidate"
            }
        ]
    }

    json_file = tmp_path / "placeholder_quote.json"
    json_file.write_text(json.dumps(payload_with_placeholder), encoding="utf-8")

    res = ingest_llm_output(str(resume_path), str(jd_path), str(json_file))
    # Un-redacting [CANDIDATE_NAME_1] matches candidate's name in original resume
    assert res["rows"][0]["verified"] is True
    assert res["verification_pass_rate"] == 1.0

def test_model_not_found_failover():
    """Verifies that ModelNotFound does not retry and fails over immediately to next provider."""
    class FailingNotFoundProvider(LLMProvider):
        def __init__(self, name: str):
            super().__init__(name, {})
            self.call_count = 0

        def generate_structured(self, prompt, system_prompt, schema, task_name, model_override=None):
            self.call_count += 1
            raise ModelNotFound("Model retired or not found", model="gemini-retired-model", provider=self.name)

    class WorkingFallbackProvider(LLMProvider):
        def __init__(self, name: str):
            super().__init__(name, {})
            self.call_count = 0

        def generate_structured(self, prompt, system_prompt, schema, task_name, model_override=None):
            self.call_count += 1
            sample = {
                "resume_profile": {"technologies": []},
                "competency_evaluations": []
            }
            return schema.model_validate(sample), {"model": "working-model", "latency_ms": 2.0}

    orch = LLMOrchestrator()
    p1 = FailingNotFoundProvider("prov1_not_found")
    p2 = WorkingFallbackProvider("prov2_working")
    orch.providers = [p1, p2]

    res, usage = orch.execute_structured(
        prompt="Test prompt",
        system_prompt="Test system",
        schema=ResumeAssessment,
        task_name="test_model_not_found"
    )

    # p1 must be called exactly ONCE (zero retries on ModelNotFound)
    assert p1.call_count == 1
    # p2 must be called and succeed
    assert p2.call_count == 1
    assert usage["model"] == "working-model"
