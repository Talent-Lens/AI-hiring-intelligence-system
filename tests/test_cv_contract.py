import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from main import process_resumes
from CV_Engine.interview_evaluator import calculate_multifactor_verdict
from NLP_Engine.llm.base_provider import LLMProvider
from NLP_Engine.llm.orchestrator import LLMOrchestrator

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
JD_PATH = FIXTURES_DIR / "jds" / "backend_engineer.txt"
RESUME_PATH = FIXTURES_DIR / "resumes" / "synthetic_strong_backend.txt"


class ScriptedProvider(LLMProvider):
    def __init__(self, assessment_dict: dict):
        super().__init__("scripted_prov", {})
        self.assessment_dict = assessment_dict

    def generate_structured(self, prompt, system_prompt, schema, task_name, model_override=None):
        obj = schema.model_validate(self.assessment_dict)
        usage = {"latency_ms": 10.0, "input_tokens": 100, "output_tokens": 50, "model": "mock", "provider": self.name}
        return obj, usage


def test_cv_contract_process_resumes_llm_off():
    jd_text = JD_PATH.read_text(encoding="utf-8")
    results, pool = process_resumes(jd_text, [str(RESUME_PATH)], return_pool=True, use_llm=False)
    
    assert len(results) == 1
    cand = results[0]
    
    # Contract invariant: final_score must be a float between 0.0 and 1.0
    assert "final_score" in cand
    assert isinstance(cand["final_score"], (int, float))
    assert 0.0 <= cand["final_score"] <= 1.0
    
    # Shape checks: all legacy contract keys present
    for key in ["rule_score", "semantic_score", "match_category", "matched_required", "missing_required", "rank"]:
        assert key in cand


def test_cv_contract_process_resumes_llm_on_mocked():
    jd_text = JD_PATH.read_text(encoding="utf-8")
    
    # Verbatim quote matches line 2 of synthetic_strong_backend.txt:
    # "Developed backend microservices using Python and FastAPI."
    mock_data = {
        "resume_profile": {"education": [], "roles": [], "projects": [], "technologies": ["Python", "FastAPI"]},
        "competency_evaluations": [
            {
                "name": "Python",
                "match_level": "strong",
                "depth": 3,
                "evidence_quote": "Developed backend microservices using Python and FastAPI.",
                "reasoning": "Strong production Python development."
            }
        ]
    }
    
    mock_orchestrator = LLMOrchestrator(providers=[ScriptedProvider(mock_data)])
    mock_orchestrator.cache_enabled = False
    
    with patch("NLP_Engine.evaluation.candidate_evaluator.LLMOrchestrator", return_value=mock_orchestrator):
        results, pool = process_resumes(jd_text, [str(RESUME_PATH)], return_pool=True, use_llm=True)
        
        assert len(results) == 1
        cand = results[0]
        
        assert "final_score" in cand
        assert isinstance(cand["final_score"], (int, float))
        assert 0.0 <= cand["final_score"] <= 1.0
        
        # Decision layer contract
        assert "decision" in cand
        assert "fit_score" in cand["decision"]
        assert 0.0 <= cand["decision"]["fit_score"] <= 100.0


def test_cv_contract_multifactor_verdict_shape():
    for score in [0.0, 0.25, 0.55, 0.75, 1.0]:
        verdict = calculate_multifactor_verdict(
            resume_nlp_score=score,
            spoken_answer_score=0.8,
            visual_confidence_score=75.0,
            is_written_mode=False
        )
        assert "final_hiring_score" in verdict
        assert "verdict" in verdict
        assert "verdict_badge" in verdict
        assert "recommendation" in verdict
        assert "signal_breakdown" in verdict
        assert verdict["signal_breakdown"]["resume_nlp_score_pct"] == round(score * 100, 1)


def test_process_resumes_never_raises_on_invalid_files(tmp_path):
    bad_file = tmp_path / "corrupted.xyz"
    bad_file.write_text("not a valid resume format", encoding="utf-8")
    
    jd_text = "Software Engineer"
    results, pool = process_resumes(jd_text, [str(bad_file)], return_pool=True, use_llm=False)
    
    assert results == []
    assert pool["parse_failure_count"] >= 1
    assert len(pool["parse_failures"]) >= 1
    assert "corrupted.xyz" in pool["parse_failures"][0]["filename"]
