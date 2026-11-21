# scripts/preview_candidate_eval.py
import os
import re
import json
import sys
import argparse
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from NLP_Engine.jd.jd_profile import build_jd_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.evaluation.candidate_evaluator import evaluate_candidate, extract_text_from_source
from NLP_Engine.llm.orchestrator import LLMOrchestrator
from NLP_Engine.llm.base_provider import LLMProvider

class MockAssessmentProvider(LLMProvider):
    def __init__(self, name: str = "mock_eval"):
        super().__init__(name, {})

    def generate_structured(self, prompt, system_prompt, schema, task_name, model_override=None):
        if task_name == "jd_profile":
            clean_text = prompt.replace("Please analyze this Job Description and produce the JDProfile:\n\n", "").strip()
            from NLP_Engine.jd.jd_profile import build_deterministic_profile
            profile = build_deterministic_profile(clean_text)
            usage = {"latency_ms": 10.0, "input_tokens": 100, "output_tokens": 50, "model": "mock", "provider": self.name}
            return profile, usage

        if task_name == "resume_assessment":
            # Extract competencies dynamically from prompt
            competencies_to_eval = []
            if "COMPETENCIES TO EVALUATE:\n" in prompt and "\n\nCANDIDATE RESUME" in prompt:
                comp_block = prompt.split("COMPETENCIES TO EVALUATE:\n")[1].split("\n\nCANDIDATE RESUME")[0].strip()
                try:
                    competencies_to_eval = json.loads(comp_block)
                except Exception:
                    pass

            # Resume text snippet
            resume_text = ""
            if "CANDIDATE RESUME" in prompt:
                resume_text = prompt.split("CANDIDATE RESUME")[1]

            eval_list = []
            for c in competencies_to_eval:
                c_name = c.get("name", "Skill")
                c_lower = c_name.lower()
                # Simple presence check for realistic mock evaluation
                if c_lower in resume_text.lower():
                    # Find a sentence containing the skill
                    found_sentence = ""
                    for s in resume_text.split("."):
                        if c_lower in s.lower() and len(s.strip().split()) >= 3:
                            found_sentence = s.strip()
                            break
                    if not found_sentence:
                        found_sentence = f"Demonstrated practical knowledge in {c_name}"

                    eval_list.append({
                        "name": c_name,
                        "match_level": "strong",
                        "depth": 2,
                        "evidence_quote": found_sentence[:150],
                        "reasoning": f"Simulated mock detection grounded in resume text for {c_name}."
                    })
                else:
                    eval_list.append({
                        "name": c_name,
                        "match_level": "not_evidenced",
                        "depth": 0,
                        "evidence_quote": "",
                        "reasoning": f"Simulated mock absence: no mentions of {c_name} found in resume."
                    })

            mock_data = {
                "resume_profile": {
                    "education": ["B.Tech Computer Science (2023-2027)"],
                    "roles": [
                        {
                            "title": "Software Engineering Intern",
                            "company": "Tech Corp",
                            "dates": "April 2026 - Present",
                            "scope": "Backend services and data processing",
                            "technologies": ["Python", "FastAPI", "PostgreSQL", "Docker"],
                            "impact": "Delivered high-throughput APIs and validation rules"
                        }
                    ],
                    "projects": [
                        {
                            "name": "AI Hiring Intelligence System",
                            "description": "Resume parsing and hybrid scoring",
                            "technologies": ["Python", "FastAPI", "Docker", "spaCy"],
                            "outcome": "Integrated with video analysis pipelines"
                        }
                    ],
                    "technologies": ["Python", "PostgreSQL", "FastAPI", "Docker", "Git"],
                    "level_signals": ["Internship delivery", "Production deployment"]
                },
                "competency_evaluations": eval_list
            }
            obj = schema.model_validate(mock_data)
            usage = {
                "latency_ms": 25.0,
                "input_tokens": 1250,
                "output_tokens": 420,
                "model": "mock-assessment-model",
                "provider": self.name
            }
            return obj, usage

def preview_candidate_eval(resume_file: str, jd_file: str, mock_mode: bool = False):
    r_path = Path(resume_file)
    j_path = Path(jd_file)

    if not r_path.exists():
        print(f"Error: Resume file '{resume_file}' not found.")
        sys.exit(1)
    if not j_path.exists():
        print(f"Error: JD file '{jd_file}' not found.")
        sys.exit(1)

    with open(j_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    is_live = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")) and not mock_mode

    print("=" * 85)
    if is_live:
        print(f"HIREVISION CANDIDATE COMPETENCY EVALUATION (LIVE ENGINE)")
    else:
        print(f"[MOCK, NOT A REAL EVALUATION] HIREVISION CANDIDATE COMPETENCY EVALUATION")
    print(f"Resume: {r_path.name} | JD: {j_path.name}")
    print("=" * 85)

    if is_live:
        orchestrator = LLMOrchestrator()
        mode_str = "Live LLM Provider API"
    else:
        mock_prov = MockAssessmentProvider()
        orchestrator = LLMOrchestrator(providers=[mock_prov])
        orchestrator.cache_enabled = False
        mode_str = "Mock Provider Mode (Simulation / No API Key)"

    print(f"[Execution Mode]: {mode_str}\n")

    # 1. Build JD Profile & Rubric
    jd_profile = build_jd_profile(jd_text, orchestrator=orchestrator)
    rubric = RubricBuilder.select_rubric(
        role_family=jd_profile.role_family,
        seniority=jd_profile.seniority,
        title=jd_profile.title,
        orchestrator=orchestrator
    )
    merged_comps = RubricBuilder.merge_competencies(
        stated_competencies=jd_profile.stated_competencies,
        rubric=rubric,
        sufficiency_score=jd_profile.jd_sufficiency_score
    )

    # 2. Evaluate Candidate
    evaluation = evaluate_candidate(
        resume_path_or_text=str(r_path),
        merged_competencies=merged_comps,
        jd_profile=jd_profile,
        orchestrator=orchestrator
    )

    # 3. Print Results Table
    print(f"{'Competency':<30} | {'Source':<8} | {'Rating':<13} | {'Depth':<5} | {'Verified':<8} | {'Legacy Agreement':<20}")
    print("-" * 95)

    for item in evaluation.competency_evaluations:
        v_str = "YES" if item.quote_verified else "NO"
        print(
            f"{item.name[:28]:<30} | "
            f"{item.source:<8} | "
            f"{item.match_level:<13} | "
            f"{item.depth:<5} | "
            f"{v_str:<8} | "
            f"{item.agreement:<20}"
        )
        if item.evidence_quote:
            print(f"   Quote: \"{item.evidence_quote[:75]}...\" (Span: {item.quote_span})")

    # 4. Summary & Telemetry
    print("\n" + "=" * 85)
    print("EVALUATION METRICS & CONFIDENCE INPUTS:")
    ci = evaluation.confidence_inputs
    if ci:
        if is_live:
            print(f"  * Verification Pass Rate: {ci.verification_pass_rate * 100:.1f}%")
            print(f"  * Legacy Agreement Rate:  {ci.legacy_agreement_rate * 100:.1f}%")
        else:
            print(f"  * Verification Pass Rate: [MOCK - NOT APPLICABLE IN SIMULATION]")
            print(f"  * Legacy Agreement Rate:  [MOCK - NOT APPLICABLE IN SIMULATION]")
        print(f"  * JD Sufficiency Score:   {ci.jd_sufficiency} / 100")
        print(f"  * Resume Word Count:      {ci.resume_word_count} words")
        print(f"  * Sections Found:         {', '.join(ci.sections_found)}")
    print(f"  * Flags Detected:         {evaluation.flags}")
    print(f"  * LLM Telemetry:          Provider: {evaluation.usage.get('provider')}, "
          f"Model: {evaluation.usage.get('model')}, "
          f"Latency: {evaluation.usage.get('latency_ms', 0):.1f}ms, "
          f"Tokens: In={evaluation.usage.get('input_tokens')}, Out={evaluation.usage.get('output_tokens')}")
    print("=" * 85)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Candidate Competency Profile against JD")
    parser.add_argument("resume", help="Path to candidate resume file")
    parser.add_argument("jd", help="Path to job description file")
    parser.add_argument("--mock", action="store_true", help="Force mock evaluation mode")
    args = parser.parse_args()

    preview_candidate_eval(args.resume, args.jd, mock_mode=args.mock)
