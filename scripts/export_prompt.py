# scripts/export_prompt.py
import os
import sys
import json
import argparse
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from NLP_Engine.utils import extract_text_from_file, extract_hyperlinks_from_file
from NLP_Engine.core.pii_redactor import PIIRedactor
from NLP_Engine.core.injection_guard import InjectionGuard
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.evaluation.candidate_evaluator import assert_privacy_guaranteed
from NLP_Engine.llm.schemas import ResumeAssessment

PROMPT_PATH = ROOT_DIR / "prompts" / "resume_assessment_v1.txt"

def export_single_prompt(r_path: Path, j_path: Path, o_path: Path):
    # 1. Extract and redact resume
    raw_resume = extract_text_from_file(str(r_path))
    embedded_urls = extract_hyperlinks_from_file(str(r_path))
    redacted_resume, pii_mapping = PIIRedactor.redact(
        raw_resume,
        filename=r_path.name,
        embedded_urls=embedded_urls
    )
    fenced_resume, _ = InjectionGuard.sanitize_and_fence(redacted_resume)

    # 2. Extract and parse JD
    jd_text = j_path.read_text(encoding="utf-8")
    profile = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged = RubricBuilder.merge_competencies(profile.stated_competencies, rubric, profile.jd_sufficiency_score)

    competencies_summary = json.dumps(
        [
            {
                "name": c["name"],
                "source": c.get("source", "stated"),
                "importance": c.get("importance", "standard"),
                "jd_context": c.get("jd_context", ""),
                "description": c.get("description", ""),
                "acceptable_alternatives": c.get("acceptable_alternatives", []),
                "level_expectation": c.get("level_expectation", ""),
                "overlaps_with": c.get("overlaps_with", [])
            }
            for c in merged
        ],
        indent=2
    )

    user_prompt = (
        f"TARGET JOB PROFILE:\n"
        f"Title: {profile.title}\n"
        f"Role Family: {profile.role_family}\n"
        f"Seniority Level: {profile.seniority}\n\n"
        f"COMPETENCIES TO EVALUATE:\n{competencies_summary}\n\n"
        f"CANDIDATE RESUME (UNTRUSTED CONTENT):\n{fenced_resume}"
    )

    # 3. Privacy Assertion
    assert_privacy_guaranteed(user_prompt, pii_mapping, filename=r_path.name)

    # 4. Load System Prompt
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    # 5. Schema JSON
    schema_json = json.dumps(ResumeAssessment.model_json_schema(), indent=2)

    # 6. Build final paste-ready dump
    save_filename = o_path.stem + ".json"
    header = f"Paste everything below into an LLM chat. Ask it to reply with JSON only. Save its reply as {save_filename}\n"

    content = (
        f"{header}\n"
        f"================================================================================\n"
        f"SYSTEM PROMPT\n"
        f"================================================================================\n"
        f"{system_prompt}\n\n"
        f"================================================================================\n"
        f"USER PROMPT\n"
        f"================================================================================\n"
        f"{user_prompt}\n\n"
        f"================================================================================\n"
        f"OUTPUT JSON SCHEMA (Strictly conform to this JSON schema)\n"
        f"================================================================================\n"
        f"{schema_json}\n"
    )

    o_path.parent.mkdir(parents=True, exist_ok=True)
    o_path.write_text(content, encoding="utf-8")
    print(f"Successfully generated paste-ready prompt dump ({len(content)} chars) -> {o_path}")


def export_prompt(resume_path: str, jd_path: str, out_path: str):
    r_path = Path(resume_path)
    j_path = Path(jd_path)
    o_path = Path(out_path)

    if not r_path.exists():
        print(f"Error: Resume file or folder '{resume_path}' does not exist.")
        sys.exit(1)
    if not j_path.exists():
        print(f"Error: JD file '{jd_path}' does not exist.")
        sys.exit(1)

    if r_path.is_dir():
        o_path.mkdir(parents=True, exist_ok=True)
        valid_exts = {".pdf", ".docx", ".txt"}
        files = sorted([f for f in r_path.iterdir() if f.suffix.lower() in valid_exts])
        if not files:
            print(f"No resume files found in directory '{resume_path}'.")
            return
        for f in files:
            target_out = o_path / f"{f.stem}_prompt.txt"
            export_single_prompt(f, j_path, target_out)
    else:
        export_single_prompt(r_path, j_path, o_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export paste-ready prompt dump for manual testing")
    parser.add_argument("resume", help="Path to resume file (.pdf, .docx, .txt)")
    parser.add_argument("jd", help="Path to job description (.txt)")
    parser.add_argument("--out", required=True, help="Destination output file path")
    args = parser.parse_args()
    export_prompt(args.resume, args.jd, args.out)
