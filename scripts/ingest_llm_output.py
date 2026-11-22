# scripts/ingest_llm_output.py
import os
import sys
import json
import re
import argparse
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pydantic import ValidationError
import copy
from NLP_Engine.utils import extract_text_from_file, extract_hyperlinks_from_file
from NLP_Engine.core.pii_redactor import PIIRedactor
from NLP_Engine.verification.quote_verifier import QuoteVerifier
from NLP_Engine.core.chunk_semantic import compute_chunk_semantic_matches
from NLP_Engine.skill_extractor import extract_skills
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply, strip_markdown_fences_and_prose

def strip_untrusted_llm_fields(data: dict) -> dict:
    """Strips unknown or injected verification fields (quote_verified, verification_source, quote_span) from LLM input."""
    if not isinstance(data, dict):
        return data
    cleaned = copy.deepcopy(data)
    valid_keys = set(CompetencyEvaluation.model_fields.keys())
    if "competency_evaluations" in cleaned and isinstance(cleaned["competency_evaluations"], list):
        stripped_evals = []
        for item in cleaned["competency_evaluations"]:
            if isinstance(item, dict):
                stripped_item = {k: v for k, v in item.items() if k in valid_keys}
                stripped_evals.append(stripped_item)
            else:
                stripped_evals.append(item)
        cleaned["competency_evaluations"] = stripped_evals
    return cleaned

def strip_markdown_fences_and_prose(raw_content: str) -> str:
    """Extracts raw JSON content from markdown code fences or surrounding prose."""
    text = raw_content.strip()
    # Check for ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    else:
        # Locate outermost JSON object {...}
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            text = text[first_brace:last_brace + 1].strip()
    return text

def ingest_llm_output(resume_path: str, jd_path: str, json_path: str) -> dict:
    r_path = Path(resume_path)
    j_path = Path(jd_path)
    ans_path = Path(json_path)

    if not r_path.exists():
        raise FileNotFoundError(f"Resume file '{resume_path}' does not exist.")
    if not j_path.exists():
        raise FileNotFoundError(f"JD file '{jd_path}' does not exist.")
    if not ans_path.exists():
        raise FileNotFoundError(f"Model output file '{json_path}' does not exist.")

    raw_file_content = ans_path.read_text(encoding="utf-8")
    cleaned_json_text = strip_markdown_fences_and_prose(raw_file_content)

    # 1. Parse JSON
    try:
        parsed_dict = json.loads(cleaned_json_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in '{json_path}': {e}") from e

    # 2. Load unredacted resume and reconstruct PII mapping
    raw_resume = extract_text_from_file(str(r_path))
    embedded_urls = extract_hyperlinks_from_file(str(r_path))
    _, pii_mapping = PIIRedactor.redact(
        raw_resume,
        filename=r_path.name,
        embedded_urls=embedded_urls
    )

    # 3. Load JD and merge competencies
    jd_text = j_path.read_text(encoding="utf-8")
    profile = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged_competencies = RubricBuilder.merge_competencies(
        profile.stated_competencies, rubric, profile.jd_sufficiency_score
    )

    # 4. Evaluate via the single production evaluate_from_reply
    cand_eval = evaluate_from_reply(
        reply_json_or_dict=parsed_dict,
        resume_text=raw_resume,
        jd_profile=profile,
        merged_competencies=merged_competencies,
        pii_mapping=pii_mapping,
        filename=r_path.name,
        verification_source_name="ingest_verifier"
    )

    rows = []
    for item in cand_eval.competency_evaluations:
        rows.append({
            "competency": item.name,
            "source": item.source,
            "importance": item.importance,
            "rating": item.match_level,
            "depth": item.depth,
            "quote": item.evidence_quote,
            "verified": item.quote_verified,
            "legacy_agreement": item.agreement
        })

    flags = cand_eval.flags
    confidence_inputs = cand_eval.confidence_inputs
    pass_rate = confidence_inputs.verification_pass_rate if confidence_inputs else 1.0
    agreement_rate = confidence_inputs.legacy_agreement_rate if confidence_inputs else 1.0
    total_evidenced = sum(1 for r in rows if r["rating"] != "not_evidenced")
    verified_count = sum(1 for r in rows if r["verified"] and r["rating"] != "not_evidenced")
    agreements_count = sum(1 for r in rows if r["legacy_agreement"] == "agree")

    # 6. Format and Print Results Table
    print("=" * 140)
    print("INGESTED CANDIDATE ASSESSMENT & VERIFICATION RESULTS")
    print("=" * 140)
    fmt = "{:<32} | {:<8} | {:<10} | {:<13} | {:<5} | {:<9} | {:<35} | {}"
    print(fmt.format("Competency", "Source", "Importance", "Rating", "Depth", "Verified", "Legacy Agreement", "Evidence Quote"))
    print("-" * 140)
    for r in rows:
        q_trunc = (r["quote"][:30] + "...") if len(r["quote"]) > 30 else r["quote"]
        if not q_trunc:
            q_trunc = "(none)"
        ver_str = "YES" if r["verified"] else "NO (DOWN)"
        print(fmt.format(
            r["competency"][:32],
            r["source"],
            r["importance"],
            r["rating"],
            r["depth"],
            ver_str,
            r["legacy_agreement"][:35],
            q_trunc
        ))

    print("\n" + "=" * 140)
    print(f"VERIFICATION PASS RATE: {verified_count}/{total_evidenced} ({pass_rate * 100:.1f}%)")
    print(f"LEGACY AGREEMENT RATE: {agreements_count}/{len(rows)} ({agreement_rate * 100:.1f}%)")
    print(f"FLAGS: {json.dumps(flags, indent=2)}")
    print(f"CONFIDENCE INPUTS: {confidence_inputs.model_dump_json(indent=2)}")
    print("=" * 140)

    return {
        "rows": rows,
        "verification_pass_rate": pass_rate,
        "flags": flags,
        "confidence_inputs": confidence_inputs
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and verify model reply saved from chat")
    parser.add_argument("resume", help="Path to original candidate resume")
    parser.add_argument("jd", help="Path to target job description")
    parser.add_argument("json_file", help="Path to saved model reply JSON")
    args = parser.parse_args()

    try:
        ingest_llm_output(args.resume, args.jd, args.json_file)
    except Exception as err:
        print(f"Ingest Error: {err}", file=sys.stderr)
        sys.exit(1)
