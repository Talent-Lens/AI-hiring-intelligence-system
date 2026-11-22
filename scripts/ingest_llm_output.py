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
from NLP_Engine.llm.schemas import ResumeAssessment, ConfidenceInputs, CompetencyEvaluation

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

    # 2. Validate against ResumeAssessment after stripping untrusted verification fields
    cleaned_dict = strip_untrusted_llm_fields(parsed_dict)
    try:
        assessment = ResumeAssessment.model_validate(cleaned_dict)
    except ValidationError as e:
        raise ValueError(f"Schema Validation Failure against ResumeAssessment:\n{e}") from e

    # 3. Load unredacted resume and reconstruct PII mapping
    raw_resume = extract_text_from_file(str(r_path))
    embedded_urls = extract_hyperlinks_from_file(str(r_path))
    _, pii_mapping = PIIRedactor.redact(
        raw_resume,
        filename=r_path.name,
        embedded_urls=embedded_urls
    )

    # 4. Load JD and merge competencies
    jd_text = j_path.read_text(encoding="utf-8")
    profile = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(profile.role_family, profile.seniority, profile.title)
    merged_competencies = RubricBuilder.merge_competencies(
        profile.stated_competencies, rubric, profile.jd_sufficiency_score
    )

    # 5. Quote Verification & Offline Repair/Downgrade
    quote_verifier = QuoteVerifier()
    flags = {}
    total_evidenced = 0
    verified_count = 0

    downgrade_ladder = {
        "strong": "good",
        "good": "partial",
        "partial": "not_evidenced",
        "transferable": "not_evidenced"
    }

    # Semantic chunk check & legacy skills
    chunk_matches = compute_chunk_semantic_matches(raw_resume, merged_competencies)
    legacy_extracted_skills = {s.lower() for s in extract_skills(raw_resume)}
    comp_meta_map = {c["name"].lower(): c for c in merged_competencies}

    rows = []
    agreements_count = 0

    for item in assessment.competency_evaluations:
        c_name = item.name
        c_name_lower = c_name.lower().strip()
        meta = comp_meta_map.get(c_name_lower, {})

        is_not_evidenced = (item.match_level.lower() == "not_evidenced")
        raw_quote = item.evidence_quote.strip()

        quote_verified = False
        if is_not_evidenced or not raw_quote:
            quote_verified = True
        else:
            total_evidenced += 1
            verified, score, span = quote_verifier.verify_quote(raw_quote, raw_resume, pii_mapping)
            if verified:
                quote_verified = True
                verified_count += 1
            else:
                # Offline downgrade logic
                prev_level = item.match_level.lower()
                new_level = downgrade_ladder.get(prev_level, "not_evidenced")
                item.match_level = new_level
                item.depth = max(0, item.depth - 1)
                flags.setdefault("unverified_quote_downgrades", []).append(
                    {"competency": c_name, "original_quote": raw_quote, "downgraded_to": new_level}
                )

        # Chunk similarity
        c_sim = chunk_matches.get(c_name, {}).get("similarity", 0.0)

        # Legacy agreement check
        alt_names = [a.lower() for a in meta.get("acceptable_alternatives", [])]
        legacy_has_skill = (c_name_lower in legacy_extracted_skills) or any(a in legacy_extracted_skills for a in alt_names)
        llm_positive = item.match_level.lower() in ("strong", "good")

        if llm_positive and not legacy_has_skill and c_sim < 0.40:
            agreement_status = "DISAGREE (LLM Strong/Good, Legacy Absent)"
            flags.setdefault("llm_strong_but_legacy_absent", []).append(c_name)
        elif not llm_positive and legacy_has_skill:
            agreement_status = "DISAGREE (Legacy Present, LLM Unrated)"
            flags.setdefault("legacy_present_but_llm_not_evidenced", []).append(c_name)
        else:
            agreement_status = "AGREE"
            agreements_count += 1

        rows.append({
            "competency": c_name,
            "source": meta.get("source", "stated"),
            "importance": meta.get("importance", "standard"),
            "rating": item.match_level,
            "depth": item.depth,
            "quote": raw_quote,
            "verified": quote_verified,
            "legacy_agreement": agreement_status
        })

    pass_rate = (verified_count / total_evidenced) if total_evidenced > 0 else 1.0
    agreement_rate = (agreements_count / len(rows)) if rows else 1.0

    sections_found = [s for s in ["experience", "education", "projects", "skills", "summary"] if re.search(r'\b' + s + r'\b', raw_resume.lower())]

    confidence_inputs = ConfidenceInputs(
        jd_sufficiency=profile.jd_sufficiency_score,
        verification_pass_rate=round(pass_rate, 3),
        legacy_agreement_rate=round(agreement_rate, 3),
        resume_word_count=len(raw_resume.split()),
        sections_found=sections_found
    )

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
