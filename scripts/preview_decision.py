#!/usr/bin/env python3
"""
scripts/preview_decision.py
Preview recruiter-ready CandidateDecision from an evaluation JSON and JD path,
or directly score an ingested model reply from scripts/ingest_llm_output.py.

Usage:
  python scripts/preview_decision.py tests/fixtures/evaluations/eval_strong_backend.json tests/fixtures/jds/backend_engineer.txt
  python scripts/preview_decision.py tests/fixtures/evaluations/eval_intern_projects.json tests/fixtures/jds/hackerrank_sde_intern.txt
  python scripts/preview_decision.py --from-ingest <ingest_json> <resume_path> <jd_path>
"""
import sys
import os
import json
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from NLP_Engine.llm.schemas import CandidateEvaluation
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.utils import extract_text_from_file


def format_decision_human_readable(decision_dict: dict, eval_id: str, jd_name: str) -> str:
    lines = []
    lines.append("=" * 80)
    lines.append(f"CANDIDATE DECISION PREVIEW: {eval_id} vs {jd_name}")
    lines.append("=" * 80)

    rec = decision_dict.get("recommendation", "UNKNOWN").upper()
    fit = decision_dict.get("fit_score", 0.0)
    conf_lbl = decision_dict.get("confidence_label", "unknown").upper()
    conf_val = decision_dict.get("confidence_score", 0.0)
    review = decision_dict.get("needs_review", False)

    lines.append(f"  * Recommendation Tier: {rec}")
    lines.append(f"  * Fit Score:           {fit:.2f} / 100")
    lines.append(f"  * Confidence:          {conf_lbl} ({conf_val:.2f})")
    lines.append(f"  * Needs Review:        {review}")
    lines.append(f"  * Engine Mode:         {decision_dict.get('engine_mode', 'llm')}")
    lines.append("")

    # Score breakdown
    sb = decision_dict.get("score_breakdown", {})
    lines.append("  [Score Breakdown Component Details]")
    lines.append(f"    - Coverage:          {sb.get('coverage', 0):.4f} (weight={sb.get('coverage_weight', 0):.2f})")
    lines.append(f"    - Depth Quality:     {sb.get('depth_quality', 0):.4f} (weight={sb.get('depth_quality_weight', 0):.2f})")
    lines.append(f"    - Level Fit:         {sb.get('level_fit', 0):.4f} (weight={sb.get('level_fit_weight', 0):.2f})")
    lines.append(f"    - Legacy Signal:     {sb.get('legacy_signal', 0):.4f} (weight={sb.get('legacy_signal_weight', 0):.2f})")
    lines.append(f"    - Tenure Midpoint:   {sb.get('tenure_midpoint', 0):.1f} yrs (range: {sb.get('tenure_range', [0,0])})")
    lines.append("")

    # Eligibility
    el = decision_dict.get("eligibility", {})
    lines.append(f"  [Eligibility Checks] (Passed Overall: {el.get('passed', True)})")
    for item in el.get("items", []):
        status_sym = "[PASS]" if item.get("status") == "pass" else ("[FAIL]" if item.get("status") == "fail" else "[UNKNOWN]")
        hard_str = "HARD" if item.get("is_hard") else "SOFT"
        lines.append(f"    {status_sym} ({hard_str}) {item.get('source_line')} -> {item.get('reasoning')}")
    lines.append("")

    # Strengths
    lines.append("  [Top Evidence-Grounded Strengths]")
    strengths = decision_dict.get("strengths", [])
    if strengths:
        for s in strengths:
            q = f"\"{s.get('quote')}\"" if s.get('quote') else "No direct quote"
            span = f"span={s.get('quote_span')}" if s.get('quote_span') else ""
            lines.append(f"    + {s.get('competency_name')} [{s.get('rating_or_depth')}]: {q} {span}")
    else:
        lines.append("    (No verified high-depth strengths identified)")
    lines.append("")

    # Concerns
    lines.append("  [Top Concerns & Evidence Gaps]")
    concerns = decision_dict.get("concerns", [])
    if concerns:
        for c in concerns:
            c_name = c.get('competency_name')
            if not c_name:
                lines.append(f"    - {c.get('reasoning')}")
            else:
                q = f"\"{c.get('quote')}\"" if c.get('quote') else ""
                lines.append(f"    - {c_name} [{c.get('rating_or_depth')}]: {c.get('reasoning')} {q}")
    else:
        lines.append("    (No critical concerns identified)")
    lines.append("")

    # Flags
    flags = decision_dict.get("flags", [])
    lines.append(f"  [Audit Flags] ({len(flags)} active)")
    for f in flags:
        lines.append(f"    ! [{f.get('severity').upper()}] {f.get('id')}: {f.get('message')}")
    lines.append("")

    # Verdict
    lines.append(f"  [Final Recruiter Verdict]")
    lines.append(f"    \"{decision_dict.get('verdict')}\"")
    lines.append("=" * 80)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Preview CandidateDecision from CandidateEvaluation or ingest JSON.")
    parser.add_argument("eval_json", nargs="?", help="Path to evaluation JSON fixture")
    parser.add_argument("jd_path", nargs="?", help="Path to JD text file")
    parser.add_argument("--legacy", action="store_true", help="Force legacy decision mode")
    parser.add_argument("--from-ingest", nargs=3, metavar=("INGEST_JSON", "RESUME_PATH", "JD_PATH"),
                        help="Score an ingested model reply: --from-ingest <ingest_json> <resume_path> <jd_path>")
    parser.add_argument("--json", action="store_true", help="Print raw JSON only")

    args = parser.parse_args()

    scoring_cfg = load_scoring_config()

    if args.from_ingest:
        ingest_file, resume_file, jd_file = args.from_ingest
        ingest_path = Path(ingest_file)
        resume_path = Path(resume_file)
        jd_path = Path(jd_file)

        if not ingest_path.exists() or not resume_path.exists() or not jd_path.exists():
            print("Error: One or more input files do not exist.")
            sys.exit(1)

        ingest_data = json.loads(ingest_path.read_text(encoding="utf-8"))
        jd_text = jd_path.read_text(encoding="utf-8")
        resume_text = extract_text_from_file(str(resume_path))

        # Reconstruct CandidateEvaluation from ingest data
        cand_eval = CandidateEvaluation.model_validate(ingest_data.get("evaluation", ingest_data))
        eval_id = ingest_path.name
        jd_name = jd_path.name

        # Verify all quotes against the actual resume file text
        from NLP_Engine.verification.quote_verifier import QuoteVerifier
        verifier = QuoteVerifier()
        for comp in cand_eval.competency_evaluations:
            if comp.evidence_quote and comp.match_level != "not_evidenced":
                verified, score, span = verifier.verify_quote(comp.evidence_quote, resume_text)
                comp.quote_verified = bool(verified)
                comp.quote_span = span if verified else None
                comp.verification_source = "ingest_verifier" if verified else None
                if not verified:
                    downgrade_ladder = {
                        "strong": "good",
                        "good": "partial",
                        "partial": "not_evidenced",
                        "transferable": "not_evidenced"
                    }
                    comp.match_level = downgrade_ladder.get(comp.match_level, "not_evidenced")
                    comp.depth = max(0, comp.depth - 1)
            else:
                comp.quote_verified = False
                comp.quote_span = None
                comp.verification_source = None
    else:
        if not args.eval_json or not args.jd_path:
            parser.print_help()
            sys.exit(1)

        eval_path = Path(args.eval_json)
        jd_path = Path(args.jd_path)
        if not eval_path.exists() or not jd_path.exists():
            print(f"Error: {eval_path} or {jd_path} not found.")
            sys.exit(1)

        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        cand_eval = CandidateEvaluation.model_validate(eval_data)
        jd_text = jd_path.read_text(encoding="utf-8")
        eval_id = eval_path.name

        # Mark fixture quotes with verified_fixture source so trusted fixtures pass verification source check
        for comp in cand_eval.competency_evaluations:
            if comp.quote_verified and not comp.verification_source:
                comp.verification_source = "verified_fixture"
        jd_name = jd_path.name

        # If resume_text was not loaded from an external file, synthesize raw_text from evaluation fixture
        text_parts = []
        prof_dict = eval_data.get("resume_profile", {})
        if prof_dict.get("education"):
            text_parts.append("EDUCATION:\n" + "\n".join(prof_dict["education"]))
        if prof_dict.get("roles"):
            role_lines = []
            for r in prof_dict["roles"]:
                title = r.get("title", "")
                comp = r.get("company", "")
                dates = r.get("tenure_dates", r.get("dates", ""))
                resps = " ".join(r.get("responsibilities", [r.get("scope", "")]))
                role_lines.append(f"{title} at {comp} ({dates}): {resps}")
            text_parts.append("EXPERIENCE:\n" + "\n".join(role_lines))
        if prof_dict.get("projects"):
            proj_lines = []
            for p in prof_dict["projects"]:
                p_name = p.get("name", "")
                p_desc = p.get("description", "")
                proj_lines.append(f"{p_name}: {p_desc}")
            text_parts.append("PROJECTS:\n" + "\n".join(proj_lines))
        if prof_dict.get("technologies"):
            text_parts.append("SKILLS:\n" + ", ".join(prof_dict["technologies"]))
        if prof_dict.get("stated_location"):
            text_parts.append(f"Location: {prof_dict['stated_location']}")
        if prof_dict.get("stated_availability"):
            text_parts.append(f"Availability: {prof_dict['stated_availability']}")
        for c in eval_data.get("competency_evaluations", []):
            if c.get("evidence_quote"):
                text_parts.append(c["evidence_quote"])
        resume_text = "\n\n".join(text_parts)

    jd_profile = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_profile.role_family, jd_profile.seniority, jd_profile.title)
    merged = RubricBuilder.merge_competencies(jd_profile.stated_competencies, rubric, jd_profile.jd_sufficiency_score)

    # Derive resume facts from profile if available
    prof = getattr(cand_eval, "resume_profile", None)
    prof_dict = eval_data.get("resume_profile", {}) if 'eval_data' in locals() else {}
    roles_list = prof_dict.get("roles", [])
    tenure_months = 0
    for r_item in roles_list:
        if isinstance(r_item, dict):
            tenure_months += r_item.get("tenure_months", 0) or 0
        else:
            tenure_months += getattr(r_item, "tenure_months", 0) or 0
    tenure_years = round(tenure_months / 12.0, 1)

    if tenure_years == 0.0 and resume_text:
        from NLP_Engine.experience_extractor import calculate_total_experience
        calc_res = calculate_total_experience(resume_text)
        tenure_years = float(calc_res.get("years", 0.0))

    resume_facts = ResumeFacts(
        total_experience=tenure_years,
        tenure_range=(tenure_years, tenure_years),
        tenure_source="calculated" if tenure_years > 0 else "none",
        year_only_dates=False,
        stated_availability=getattr(prof, "stated_availability", None) if prof else None,
        stated_location=getattr(prof, "stated_location", None) if prof else None,
        raw_text=resume_text
    )

    legacy_result = {
        "final_score": 0.75 if tenure_years > 1 else 0.50,
        "rule_score": 0.70 if tenure_years > 1 else 0.40,
        "semantic_score": 0.80 if tenure_years > 1 else 0.60,
        "rule_score_applicable": True,
        "total_experience": tenure_years
    }

    mode = "legacy" if args.legacy else getattr(cand_eval, "engine_mode", "llm")

    decision = build_decision(
        jd_profile=jd_profile,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=resume_facts,
        legacy_result=legacy_result,
        engine_mode=mode,
        config=scoring_cfg
    )

    dec_dict = decision.model_dump()
    if args.json:
        print(json.dumps(dec_dict, indent=2))
    else:
        print(format_decision_human_readable(dec_dict, eval_id, jd_name))
        print("\n[Raw JSON Representation]")
        print(json.dumps(dec_dict, indent=2))


if __name__ == "__main__":
    main()
