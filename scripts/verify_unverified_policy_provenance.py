#!/usr/bin/env python3
"""
scripts/verify_unverified_policy_provenance.py
Prints per-competency tables for invented-quotes ingest run under both policies:
1. zero_credit (default)
2. ladder (downgrade ladder)
Columns: name, source, importance, effective weight, model-claimed level, scored level, credit, depth
"""
import sys
import json
import copy
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from NLP_Engine.llm.schemas import CandidateEvaluation
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.decision.schemas import ResumeFacts

def run_provenance_for_policy(policy_name: str):
    cfg = load_scoring_config()
    cfg["unverified_claim_policy"] = policy_name

    jd_path = ROOT_DIR / "tests" / "fixtures" / "jds" / "backend_engineer.txt"
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    fix_path = ROOT_DIR / "tests" / "fixtures" / "evaluations" / "ingest_synthetic_invented_quotes.json"
    with open(fix_path, "r", encoding="utf-8") as f:
        eval_dict = json.load(f)

    jd_prof = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)

    eval_data = eval_dict.get("evaluation", eval_dict)
    cand_eval = CandidateEvaluation(**eval_data)

    facts = ResumeFacts(
        total_experience=3.7,
        tenure_range=(3.7, 3.7),
        raw_text="Extensive engineering experience with backend systems. " * 30,
        sections_found=["experience", "skills", "projects", "education"]
    )

    dec = build_decision(
        jd_profile=jd_prof,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=facts,
        legacy_result={"final_score": 0.85, "rule_score": 0.85},
        config=cfg
    )

    sb = dec.score_breakdown
    eval_map = {c.name.lower().strip(): c for c in cand_eval.competency_evaluations}

    print("=" * 125)
    print(f"INVENTED-QUOTES INGEST RUN UNDER POLICY: '{policy_name.upper()}'")
    print("=" * 125)
    print(f"Fit Score: {dec.fit_score:.2f} | Tier: {dec.recommendation.value} | Confidence: {dec.confidence_score:.2f} ({dec.confidence_label})")
    print(f"Coverage: {sb.coverage:.4f} | DepthQuality: {sb.depth_quality:.4f} | LevelFit: {sb.level_fit:.4f} | LegacySignal: {sb.legacy_signal:.4f}")
    flags_list = [f.id for f in dec.flags]
    print(f"Flags: {flags_list}")
    print("-" * 125)

    headers = [
        "Competency Name", "Source", "Importance", "Eff W",
        "Model-Claimed", "Scored Level", "Credit", "Depth"
    ]
    fmt = "{:<32} {:<9} {:<10} {:>6} {:<15} {:<15} {:>6} {:>5}"
    print(fmt.format(*headers))
    print("-" * 125)

    for comp in merged:
        c_name = comp["name"]
        c_low = c_name.lower().strip()
        source = comp.get("source", "stated")
        imp = comp.get("importance", "standard")
        eff_w = sb.weights_used.get(c_name, 2.0)
        c_credit = sb.per_competency_credit.get(c_name, 0.0)

        ev = eval_map.get(c_low)
        if ev:
            claimed_lvl = getattr(ev, "model_claimed_level", None) or ev.match_level
            scored_lvl = ev.match_level
            scored_d = ev.depth
        else:
            claimed_lvl = "N/A"
            scored_lvl = "not_evidenced"
            scored_d = 0

        print(fmt.format(
            c_name[:32], source, imp, f"{eff_w:.1f}",
            str(claimed_lvl), str(scored_lvl), f"{c_credit:.2f}", scored_d
        ))

    print("=" * 125)
    print()

def main():
    run_provenance_for_policy("zero_credit")
    run_provenance_for_policy("ladder")

if __name__ == "__main__":
    main()
