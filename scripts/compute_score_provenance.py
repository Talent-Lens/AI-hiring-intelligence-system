#!/usr/bin/env python3
"""
scripts/compute_score_provenance.py
Prints per-competency tables with exact weights, credits, depths, depth factors,
and score breakdowns for:
(1) Verbatim ingest run (78.31)
(2) Invented-quotes ingest run (70.17)
(3) eval_intern_projects.json vs hackerrank_sde_intern.txt
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.llm.schemas import CandidateEvaluation
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.scorer import compute_scores, load_scoring_config
from NLP_Engine.decision.schemas import ResumeFacts

cfg = load_scoring_config()


def print_provenance_table(title: str, jd_text: str, eval_data: dict, python_state: tuple = None, tenure: float = 3.7, legacy: float = 0.85):
    print("=" * 100)
    print(title)
    print("=" * 100)

    jd_prof = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)

    cand_eval = CandidateEvaluation(**eval_data)
    if python_state:
        m_level, d_val, q_ver, v_src = python_state
        for c in cand_eval.competency_evaluations:
            if c.name.lower() == "python":
                c.match_level = m_level
                c.depth = d_val
                c.quote_verified = q_ver
                c.verification_source = v_src

    scores = compute_scores(
        candidate_eval=cand_eval,
        merged_competencies=merged,
        resume_facts=ResumeFacts(total_experience=tenure, tenure_range=(tenure, tenure)),
        legacy_result={"final_score": legacy, "rule_score": legacy},
        seniority=jd_prof.seniority,
        config=cfg
    )

    eval_map = {c.name.lower().strip(): c for c in cand_eval.competency_evaluations}

    headers = [
        "Competency Name", "Source", "Importance", "Base W", "Discount",
        "Eff W", "Match Level", "Credit", "Depth", "Depth Factor"
    ]
    fmt = "{:<32} {:<9} {:<10} {:>6} {:>8} {:>6} {:<14} {:>6} {:>5} {:>12}"
    print(fmt.format(*headers))
    print("-" * 105)

    sum_eff_w = 0.0
    sum_credit_w = 0.0
    sum_depth_w = 0.0

    for comp in merged:
        name = comp["name"]
        src = comp["source"]
        imp = comp["importance"]
        base_w = comp["weight"]
        overlaps = comp.get("overlaps_with", [])
        disc = 0.5 if (src == "inferred" and overlaps) else 1.0
        eff_w = base_w * disc

        ev = eval_map.get(name.lower().strip())
        m_level = getattr(ev, "match_level", "not_evidenced") if ev else "not_evidenced"
        depth = getattr(ev, "depth", 0) if ev else 0
        credit = scores.per_competency_credit.get(name, 0.0)
        expected_d = cfg.get("expected_depth", {}).get(jd_prof.seniority.lower(), 3.0)
        df = min(1.0, depth / expected_d) if expected_d > 0 else 1.0

        sum_eff_w += eff_w
        sum_credit_w += eff_w * credit
        sum_depth_w += eff_w * df

        print(fmt.format(
            name[:32], src, imp, f"{base_w:.1f}", f"{disc:.1f}",
            f"{eff_w:.3f}", m_level, f"{credit:.2f}", f"{depth}", f"{df:.4f}"
        ))

    print("-" * 105)
    print(fmt.format(
        "SUMS", "", "", "", "",
        f"{sum_eff_w:.3f}", "", f"{sum_credit_w:.4f}", "", f"{sum_depth_w:.4f}"
    ))
    print("")
    print("Score Components:")
    print(f"  Coverage:       {sum_credit_w:.4f} / {sum_eff_w:.4f} = {scores.coverage:.4f} (weight={scores.coverage_weight})")
    print(f"  Depth Quality:  {sum_depth_w:.4f} / {sum_eff_w:.4f} = {scores.depth_quality:.4f} (weight={scores.depth_quality_weight})")
    print(f"  Level Fit:      {scores.level_fit:.4f} (weight={scores.level_fit_weight})")
    print(f"  Legacy Signal:  {scores.legacy_signal:.4f} (weight={scores.legacy_signal_weight})")
    tier = "advance" if scores.fit_score >= 75.0 else ("consider" if scores.fit_score >= 55.0 else ("hold" if scores.fit_score >= 35.0 else "not_a_fit"))
    print(f"  FIT SCORE:      {scores.fit_score:.2f} / 100")
    print(f"  TIER:           {tier.upper()}\n")


def main():
    jd_backend = Path("tests/fixtures/jds/backend_engineer.txt").read_text(encoding="utf-8")
    with open("tests/fixtures/evaluations/eval_strong_backend.json", "r", encoding="utf-8") as f:
        base_backend = json.load(f)

    # 1. Verbatim ingest run (78.31)
    print_provenance_table(
        "1. VERBATIM INGEST RUN (Python at 'good', Depth 3, Credit 0.8)",
        jd_backend, base_backend, python_state=("good", 3, True, "ingest_verifier"),
        tenure=3.7, legacy=0.85
    )

    # 2. Invented-quotes ingest run (70.17)
    print_provenance_table(
        "2. INVENTED-QUOTES INGEST RUN (Python unverified -> 'not_evidenced', Depth 0, Credit 0.0)",
        jd_backend, base_backend, python_state=("not_evidenced", 0, False, None),
        tenure=3.7, legacy=0.85
    )

    # 3. eval_intern_projects.json vs hackerrank_sde_intern.txt
    jd_intern = Path("tests/fixtures/jds/hackerrank_sde_intern.txt").read_text(encoding="utf-8")
    with open("tests/fixtures/evaluations/eval_intern_projects.json", "r", encoding="utf-8") as f:
        eval_intern = json.load(f)

    print_provenance_table(
        "3. eval_intern_projects.json vs hackerrank_sde_intern.txt",
        jd_intern, eval_intern, python_state=None,
        tenure=0.0, legacy=0.70
    )


if __name__ == "__main__":
    main()
