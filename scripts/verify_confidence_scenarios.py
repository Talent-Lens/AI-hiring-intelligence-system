#!/usr/bin/env python3
"""
scripts/verify_confidence_scenarios.py
Evaluates confidence across test scenarios:
  1. 0/8 unverified quotes (100% verified)
  2. 1/8 unverified quotes (87.5% verified)
  3. 3/8 unverified quotes (62.5% verified, 37.5% unverified >= 25% threshold)
  4. 4/8 unverified quotes (50.0% verified, 50.0% unverified >= 50% threshold)
  5. Sparse JD (< 6 competencies / sufficiency < 40)
  6. Legacy mode (no LLM)
Prints every component value and config parameters.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.llm.schemas import CandidateEvaluation, EvaluatedCompetency, ResumeProfile
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.confidence import evaluate_confidence
from NLP_Engine.decision.scorer import load_scoring_config


def make_eval_with_unverified(total: int, unverified_count: int) -> CandidateEvaluation:
    comps = []
    for i in range(total):
        is_unver = (i < unverified_count)
        comps.append(EvaluatedCompetency(
            name=f"skill_{i+1}",
            source="stated",
            importance="must" if i < 3 else "standard",
            match_level="good",
            depth=3,
            evidence_quote=f"Evidenced quote for skill {i+1}",
            quote_verified=not is_unver,
            verification_source="candidate_evaluator" if not is_unver else None,
            reasoning=f"Reasoning for skill {i+1}",
            chunk_similarity=0.85 if not is_unver else 0.0,
            agreement="agree"
        ))
    return CandidateEvaluation(
        filename_or_id="conf_test.pdf",
        engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=[f"skill_{i+1}" for i in range(total)], stated_location="Bengaluru"),
        competency_evaluations=comps
    )


def main():
    cfg = load_scoring_config()
    conf_cfg = cfg.get("confidence", {})
    weights = conf_cfg.get("weights", {
        "jd_sufficiency": 0.30,
        "verification_pass_rate": 0.30,
        "legacy_agreement_rate": 0.20,
        "resume_completeness": 0.20
    })
    cutoffs = conf_cfg.get("cutoffs", {"high": 0.75, "medium": 0.50, "low": 0.0})
    caps = cfg.get("caps", {})

    print("=== CONFIDENCE SCORING CONFIGURATION PARAMETERS ===")
    print(f"Weights: {weights}")
    print(f"Cutoffs: {cutoffs}")
    print(f"Sparse JD threshold: {caps.get('sparse_jd_sufficiency_threshold', 40.0)}")
    print(f"Unverified medium cap threshold: {conf_cfg.get('unverified_medium_threshold', 0.25)}")
    print(f"Unverified low cap threshold:    {conf_cfg.get('unverified_low_threshold', 0.50)}")
    print("\nFormula / Calculation Logic:")
    print("  norm_suff   = jd_sufficiency / 100.0")
    print("  norm_verif  = verified_quotes / total_evidenced_quotes")
    print("  norm_agree  = legacy_agreement_rate")
    print("  completeness = (min(1.0, len(text)/1200) * 0.5) + (min(1.0, len(sections)/4) * 0.5)")
    print("  raw_conf    = 0.30*norm_suff + 0.30*norm_verif + 0.20*norm_agree + 0.20*completeness")
    print("  Base Label  = 'high' if raw >= 0.75 else ('medium' if raw >= 0.50 else 'low')")
    print("  Caps:")
    print("    - If unverified_share >= 0.50 -> label = 'low'")
    print("    - Else if unverified_share >= 0.25 and label == 'high' -> label = 'medium'")
    print("    - If jd_sufficiency < sparse_threshold and label == 'high' -> label = 'medium'")
    print("    - Legacy mode -> conf_score=0.35, label='low', needs_review=True\n")

    # Standard resume facts for testing
    standard_facts = ResumeFacts(
        total_experience=3.5,
        tenure_range=(3.5, 3.5),
        year_only_dates=False,
        raw_text="Substantial resume text with full descriptions of experience, projects, skills, education. " * 20,
        sections_found=["experience", "skills", "projects", "education"]
    )

    scenarios = [
        ("0/8 unverified (100% verified)", make_eval_with_unverified(8, 0), standard_facts, 85.0, "llm", 0.0, 1.0),
        ("1/8 unverified (12.5% unverified)", make_eval_with_unverified(8, 1), standard_facts, 85.0, "llm", 1.0/8, 7.0/8),
        ("3/8 unverified (37.5% unverified)", make_eval_with_unverified(8, 3), standard_facts, 85.0, "llm", 3.0/8, 5.0/8),
        ("4/8 unverified (50.0% unverified)", make_eval_with_unverified(8, 4), standard_facts, 85.0, "llm", 4.0/8, 4.0/8),
        ("Sparse JD (< 6 comps / suff 35)", make_eval_with_unverified(4, 0), standard_facts, 35.0, "llm", 0.0, 1.0),
        ("Legacy mode (no LLM)", None, standard_facts, 85.0, "legacy", 0.0, 0.0),
    ]

    header = f"{'Scenario':<34} | {'Suff':<5} | {'Verif%':<7} | {'Agree%':<7} | {'Comp%':<6} | {'RawConf':<8} | {'Cap Applied':<20} | {'Final':<6} | {'Label':<7} | {'Review'}"
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for name, ceval, facts, suff, emode, unver_share, ver_rate in scenarios:
        score, label, review = evaluate_confidence(
            candidate_eval=ceval,
            resume_facts=facts,
            jd_sufficiency=suff,
            engine_mode=emode,
            config=cfg,
            legacy_agreement_rate=0.85
        )

        if emode == "legacy":
            suff_s = "N/A"
            ver_s = "N/A"
            agr_s = "N/A"
            comp_s = "N/A"
            raw_s = "0.35"
            cap_s = "Legacy fixed low"
        else:
            w_suff = 0.30
            w_ver = 0.30
            w_agr = 0.20
            w_com = 0.20
            suff_val = suff / 100.0
            ver_val = ver_rate
            agr_val = 0.85
            comp_val = 1.0
            raw_val = (w_suff * suff_val) + (w_ver * ver_val) + (w_agr * agr_val) + (w_com * comp_val)
            suff_s = f"{suff_val:.2f}"
            ver_s = f"{ver_val:.2f}"
            agr_s = f"{agr_val:.2f}"
            comp_s = f"{comp_val:.2f}"
            raw_s = f"{raw_val:.2f}"

            if unver_share >= 0.50:
                cap_s = f"Unverified >=50% (->low)"
            elif unver_share >= 0.25:
                cap_s = f"Unverified >=25% (->med)"
            elif suff < 40.0:
                cap_s = f"Sparse JD <40 (->med)"
            else:
                cap_s = "None (Within High)"

        print(f"{name:<34} | {suff_s:<5} | {ver_s:<7} | {agr_s:<7} | {comp_s:<6} | {raw_s:<8} | {cap_s:<20} | {score:<6.2f} | {label:<7} | {review}")

    print("=" * len(header))


if __name__ == "__main__":
    main()
