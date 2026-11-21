# NLP_Engine/decision/decision_builder.py
from typing import List, Dict, Any, Optional
from .schemas import (
    CandidateDecision,
    Recommendation,
    ScoreBreakdown,
    EligibilityResult,
    ResumeFacts
)
from .scorer import compute_scores, load_scoring_config
from .eligibility_checker import check_eligibility
from .confidence import compute_confidence, evaluate_confidence
from .flags import evaluate_flags
from .text_builder import build_insights, build_verdict


def build_decision(
    jd_profile: Any,
    merged_competencies: List[Dict[str, Any]],
    candidate_evaluation: Any,
    resume_facts: Any,
    legacy_result: Dict[str, Any],
    engine_mode: str = "llm",
    config: Optional[dict] = None
) -> CandidateDecision:
    """
    Constructs a deterministic, recruiter-ready CandidateDecision.
    Explicitly operates only on evaluated skills, tenure facts, and rubric weights.
    Does NOT receive candidate name, college, photo, or personal identifiers.
    """
    cfg = config or load_scoring_config()
    tc = cfg.get("tier_cutoffs", {"advance": 75.0, "consider": 55.0, "hold": 35.0, "not_a_fit": 0.0})
    caps = cfg.get("caps", {})
    must_have_thresh = int(caps.get("must_have_unmet_threshold", 2))
    legacy_cap = caps.get("legacy_mode_tier_cap", "consider")

    seniority = getattr(jd_profile, "seniority", "mid") if hasattr(jd_profile, "seniority") else (jd_profile.get("seniority", "mid") if isinstance(jd_profile, dict) else "mid")
    role_title = getattr(jd_profile, "title", "Software Engineer") if hasattr(jd_profile, "title") else (jd_profile.get("title", "Software Engineer") if isinstance(jd_profile, dict) else "Software Engineer")
    jd_sufficiency = float(getattr(jd_profile, "jd_sufficiency_score", 80.0) if hasattr(jd_profile, "jd_sufficiency_score") else (jd_profile.get("jd_sufficiency_score", 80.0) if isinstance(jd_profile, dict) else 80.0))
    constraints = getattr(jd_profile, "eligibility_constraints", []) if hasattr(jd_profile, "eligibility_constraints") else (jd_profile.get("eligibility_constraints", []) if isinstance(jd_profile, dict) else [])

    # Legacy Fallback Mode
    if engine_mode == "legacy":
        final_score = float(legacy_result.get("final_score", 0.0))
        # Map 0..1 to 0..100 if normalized
        fit_score = round(final_score * 100.0, 2) if final_score <= 1.0 else round(final_score, 2)

        # Cutoffs
        if fit_score >= tc["advance"]:
            tier = Recommendation.ADVANCE
        elif fit_score >= tc["consider"]:
            tier = Recommendation.CONSIDER
        elif fit_score >= tc["hold"]:
            tier = Recommendation.HOLD
        else:
            tier = Recommendation.NOT_A_FIT

        # Legacy tier cap: never exceed consider
        if tier == Recommendation.ADVANCE:
            tier = Recommendation.CONSIDER

        score_bd = ScoreBreakdown(
            coverage=round(fit_score / 100.0, 4),
            coverage_weight=0.55,
            depth_quality=round(fit_score / 100.0, 4),
            depth_quality_weight=0.20,
            level_fit=1.0,
            level_fit_weight=0.15,
            legacy_signal=round(float(legacy_result.get("rule_score", 0.5)), 4),
            legacy_signal_weight=0.10,
            fit_score=fit_score,
            tenure_midpoint=float(legacy_result.get("total_experience", 0.0)),
            tenure_range=(float(legacy_result.get("total_experience", 0.0)), float(legacy_result.get("total_experience", 0.0))),
            year_only_dates=False,
            per_competency_credit={},
            weights_used={},
            overlap_discounts_applied={},
            scoring_version="legacy"
        )

        eligibility_res = check_eligibility(constraints, resume_facts, config=cfg)
        flags = evaluate_flags(candidate_evaluation, resume_facts, jd_sufficiency, seniority, engine_mode="legacy", config=cfg)

        return CandidateDecision(
            fit_score=fit_score,
            recommendation=tier,
            confidence_score=0.35,
            confidence_label="low",
            needs_review=True,
            score_breakdown=score_bd,
            eligibility=eligibility_res,
            strengths=[],
            concerns=[],
            verdict=f"Legacy evaluation produced fit score of {fit_score}/100 with low confidence; manual review recommended.",
            flags=flags,
            engine_mode="legacy"
        )

    # Standard LLM Evaluation Mode
    comp_evals = getattr(candidate_evaluation, "competency_evaluations", []) if hasattr(candidate_evaluation, "competency_evaluations") else (candidate_evaluation.get("competency_evaluations", []) if isinstance(candidate_evaluation, dict) else [])

    score_bd = compute_scores(
        merged_competencies=merged_competencies,
        candidate_evaluations=comp_evals,
        resume_facts=resume_facts,
        legacy_result=legacy_result,
        seniority=seniority,
        config=cfg
    )

    eligibility_res = check_eligibility(constraints, resume_facts, config=cfg)
    flags = evaluate_flags(candidate_evaluation, resume_facts, jd_sufficiency, seniority, engine_mode="llm", config=cfg)

    # Confidence calculation
    conf_inputs = getattr(candidate_evaluation, "confidence_inputs", None)
    v_rate = float(getattr(conf_inputs, "verification_pass_rate", 0.85) if conf_inputs else 0.85)
    a_rate = float(getattr(conf_inputs, "legacy_agreement_rate", 0.80) if conf_inputs else 0.80)

    conf_score, conf_label, needs_review = evaluate_confidence(
        candidate_eval=candidate_evaluation,
        eligibility=eligibility_res,
        jd_sufficiency=jd_sufficiency,
        resume_facts=resume_facts,
        flags=flags,
        engine_mode="llm",
        config=cfg
    )

    # 1. Base tier from fit_score
    fit_score = score_bd.fit_score
    if fit_score >= tc["advance"]:
        tier = Recommendation.ADVANCE
    elif fit_score >= tc["consider"]:
        tier = Recommendation.CONSIDER
    elif fit_score >= tc["hold"]:
        tier = Recommendation.HOLD
    else:
        tier = Recommendation.NOT_A_FIT

    # 2. Must-have unmet cap:
    # 1 stated MUST not_evidenced caps at consider; 2+ cap at hold (transferable counts as evidence)
    eval_map = {}
    for ev in comp_evals:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        eval_map[name.lower().strip()] = ev

    unmet_stated_must_count = 0
    for comp in merged_competencies:
        if comp.get("source") == "stated" and comp.get("importance") == "must":
            c_name = comp.get("name", "").lower().strip()
            ev = eval_map.get(c_name)
            m_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
            # transferable counts as evidence, so only not_evidenced counts as unmet
            if m_level == "not_evidenced":
                unmet_stated_must_count += 1

    multi_thresh = int(caps.get("must_have_multi_unmet_threshold", caps.get("must_have_unmet_threshold", 2)))
    if unmet_stated_must_count >= multi_thresh:
        if tier in [Recommendation.ADVANCE, Recommendation.CONSIDER]:
            tier = Recommendation.HOLD
    elif unmet_stated_must_count == 1:
        if tier == Recommendation.ADVANCE:
            tier = Recommendation.CONSIDER

    # 3. Eligibility hard fail override:
    if not eligibility_res.passed:
        tier = Recommendation.NOT_ELIGIBLE

    # 4. Check if tier is within margin of a cutoff with medium or lower confidence
    margin = float(cfg.get("confidence", {}).get("near_miss_margin", 5.0))
    if conf_label in ["low", "medium"]:
        if abs(fit_score - tc["advance"]) <= margin or abs(fit_score - tc["consider"]) <= margin or abs(fit_score - tc["hold"]) <= margin:
            needs_review = True

    # 5. Build Grounded Text (strengths, concerns, verdict)
    strengths, concerns = build_insights(
        merged_competencies=merged_competencies,
        candidate_evaluations=comp_evals,
        weights_used=score_bd.weights_used,
        credits=score_bd.per_competency_credit,
        seniority=seniority,
        config=cfg
    )

    verdict = build_verdict(
        tier=tier,
        strengths=strengths,
        merged_competencies=merged_competencies,
        candidate_evaluations=comp_evals,
        seniority=seniority,
        jd_sufficiency=jd_sufficiency,
        role_title=role_title
    )

    return CandidateDecision(
        fit_score=fit_score,
        recommendation=tier,
        confidence_score=conf_score,
        confidence_label=conf_label,
        needs_review=needs_review,
        score_breakdown=score_bd,
        eligibility=eligibility_res,
        strengths=strengths,
        concerns=concerns,
        verdict=verdict,
        flags=flags,
        engine_mode=engine_mode
    )
