# NLP_Engine/decision/decision_builder.py
import copy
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

ALLOWED_VERIFICATION_SOURCES = ("candidate_evaluator", "ingest_verifier")
DOWNGRADE_LADDER = {
    "strong": "good",
    "good": "partial",
    "partial": "not_evidenced",
    "transferable": "not_evidenced"
}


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
            confidence_raw=0.35,
            confidence_score=0.35,
            confidence_label="low",
            caps_applied=["legacy_engine_mode"],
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
    raw_comp_evals = getattr(candidate_evaluation, "competency_evaluations", []) if hasattr(candidate_evaluation, "competency_evaluations") else (candidate_evaluation.get("competency_evaluations", []) if isinstance(candidate_evaluation, dict) else [])

    # Sanitize evaluations under strict quote verification policy
    comp_evals = []
    unverified_claims_names = []
    model_claims_count = 0
    unverified_claims_count = 0

    for comp in raw_comp_evals:
        if hasattr(comp, "model_copy"):
            c = comp.model_copy(deep=True)
        elif isinstance(comp, dict):
            c = copy.deepcopy(comp)
        else:
            c = copy.copy(comp)

        match_level = getattr(c, "match_level", c.get("match_level", "not_evidenced") if isinstance(c, dict) else "not_evidenced")
        initial_claimed_level = getattr(comp, "model_claimed_level", None) or match_level
        depth = float(getattr(c, "depth", c.get("depth", 0) if isinstance(c, dict) else 0))
        quote = getattr(c, "evidence_quote", c.get("evidence_quote", "") if isinstance(c, dict) else "")
        quote_verified = getattr(c, "quote_verified", c.get("quote_verified", False) if isinstance(c, dict) else False)
        verif_src = getattr(c, "verification_source", c.get("verification_source", None) if isinstance(c, dict) else None)
        c_name = getattr(c, "name", c.get("name", "") if isinstance(c, dict) else "")

        def _set(item, key, val):
            if isinstance(item, dict):
                item[key] = val
            else:
                setattr(item, key, val)

        unverified_policy = str(cfg.get("unverified_claim_policy", "zero_credit")).lower().strip()
        is_verified = (quote_verified is True) and (verif_src in ALLOWED_VERIFICATION_SOURCES)

        if initial_claimed_level != "not_evidenced":
            model_claims_count += 1
            if not is_verified or (initial_claimed_level == "strong" and (not quote or not str(quote).strip())):
                unverified_claims_count += 1

        if match_level != "not_evidenced":
            if not is_verified:
                unverified_claims_names.append(c_name)
                _set(c, "model_claimed_level", match_level)
                _set(c, "model_claimed_depth", int(depth))
                if unverified_policy == "ladder":
                    downgraded_level = DOWNGRADE_LADDER.get(match_level, "not_evidenced")
                    _set(c, "match_level", downgraded_level)
                    new_depth = max(0, depth - 1) if downgraded_level != "not_evidenced" else 0
                    _set(c, "depth", new_depth)
                else:  # "zero_credit" default
                    _set(c, "match_level", "not_evidenced")
                    _set(c, "depth", 0)
                _set(c, "quote_verified", False)
                _set(c, "verification_source", None)
                _set(c, "evidence_quote", "")
                _set(c, "quote_span", None)
            else:
                # Strong match with empty quote rule
                if match_level == "strong" and (not quote or not str(quote).strip()):
                    unverified_claims_names.append(c_name)
                    _set(c, "model_claimed_level", match_level)
                    _set(c, "model_claimed_depth", int(depth))
                    _set(c, "match_level", "not_evidenced")
                    _set(c, "depth", 0)
                    _set(c, "quote_verified", False)
                    _set(c, "verification_source", None)
                    _set(c, "evidence_quote", "")
                    _set(c, "quote_span", None)
        else:
            _set(c, "evidence_quote", "")
            _set(c, "quote_span", None)
            _set(c, "quote_verified", False)
            _set(c, "verification_source", None)

        comp_evals.append(c)

    if model_claims_count > 0:
        pre_unverified_share = unverified_claims_count / float(model_claims_count)
        pre_verification_pass_rate = (model_claims_count - unverified_claims_count) / float(model_claims_count)
    else:
        pre_unverified_share = 0.0
        pre_verification_pass_rate = 1.0

    # Wrap sanitized evaluations into an evaluation container for flags and confidence
    eval_for_flags = candidate_evaluation
    if candidate_evaluation is not None:
        if hasattr(candidate_evaluation, "competency_evaluations"):
            candidate_evaluation.competency_evaluations = comp_evals
        if hasattr(candidate_evaluation, "model_copy"):
            eval_for_flags = candidate_evaluation.model_copy(update={"competency_evaluations": comp_evals})
        elif isinstance(candidate_evaluation, dict):
            eval_for_flags = copy.deepcopy(candidate_evaluation)
            eval_for_flags["competency_evaluations"] = comp_evals
        elif hasattr(candidate_evaluation, "competency_evaluations"):
            eval_for_flags = copy.copy(candidate_evaluation)
            eval_for_flags.competency_evaluations = comp_evals

    score_bd = compute_scores(
        merged_competencies=merged_competencies,
        candidate_evaluations=comp_evals,
        resume_facts=resume_facts,
        legacy_result=legacy_result,
        seniority=seniority,
        config=cfg
    )

    eligibility_res = check_eligibility(constraints, resume_facts, config=cfg)
    flags = evaluate_flags(
        eval_for_flags,
        resume_facts,
        jd_sufficiency,
        seniority,
        engine_mode="llm",
        config=cfg,
        unverified_claims_names=unverified_claims_names
    )

    # Confidence calculation
    conf_res = evaluate_confidence(
        candidate_eval=eval_for_flags,
        eligibility=eligibility_res,
        jd_sufficiency=jd_sufficiency,
        resume_facts=resume_facts,
        flags=flags,
        engine_mode="llm",
        config=cfg,
        unverified_share=pre_unverified_share,
        verification_pass_rate=pre_verification_pass_rate
    )
    conf_raw = conf_res.confidence_raw
    conf_score = conf_res.confidence
    conf_label = conf_res.confidence_label
    caps_applied = conf_res.caps_applied
    needs_review = conf_res.needs_review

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
            caps_applied.append(f"must_have_multi_unmet_cap ({unmet_stated_must_count})")
        else:
            caps_applied.append(f"must_have_multi_unmet ({unmet_stated_must_count})")
    elif unmet_stated_must_count == 1:
        if tier == Recommendation.ADVANCE:
            tier = Recommendation.CONSIDER
            caps_applied.append("must_have_single_unmet_cap")
        else:
            caps_applied.append("must_have_single_unmet")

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
        confidence_raw=conf_raw,
        confidence_score=conf_score,
        confidence_label=conf_label,
        caps_applied=caps_applied,
        needs_review=needs_review,
        score_breakdown=score_bd,
        eligibility=eligibility_res,
        strengths=strengths,
        concerns=concerns,
        verdict=verdict,
        flags=flags,
        engine_mode=engine_mode
    )
