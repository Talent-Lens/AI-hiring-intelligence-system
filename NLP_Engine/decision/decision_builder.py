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
from .scorer import compute_scores, load_scoring_config, calculate_level_fit, calculate_legacy_signal, round_half_up
from .eligibility_checker import check_eligibility
from .confidence import compute_confidence, evaluate_confidence
from .flags import evaluate_flags
from .text_builder import build_insights, build_verdict
from .competency_classifier import (
    build_canonical_competencies_from_evaluations,
    build_canonical_competencies_from_legacy,
    canonical_taxonomy_key,
    derive_insights_from_canonical,
    detect_source_location,
    is_skills_list_quote,
)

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
        raw_text = getattr(resume_facts, "raw_text", "") if hasattr(resume_facts, "raw_text") else (resume_facts.get("raw_text", "") if isinstance(resume_facts, dict) else "")
        canonical_comps = build_canonical_competencies_from_legacy(
            merged_competencies=merged_competencies,
            demonstrated_skills=legacy_result.get("demonstrated_skills", {}),
            mentioned_only_skills=legacy_result.get("mentioned_only_skills", {}),
            resume_text=raw_text,
        )

        if merged_competencies:
            canon_names = {c["name"].lower().strip() for c in canonical_comps}
            deduped_legacy_merged = [c for c in merged_competencies if c.get("name", "").lower().strip() in canon_names]
            score_bd = compute_scores(
                merged_competencies=deduped_legacy_merged,
                candidate_evaluations=canonical_comps,
                resume_facts=resume_facts,
                legacy_result=legacy_result,
                seniority=seniority,
                config=cfg,
            )
            score_bd.scoring_version = "legacy"
            fit_score = score_bd.fit_score
        else:
            weights_cfg = cfg.get("component_weights", {
                "coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10
            })
            w_cov = float(weights_cfg.get("coverage", 0.55))
            w_dep = float(weights_cfg.get("depth_quality", 0.20))
            w_lvl = float(weights_cfg.get("level_fit", 0.15))
            w_leg = float(weights_cfg.get("legacy_signal", 0.10))
            cov = float(legacy_result.get("skill_coverage", 0.0))
            dep = float(legacy_result.get("semantic_score", 0.0))
            t_yrs = float(getattr(resume_facts, "total_experience", 0.0) if hasattr(resume_facts, "total_experience") else legacy_result.get("total_experience", 0.0))
            lvl = calculate_level_fit(seniority=seniority, tenure_years=t_yrs, config=cfg)
            leg = calculate_legacy_signal(legacy_result=legacy_result, config=cfg)
            fit_score = round_half_up(max(0.0, min(100.0, 100.0 * (w_cov * cov + w_dep * dep + w_lvl * lvl + w_leg * leg))), 2)
            score_bd = ScoreBreakdown(
                coverage=round_half_up(cov, 4),
                coverage_weight=w_cov,
                depth_quality=round_half_up(dep, 4),
                depth_quality_weight=w_dep,
                level_fit=round_half_up(lvl, 4),
                level_fit_weight=w_lvl,
                legacy_signal=round_half_up(leg, 4),
                legacy_signal_weight=w_leg,
                fit_score=fit_score,
                tenure_midpoint=t_yrs,
                tenure_range=(t_yrs, t_yrs),
                year_only_dates=False,
                per_competency_credit={},
                weights_used={},
                overlap_discounts_applied={},
                scoring_version="legacy"
            )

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

        eligibility_res = check_eligibility(constraints, resume_facts, config=cfg)
        flags = evaluate_flags(candidate_evaluation, resume_facts, jd_sufficiency, seniority, engine_mode="legacy", config=cfg)
        exp_info = {
            "total_experience": getattr(resume_facts, "total_experience", 0.0) if hasattr(resume_facts, "total_experience") else 0.0,
            "source": getattr(resume_facts, "tenure_source", "none") if hasattr(resume_facts, "tenure_source") else "none",
        }
        canonical_ins = derive_insights_from_canonical(
            canonical_comps,
            role_title=role_title,
            seniority=seniority,
            merged_competencies=merged_competencies,
            experience_info=exp_info,
        )
        score_components = {
            "coverage": score_bd.coverage,
            "depth_quality": score_bd.depth_quality,
            "level_fit": score_bd.level_fit,
            "legacy_signal": score_bd.legacy_signal,
            "coverage_weight": score_bd.coverage_weight,
            "depth_quality_weight": score_bd.depth_quality_weight,
            "level_fit_weight": score_bd.level_fit_weight,
            "legacy_signal_weight": score_bd.legacy_signal_weight,
        }

        legacy_exp = float(getattr(resume_facts, "total_experience", 0.0) if hasattr(resume_facts, "total_experience") else 0.0)
        leg_explain = (
            f"Legacy rule+semantic evaluation produced {fit_score:.1f}/100 ({tier.value}): "
            f"Coverage {score_bd.coverage * score_bd.coverage_weight * 100:.1f}/{score_bd.coverage_weight * 100:.0f}, "
            f"Depth {score_bd.depth_quality * score_bd.depth_quality_weight * 100:.1f}/{score_bd.depth_quality_weight * 100:.0f}, "
            f"Level fit {score_bd.level_fit * score_bd.level_fit_weight * 100:.1f}/{score_bd.level_fit_weight * 100:.0f} "
            f"({legacy_exp:.1f} yrs), Signal {score_bd.legacy_signal * score_bd.legacy_signal_weight * 100:.1f}/{score_bd.legacy_signal_weight * 100:.0f}. "
            f"Capped at Consider (legacy fallback)."
        )

        return CandidateDecision(
            fit_score=fit_score,
            recommendation=tier,
            confidence_raw=0.35,
            confidence_score=0.35,
            confidence_label="low",
            caps_applied=["legacy_engine_mode"],
            needs_review=True,
            score_breakdown=score_bd,
            score_components=score_components,
            competency_evaluations=canonical_comps,
            eligibility=eligibility_res,
            strengths=[],
            concerns=[],
            recommendations=canonical_ins["recommendations"],
            verdict=f"Legacy evaluation produced fit score of {fit_score}/100 with low confidence; manual review recommended.",
            score_explanation=leg_explain,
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

    raw_resume_text = getattr(resume_facts, "raw_text", "") if hasattr(resume_facts, "raw_text") else (resume_facts.get("raw_text", "") if isinstance(resume_facts, dict) else "")

    # Context-aware check: if resume_text is available and quote is strictly from a Skills/Keywords list,
    # do not award strong/full credit — downgrade to mentioned_only (0.40 credit, depth 1).
    if raw_resume_text:
        for c in comp_evals:
            ml_c = getattr(c, "match_level", c.get("match_level", "not_evidenced") if isinstance(c, dict) else "not_evidenced")
            q_c = getattr(c, "evidence_quote", c.get("evidence_quote", "") if isinstance(c, dict) else "")
            if ml_c != "not_evidenced" and q_c:
                loc = detect_source_location(q_c, raw_resume_text)
                if is_skills_list_quote(q_c, loc):
                    if isinstance(c, dict):
                        c["match_level"] = "mentioned_only"
                        c["depth"] = 1
                    else:
                        c.match_level = "mentioned_only"
                        c.depth = 1

    # Only allow deterministic legacy recovery for competencies NOT evaluated/rejected by LLM verification
    unverified_set = {u.lower().strip() for u in unverified_claims_names if u}
    safe_legacy_demo = {
        k: v for k, v in (legacy_result.get("demonstrated_skills", {}) or {}).items()
        if k.lower().strip() not in unverified_set
    }
    safe_legacy_ment = {
        k: v for k, v in (legacy_result.get("mentioned_only_skills", {}) or {}).items()
        if k.lower().strip() not in unverified_set
    }

    canonical_comps = build_canonical_competencies_from_evaluations(
        merged_competencies=merged_competencies,
        candidate_evaluations=comp_evals,
        resume_text=raw_resume_text,
        legacy_demonstrated=safe_legacy_demo,
        legacy_mentioned=safe_legacy_ment,
    )
    exp_info = {
        "total_experience": getattr(resume_facts, "total_experience", 0.0) if hasattr(resume_facts, "total_experience") else 0.0,
        "source": getattr(resume_facts, "tenure_source", "none") if hasattr(resume_facts, "tenure_source") else "none",
    }
    canonical_ins = derive_insights_from_canonical(
        canonical_comps,
        role_title=role_title,
        seniority=seniority,
        merged_competencies=merged_competencies,
        experience_info=exp_info,
    )

    unverified_policy_top = str(cfg.get("unverified_claim_policy", "zero_credit")).lower().strip()
    score_evals = canonical_comps if (canonical_comps and unverified_policy_top != "ladder") else comp_evals
    # Deduplicate merged_competencies by canonical taxonomy key when scoring with canonical_comps
    if score_evals is canonical_comps:
        canon_names = {c["name"].lower().strip() for c in canonical_comps}
        deduped_merged = [c for c in merged_competencies if c.get("name", "").lower().strip() in canon_names]
    else:
        deduped_merged = merged_competencies

    score_bd = compute_scores(
        merged_competencies=deduped_merged,
        candidate_evaluations=score_evals,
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
    for ev in score_evals:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        eval_map[name.lower().strip()] = ev

    unmet_stated_must_count = 0
    for comp in deduped_merged:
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
    text_evals = canonical_comps if (canonical_comps and unverified_policy_top != "ladder") else comp_evals
    strengths, concerns = build_insights(
        merged_competencies=deduped_merged,
        candidate_evaluations=text_evals,
        weights_used=score_bd.weights_used,
        credits=score_bd.per_competency_credit,
        seniority=seniority,
        config=cfg
    )

    verdict = build_verdict(
        tier=tier,
        strengths=strengths,
        merged_competencies=deduped_merged,
        candidate_evaluations=text_evals,
        seniority=seniority,
        jd_sufficiency=jd_sufficiency,
        role_title=role_title
    )

    score_components = {
        "coverage": score_bd.coverage,
        "depth_quality": score_bd.depth_quality,
        "level_fit": score_bd.level_fit,
        "legacy_signal": score_bd.legacy_signal,
        "coverage_weight": score_bd.coverage_weight,
        "depth_quality_weight": score_bd.depth_quality_weight,
        "level_fit_weight": score_bd.level_fit_weight,
        "legacy_signal_weight": score_bd.legacy_signal_weight,
    }

    cov_pts = score_bd.coverage * score_bd.coverage_weight * 100.0
    dep_pts = score_bd.depth_quality * score_bd.depth_quality_weight * 100.0
    lvl_pts = score_bd.level_fit * score_bd.level_fit_weight * 100.0
    leg_pts = score_bd.legacy_signal * score_bd.legacy_signal_weight * 100.0
    n_proven = sum(1 for ce in canonical_comps if ce.get("classification") == "DIRECT_PROVEN")
    n_partial = sum(1 for ce in canonical_comps if ce.get("classification") == "PARTIAL")
    n_ment = sum(1 for ce in canonical_comps if ce.get("classification") == "MENTIONED_ONLY")
    n_miss = sum(1 for ce in canonical_comps if ce.get("classification") == "NOT_EVIDENCED")
    cap_note = f" Caps applied: {', '.join(caps_applied)}." if caps_applied else ""
    unver_note = f" {len(unverified_claims_names)} unverified model claim(s) excluded." if unverified_claims_names else ""
    score_explanation = (
        f"Score {fit_score:.1f}/100 ({tier.value}, {conf_label} confidence): "
        f"Coverage {cov_pts:.1f}/{score_bd.coverage_weight * 100:.0f} "
        f"({n_proven} proven, {n_partial} partial, {n_ment} mentioned, {n_miss} missing), "
        f"Depth {dep_pts:.1f}/{score_bd.depth_quality_weight * 100:.0f}, "
        f"Level fit {lvl_pts:.1f}/{score_bd.level_fit_weight * 100:.0f} ({exp_info['total_experience']:.1f} yrs for {seniority}), "
        f"Experience/Signal {leg_pts:.1f}/{score_bd.legacy_signal_weight * 100:.0f}."
        f"{cap_note}{unver_note}"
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
        score_components=score_components,
        competency_evaluations=canonical_comps,
        eligibility=eligibility_res,
        strengths=strengths,
        concerns=concerns,
        recommendations=canonical_ins["recommendations"],
        verdict=verdict,
        score_explanation=score_explanation,
        flags=flags,
        engine_mode=engine_mode
    )
