# NLP_Engine/decision/confidence.py
from typing import Dict, Any, Tuple, Optional, List
from .scorer import load_scoring_config


def evaluate_confidence(
    candidate_eval: Any = None,
    eligibility: Any = None,
    jd_sufficiency: float = 80.0,
    resume_facts: Any = None,
    flags: Optional[List[Any]] = None,
    engine_mode: str = "llm",
    config: Optional[dict] = None,
    **kwargs
) -> Tuple[float, str, bool]:
    cfg = config or load_scoring_config()
    conf_cfg = cfg.get("confidence", {})
    weights = conf_cfg.get("weights", {
        "jd_sufficiency": 0.30,
        "verification_pass_rate": 0.30,
        "legacy_agreement_rate": 0.20,
        "resume_completeness": 0.20
    })
    cutoffs = conf_cfg.get("cutoffs", {
        "high": 0.75,
        "medium": 0.50,
        "low": 0.0
    })
    caps = cfg.get("caps", {})
    sparse_threshold = float(caps.get("sparse_jd_sufficiency_threshold", 40.0))

    if engine_mode == "legacy":
        return 0.35, "low", True

    conf_inputs = getattr(candidate_eval, "confidence_inputs", None)
    comp_evals = getattr(candidate_eval, "competency_evaluations", []) if hasattr(candidate_eval, "competency_evaluations") else (candidate_eval.get("competency_evaluations", []) if isinstance(candidate_eval, dict) else [])

    if comp_evals:
        evidenced_comps = [c for c in comp_evals if getattr(c, "match_level", c.get("match_level", "") if isinstance(c, dict) else "") != "not_evidenced"]
        if evidenced_comps:
            verified_count = sum(1 for c in evidenced_comps if getattr(c, "quote_verified", c.get("quote_verified", False) if isinstance(c, dict) else False))
            verification_pass_rate = verified_count / float(len(evidenced_comps))
            unverified_share = (len(evidenced_comps) - verified_count) / float(len(evidenced_comps))
        else:
            verification_pass_rate = 1.0
            unverified_share = 0.0
    elif conf_inputs:
        verification_pass_rate = getattr(conf_inputs, "verification_pass_rate", 1.0)
        unverified_share = 1.0 - verification_pass_rate
    else:
        verification_pass_rate = kwargs.get("verification_pass_rate", 1.0)
        unverified_share = 1.0 - verification_pass_rate

    if conf_inputs:
        legacy_agreement_rate = getattr(conf_inputs, "legacy_agreement_rate", 0.8)
        resume_word_count = getattr(conf_inputs, "resume_word_count", 300)
        sections = getattr(conf_inputs, "sections_found", [])
    else:
        legacy_agreement_rate = kwargs.get("legacy_agreement_rate", 0.8)
        resume_word_count = kwargs.get("resume_word_count", 300)
        sections = []

    # 1. Normalized components (0..1)
    norm_suff = min(1.0, max(0.0, float(jd_sufficiency) / 100.0))
    norm_verif = min(1.0, max(0.0, float(verification_pass_rate)))
    norm_agree = min(1.0, max(0.0, float(legacy_agreement_rate)))

    # Resume completeness calculation
    raw_text = getattr(resume_facts, "raw_text", "") if hasattr(resume_facts, "raw_text") else (resume_facts.get("raw_text", "") if isinstance(resume_facts, dict) else "")
    if not sections and hasattr(resume_facts, "sections_found"):
        sections = getattr(resume_facts, "sections_found", [])

    text_len_score = min(1.0, len(raw_text) / 1200.0) if raw_text else min(1.0, resume_word_count / 300.0)
    sections_score = min(1.0, len(sections) / 4.0) if sections else 0.5
    resume_completeness = (text_len_score * 0.5) + (sections_score * 0.5)

    w_suff = float(weights.get("jd_sufficiency", 0.30))
    w_ver = float(weights.get("verification_pass_rate", 0.30))
    w_agr = float(weights.get("legacy_agreement_rate", 0.20))
    w_com = float(weights.get("resume_completeness", 0.20))

    raw_conf = (
        (w_suff * norm_suff) +
        (w_ver * norm_verif) +
        (w_agr * norm_agree) +
        (w_com * resume_completeness)
    )
    conf_score = round(max(0.0, min(1.0, raw_conf)), 2)

    # Determine label
    if conf_score >= cutoffs.get("high", 0.75):
        label = "high"
    elif conf_score >= cutoffs.get("medium", 0.50):
        label = "medium"
    else:
        label = "low"

    # Caps (lowest-bound applies)
    # Cap 1: Sparse JD caps at medium
    if jd_sufficiency < sparse_threshold and label == "high":
        label = "medium"

    # Cap 2: Short resume word count (< 150 words) caps at medium
    if resume_word_count < 150 and label == "high":
        label = "medium"

    # Cap 3: All-unknown eligibility caps at medium
    if eligibility is not None:
        items = getattr(eligibility, "items", [])
        unknowns = getattr(eligibility, "unknowns", [])
        if unknowns and len(unknowns) == len(items) and len(items) > 0 and label == "high":
            label = "medium"

    # Cap 4: Unverified quotes share caps confidence
    unverif_med_thresh = float(conf_cfg.get("unverified_medium_threshold", 0.25))
    unverif_low_thresh = float(conf_cfg.get("unverified_low_threshold", 0.50))
    if unverified_share >= unverif_low_thresh:
        label = "low"
    elif unverified_share >= unverif_med_thresh and label == "high":
        label = "medium"

    # Check review triggers
    flag_ids = [getattr(f, "id", f.get("id", "") if isinstance(f, dict) else "") for f in (flags or [])]
    needs_review = False

    if label in ("low", "medium") and (jd_sufficiency < sparse_threshold or resume_word_count < 150):
        needs_review = True
    if label == "low":
        needs_review = True
    if "possible_prompt_injection" in flag_ids:
        needs_review = True
    if "unverified_claims" in flag_ids:
        needs_review = True

    return conf_score, label, needs_review


def compute_confidence(
    jd_sufficiency: float,
    verification_pass_rate: float,
    legacy_agreement_rate: float,
    resume_facts: Any,
    flags: List[Any],
    engine_mode: str = "llm",
    config: Optional[dict] = None
) -> Tuple[float, str, bool]:
    """Compatibility wrapper around evaluate_confidence."""
    return evaluate_confidence(
        candidate_eval=None,
        eligibility=None,
        jd_sufficiency=jd_sufficiency,
        resume_facts=resume_facts,
        flags=flags,
        engine_mode=engine_mode,
        config=config,
        verification_pass_rate=verification_pass_rate,
        legacy_agreement_rate=legacy_agreement_rate
    )
