# NLP_Engine/decision/confidence.py
from typing import Dict, Any, Tuple, Optional, List, NamedTuple
from .scorer import load_scoring_config


class ConfidenceResult(NamedTuple):
    confidence_raw: float
    confidence: float
    confidence_label: str
    caps_applied: List[str]
    needs_review: bool


def evaluate_confidence(
    candidate_eval: Any = None,
    eligibility: Any = None,
    jd_sufficiency: float = 80.0,
    resume_facts: Any = None,
    flags: Optional[List[Any]] = None,
    engine_mode: str = "llm",
    config: Optional[dict] = None,
    **kwargs
) -> ConfidenceResult:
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
        return ConfidenceResult(
            confidence_raw=0.35,
            confidence=0.35,
            confidence_label="low",
            caps_applied=["legacy_engine_mode"],
            needs_review=True
        )

    conf_inputs = getattr(candidate_eval, "confidence_inputs", None)
    comp_evals = getattr(candidate_eval, "competency_evaluations", []) if hasattr(candidate_eval, "competency_evaluations") else (candidate_eval.get("competency_evaluations", []) if isinstance(candidate_eval, dict) else [])

    if "unverified_share" in kwargs and "verification_pass_rate" in kwargs:
        unverified_share = float(kwargs["unverified_share"])
        verification_pass_rate = float(kwargs["verification_pass_rate"])
    elif comp_evals:
        claims = [
            c for c in comp_evals
            if (getattr(c, "model_claimed_level", None) or getattr(c, "match_level", c.get("match_level", "") if isinstance(c, dict) else "")) != "not_evidenced"
        ]
        if claims:
            verified_count = sum(
                1 for c in claims
                if getattr(c, "quote_verified", c.get("quote_verified", False) if isinstance(c, dict) else False)
                and getattr(c, "verification_source", c.get("verification_source", None) if isinstance(c, dict) else None) in ("candidate_evaluator", "ingest_verifier")
            )
            verification_pass_rate = verified_count / float(len(claims))
            unverified_share = (len(claims) - verified_count) / float(len(claims))
        else:
            verification_pass_rate = 1.0
            unverified_share = 0.0
    elif conf_inputs:
        verification_pass_rate = getattr(conf_inputs, "verification_pass_rate", 1.0)
        unverified_share = 1.0 - verification_pass_rate
    else:
        verification_pass_rate = kwargs.get("verification_pass_rate", 1.0)
        unverified_share = kwargs.get("unverified_share", 1.0 - verification_pass_rate)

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
    conf_raw = round(max(0.0, min(1.0, raw_conf)), 2)

    # Determine base label from raw confidence
    high_cutoff = float(cutoffs.get("high", 0.75))
    med_cutoff = float(cutoffs.get("medium", 0.50))

    if conf_raw >= high_cutoff:
        label = "high"
    elif conf_raw >= med_cutoff:
        label = "medium"
    else:
        label = "low"

    caps_applied = []

    # Caps (lowest-bound applies)
    # Cap 1: Sparse JD caps at medium
    if jd_sufficiency < sparse_threshold and label == "high":
        label = "medium"
        caps_applied.append(f"sparse_jd (<{sparse_threshold})")

    # Cap 2: Short resume word count (< 150 words) caps at medium
    if resume_word_count < 150 and label == "high":
        label = "medium"
        caps_applied.append("short_resume (<150 words)")

    # Cap 3: All-unknown eligibility caps at medium
    if eligibility is not None:
        items = getattr(eligibility, "items", [])
        unknowns = getattr(eligibility, "unknowns", [])
        if unknowns and len(unknowns) == len(items) and len(items) > 0 and label == "high":
            label = "medium"
            caps_applied.append("all_unknown_eligibility")

    # Cap 4: Unverified quotes share caps confidence
    unverif_med_thresh = float(conf_cfg.get("unverified_medium_threshold", caps.get("unverified_medium_threshold", 0.25)))
    unverif_low_thresh = float(conf_cfg.get("unverified_low_threshold", caps.get("unverified_low_threshold", 0.50)))
    if unverified_share >= unverif_low_thresh:
        label = "low"
        caps_applied.append(f"unverified_share >= {unverif_low_thresh:.2f}")
    elif unverified_share >= unverif_med_thresh and label == "high":
        label = "medium"
        caps_applied.append(f"unverified_share >= {unverif_med_thresh:.2f}")

    flag_ids = [getattr(f, "id", f.get("id", "") if isinstance(f, dict) else "") for f in (flags or [])]
    if "unverified_claims" in flag_ids and label == "high":
        label = "medium"
        caps_applied.append("unverified_claims_flag")

    # Numeric value after caps: never above the ceiling of the final label
    conf_capped = conf_raw
    if label == "low":
        ceiling = round(med_cutoff - 0.01, 2)  # 0.49
        if conf_capped > ceiling:
            conf_capped = ceiling
            if not any(c.startswith("capped_to_label_ceiling") for c in caps_applied):
                caps_applied.append(f"capped_to_label_ceiling ({ceiling})")
    elif label == "medium":
        ceiling = round(high_cutoff - 0.01, 2)  # 0.74
        if conf_capped > ceiling:
            conf_capped = ceiling
            if not any(c.startswith("capped_to_label_ceiling") for c in caps_applied):
                caps_applied.append(f"capped_to_label_ceiling ({ceiling})")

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

    return ConfidenceResult(
        confidence_raw=conf_raw,
        confidence=conf_capped,
        confidence_label=label,
        caps_applied=caps_applied,
        needs_review=needs_review
    )


def compute_confidence(
    jd_sufficiency: float,
    verification_pass_rate: float,
    legacy_agreement_rate: float,
    resume_facts: Any,
    flags: List[Any],
    engine_mode: str = "llm",
    config: Optional[dict] = None
) -> ConfidenceResult:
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
