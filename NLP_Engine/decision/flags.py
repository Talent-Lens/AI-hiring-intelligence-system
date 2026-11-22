# NLP_Engine/decision/flags.py
from typing import List, Dict, Any, Optional
from .schemas import Flag
from .scorer import load_scoring_config


def evaluate_flags(
    candidate_evaluation: Any = None,
    resume_facts: Any = None,
    jd_sufficiency: float = 80.0,
    seniority: str = "mid",
    engine_mode: str = "llm",
    config: Optional[dict] = None,
    candidate_eval: Any = None,
    unverified_claims_names: Optional[List[str]] = None,
    **kwargs
) -> List[Flag]:
    if candidate_evaluation is None and candidate_eval is not None:
        candidate_evaluation = candidate_eval

    cfg = config or load_scoring_config()
    flags_cfg = cfg.get("flags", {})
    min_len = int(flags_cfg.get("min_text_length", 150))
    unverif_thresh = int(flags_cfg.get("unverified_claims_threshold", 2))
    thin_depth_thresh = float(flags_cfg.get("thin_evidence_depth_threshold", 1.0))
    thin_share_thresh = float(flags_cfg.get("thin_evidence_share_threshold", 0.50))
    thin_min_skills = int(flags_cfg.get("thin_evidence_min_skills", 5))
    overqual_mult = float(cfg.get("level_fit", {}).get("overqualified_multiplier", 2.5))
    min_tenure_map = cfg.get("min_tenure", cfg.get("min_tenure_years", {}))

    flags: List[Flag] = []

    # 1. rule_based_only
    if engine_mode == "legacy":
        flags.append(Flag(
            id="rule_based_only",
            severity="info",
            message="Evaluated using deterministic rule and keyword signals without LLM reasoning",
            evidence="engine_mode=legacy"
        ))
        return flags

    # 2. unparseable_or_scanned
    raw_text = getattr(resume_facts, "raw_text", "") if hasattr(resume_facts, "raw_text") else (resume_facts.get("raw_text", "") if isinstance(resume_facts, dict) else "")
    if len(raw_text.strip()) < min_len:
        flags.append(Flag(
            id="unparseable_or_scanned",
            severity="critical",
            message="Resume text is extremely short or unparseable, indicating an un-OCR'd scan or conversion issue",
            evidence=f"Text length: {len(raw_text.strip())} chars (minimum expected: {min_len})"
        ))

    # 3. possible_prompt_injection
    upstream_flags = getattr(candidate_evaluation, "flags", []) if hasattr(candidate_evaluation, "flags") else (candidate_evaluation.get("flags", []) if isinstance(candidate_evaluation, dict) else [])
    for uf in upstream_flags:
        u_id = getattr(uf, "id", uf.get("id", "") if isinstance(uf, dict) else "")
        if "injection" in u_id.lower() or "suspicious" in u_id.lower():
            flags.append(Flag(
                id="possible_prompt_injection",
                severity="critical",
                message="Suspicious instruction override or prompt injection markers detected in resume content",
                evidence=str(getattr(uf, "evidence", uf.get("evidence", "") if isinstance(uf, dict) else ""))
            ))

    # 4. unverified_claims
    competencies = getattr(candidate_evaluation, "competency_evaluations", []) if hasattr(candidate_evaluation, "competency_evaluations") else (candidate_evaluation.get("competency_evaluations", []) if isinstance(candidate_evaluation, dict) else [])
    unverified_count = 0
    unverified_names = []
    total_evidenced = 0
    depth_one_or_less = 0

    for c in competencies:
        match_level = getattr(c, "match_level", c.get("match_level", "not_evidenced") if isinstance(c, dict) else "not_evidenced")
        quote_verified = getattr(c, "quote_verified", c.get("quote_verified", False) if isinstance(c, dict) else False)
        name = getattr(c, "name", c.get("name", "") if isinstance(c, dict) else "")
        depth = float(getattr(c, "depth", c.get("depth", 0) if isinstance(c, dict) else 0))

        if match_level != "not_evidenced":
            total_evidenced += 1
            if not quote_verified:
                unverified_count += 1
                unverified_names.append(name)
            if depth <= thin_depth_thresh:
                depth_one_or_less += 1

    # Include explicit unverified claims tracked before downgrade
    if unverified_claims_names:
        for u_name in unverified_claims_names:
            if u_name not in unverified_names:
                unverified_names.append(u_name)
    upstream_flags_dict = getattr(candidate_evaluation, "flags", {}) if hasattr(candidate_evaluation, "flags") else (candidate_evaluation.get("flags", {}) if isinstance(candidate_evaluation, dict) else {})
    if isinstance(upstream_flags_dict, dict) and "unverified_quote_downgrades" in upstream_flags_dict:
        for u_item in upstream_flags_dict["unverified_quote_downgrades"]:
            u_name = u_item.get("competency", "") if isinstance(u_item, dict) else str(u_item)
            if u_name and u_name not in unverified_names:
                unverified_names.append(u_name)

    unverified_count = len(unverified_names)

    if unverified_count >= unverif_thresh:
        flags.append(Flag(
            id="unverified_claims",
            severity="warning",
            message=f"{unverified_count} competency evidence quotes could not be verified against the resume text",
            evidence=f"Unverified for: {', '.join(unverified_names[:5])}"
        ))

    # 5. keyword_heavy_thin_evidence
    if total_evidenced >= thin_min_skills:
        thin_share = depth_one_or_less / float(total_evidenced)
        if thin_share >= thin_share_thresh:
            flags.append(Flag(
                id="keyword_heavy_thin_evidence",
                severity="warning",
                message=f"Candidate lists multiple competencies ({total_evidenced}) but {int(thin_share*100)}% lack depth beyond superficial keyword mentions",
                evidence=f"{depth_one_or_less}/{total_evidenced} evidenced skills at depth <= {thin_depth_thresh}"
            ))

    # 6. year_only_dates
    year_only_dates = getattr(resume_facts, "year_only_dates", False) if hasattr(resume_facts, "year_only_dates") else bool(resume_facts.get("year_only_dates", False) if isinstance(resume_facts, dict) else False)
    if year_only_dates:
        flags.append(Flag(
            id="year_only_dates",
            severity="info",
            message="Resume experience contains 4-digit years without months; tenure is calculated from midpoints",
            evidence="Date formats contain only years (e.g. 2022 - 2024)"
        ))

    # 7. overqualified
    tenure_years = getattr(resume_facts, "total_experience", 0.0) if hasattr(resume_facts, "total_experience") else float(resume_facts.get("total_experience", 0.0) if isinstance(resume_facts, dict) else 0.0)
    max_tenure_map = cfg.get("max_tenure_years", {
        "intern": 2.0, "entry": 3.0, "mid": 7.0, "senior": 12.0, "lead": 20.0
    })
    max_allowed = max_tenure_map.get(seniority.lower(), 7.0)
    if tenure_years > max_allowed:
        flags.append(Flag(
            id="overqualified",
            severity="info",
            message=f"Candidate tenure ({tenure_years:.1f} yrs) exceeds maximum expected for {seniority} level ({max_allowed:.1f} yrs)",
            evidence=f"tenure={tenure_years:.1f} yrs vs max={max_allowed:.1f} yrs"
        ))

    # 8. sparse_jd
    if jd_sufficiency < 40:
        flags.append(Flag(
            id="sparse_jd",
            severity="info",
            message="Job description has low explicit detail; evaluation augmented with inferred role rubric",
            evidence=f"JD sufficiency score: {jd_sufficiency}/100"
        ))

    return flags
