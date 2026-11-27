# NLP_Engine/decision/scorer.py
import yaml
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from .schemas import ScoreBreakdown


def round_half_up(value: float, decimals: int = 2) -> float:
    """Deterministic ROUND_HALF_UP rounding policy (no truncation, no banker's rounding)."""
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return float(Decimal(str(float(value))).quantize(q, rounding=ROUND_HALF_UP))

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SCORING_CONFIG_PATH = ROOT_DIR / "config" / "scoring.yaml"


def load_scoring_config(path_or_dict: Optional[Any] = None) -> dict:
    if isinstance(path_or_dict, dict):
        config = path_or_dict
        cfg_name = "custom_config"
    else:
        cfg_path = path_or_dict or SCORING_CONFIG_PATH
        if not cfg_path.exists():
            raise FileNotFoundError(f"Scoring config not found at: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        cfg_name = cfg_path.name

    # Validate weights sum to 1.0
    cw = config.get("component_weights", config.get("weights", {}))
    total_w = sum(cw.values())
    if abs(total_w - 1.0) > 1e-4:
        raise ValueError(f"Weights must sum to 1.0, got {total_w}")

    # Validate cutoffs are ordered
    tc = config.get("tier_cutoffs", {})
    adv = tc.get("advance", 75.0)
    con = tc.get("consider", 55.0)
    hld = tc.get("hold", 35.0)
    naf = tc.get("not_a_fit", 0.0)
    if not (adv > con > hld >= naf):
        raise ValueError("Tier cutoffs must be strictly ordered descending (advance > consider > hold >= not_a_fit)")

    return config


def calculate_level_fit(
    seniority: str,
    tenure_years: float,
    max_evidenced_depth: float = 0.0,
    config: Optional[dict] = None
) -> float:
    cfg = config or load_scoring_config()
    min_tenure_map = cfg.get("min_tenure_years", cfg.get("min_tenure", {
        "intern": 0.0, "entry": 0.0, "mid": 2.0, "senior": 5.0, "lead": 8.0
    }))
    level_fit_cfg = cfg.get("level_fit", {})

    sen = seniority.lower().strip()
    min_years = float(min_tenure_map.get(sen, 2.0))

    # Spec: credit = min(1.0, tenure/min) when min > 0 else 1.0.
    # No floor for mid/senior/lead; for intern/entry min_years is 0.0 so credit is 1.0.
    if min_years <= 0.0:
        base_credit = 1.0
    else:
        base_credit = min(1.0, tenure_years / min_years)

    return round(base_credit, 4)


def calculate_legacy_signal(
    legacy_result: Dict[str, Any],
    candidate_evaluations: Optional[List[Any]] = None,
    config: Optional[dict] = None
) -> float:
    """
    Computes the Experience & Legacy Signal component (0.0-1.0, 10% weight in Fit Score).

    Combines normalized chunk-level semantic similarity (or whole-document semantic
    score when chunk scores are absent) with the legacy rule-based skill overlap score
    (50/50 when rule scoring is applicable, otherwise semantic-only), then clips to
    the configured [min_contribution, max_contribution] range ([0.40, 0.85] default).
    """
    cfg = config or load_scoring_config()
    legacy_sig_cfg = cfg.get("legacy_signal", {})

    chunk_sims = []
    if candidate_evaluations:
        for ev in candidate_evaluations:
            c_sim = getattr(ev, "chunk_similarity", ev.get("chunk_similarity", 0.0) if isinstance(ev, dict) else 0.0)
            if c_sim is not None and c_sim > 0:
                chunk_sims.append(float(c_sim))

    mean_chunk_sim = (sum(chunk_sims) / len(chunk_sims)) if chunk_sims else float(legacy_result.get("semantic_score", legacy_result.get("final_score", 0.5)))
    clip_range = legacy_sig_cfg.get("clip_range", [0.3, 0.8])
    low_clip, high_clip = clip_range[0], clip_range[1]
    norm_chunk_sim = min(1.0, max(0.0, (mean_chunk_sim - low_clip) / (high_clip - low_clip))) if high_clip > low_clip else mean_chunk_sim

    rule_score_applicable = bool(legacy_result.get("rule_score_applicable", True))
    legacy_rule_score = float(legacy_result.get("rule_score", legacy_result.get("final_score", 0.0)))

    if rule_score_applicable:
        legacy_signal = (norm_chunk_sim * 0.5) + (legacy_rule_score * 0.5)
    else:
        legacy_signal = norm_chunk_sim

    # Clip to max/min if configured
    max_sig = float(legacy_sig_cfg.get("max_contribution", 0.85))
    min_sig = float(legacy_sig_cfg.get("min_contribution", 0.40))
    legacy_signal = min(max_sig, max(min_sig, legacy_signal))

    return round(legacy_signal, 4)


def compute_scores(
    merged_competencies: List[Dict[str, Any]],
    candidate_evaluations: Optional[List[Any]] = None,
    resume_facts: Any = None,
    legacy_result: Optional[Dict[str, Any]] = None,
    seniority: str = "mid",
    config: Optional[dict] = None,
    candidate_eval: Optional[Any] = None,
    **kwargs
) -> ScoreBreakdown:
    cfg = config or load_scoring_config()

    if candidate_evaluations is None and candidate_eval is not None:
        if hasattr(candidate_eval, "competency_evaluations"):
            candidate_evaluations = candidate_eval.competency_evaluations
        elif isinstance(candidate_eval, dict):
            candidate_evaluations = candidate_eval.get("competency_evaluations", [])
        else:
            candidate_evaluations = []
    elif candidate_evaluations is None:
        candidate_evaluations = []
    if legacy_result is None:
        legacy_result = {}

    match_credit_map = cfg.get("match_credit", {
        "strong": 1.0,
        "good": 0.8,
        "transferable": 0.6,
        "partial": 0.4,
        "mentioned_only": 0.4,
        "direct_proven": 1.0,
        "not_evidenced": 0.0
    })
    if "mentioned_only" not in match_credit_map:
        match_credit_map["mentioned_only"] = 0.4
    if "direct_proven" not in match_credit_map:
        match_credit_map["direct_proven"] = 1.0
    overlap_discount = float(cfg.get("overlap_discount", 0.5))
    expected_depth_map = cfg.get("expected_depth", {
        "intern": 2.5, "entry": 2.5, "mid": 3.0, "senior": 3.5, "lead": 4.0
    })
    min_tenure_map = cfg.get("min_tenure_years", {
        "intern": 0.0, "entry": 0.0, "mid": 2.0, "senior": 5.0, "lead": 8.0
    })
    level_fit_cfg = cfg.get("level_fit", {})
    legacy_sig_cfg = cfg.get("legacy_signal", {})
    weights_cfg = cfg.get("component_weights", {
        "coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10
    })

    # Index evaluation items by competency name lower-cased
    eval_map = {}
    for ev in candidate_evaluations:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        eval_map[name.lower().strip()] = ev

    per_comp_credit = {}
    weights_used = {}
    overlap_discounts_applied = {}

    weighted_credit_sum = 0.0
    total_weight = 0.0

    depth_weighted_sum = 0.0
    max_evidenced_depth = 0.0

    for comp in merged_competencies:
        comp_name = comp.get("name", "").strip()
        comp_name_lower = comp_name.lower()
        base_weight = float(comp.get("weight", 2.0))
        source = comp.get("source", "stated")
        overlaps_with = comp.get("overlaps_with", [])

        # Apply overlap discount to inferred competencies with non-empty overlaps_with
        effective_weight = base_weight
        if source == "inferred" and overlaps_with:
            effective_weight = base_weight * overlap_discount
            overlap_discounts_applied[comp_name] = overlap_discount
        else:
            overlap_discounts_applied[comp_name] = 1.0

        weights_used[comp_name] = effective_weight

        ev = eval_map.get(comp_name_lower)
        if ev:
            match_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
            depth = float(getattr(ev, "depth", ev.get("depth", 0) if isinstance(ev, dict) else 0))
            if isinstance(ev, dict) and "classification" in ev and "credit" in ev:
                credit = float(ev["credit"])
            else:
                credit = match_credit_map.get(match_level, 0.0)
        else:
            match_level = "not_evidenced"
            depth = 0.0
            credit = 0.0

        per_comp_credit[comp_name] = credit

        weighted_credit_sum += effective_weight * credit
        total_weight += effective_weight

        # depth_quality: expected depth per seniority from config, computed over ALL competencies
        # weighted by effective weight with not_evidenced contributing 0
        if match_level != "not_evidenced":
            expected_d = expected_depth_map.get(seniority.lower(), 3.0)
            norm_depth = min(1.0, depth / expected_d) if expected_d > 0 else 1.0
            depth_weighted_sum += effective_weight * norm_depth
            if depth > max_evidenced_depth:
                max_evidenced_depth = depth

    # 1. Coverage
    coverage = (weighted_credit_sum / total_weight) if total_weight > 0 else 0.0

    # 2. Depth Quality (over ALL competencies weighted by effective weight, not_evidenced=0)
    depth_quality = (depth_weighted_sum / total_weight) if total_weight > 0 else 0.0

    # 3. Level Fit
    tenure_years = getattr(resume_facts, "total_experience", 0.0) if hasattr(resume_facts, "total_experience") else float(resume_facts.get("total_experience", 0.0) if isinstance(resume_facts, dict) else 0.0)
    tenure_range = getattr(resume_facts, "tenure_range", (tenure_years, tenure_years)) if hasattr(resume_facts, "tenure_range") else tuple(resume_facts.get("tenure_range", (tenure_years, tenure_years)) if isinstance(resume_facts, dict) else (tenure_years, tenure_years))
    year_only_dates = getattr(resume_facts, "year_only_dates", False) if hasattr(resume_facts, "year_only_dates") else bool(resume_facts.get("year_only_dates", False) if isinstance(resume_facts, dict) else False)
    tenure_midpoint = (tenure_range[0] + tenure_range[1]) / 2.0 if tenure_range else tenure_years

    level_fit = calculate_level_fit(
        seniority=seniority,
        tenure_years=tenure_midpoint,
        max_evidenced_depth=max_evidenced_depth,
        config=cfg
    )

    # 4. Legacy Signal
    legacy_signal = calculate_legacy_signal(
        legacy_result=legacy_result,
        candidate_evaluations=candidate_evaluations,
        config=cfg
    )

    w_cov = float(weights_cfg.get("coverage", 0.55))
    w_dep = float(weights_cfg.get("depth_quality", 0.20))
    w_lvl = float(weights_cfg.get("level_fit", 0.15))
    w_leg = float(weights_cfg.get("legacy_signal", 0.10))

    weight_sum = w_cov + w_dep + w_lvl + w_leg
    if abs(weight_sum - 1.0) > 1e-4:
        raise ValueError(f"Component weights must sum to 1.0, got {weight_sum:.4f}")

    # Rounding policy:
    # 1. Components are rounded to 4 decimal places via ROUND_HALF_UP.
    # 2. Fit Score is computed from those component ratios (55% coverage + 20% depth_quality
    #    + 15% level_fit + 10% legacy_signal) and rounded HALF_UP to 2 decimal places
    #    (never truncated).
    cov_4 = round_half_up(coverage, 4)
    dep_4 = round_half_up(depth_quality, 4)
    lvl_4 = round_half_up(level_fit, 4)
    leg_4 = round_half_up(legacy_signal, 4)

    raw_fit = 100.0 * (
        (w_cov * coverage) +
        (w_dep * depth_quality) +
        (w_lvl * level_fit) +
        (w_leg * legacy_signal)
    )
    fit_score = round_half_up(max(0.0, min(100.0, raw_fit)), 2)

    return ScoreBreakdown(
        coverage=cov_4,
        coverage_weight=w_cov,
        depth_quality=dep_4,
        depth_quality_weight=w_dep,
        level_fit=lvl_4,
        level_fit_weight=w_lvl,
        legacy_signal=leg_4,
        legacy_signal_weight=w_leg,
        fit_score=fit_score,
        tenure_midpoint=round(tenure_midpoint, 2),
        tenure_range=(round(tenure_range[0], 2), round(tenure_range[1], 2)),
        year_only_dates=year_only_dates,
        per_competency_credit=per_comp_credit,
        weights_used=weights_used,
        overlap_discounts_applied=overlap_discounts_applied,
        scoring_version=cfg.get("scoring_version", "1.0.0")
    )
