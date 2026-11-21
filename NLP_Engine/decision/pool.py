# NLP_Engine/decision/pool.py
import hashlib
from typing import List, Dict, Any, Optional
from .schemas import CandidateDecision, Recommendation, PoolSummary
from .scorer import load_scoring_config

TIER_ORDER = {
    Recommendation.ADVANCE: 0,
    Recommendation.CONSIDER: 1,
    Recommendation.HOLD: 2,
    Recommendation.NOT_A_FIT: 3,
    Recommendation.NOT_ELIGIBLE: 4
}


def _get_field(d: Any, field: str, default: Any = None) -> Any:
    if hasattr(d, field):
        return getattr(d, field)
    if isinstance(d, dict):
        if field in d:
            return d[field]
        if "decision" in d:
            sub = d["decision"]
            if hasattr(sub, field):
                return getattr(sub, field)
            if isinstance(sub, dict) and field in sub:
                return sub[field]
    return default


def rank_pool(decisions: List[Any]) -> List[Any]:
    """Sorts candidates by recommendation tier priority, then fit_score, then confidence_score."""
    def _rank_key(d):
        rec = _get_field(d, "recommendation")
        if hasattr(rec, "value"):
            rec_val = rec.value
        elif isinstance(rec, str):
            rec_val = rec.lower()
        else:
            rec_val = "hold"
        rec_enum = Recommendation(rec_val) if rec_val in Recommendation._value2member_map_ else Recommendation.HOLD
        tier_prio = TIER_ORDER.get(rec_enum, 5)
        fit = float(_get_field(d, "fit_score", 0.0) or 0.0)
        conf = float(_get_field(d, "confidence_score", 0.0) or 0.0)
        return (tier_prio, -fit, -conf)

    return sorted(decisions, key=_rank_key)


def calculate_percentile(target: Any, pool: List[Any]) -> Optional[float]:
    """
    Returns the percentage of other candidates in the pool who have a lower fit_score.
    Spec definition: N_lower / (N - 1) * 100.0.
    Returns None if the pool has fewer than 5 candidates.
    """
    n = len(pool)
    if n < 5:
        return None

    if isinstance(target, (int, float)):
        target_score = float(target)
        lower_count = sum(1 for d in pool if float(_get_field(d, "fit_score", 0.0) or 0.0) < target_score)
        pct = (lower_count / (n - 1)) * 100.0
        return round(min(100.0, max(0.0, pct)), 1)

    target_score = float(_get_field(target, "fit_score", 0.0) or 0.0)
    others = [d for d in pool if d is not target]
    denom = len(others) if len(others) == n - 1 else (n - 1)
    if denom <= 0:
        return None
    lower_count = sum(1 for d in others if float(_get_field(d, "fit_score", 0.0) or 0.0) < target_score)
    pct = (lower_count / denom) * 100.0
    return round(min(100.0, max(0.0, pct)), 1)


def find_near_misses(
    decisions: List[Any],
    config: Optional[dict] = None,
    advance_cutoff: Optional[float] = None,
    threshold: Optional[float] = None
) -> List[Dict[str, Any]]:
    """Identifies candidates within near_miss_margin points below advance or consider cutoffs."""
    cfg = config or load_scoring_config()
    tc = cfg.get("tier_cutoffs", {"advance": 75.0, "consider": 55.0})
    adv_cutoff = advance_cutoff if advance_cutoff is not None else float(tc.get("advance", 75.0))
    margin = threshold if threshold is not None else float(cfg.get("confidence", {}).get("near_miss_margin", 5.0))

    near_misses = []
    for d in decisions:
        rec = _get_field(d, "recommendation")
        rec_val = rec.value if hasattr(rec, "value") else str(rec).lower()
        fit_val = float(_get_field(d, "fit_score", 0.0) or 0.0)
        concerns = _get_field(d, "concerns", [])
        strengths = _get_field(d, "strengths", [])

        if rec_val == "consider":
            diff = adv_cutoff - fit_val
            if 0 < diff <= margin:
                top_concerns = [_get_field(c, "competency_name", "") for c in (concerns or [])[:2]]
                top_strengths = [_get_field(s, "competency_name", "") for s in (strengths or [])[:1]]
                near_misses.append({
                    "fit_score": fit_val,
                    "target_tier": "advance",
                    "points_away": round(diff, 2),
                    "note": f"Strong in {', '.join(top_strengths) if top_strengths else 'core skills'}, but {', '.join(top_concerns) if top_concerns else 'depth gaps'} held back score",
                    "decision": d
                })
        elif rec_val == "hold":
            con_cutoff = float(tc.get("consider", 55.0))
            diff = con_cutoff - fit_val
            if 0 < diff <= margin:
                top_concerns = [_get_field(c, "competency_name", "") for c in (concerns or [])[:2]]
                top_strengths = [_get_field(s, "competency_name", "") for s in (strengths or [])[:1]]
                near_misses.append({
                    "fit_score": fit_val,
                    "target_tier": "consider",
                    "points_away": round(diff, 2),
                    "note": f"Strong in {', '.join(top_strengths) if top_strengths else 'core skills'}, but lacks evidence in {', '.join(top_concerns) if top_concerns else 'required competencies'}",
                    "decision": d
                })
    return near_misses


def generate_why_not(decision: Any, target_recommendation: Optional[str] = None) -> Any:
    """Generates a concise explanation or bullet points why candidate was not placed in target recommendation."""
    rec = _get_field(decision, "recommendation")
    rec_val = rec.value if hasattr(rec, "value") else str(rec).lower()
    concerns = _get_field(decision, "concerns", [])

    if target_recommendation == "advance":
        reasons = []
        for c in (concerns or []):
            c_name = _get_field(c, "competency_name", "")
            reason = _get_field(c, "reasoning", "")
            reasons.append(f"{c_name}: {reason}")
        if not reasons:
            reasons.append("Fit score did not reach the advance cutoff threshold (75.0)")
        return reasons

    if rec_val == "not_eligible":
        elig = _get_field(decision, "eligibility")
        hard_fails = getattr(elig, "hard_fails", []) if elig else []
        if hard_fails:
            return f"Hard eligibility requirement not met: {hard_fails[0].source_line}"
        return "Mandatory eligibility requirements not satisfied"

    if rec_val in ("not_a_fit", "hold"):
        if concerns:
            c_names = [_get_field(c, "competency_name", "") for c in concerns[:2]]
            return f"Low coverage or depth on core competencies: {', '.join(c_names)}"
        return "Overall competency and experience fit score fell below the minimum cutoff"

    return ""


def summarize_pool(
    decisions: List[Any],
    candidate_texts: Optional[List[str]] = None,
    config: Optional[dict] = None
) -> PoolSummary:
    """Computes comprehensive summary statistics for a pool of candidate decisions."""
    counts_by_tier = {
        Recommendation.ADVANCE.value: 0,
        Recommendation.CONSIDER.value: 0,
        Recommendation.HOLD.value: 0,
        Recommendation.NOT_A_FIT.value: 0,
        Recommendation.NOT_ELIGIBLE.value: 0
    }
    needs_review_count = 0
    parse_failure_count = 0
    why_not_map = {}

    for i, d in enumerate(decisions):
        rec = _get_field(d, "recommendation")
        if hasattr(rec, "value"):
            t_val = rec.value
        elif isinstance(rec, str):
            t_val = rec.lower()
        else:
            t_val = "hold"
        counts_by_tier[t_val] = counts_by_tier.get(t_val, 0) + 1

        if bool(_get_field(d, "needs_review", False)):
            needs_review_count += 1

        flags = _get_field(d, "flags", [])
        for f in (flags or []):
            f_id = getattr(f, "id", f.get("id", "") if isinstance(f, dict) else "")
            if f_id == "unparseable_or_scanned":
                parse_failure_count += 1
                break

        if t_val in [Recommendation.NOT_A_FIT.value, Recommendation.NOT_ELIGIBLE.value]:
            why_not_map[f"candidate_{i+1}"] = generate_why_not(d)

    # Duplicate detection by text sha256
    duplicate_groups = []
    if candidate_texts:
        hashes = {}
        text_list = list(candidate_texts.values()) if isinstance(candidate_texts, dict) else candidate_texts
        for idx, txt in enumerate(text_list):
            norm = " ".join(txt.strip().lower().split())
            if not norm:
                continue
            h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            hashes.setdefault(h, []).append(f"candidate_{idx+1}")
        duplicate_groups = [group for group in hashes.values() if len(group) > 1]

    duplicate_count = sum(len(g) for g in duplicate_groups)
    near_misses = find_near_misses(decisions, config=config)

    return PoolSummary(
        total_candidates=len(decisions),
        counts_by_tier=counts_by_tier,
        needs_review_count=needs_review_count,
        parse_failure_count=parse_failure_count,
        duplicate_count=duplicate_count,
        duplicate_groups=duplicate_groups,
        near_misses=near_misses,
        why_not_map=why_not_map
    )
