# NLP_Engine/decision/text_builder.py
import re
from typing import List, Dict, Any, Tuple, Optional
from .schemas import GroundedInsight, Recommendation

BANNED_PHRASES = [
    "foundational eligibility",
    "demonstrates",
    "well-rounded",
]


def clean_quote(quote: str, max_words: int = 25) -> str:
    """Ensures verbatim quote is concise and does not exceed word limit."""
    words = quote.strip().split()
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return " ".join(words)


def build_insights(
    merged_competencies: List[Dict[str, Any]],
    candidate_evaluations: List[Any],
    weights_used: Dict[str, float],
    credits: Dict[str, float]
) -> Tuple[List[GroundedInsight], List[GroundedInsight]]:
    eval_map = {}
    for ev in candidate_evaluations:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        eval_map[name.lower().strip()] = ev

    strength_candidates = []
    concern_candidates = []

    for comp in merged_competencies:
        comp_name = comp.get("name", "").strip()
        comp_name_lower = comp_name.lower()
        w = weights_used.get(comp_name, 2.0)
        c = credits.get(comp_name, 0.0)
        source = comp.get("source", "stated")
        importance = comp.get("importance", "standard")

        ev = eval_map.get(comp_name_lower)
        if not ev:
            continue

        match_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
        depth = float(getattr(ev, "depth", ev.get("depth", 0) if isinstance(ev, dict) else 0))
        quote = getattr(ev, "evidence_quote", ev.get("evidence_quote", "") if isinstance(ev, dict) else "")
        span = getattr(ev, "quote_span", ev.get("quote_span", None) if isinstance(ev, dict) else None)
        quote_verified = getattr(ev, "quote_verified", ev.get("quote_verified", False) if isinstance(ev, dict) else False)

        # Strengths: only evidenced and verified quotes
        if match_level != "not_evidenced" and quote and quote_verified:
            score_contrib = w * c
            strength_candidates.append({
                "name": comp_name,
                "rating": f"{match_level} (depth {int(depth)})",
                "quote": clean_quote(quote),
                "span": span,
                "reasoning": f"Evidenced in candidate project/work experience with depth {int(depth)}/5",
                "score": score_contrib
            })

        # Concerns: stated competencies prioritized first, sorted by w * (1 - c)
        if c < 1.0:
            loss = w * (1.0 - c)
            priority_mult = 2.0 if source == "stated" else 1.0
            if match_level == "not_evidenced":
                reasoning = "Not evidenced in the resume"
                c_quote = ""
                c_span = None
            else:
                reasoning = f"Evidenced at partial depth ({int(depth)}/5); lacking production complexity proof"
                c_quote = clean_quote(quote) if quote and quote_verified else ""
                c_span = span if quote_verified else None

            concern_candidates.append({
                "name": comp_name,
                "rating": f"{match_level} (depth {int(depth)})" if match_level != "not_evidenced" else "not evidenced",
                "quote": c_quote,
                "span": c_span,
                "reasoning": reasoning,
                "loss": loss * priority_mult
            })

    # Sort top strengths by score contribution
    strength_candidates.sort(key=lambda x: x["score"], reverse=True)
    strengths = [
        GroundedInsight(
            competency_name=s["name"],
            rating_or_depth=s["rating"],
            quote=s["quote"],
            quote_span=s["span"],
            reasoning=s["reasoning"]
        )
        for s in strength_candidates[:3]
    ]

    # Sort top concerns by impact loss
    concern_candidates.sort(key=lambda x: x["loss"], reverse=True)
    concerns = [
        GroundedInsight(
            competency_name=c["name"],
            rating_or_depth=c["rating"],
            quote=c["quote"],
            quote_span=c["span"],
            reasoning=c["reasoning"]
        )
        for c in concern_candidates[:3]
    ]

    return strengths, concerns


def build_verdict(
    tier: Recommendation,
    strengths: List[GroundedInsight],
    merged_competencies: List[Dict[str, Any]],
    candidate_evaluations: List[Any],
    seniority: str,
    jd_sufficiency: float,
    role_title: str
) -> str:
    eval_map = {}
    for ev in candidate_evaluations:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        eval_map[name.lower().strip()] = ev

    # Identify not-evidenced stated must-have competencies
    unmet_must = []
    for comp in merged_competencies:
        if comp.get("source") == "stated" and comp.get("importance") == "must":
            c_name = comp.get("name", "")
            ev = eval_map.get(c_name.lower().strip())
            m_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
            if m_level == "not_evidenced":
                unmet_must.append(c_name)

    top_skills = [s.competency_name for s in strengths[:2]]
    skills_part = f"with proven strength in {', '.join(top_skills)}" if top_skills else "with broad baseline coverage"

    tier_label = tier.value.replace("_", " ").title()

    if unmet_must:
        must_part = f", but lacks evidence for {len(unmet_must)} mandatory requirement(s): {', '.join(unmet_must)}"
    else:
        must_part = ", satisfying core stated requirements"

    sparse_part = f" evaluated against an inferred {role_title.lower()} rubric" if jd_sufficiency < 40 else ""

    verdict = (
        f"Recommendation is {tier_label} for {seniority}-level {role_title} {skills_part}{must_part}{sparse_part}."
    )

    # Sanity check against banned phrases
    for bp in BANNED_PHRASES:
        verdict = re.sub(re.escape(bp), "shows evidence of", verdict, flags=re.I)

    return verdict


def select_grounded_strengths(
    candidate_evaluations: List[Any],
    max_count: int = 3
) -> List[GroundedInsight]:
    strengths = []
    for ev in candidate_evaluations:
        m_level = getattr(ev, "match_level", "")
        depth = getattr(ev, "depth", 0)
        quote = getattr(ev, "evidence_quote", "")
        verified = getattr(ev, "quote_verified", False)
        span = getattr(ev, "quote_span", None)
        c_name = getattr(ev, "name", "")
        if m_level != "not_evidenced" and quote and verified:
            strengths.append(GroundedInsight(
                competency_name=c_name,
                rating_or_depth=f"{m_level} (depth {depth})",
                quote=clean_quote(quote),
                quote_span=span,
                reasoning=f"Evidenced in candidate project/work experience with depth {depth}/5"
            ))
    strengths.sort(key=lambda s: s.rating_or_depth, reverse=True)
    return strengths[:max_count]


def select_grounded_concerns(
    candidate_evaluations: List[Any],
    merged_competencies: Optional[List[Dict[str, Any]]] = None,
    max_count: int = 3
) -> List[GroundedInsight]:
    concerns = []
    for ev in candidate_evaluations:
        m_level = getattr(ev, "match_level", "")
        depth = getattr(ev, "depth", 0)
        quote = getattr(ev, "evidence_quote", "")
        verified = getattr(ev, "quote_verified", False)
        span = getattr(ev, "quote_span", None)
        c_name = getattr(ev, "name", "")
        if m_level in ("partial", "not_evidenced", "transferable") or depth < 3:
            concerns.append(GroundedInsight(
                competency_name=c_name,
                rating_or_depth=f"{m_level} (depth {depth})" if m_level != "not_evidenced" else "not evidenced",
                quote=clean_quote(quote) if verified else "",
                quote_span=span if verified else None,
                reasoning="Evidenced at partial depth; lacking production complexity proof" if m_level != "not_evidenced" else "Not evidenced in the resume"
            ))
    return concerns[:max_count]


def build_recruiter_verdict(
    recommendation: Recommendation,
    seniority: str = "mid",
    role_title: str = "Backend Engineer",
    strengths: Optional[List[GroundedInsight]] = None,
    concerns: Optional[List[GroundedInsight]] = None,
    jd_sufficiency: float = 80.0,
    unmet_must_haves: Optional[List[str]] = None
) -> str:
    top_skills = [s.competency_name for s in (strengths or [])[:2]]
    skills_part = f"with proven strength in {', '.join(top_skills)}" if top_skills else "with broad baseline coverage"
    tier_label = recommendation.value.replace("_", " ").title()

    if unmet_must_haves:
        must_part = f", but lacks evidence for {len(unmet_must_haves)} mandatory requirement(s): {', '.join(unmet_must_haves)}"
    else:
        must_part = ", satisfying core stated requirements"

    sparse_part = f" evaluated against an inferred {role_title.lower()} rubric" if jd_sufficiency < 40 else ""

    verdict = (
        f"Recommendation is {tier_label} for {seniority}-level {role_title} {skills_part}{must_part}{sparse_part}."
    )
    for bp in BANNED_PHRASES:
        verdict = re.sub(re.escape(bp), "shows evidence of", verdict, flags=re.I)
    return verdict
