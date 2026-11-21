# NLP_Engine/decision/text_builder.py
import re
from typing import List, Dict, Any, Tuple, Optional
from .schemas import GroundedInsight, Recommendation
from .scorer import load_scoring_config

BANNED_PHRASES = [
    "proven strength",
    "satisfying core stated requirements",
    "broad baseline coverage",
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
    credits: Dict[str, float],
    seniority: str = "mid",
    config: Optional[dict] = None
) -> Tuple[List[GroundedInsight], List[GroundedInsight]]:
    cfg = config or load_scoring_config()
    expected_depth_map = cfg.get("expected_depth", {
        "intern": 2.5, "entry": 2.5, "mid": 3.0, "senior": 3.5, "lead": 4.0
    })
    expected_d = expected_depth_map.get(seniority.lower(), 3.0)

    eval_map = {}
    for ev in candidate_evaluations:
        name = getattr(ev, "name", ev.get("name", "") if isinstance(ev, dict) else "")
        eval_map[name.lower().strip()] = ev

    strength_candidates = []
    # 1. Strengths: verified quotes only, match_level != not_evidenced
    for comp in merged_competencies:
        comp_name = comp.get("name", "").strip()
        comp_name_lower = comp_name.lower()
        w = weights_used.get(comp_name, 2.0)
        c = credits.get(comp_name, 0.0)

        ev = eval_map.get(comp_name_lower)
        if not ev:
            continue

        match_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
        depth = float(getattr(ev, "depth", ev.get("depth", 0) if isinstance(ev, dict) else 0))
        quote = getattr(ev, "evidence_quote", ev.get("evidence_quote", "") if isinstance(ev, dict) else "")
        span = getattr(ev, "quote_span", ev.get("quote_span", None) if isinstance(ev, dict) else None)
        quote_verified = getattr(ev, "quote_verified", ev.get("quote_verified", False) if isinstance(ev, dict) else False)

        if match_level != "not_evidenced" and quote and quote_verified:
            score_contrib = w * c
            strength_candidates.append({
                "name": comp_name,
                "rating": f"{match_level} (depth {int(depth)} of 4)",
                "quote": clean_quote(quote),
                "span": span,
                "reasoning": f"Evidenced in candidate project/work experience with depth {int(depth)} of 4",
                "score": score_contrib
            })

    # Sort top strengths by score contribution
    strength_candidates.sort(key=lambda x: x["score"], reverse=True)
    selected_strengths = strength_candidates[:3]
    selected_strength_names = {s["name"].lower().strip() for s in selected_strengths}

    strengths = [
        GroundedInsight(
            competency_name=s["name"],
            rating_or_depth=s["rating"],
            quote=s["quote"],
            quote_span=s["span"],
            reasoning=s["reasoning"]
        )
        for s in selected_strengths
    ]

    # 2. Concerns:
    # Rule 1: A competency CANNOT appear as both a strength and a concern
    # Rule 2: Concerns ONLY for STATED competencies
    # Rule 3: Only with credit < 0.8 OR depth < expected_depth for the level
    # Rule 4: Do not pad to three! If none: "No gaps identified among the evaluated competencies."
    # Rule 5: 0-4 scale in words ("depth X of 4"), never "3/5", never call depth 3 "partial"
    # Rule 6: Every strength/concern quote must be verified
    concern_candidates = []
    for comp in merged_competencies:
        comp_name = comp.get("name", "").strip()
        comp_name_lower = comp_name.lower()
        if comp_name_lower in selected_strength_names:
            continue

        source = comp.get("source", "stated")
        if source != "stated":
            continue

        w = weights_used.get(comp_name, 2.0)
        c = credits.get(comp_name, 0.0)

        ev = eval_map.get(comp_name_lower)
        if ev:
            match_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
            depth = float(getattr(ev, "depth", ev.get("depth", 0) if isinstance(ev, dict) else 0))
            quote = getattr(ev, "evidence_quote", ev.get("evidence_quote", "") if isinstance(ev, dict) else "")
            span = getattr(ev, "quote_span", ev.get("quote_span", None) if isinstance(ev, dict) else None)
            quote_verified = getattr(ev, "quote_verified", ev.get("quote_verified", False) if isinstance(ev, dict) else False)
        else:
            match_level = "not_evidenced"
            depth = 0.0
            quote = ""
            span = None
            quote_verified = False

        if c < 0.8 or (depth < expected_d and match_level != "not_evidenced"):
            loss = w * (1.0 - c)
            if match_level == "not_evidenced":
                reasoning = "Not evidenced in the resume"
                c_quote = ""
                c_span = None
                r_depth = "not evidenced"
            else:
                reasoning = f"Evidenced below expected depth ({int(depth)} of 4 vs expected {expected_d:.1f})"
                c_quote = clean_quote(quote) if (quote and quote_verified) else ""
                c_span = span if quote_verified else None
                r_depth = f"{match_level} (depth {int(depth)} of 4)"

            concern_candidates.append({
                "name": comp_name,
                "rating": r_depth,
                "quote": c_quote,
                "span": c_span,
                "reasoning": reasoning,
                "loss": loss
            })

    concern_candidates.sort(key=lambda x: x["loss"], reverse=True)
    if not concern_candidates:
        concerns = [
            GroundedInsight(
                competency_name="",
                rating_or_depth="",
                quote="",
                quote_span=None,
                reasoning="No gaps identified among the evaluated competencies."
            )
        ]
    else:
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

    top_skills = [s.competency_name for s in strengths[:2] if s.competency_name]
    skills_part = f"with evidence in {', '.join(top_skills)}" if top_skills else "with no qualifying technical competencies evidenced"

    tier_label = tier.value.replace("_", " ").title()

    # Deduplicate role title and seniority
    sen_lower = seniority.lower().strip()
    title_lower = role_title.lower().strip()
    if sen_lower in title_lower:
        level_title = role_title
    else:
        level_title = f"{seniority}-level {role_title}"

    if unmet_must:
        must_part = f", but lacks evidence for {len(unmet_must)} mandatory requirement(s): {', '.join(unmet_must)}"
    else:
        must_part = ", with all stated mandatory requirements evidenced"

    sparse_part = f" (evaluated with inferred {role_title} rubric due to sparse JD)" if jd_sufficiency < 40 else ""

    verdict = f"Recommendation is {tier_label} for {level_title} {skills_part}{must_part}{sparse_part}."

    # Strip banned phrases
    for bp in BANNED_PHRASES:
        verdict = re.sub(re.escape(bp), "", verdict, flags=re.I)

    # Clean double spaces
    return re.sub(r'\s+', ' ', verdict).strip()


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
                rating_or_depth=f"{m_level} (depth {int(depth)} of 4)",
                quote=clean_quote(quote),
                quote_span=span,
                reasoning=f"Evidenced in candidate project/work experience with depth {int(depth)} of 4"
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
                rating_or_depth=f"{m_level} (depth {int(depth)} of 4)" if m_level != "not_evidenced" else "not evidenced",
                quote=clean_quote(quote) if verified else "",
                quote_span=span if verified else None,
                reasoning="Evidenced below expected depth" if m_level != "not_evidenced" else "Not evidenced in the resume"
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
    return build_verdict(
        tier=recommendation,
        strengths=strengths or [],
        merged_competencies=[],
        candidate_evaluations=[],
        seniority=seniority,
        jd_sufficiency=jd_sufficiency,
        role_title=role_title
    )
