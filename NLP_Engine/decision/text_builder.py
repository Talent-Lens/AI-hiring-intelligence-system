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


def extract_transferred_from(reasoning: str) -> Optional[str]:
    """Extracts origin technology from transferable reasoning text."""
    if not reasoning:
        return None
    m = re.search(r'(?:transferable from|transferable to .*? from|skills transferable from|experience transferable from)\s+([A-Za-z0-9\s/]+?)(?:\s+microservices|\s+backend|\s+architecture|\s+with|\s+to|\.|$)', reasoning, re.IGNORECASE)
    if m:
        clean = m.group(1).strip()
        if len(clean) > 2 and len(clean) < 30:
            return clean
    if "ruby on rails" in reasoning.lower() or "rails" in reasoning.lower():
        return "Ruby on Rails"
    return None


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
        verif_src = getattr(ev, "verification_source", ev.get("verification_source", None) if isinstance(ev, dict) else None)
        ev_reasoning = getattr(ev, "reasoning", ev.get("reasoning", "") if isinstance(ev, dict) else "")

        # Untrusted or unsourced quotes are treated as unverified
        is_trusted_verified = quote_verified and (verif_src in ("candidate_evaluator", "ingest_verifier"))

        # Strengths: must have verified quote, match_level != not_evidenced, and not be below expected depth/credit
        if match_level != "not_evidenced" and quote and is_trusted_verified and (depth >= expected_d or c >= 0.8):
            score_contrib = w * c
            transferred_from = extract_transferred_from(ev_reasoning) if match_level == "transferable" else None
            if transferred_from:
                rating_str = f"transferable from {transferred_from} (depth {int(depth)} of 4)"
                reasoning_str = f"Transferable experience from {transferred_from} with depth {int(depth)} of 4"
            else:
                rating_str = f"{match_level} (depth {int(depth)} of 4)"
                reasoning_str = f"Evidenced in candidate project/work experience with depth {int(depth)} of 4"

            strength_candidates.append({
                "name": comp_name,
                "rating": rating_str,
                "quote": clean_quote(quote),
                "span": span,
                "reasoning": reasoning_str,
                "credit": c,
                "depth": depth,
                "weight": w
            })

    # Deduplicate quotes: if one quote supports multiple competencies, group them as "comp1, comp2"
    grouped_strengths = []
    seen_quotes = {}
    for s in strength_candidates:
        q = s["quote"]
        if q in seen_quotes:
            idx = seen_quotes[q]
            grouped_strengths[idx]["name"] += f", {s['name']}"
            grouped_strengths[idx]["credit"] = max(grouped_strengths[idx]["credit"], s["credit"])
            grouped_strengths[idx]["depth"] = max(grouped_strengths[idx]["depth"], s["depth"])
            grouped_strengths[idx]["weight"] += s["weight"]
        else:
            seen_quotes[q] = len(grouped_strengths)
            grouped_strengths.append(dict(s))

    # Top evidence ordered strictly by (credit, depth, effective_weight) descending
    grouped_strengths.sort(
        key=lambda x: (x["credit"], x["depth"], x["weight"]),
        reverse=True
    )
    selected_strengths = grouped_strengths[:3]

    # Collect individual names of selected strengths to ensure concerns set is disjoint
    selected_strength_names = set()
    for s in selected_strengths:
        for sub_name in s["name"].split(","):
            selected_strength_names.add(sub_name.strip().lower())

    strengths = [
        GroundedInsight(
            competency_name=s["name"],
            rating_or_depth=s["rating"],
            quote=s["quote"],
            quote_span=s["span"],
            reasoning=s["reasoning"],
            summary=(
                f"Applied in candidate work/projects: \"{s['quote']}\" (depth {int(s['depth'])} of 4)."
                if s["quote"]
                else s["reasoning"]
            ),
        )
        for s in selected_strengths
    ]

    # 2. Concerns:
    # Rule 1: A competency CANNOT appear as both a strength and a concern
    # Rule 2: Concerns ONLY for STATED competencies
    # Rule 3: Only with credit < 0.8 OR depth < expected_depth (strictly <)
    # Rule 4: Do not pad to three! If none: "No gaps identified among the evaluated competencies."
    # Rule 5: 0-4 scale in words ("depth X of 4")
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
            verif_src = getattr(ev, "verification_source", ev.get("verification_source", None) if isinstance(ev, dict) else None)
            ev_reasoning = getattr(ev, "reasoning", ev.get("reasoning", "") if isinstance(ev, dict) else "")
            is_trusted_verified = quote_verified and (verif_src in ("candidate_evaluator", "ingest_verifier"))
        else:
            match_level = "not_evidenced"
            depth = 0.0
            quote = ""
            span = None
            is_trusted_verified = False
            ev_reasoning = ""

        # Depth concern condition: strictly depth < expected_d
        is_depth_concern = (depth < expected_d and match_level != "not_evidenced")
        is_credit_concern = (c < 0.8)

        if is_credit_concern or is_depth_concern:
            loss = w * (1.0 - c)
            transferred_from = extract_transferred_from(ev_reasoning) if match_level == "transferable" else None

            model_claimed_level = getattr(ev, "model_claimed_level", ev.get("model_claimed_level", None) if isinstance(ev, dict) else None)

            if model_claimed_level and not is_trusted_verified:
                reasoning = "rated by the model but not verifiable in the resume text"
                c_quote = ""
                c_span = None
                r_depth = f"unverified ({model_claimed_level})"
            elif match_level == "not_evidenced":
                reasoning = "Not evidenced in the resume"
                c_quote = ""
                c_span = None
                r_depth = "not evidenced"
            elif match_level == "mentioned_only":
                reasoning = "Listed in Skills/Keywords without practical project or work proof"
                c_quote = clean_quote(quote) if (quote and is_trusted_verified) else ""
                c_span = span if is_trusted_verified else None
                r_depth = "mentioned_only (depth 1 of 4)"
            elif is_depth_concern:
                reasoning = f"Evidenced below expected depth ({int(depth)} of 4 vs expected {expected_d:.1f})"
                c_quote = clean_quote(quote) if (quote and is_trusted_verified) else ""
                c_span = span if is_trusted_verified else None
                r_depth = f"{match_level} (depth {int(depth)} of 4)"
            elif match_level == "transferable":
                reasoning = f"Transferable match from {transferred_from} provides partial credit (0.6)" if transferred_from else "Transferable match provides partial credit (0.6)"
                c_quote = clean_quote(quote) if (quote and is_trusted_verified) else ""
                c_span = span if is_trusted_verified else None
                r_depth = f"transferable from {transferred_from} (depth {int(depth)} of 4)" if transferred_from else f"transferable (depth {int(depth)} of 4)"
            else:
                reasoning = f"Partial credit ({c:.1f}) below standard full threshold"
                c_quote = clean_quote(quote) if (quote and is_trusted_verified) else ""
                c_span = span if is_trusted_verified else None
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
                reasoning=c["reasoning"],
                summary=(
                    f"{c['reasoning']} — \"{c['quote']}\""
                    if c["quote"]
                    else c["reasoning"]
                ),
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

    # Identify stated must-have competencies and whether any are unmet
    stated_must = [
        comp.get("name", "")
        for comp in merged_competencies
        if comp.get("source") == "stated" and comp.get("importance") == "must"
    ]
    unmet_must = []
    for c_name in stated_must:
        ev = eval_map.get(c_name.lower().strip())
        m_level = getattr(ev, "match_level", ev.get("match_level", "not_evidenced") if isinstance(ev, dict) else "not_evidenced")
        if m_level == "not_evidenced":
            unmet_must.append(c_name)

    top_skills = [s.competency_name for s in strengths[:2] if s.competency_name]
    tier_label = tier.value.replace("_", " ").title()

    sen_lower = seniority.lower().strip()
    title_lower = role_title.lower().strip()
    if sen_lower in title_lower:
        level_title = role_title
    else:
        level_title = f"{sen_lower}-level {role_title}"

    sparse_part = f" (evaluated with inferred {role_title} rubric due to sparse JD)" if jd_sufficiency < 40 else ""

    if not stated_must:
        req_part = f"no mandatory requirements are stated; evaluated against an inferred {role_title} rubric"
        if top_skills:
            verdict = f"Recommendation is {tier_label} for {level_title} based on evidence in {', '.join(top_skills)}; {req_part}."
        else:
            verdict = f"Recommendation is {tier_label} for {level_title} with no qualifying technical competencies evidenced; {req_part}."
    elif unmet_must:
        if top_skills:
            verdict = f"Recommendation is {tier_label} for {level_title} with evidence in {', '.join(top_skills)}, but lacking evidence for {len(unmet_must)} mandatory requirement(s): {', '.join(unmet_must)}{sparse_part}."
        else:
            verdict = f"Recommendation is {tier_label} for {level_title} with no qualifying technical competencies evidenced, lacking {len(unmet_must)} mandatory requirement(s): {', '.join(unmet_must)}{sparse_part}."
    else:
        if top_skills:
            verdict = f"Recommendation is {tier_label} for {level_title} based on evidence in {', '.join(top_skills)}; all stated mandatory requirements are met{sparse_part}."
        else:
            verdict = f"Recommendation is {tier_label} for {level_title} with no qualifying technical competencies evidenced{sparse_part}."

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
        verif_src = getattr(ev, "verification_source", None)
        span = getattr(ev, "quote_span", None)
        c_name = getattr(ev, "name", "")
        is_trusted = verified and (verif_src in ("candidate_evaluator", "ingest_verifier"))
        if m_level != "not_evidenced" and quote and is_trusted:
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
