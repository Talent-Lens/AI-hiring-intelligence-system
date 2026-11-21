#!/usr/bin/env python3
"""
scripts/verify_pool_scenario.py
Rebuilds the pool analysis scenario dynamically from 8 code-generated synthetic
CandidateEvaluation objects evaluated against tests/fixtures/jds/backend_engineer.txt
using build_decision.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.llm.schemas import CandidateEvaluation, EvaluatedCompetency, ResumeProfile
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts, Recommendation
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.decision.pool import rank_pool, calculate_percentile, find_near_misses, generate_why_not, summarize_pool


def main():
    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    jd_text = jd_path.read_text(encoding="utf-8")
    jd_prof = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)
    scoring_cfg = load_scoring_config()

    # 8 Code-generated synthetic candidate evaluations
    profiles_data = [
        # Cand 1: Strong senior/lead candidate (Advance, >80)
        {
            "id": "candidate_01_strong.pdf",
            "tenure": 4.5,
            "legacy": 0.90,
            "comps": [
                ("python", "must", "strong", 4, "Architected high-throughput async Python services"),
                ("fastapi", "must", "strong", 4, "Built production FastAPI REST APIs with pydantic schemas"),
                ("django", "must", "strong", 4, "Led enterprise Django monolith with automated testing"),
                ("postgresql", "standard", "strong", 4, "Optimized PostgreSQL indexes and partitioned tables"),
                ("docker", "standard", "strong", 4, "Multi-stage Docker builds and orchestration"),
                ("ci/cd", "standard", "good", 3, "Built automated GitHub Actions deployment pipelines"),
                ("redis", "standard", "good", 3, "In-memory caching and session management using Redis"),
                ("microservices", "standard", "good", 3, "Distributed microservices backend architecture")
            ]
        },
        # Cand 2: Solid Mid backend dev (Advance, ~76-78)
        {
            "id": "candidate_02_solid_mid.pdf",
            "tenure": 3.2,
            "legacy": 0.85,
            "comps": [
                ("python", "must", "good", 3, "Developed backend microservices using Python"),
                ("fastapi", "must", "good", 3, "Created robust REST APIs using FastAPI"),
                ("django", "must", "good", 3, "Built full stack features in Django"),
                ("postgresql", "standard", "good", 3, "Designed relational schemas in PostgreSQL"),
                ("docker", "standard", "good", 3, "Containerized microservices with Docker"),
                ("ci/cd", "standard", "partial", 2, "Configured basic CI test runner"),
                ("redis", "standard", "good", 3, "Used Redis for caching"),
                ("microservices", "standard", "partial", 2, "Service to service communication")
            ]
        },
        # Cand 3: Near-miss below Advance cutoff (Consider, ~72-74)
        {
            "id": "candidate_03_near_miss_advance.pdf",
            "tenure": 2.5,
            "legacy": 0.78,
            "comps": [
                ("python", "must", "good", 3, "Developed backend microservices in Python"),
                ("fastapi", "must", "good", 3, "Built REST endpoints with FastAPI"),
                ("django", "must", "good", 3, "Maintained Django web portal"),
                ("postgresql", "standard", "good", 3, "Queried and maintained PostgreSQL databases"),
                ("docker", "standard", "partial", 2, "Basic Docker compose environment setup"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, ""),
                ("microservices", "standard", "partial", 2, "Basic microservice interaction")
            ]
        },
        # Cand 4: Solid Consider candidate (~64-67)
        {
            "id": "candidate_04_mid_consider.pdf",
            "tenure": 2.2,
            "legacy": 0.72,
            "comps": [
                ("python", "must", "good", 3, "Wrote Python scripts and services"),
                ("fastapi", "must", "good", 3, "Developed backend services using FastAPI"),
                ("django", "must", "not_evidenced", 0, ""), # 1 missing must-have caps at consider
                ("postgresql", "standard", "good", 3, "Used PostgreSQL for persistence"),
                ("docker", "standard", "good", 3, "Docker container management"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "good", 3, "Redis key value lookups")
            ]
        },
        # Cand 5: Transferable stack candidate (~58-60)
        {
            "id": "candidate_05_transferable.pdf",
            "tenure": 2.0,
            "legacy": 0.65,
            "comps": [
                ("python", "must", "good", 3, "Built Python scripts for automation"),
                ("fastapi", "must", "transferable", 2, "Experience in Express transferable to FastAPI REST APIs"),
                ("django", "must", "partial", 2, "Contributed to Django internal tooling"),
                ("postgresql", "standard", "partial", 2, "Basic SQL and relational database queries"),
                ("docker", "standard", "partial", 2, "Used Docker desktop in local development"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, "")
            ]
        },
        # Cand 6: Near-miss below Consider cutoff (Hold, ~52-54)
        {
            "id": "candidate_06_near_miss_consider.pdf",
            "tenure": 1.5,
            "legacy": 0.60,
            "comps": [
                ("python", "must", "good", 3, "Academic Python coursework and scripts"),
                ("fastapi", "must", "partial", 2, "Built a small student project with FastAPI"),
                ("django", "must", "partial", 2, "Basic knowledge of Django ORM"),
                ("postgresql", "standard", "partial", 2, "Basic SQLite and PostgreSQL queries"),
                ("docker", "standard", "not_evidenced", 0, ""),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, "")
            ]
        },
        # Cand 7: Missing must-haves (Hold, capped at hold)
        {
            "id": "candidate_07_missing_must.pdf",
            "tenure": 2.5,
            "legacy": 0.50,
            "comps": [
                ("python", "must", "not_evidenced", 0, ""),
                ("fastapi", "must", "not_evidenced", 0, ""), # 2 missing must-haves caps at hold
                ("django", "must", "good", 3, "Maintained Django web portal"),
                ("postgresql", "standard", "good", 3, "PostgreSQL schema and query optimization"),
                ("docker", "standard", "good", 3, "Dockerized services"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, "")
            ]
        },
        # Cand 8: Unrelated / Poor Fit (Not A Fit, ~12-25)
        {
            "id": "candidate_08_poor_fit.pdf",
            "tenure": 0.5,
            "legacy": 0.35,
            "comps": [
                ("python", "must", "not_evidenced", 0, ""),
                ("fastapi", "must", "not_evidenced", 0, ""),
                ("django", "must", "not_evidenced", 0, ""),
                ("postgresql", "standard", "not_evidenced", 0, ""),
                ("docker", "standard", "partial", 1, "Ran container command in tutorial"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, "")
            ]
        }
    ]

    decisions = []
    candidate_texts = {}

    for p in profiles_data:
        comp_items = []
        raw_text_parts = [f"Resume of candidate for backend engineer role with {p['tenure']} years experience."]
        for (c_name, imp, m_level, depth, quote) in p["comps"]:
            has_quote = bool(quote)
            comp_items.append(EvaluatedCompetency(
                name=c_name,
                source="stated",
                importance=imp,
                match_level=m_level,
                depth=depth,
                evidence_quote=quote,
                quote_verified=has_quote,
                quote_span=(len(" ".join(raw_text_parts)), len(" ".join(raw_text_parts)) + len(quote)) if has_quote else None,
                verification_source="verified_fixture" if has_quote else None,
                reasoning=f"Candidate evidence for {c_name}",
                chunk_similarity=0.85 if has_quote else 0.0,
                agreement="agree"
            ))
            if quote:
                raw_text_parts.append(quote)

        raw_resume = "\n".join(raw_text_parts)
        candidate_texts[p["id"]] = raw_resume

        cand_eval = CandidateEvaluation(
            filename_or_id=p["id"],
            engine_mode="llm",
            resume_profile=ResumeProfile(
                roles=[],
                technologies=["Python", "FastAPI", "PostgreSQL", "Docker", "Django"],
                stated_location="Bengaluru, India"
            ),
            competency_evaluations=comp_items
        )

        facts = ResumeFacts(
            total_experience=p["tenure"],
            tenure_range=(p["tenure"], p["tenure"]),
            year_only_dates=False,
            raw_text=raw_resume
        )

        dec = build_decision(
            jd_profile=jd_prof,
            merged_competencies=merged,
            candidate_evaluation=cand_eval,
            resume_facts=facts,
            legacy_result={"final_score": p["legacy"], "rule_score": p["legacy"]},
            engine_mode="llm",
            config=scoring_cfg
        )

        decisions.append({
            "filename": p["id"],
            "decision": dec
        })

    # Add 1 duplicate candidate to test deduplication
    decisions.append({
        "filename": "candidate_01_duplicate.pdf",
        "decision": decisions[0]["decision"]
    })
    candidate_texts["candidate_01_duplicate.pdf"] = candidate_texts[profiles_data[0]["id"]]

    # Summarize pool
    pool_summary = summarize_pool(decisions, candidate_texts=candidate_texts, config=scoring_cfg)
    ps_dict = pool_summary.model_dump()

    print("=== 6b. POOL ANALYSIS OF 8 SYNTHETIC CANDIDATES (COMPUTED VIA BUILD_DECISION) ===")
    print("Funnel Counts per Tier:", ps_dict["counts_by_tier"])
    print("Total Candidates (deduplicated):", ps_dict["total_candidates"])
    print("Duplicate Count:", ps_dict["duplicate_count"])
    print("Duplicate Groups:", ps_dict["duplicate_groups"])
    print("Needs Review Count:", ps_dict["needs_review_count"])

    dec_objs = [x["decision"] for x in decisions]
    ranked = rank_pool(decisions)
    print("\nRanking Order with Spec Percentiles (N_lower / (N - 1)):")
    for rank_idx, item in enumerate(ranked):
        fn = item["filename"]
        d = item["decision"]
        pct = calculate_percentile(d, dec_objs)
        why = generate_why_not(d, target_recommendation="advance") if d.recommendation != Recommendation.ADVANCE else "N/A (Advanced)"
        print(f"  Rank {rank_idx+1}: {fn} | Score: {d.fit_score:.2f} | Tier: {d.recommendation.value} | Percentile: {pct}% | Why Not: {why}")

    print("\nNear Miss Candidates:")
    near_misses = find_near_misses(dec_objs, config=scoring_cfg)
    for nm in near_misses:
        print(f"  - Target: {nm['target_tier'].upper()} | Score: {nm['fit_score']:.2f} | Points Away: {nm['points_away']:.2f} | Note: {nm['note']}")

    # Percentile test under 5 candidates
    small_pool = dec_objs[:3]
    print("\nPercentile for small pool (3 candidates < 5 threshold):")
    for d in small_pool:
        print(f"  Candidate score {d.fit_score:.2f}: percentile={calculate_percentile(d, small_pool)}")


if __name__ == "__main__":
    main()
