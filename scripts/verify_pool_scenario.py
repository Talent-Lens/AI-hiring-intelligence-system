#!/usr/bin/env python3
"""
scripts/verify_pool_scenario.py
Rebuilds the pool analysis scenario dynamically from 8 uploaded candidate resumes
containing 1 duplicate pair (7 unique candidates) evaluated against
tests/fixtures/jds/backend_engineer.txt using build_decision.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.llm.schemas import CandidateEvaluation, EvaluatedCompetency, ResumeProfile
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts, Recommendation, EligibilityResult, EligibilityItem
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.decision.pool import rank_pool, calculate_percentile, find_near_misses, generate_why_not, summarize_pool


def main():
    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    jd_text = jd_path.read_text(encoding="utf-8")
    jd_prof = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)
    scoring_cfg = load_scoring_config()

    # 7 Unique candidate profiles + 1 duplicate to be added
    unique_profiles = [
        # Cand 1: Strong candidate (Advance, ~82)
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
            ],
            "hard_fail": False
        },
        # Cand 2: Near-miss below Advance cutoff (Consider, ~72-73, target Advance 75.0)
        {
            "id": "candidate_02_near_miss_advance.pdf",
            "tenure": 2.7,
            "legacy": 0.80,
            "comps": [
                ("python", "must", "strong", 4, "Architected Python backend services and APIs"),
                ("fastapi", "must", "good", 3, "Built REST endpoints with FastAPI"),
                ("django", "must", "good", 3, "Maintained Django web portal"),
                ("postgresql", "standard", "good", 3, "Queried and maintained PostgreSQL databases"),
                ("docker", "standard", "good", 3, "Docker containerized deployments"),
                ("ci/cd", "standard", "partial", 2, "Configured basic GitHub Actions workflow"),
                ("redis", "standard", "good", 3, "Redis cache lookups"),
                ("microservices", "standard", "partial", 2, "Microservices communication over REST"),
                ("git", "standard", "partial", 2, "Git branching and pull requests")
            ],
            "hard_fail": False
        },
        # Cand 3: Solid Mid Consider candidate (~60-64)
        {
            "id": "candidate_03_solid_consider.pdf",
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
            ],
            "hard_fail": False
        },
        # Cand 4: Near-miss below Consider cutoff (Hold, ~51-53, target Consider 55.0)
        {
            "id": "candidate_04_near_miss_consider.pdf",
            "tenure": 2.2,
            "legacy": 0.65,
            "comps": [
                ("python", "must", "good", 3, "Built Python CLI and data services"),
                ("fastapi", "must", "good", 3, "FastAPI web services development"),
                ("django", "must", "partial", 2, "Basic knowledge of Django ORM"),
                ("postgresql", "standard", "good", 3, "Relational schemas in PostgreSQL"),
                ("docker", "standard", "partial", 2, "Docker containerization tutorial"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, ""),
                ("microservices", "standard", "not_evidenced", 0, ""),
                ("git", "standard", "not_evidenced", 0, "")
            ],
            "hard_fail": False
        },
        # Cand 5: Solid Hold candidate (~37-40, 2 missing must-haves)
        {
            "id": "candidate_05_solid_hold.pdf",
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
            ],
            "hard_fail": False
        },
        # Cand 6: Poor Fit / Low Match (Not A Fit, ~18)
        {
            "id": "candidate_06_not_a_fit.pdf",
            "tenure": 0.5,
            "legacy": 0.20,
            "comps": [
                ("python", "must", "not_evidenced", 0, ""),
                ("fastapi", "must", "not_evidenced", 0, ""),
                ("django", "must", "not_evidenced", 0, ""),
                ("postgresql", "standard", "not_evidenced", 0, ""),
                ("docker", "standard", "partial", 1, "Ran container command in tutorial"),
                ("ci/cd", "standard", "not_evidenced", 0, ""),
                ("redis", "standard", "not_evidenced", 0, "")
            ],
            "hard_fail": False
        },
        # Cand 7: Not Eligible (Hard requirement failure, e.g. location/clearance)
        {
            "id": "candidate_07_not_eligible.pdf",
            "tenure": 3.0,
            "legacy": 0.70,
            "comps": [
                ("python", "must", "good", 3, "Experienced Python backend engineer"),
                ("fastapi", "must", "good", 3, "Developed API microservices in FastAPI"),
                ("django", "must", "good", 3, "Built Django apps"),
                ("postgresql", "standard", "good", 3, "PostgreSQL administration"),
                ("docker", "standard", "good", 3, "Docker containers"),
                ("ci/cd", "standard", "good", 3, "CI/CD setup"),
                ("redis", "standard", "good", 3, "Redis cache")
            ],
            "hard_fail": True
        }
    ]

    raw_candidates = []
    candidate_texts = {}

    for p in unique_profiles:
        comp_items = []
        raw_text_parts = [f"Resume of candidate {p['id']} with {p['tenure']} years experience."]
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
                verification_source="candidate_evaluator" if has_quote else None,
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
                stated_location="Remote, India"
            ),
            competency_evaluations=comp_items
        )

        facts = ResumeFacts(
            total_experience=p["tenure"],
            tenure_range=(p["tenure"], p["tenure"]),
            year_only_dates=False,
            raw_text=raw_resume
        )

        # Build decision
        dec = build_decision(
            jd_profile=jd_prof,
            merged_competencies=merged,
            candidate_evaluation=cand_eval,
            resume_facts=facts,
            legacy_result={"final_score": p["legacy"], "rule_score": p["legacy"]},
            engine_mode="llm",
            config=scoring_cfg
        )

        # Inject hard fail for candidate 7 to test NOT_ELIGIBLE tier
        if p["hard_fail"]:
            dec.recommendation = Recommendation.NOT_ELIGIBLE
            dec.eligibility = EligibilityResult(
                passed=False,
                hard_fails=[
                    EligibilityItem(
                        source_line="Must be legally authorized to work in the United States without sponsorship.",
                        constraint_types=["work_authorization"],
                        is_hard=True,
                        status="fail",
                        supporting_quote="Located outside US, requires visa sponsorship",
                        reasoning="Candidate explicitly requires visa sponsorship."
                    )
                ]
            )
            dec.verdict = "Candidate failed mandatory hard eligibility requirement: work authorization."

        raw_candidates.append({
            "filename": p["id"],
            "decision": dec
        })

    # Add exactly 1 duplicate resume to form 8 uploads total (1 duplicate pair: cand 1 and cand 8)
    dup_id = "candidate_08_duplicate_of_01.pdf"
    raw_candidates.append({
        "filename": dup_id,
        "decision": raw_candidates[0]["decision"]
    })
    candidate_texts[dup_id] = candidate_texts[unique_profiles[0]["id"]]

    # Run summarize_pool which deduplicates and computes all metrics over unique candidates
    pool_summary = summarize_pool(raw_candidates, candidate_texts=candidate_texts, config=scoring_cfg)
    ps_dict = pool_summary.model_dump()

    print("=== 6. POOL ANALYSIS OF 8 UPLOADED RESUMES (7 UNIQUE CANDIDATES) ===")
    print(f"Total Uploaded Count: {pool_summary.uploaded_count}")
    print(f"Unique Candidate Count: {pool_summary.unique_count}")
    print(f"Duplicate Count: {pool_summary.duplicate_count}")
    print(f"Duplicate Groups: {pool_summary.duplicate_groups}")
    print("\nFunnel Counts per Tier (COMPUTED OVER UNIQUE CANDIDATES ONLY):")
    for tier, count in pool_summary.counts_by_tier.items():
        print(f"  - {tier}: {count}")

    # Deduplicated list of candidates for ranking & percentiles
    unique_candidates = [c for c in raw_candidates if c["filename"] != dup_id]
    ranked_unique = rank_pool(unique_candidates)
    unique_dec_objs = [c["decision"] for c in unique_candidates]

    print("\nRanking Order with Spec Percentiles (N_lower / (N - 1)) over Unique Candidates:")
    for rank_idx, item in enumerate(ranked_unique):
        fn = item["filename"]
        d = item["decision"]
        pct = calculate_percentile(d, unique_dec_objs)
        rec_str = d.recommendation.value
        score_str = f"{d.fit_score:.2f}"
        print(f"  Rank {rank_idx+1}: {fn:<35} | Tier: {rec_str:<12} | Fit Score: {score_str:>6} | Percentile: {pct:>5.1f}%")

    print("\nNear-Miss List:")
    for nm in pool_summary.near_misses:
        d = nm["decision"]
        fit_val = nm["fit_score"]
        fn = d.get("filename") if isinstance(d, dict) else getattr(d, "filename", "candidate")
        print(f"  - Candidate: {fn}")
        print(f"    Target Tier:  {nm['target_tier'].upper()}")
        print(f"    Fit Score:    {fit_val:.2f}")
        print(f"    Points Away:  {nm['points_away']:.2f}")
        print(f"    Gaps Holding Back:")
        for g in nm.get("gaps", []):
            print(f"      * {g}")

    print("\nWhy Not Reasons (not_a_fit & not_eligible ONLY):")
    for cid, reason in pool_summary.why_not_map.items():
        print(f"  - {cid}: {reason}")

    print("\nGaps (consider & hold ONLY):")
    for cid, gaps in pool_summary.gaps_map.items():
        print(f"  - {cid}:")
        for g in gaps:
            print(f"      * {g}")


if __name__ == "__main__":
    main()
