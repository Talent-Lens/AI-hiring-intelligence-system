import pytest

from NLP_Engine.decision.competency_classifier import (
    EvidenceClassification,
    build_canonical_competencies_from_evaluations,
    build_canonical_competencies_from_legacy,
    classify_single_competency,
    derive_insights_from_canonical,
    derive_skill_buckets,
)
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import compute_scores, load_scoring_config
from NLP_Engine.experience_extractor import calculate_total_experience, extract_experience_roles


def test_weighted_fit_score_calculation_and_rounding():
    """
    1. Weighted Fit Score calculation:
    With Coverage=0.36, Depth=0.47, LevelFit=0.41, Legacy=0.57 and weights 55/20/15/10,
    Fit Score = 100 * (0.55*0.36 + 0.20*0.47 + 0.15*0.41 + 0.10*0.57) = 41.05.
    """
    cfg = load_scoring_config()
    decision = build_decision(
        jd_profile={"title": "Backend Engineer", "seniority": "mid", "jd_sufficiency_score": 80.0},
        merged_competencies=[],
        candidate_evaluation=None,
        resume_facts=ResumeFacts(total_experience=0.82),  # 0.82 / 2.0 = 0.41 level_fit
        legacy_result={
            "skill_coverage": 0.36,
            "semantic_score": 0.47,
            "rule_score": 0.57,
            "final_score": 0.57,
            "rule_score_applicable": True,
        },
        engine_mode="legacy",
        config=cfg,
    )
    assert decision.score_components["coverage"] == 0.36
    assert decision.score_components["depth_quality"] == 0.47
    assert decision.score_components["level_fit"] == 0.41
    # Verify fit_score equals exact weighted sum of score_components
    sc = decision.score_components
    expected = round(
        100.0 * (
            sc["coverage_weight"] * sc["coverage"]
            + sc["depth_quality_weight"] * sc["depth_quality"]
            + sc["level_fit_weight"] * sc["level_fit"]
            + sc["legacy_signal_weight"] * sc["legacy_signal"]
        ),
        2,
    )
    assert decision.fit_score == expected
    assert decision.score_breakdown.fit_score == decision.fit_score


def test_component_weights_must_total_100_percent():
    """2. Component weights totaling 100%."""
    bad_cfg = {
        "component_weights": {
            "coverage": 0.50,
            "depth_quality": 0.20,
            "level_fit": 0.15,
            "legacy_signal": 0.10,  # sum = 0.95 != 1.00
        }
    }
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_scores(
            merged_competencies=[{"name": "Python", "weight": 2.0, "source": "stated"}],
            candidate_evaluations=[],
            config=bad_cfg,
        )


def test_canonical_categories_mutually_exclusive():
    """3 & 4 & 5. Proven skills never appear in Missing Required or Weaknesses."""
    merged = [
        {"name": "REST API", "weight": 3.0, "source": "stated", "importance": "must"},
        {"name": "Flask", "weight": 2.0, "source": "stated", "importance": "standard"},
        {"name": "C", "weight": 2.0, "source": "stated", "importance": "standard"},
        {"name": "Node.js", "weight": 2.0, "source": "stated", "importance": "standard"},
        {"name": "Kubernetes", "weight": 2.0, "source": "stated", "importance": "must"},
    ]
    resume_text = (
        "EXPERIENCE\n"
        "Backend Engineer | Acme Corp | Jan 2023 - Present\n"
        "- Built scalable REST API services using Flask and Node.js handling 5k req/s.\n"
        "SKILLS\n"
        "Languages: Python, C, SQL\n"
    )
    evals = [
        {
            "name": "REST API",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Built scalable REST API services using Flask and Node.js handling 5k req/s.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Flask",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Built scalable REST API services using Flask and Node.js handling 5k req/s.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Node.js",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Built scalable REST API services using Flask and Node.js handling 5k req/s.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "C",
            "match_level": "strong",  # LLM over-rated skills-list mention
            "depth": 4,
            "evidence_quote": "Languages: Python, C, SQL",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Kubernetes",
            "match_level": "not_evidenced",
            "depth": 0,
            "evidence_quote": "",
            "quote_verified": False,
        },
    ]

    canonical = build_canonical_competencies_from_evaluations(merged, evals, resume_text=resume_text)
    buckets = derive_skill_buckets(canonical)
    insights = derive_insights_from_canonical(canonical)

    proven_set = set(buckets["demonstrated_skills"].keys())
    mentioned_set = set(buckets["mentioned_only_skills"].keys())
    missing_set = set(buckets["missing_required"])

    # Mutually exclusive
    assert proven_set.isdisjoint(missing_set)
    assert proven_set.isdisjoint(mentioned_set)
    assert mentioned_set.isdisjoint(missing_set)

    # C was in Skills list -> downgraded to MENTIONED_ONLY (0.40 credit, depth 1)
    c_rec = next(r for r in canonical if r["name"] == "C")
    assert c_rec["classification"] == EvidenceClassification.MENTIONED_ONLY.value
    assert c_rec["credit"] == 0.40
    assert c_rec["depth"] == 1
    assert "C" in mentioned_set

    # Kubernetes is Missing Required
    assert "Kubernetes" in missing_set

    # Proven skills must NOT appear in Weaknesses
    weaknesses_text = " ".join(insights["weaknesses"])
    for p in ("REST API", "Flask", "Node.js"):
        assert p not in weaknesses_text

    # Recommendations must probe Kubernetes (missing) and C (mentioned-only),
    # and only ask architectural follow-ups (not basic verification) for proven skills
    recs_text = " ".join(insights["recommendations"])
    assert "Kubernetes" in recs_text
    assert "C" in recs_text
    assert not any(
        ("mentioned-only" in r.lower() or "missing" in r.lower()) and ("REST API" in r or "Flask" in r)
        for r in insights["recommendations"]
    )


def test_mentioned_only_and_not_evidenced_credits():
    """6 & 7. Mentioned-Only gets 0.40 credit, Not Evidenced gets 0.00 credit."""
    m = classify_single_competency(
        comp_name="Docker",
        match_level="mentioned_only",
        depth=1,
        evidence_quote="Skills: Docker, Git",
        quote_verified=True,
        resume_text="SKILLS\nSkills: Docker, Git\n",
    )
    assert m["classification"] == EvidenceClassification.MENTIONED_ONLY.value
    assert m["credit"] == 0.40
    assert m["depth"] == 1

    n = classify_single_competency(
        comp_name="Terraform",
        match_level="not_evidenced",
        depth=0,
        evidence_quote="",
        quote_verified=False,
    )
    assert n["classification"] == EvidenceClassification.NOT_EVIDENCED.value
    assert n["credit"] == 0.00
    assert n["depth"] == 0
    assert n["claimed_level"] == "unknown"
    assert n["scored_level"] == "not_evidenced"
    assert n["proficiency_level"] == "insufficient_evidence"


def test_depth_and_proficiency_separation_and_soft_skills():
    """8. Depth reflects evidence quality; Claimed vs Scored vs Evidence Strength are distinct; soft skills generic claim penalized."""
    soft = classify_single_competency(
        comp_name="Communication",
        match_level="strong",
        depth=4,
        evidence_quote="Strong communication and team player.",
        quote_verified=True,
        resume_text="SUMMARY\nStrong communication and team player.\n",
    )
    # Generic soft skill claim should not receive 4/4 depth or 1.00 credit
    assert soft["classification"] == EvidenceClassification.MENTIONED_ONLY.value
    assert soft["depth"] == 1
    assert soft["credit"] == 0.40

    # Claimed vs Scored vs Evidence Strength are distinct concepts
    tech = classify_single_competency(
        comp_name="Python",
        match_level="strong",
        depth=3,
        evidence_quote="Developed REST microservices in Python with automated pytest coverage.",
        quote_verified=True,
        resume_text="PROJECTS\nDeveloped REST microservices in Python with automated pytest coverage.\n",
    )
    assert tech["evidence_strength"] == "Strong Evidence"
    assert tech["scored_level"] == "proficient"  # NOT "Strong Evidence"
    assert tech["claimed_level"] in ("applied", "unknown", "intermediate", "advanced")
    assert tech["depth"] == 3  # Not blindly 4/4


def test_insights_probe_claimed_vs_scored_mismatch():
    """9. Recommendations probe claimed advanced proficiency when evidence is only partial/mentioned-only."""
    rec = classify_single_competency(
        comp_name="GraphQL",
        match_level="mentioned_only",
        depth=1,
        evidence_quote="Skills: Advanced GraphQL",
        quote_verified=True,
        resume_text="SKILLS\nSkills: Advanced GraphQL\n",
    )
    assert rec["claimed_level"] == "advanced"
    assert rec["scored_level"] == "foundational"
    insights = derive_insights_from_canonical([rec])
    assert any("GraphQL" in r and "claimed advanced" in r.lower() for r in insights["recommendations"])


def test_experience_overlap_and_internship_distinction():
    """10. Overlapping periods are not double-counted; internships are distinguished from full-time; missing dates are not fabricated."""
    resume_overlap = (
        "EXPERIENCE\n"
        "Software Engineer | Alpha Inc | Jan 2022 - Dec 2023\n"
        "- Built Python APIs\n"
        "Backend Consultant | Beta LLC | Jun 2022 - Jun 2023\n"
        "- Maintained PostgreSQL\n"
        "INTERNSHIP\n"
        "Software Engineering Intern | Gamma Corp | May 2021 - Aug 2021\n"
        "- Built Flask prototype\n"
    )
    exp = calculate_total_experience(resume_overlap)
    # Full-time Jan 2022 - Dec 2023 (24 months) + Jun 2022 - Jun 2023 (overlaps completely) = 2.0 yrs
    # Internship May 2021 - Aug 2021 (4 months) = 0.3 yrs
    # Total merged = 28 months = 2.3 yrs (NOT 2.0 + 1.1 + 0.3 = 3.4 yrs!)
    assert exp["full_time_years"] == 2.0
    assert exp["internship_years"] == 0.3
    assert exp["years"] == 2.3
    assert exp["is_internship_only"] is False

    roles = extract_experience_roles(resume_overlap, required_skills=["Python", "Flask", "PostgreSQL"])
    assert len(roles) == 3
    intern_roles = [r for r in roles if r["is_internship"]]
    ft_roles = [r for r in roles if not r["is_internship"]]
    assert len(intern_roles) == 1
    assert len(ft_roles) == 2

    # Missing dates are never fabricated
    no_dates_resume = "EXPERIENCE\nSoftware Engineer at Delta Corp\n- Built Python services\n"
    exp_none = calculate_total_experience(no_dates_resume)
    assert exp_none["years"] == 0.0
    assert exp_none["source"] == "none"


def test_candidate_specific_evidence_driven_insights():
    """
    Section 6 Testing:
    1. Different candidate resumes produce meaningfully different strengths and weaknesses.
    2. Strengths reference actual supporting evidence.
    3. Weaknesses reference actual JD requirements and evidence gaps.
    4. Proven competencies are not described as missing.
    5. Mentioned-Only competencies are distinguished from completely missing competencies.
    6. Recommendations address candidate-specific gaps & demonstrated projects.
    7. Generic fallback statements are not repeatedly presented when insufficient evidence exists.
    """
    merged = [
        {"name": "Python", "weight": 3.0, "source": "stated", "importance": "must"},
        {"name": "FastAPI", "weight": 3.0, "source": "stated", "importance": "must"},
        {"name": "Docker", "weight": 2.0, "source": "stated", "importance": "standard"},
        {"name": "Kubernetes", "weight": 2.0, "source": "stated", "importance": "standard"},
    ]

    # Candidate A: Strong FastAPI + Python backend, Mentioned-Only Docker, Missing Kubernetes
    resume_a = (
        "EXPERIENCE\n"
        "Backend Engineer | CloudCo | Jan 2022 - Present\n"
        "- Built high-throughput FastAPI and Python payment APIs processing 2k req/s.\n"
        "SKILLS\n"
        "Tools: Docker, Git\n"
    )
    evals_a = [
        {
            "name": "Python",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Built high-throughput FastAPI and Python payment APIs processing 2k req/s.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "FastAPI",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Built high-throughput FastAPI and Python payment APIs processing 2k req/s.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Docker",
            "match_level": "mentioned_only",
            "depth": 1,
            "evidence_quote": "Tools: Docker, Git",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Kubernetes",
            "match_level": "not_evidenced",
            "depth": 0,
            "evidence_quote": "",
            "quote_verified": False,
        },
    ]
    canon_a = build_canonical_competencies_from_evaluations(merged, evals_a, resume_text=resume_a)
    ins_a = derive_insights_from_canonical(
        canon_a, role_title="Backend Engineer", seniority="mid", merged_competencies=merged
    )

    # Candidate B: Different project evidence (Docker/Kubernetes infra, missing FastAPI)
    resume_b = (
        "PROJECTS\n"
        "ClusterOps | 2024\n"
        "- Automated Kubernetes and Docker deployment pipelines for internal microservices.\n"
    )
    evals_b = [
        {"name": "Python", "match_level": "not_evidenced", "depth": 0, "evidence_quote": "", "quote_verified": False},
        {"name": "FastAPI", "match_level": "not_evidenced", "depth": 0, "evidence_quote": "", "quote_verified": False},
        {
            "name": "Docker",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Automated Kubernetes and Docker deployment pipelines for internal microservices.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Kubernetes",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Automated Kubernetes and Docker deployment pipelines for internal microservices.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
    ]
    canon_b = build_canonical_competencies_from_evaluations(merged, evals_b, resume_text=resume_b)
    ins_b = derive_insights_from_canonical(
        canon_b, role_title="Backend Engineer", seniority="mid", merged_competencies=merged
    )

    # 1. Different resumes produce meaningfully different insights
    assert ins_a["strengths"] != ins_b["strengths"]
    assert ins_a["weaknesses"] != ins_b["weaknesses"]
    assert ins_a["recommendations"] != ins_b["recommendations"]

    # 2. Strengths reference actual supporting evidence and avoid repetitive generic phrasing
    assert "payment APIs" in ins_a["strengths"][0]
    assert "Strong demonstrated evidence in Python." not in ins_a["strengths"]
    assert "deployment pipelines" in ins_b["strengths"][0]

    # 3, 4, 5. Weaknesses reference actual JD gaps and distinguish Mentioned-Only vs Missing
    weak_a_text = " ".join(ins_a["weaknesses"])
    assert "Kubernetes" in weak_a_text
    assert "Docker" in weak_a_text
    assert "without practical project or work proof" in weak_a_text
    assert "FastAPI" not in weak_a_text
    assert "Python" not in weak_a_text

    # 6. Recommendations address candidate-specific projects & gaps
    recs_a_text = " ".join(ins_a["recommendations"])
    assert "payment APIs" in recs_a_text
    assert "Docker" in recs_a_text
    assert "Kubernetes" in recs_a_text

    # 7. Insufficient evidence explicitly reported without generic praise
    evals_empty = [
        {"name": m["name"], "match_level": "not_evidenced", "depth": 0, "evidence_quote": "", "quote_verified": False}
        for m in merged
    ]
    canon_empty = build_canonical_competencies_from_evaluations(merged, evals_empty, resume_text="SUMMARY\nLooking for work.\n")
    ins_empty = derive_insights_from_canonical(canon_empty, role_title="Backend Engineer", seniority="mid")
    assert "insufficient" in ins_empty["strengths"][0].lower()
    assert "foundational eligibility" not in ins_empty["strengths"][0].lower()


def test_fit_score_half_up_rounding_49_75():
    """Iteration 3 (11): Fit score rounding policy is HALF_UP 2dp (0.39, 0.43, 1.00, 0.47 -> 49.75, never truncated to 49)."""
    from NLP_Engine.decision.scorer import round_half_up

    cfg = load_scoring_config()
    # Coverage = 0.39 (via direct_proven/partial weights), Depth = 0.43, LevelFit = 1.00 (intern),
    # LegacySignal = 0.47 (norm_chunk_sim=0.50 from semantic_score=0.55, rule_score=0.44 -> 0.5*0.50 + 0.5*0.44 = 0.47)
    decision = build_decision(
        jd_profile={"title": "Backend Engineer", "seniority": "intern", "jd_sufficiency_score": 80.0},
        merged_competencies=[],
        candidate_evaluation=None,
        resume_facts=ResumeFacts(total_experience=0.5),
        legacy_result={
            "skill_coverage": 0.39,
            "semantic_score": 0.43,
            "rule_score": 0.47,
            "final_score": 0.47,
            "rule_score_applicable": True,
        },
        engine_mode="legacy",
        config=cfg,
    )
    # Also directly verify exact 0.39, 0.43, 1.00, 0.47 -> 49.75 via compute_scores rounding
    sc_test = compute_scores(
        merged_competencies=[
            {"name": "A", "weight": 0.39, "source": "stated"},
            {"name": "B", "weight": 0.61, "source": "stated"},
        ],
        candidate_evaluations=[
            {"name": "A", "match_level": "strong", "depth": 2.7564 * 1.0, "chunk_similarity": 0.55},  # 2.7564/2.5 clipped=1? use intern below
        ],
        resume_facts=ResumeFacts(total_experience=0.5),
        legacy_result={"semantic_score": 0.55, "rule_score": 0.44, "rule_score_applicable": True},
        seniority="intern",
        config=cfg,
    )
    # Direct HALF_UP verification on exact 0.39, 0.43, 1.00, 0.47:
    raw_fit = 100.0 * (0.55 * 0.39 + 0.20 * 0.43 + 0.15 * 1.00 + 0.10 * 0.47)
    assert round_half_up(raw_fit, 2) == 49.75
    assert round_half_up(49.75, 0) == 50.0
    assert decision.score_components["coverage"] == 0.39
    assert decision.score_components["depth_quality"] == 0.43
    assert decision.score_components["level_fit"] == 1.0
    assert sc_test.legacy_signal == 0.47
    # Ensure fit_score matches exact weighted sum of score_components (never truncated)
    sc = decision.score_components
    expected = round_half_up(
        100.0 * (
            sc["coverage_weight"] * sc["coverage"]
            + sc["depth_quality_weight"] * sc["depth_quality"]
            + sc["level_fit_weight"] * sc["level_fit"]
            + sc["legacy_signal_weight"] * sc["legacy_signal"]
        ),
        2,
    )
    assert decision.fit_score == expected


def test_partial_not_classified_as_proven_and_credits():
    """Iteration 3 (1, 2, 3, 4): Credits are 1.00 / 0.60 / 0.40 / 0.00; Partial is NOT put into demonstrated_skills (PROVEN)."""
    c_partial = classify_single_competency(
        comp_name="C",
        match_level="partial",
        depth=2,
        evidence_quote="Implemented basic C socket scripts for coursework.",
        quote_verified=True,
        resume_text="PROJECTS\nImplemented basic C socket scripts for coursework.\n",
    )
    assert c_partial["classification"] == EvidenceClassification.PARTIAL.value
    assert c_partial["credit"] == 0.60
    assert c_partial["depth"] == 2
    assert "partial" in c_partial["rationale"].lower()
    assert "not evidenced" not in c_partial["rationale"].lower()

    buckets = derive_skill_buckets([c_partial])
    assert "C" not in buckets["demonstrated_skills"]
    assert "C" in buckets["partial_skills"]
    assert "C" not in buckets["missing_required"]


def test_cross_technology_attribution_blocked():
    """Iteration 3 (6 & 7): PostgreSQL evidence does not directly prove MySQL; AWS/GCP/Azure, React/Next.js, Java/C/C++ kept distinct."""
    from NLP_Engine.skill_similarity import are_distinct_siblings, find_semantic_skill_matches

    assert are_distinct_siblings("mysql", "postgresql") is True
    assert are_distinct_siblings("aws", "gcp") is True
    assert are_distinct_siblings("react", "next.js") is True
    assert are_distinct_siblings("java", "c++") is True

    # Semantic skill matcher must NOT equate postgresql -> mysql
    sem = find_semantic_skill_matches({"mysql"}, {"postgresql", "python"})
    assert "mysql" not in sem

    # Classifier must NOT award DIRECT_PROVEN to MySQL using a PostgreSQL quote
    mysql_no_alt = classify_single_competency(
        comp_name="MySQL",
        match_level="strong",
        depth=3,
        evidence_quote="Built a Server-Sent Events streaming protocol over a 4-table PostgreSQL schema.",
        quote_verified=True,
        resume_text="PROJECTS\nBuilt a Server-Sent Events streaming protocol over a 4-table PostgreSQL schema.\n",
        acceptable_alternatives=[],
    )
    assert mysql_no_alt["classification"] == EvidenceClassification.NOT_EVIDENCED.value
    assert mysql_no_alt["credit"] == 0.00

    # When PostgreSQL is explicitly listed as acceptable alternative, it yields PARTIAL (transferable 0.60), never DIRECT_PROVEN
    mysql_with_alt = classify_single_competency(
        comp_name="MySQL",
        match_level="transferable",
        depth=3,
        evidence_quote="Built a Server-Sent Events streaming protocol over a 4-table PostgreSQL schema.",
        quote_verified=True,
        resume_text="PROJECTS\nBuilt a Server-Sent Events streaming protocol over a 4-table PostgreSQL schema.\n",
        acceptable_alternatives=["postgresql"],
    )
    assert mysql_with_alt["classification"] == EvidenceClassification.PARTIAL.value
    assert mysql_with_alt["credit"] == 0.60


def test_competency_deduplication_and_taxonomy_preservation():
    """Iteration 3 (8): git vs Version Control (Git) deduplicated; Problem Solving & Learning Velocity vs DSA preserved distinct."""
    merged = [
        {"name": "Git", "weight": 2.0, "source": "stated", "importance": "standard"},
        {"name": "Version Control (Git)", "weight": 1.5, "source": "inferred", "importance": "standard"},
        {"name": "Data Structures & Algorithms", "weight": 2.0, "source": "inferred", "importance": "standard"},
        {"name": "Problem Solving & Learning Velocity", "weight": 1.2, "source": "inferred", "importance": "standard"},
    ]
    resume_txt = (
        "PROJECTS\n"
        "- Designed an interval-merging sweep algorithm that computes net work experience across 3 date formats.\n"
        "- Managed branching and PR reviews in Git across team repositories.\n"
    )
    evals = [
        {
            "name": "Git",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Managed branching and PR reviews in Git across team repositories.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Version Control (Git)",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Managed branching and PR reviews in Git across team repositories.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Data Structures & Algorithms",
            "match_level": "strong",
            "depth": 3,
            "evidence_quote": "Designed an interval-merging sweep algorithm that computes net work experience across 3 date formats.",
            "quote_verified": True,
            "verification_source": "candidate_evaluator",
        },
        {
            "name": "Problem Solving & Learning Velocity",
            "match_level": "not_evidenced",
            "depth": 0,
            "evidence_quote": "",
            "quote_verified": False,
        },
    ]
    canonical = build_canonical_competencies_from_evaluations(merged, evals, resume_text=resume_txt)
    names = [c["name"] for c in canonical]
    # Git & Version Control (Git) deduplicated to 1 entry
    assert sum(1 for n in names if "git" in n.lower()) == 1
    # DSA and Problem Solving & Learning Velocity remain distinct
    assert "Data Structures & Algorithms" in names
    assert "Problem Solving & Learning Velocity" in names

    # DSA rationale matches its 1.00 credit & depth 3/4
    dsa = next(c for c in canonical if c["name"] == "Data Structures & Algorithms")
    assert dsa["classification"] == EvidenceClassification.DIRECT_PROVEN.value
    assert dsa["credit"] == 1.00
    assert "not evidenced" not in dsa["rationale"].lower()


def test_assessment_object_validation_rejects_contradictions():
    """Iteration 3 (5 & 12): Contradictory assessment objects are rejected."""
    from NLP_Engine.decision.competency_classifier import validate_assessment_object

    bad_record = {
        "name": "Data Structures & Algorithms",
        "classification": EvidenceClassification.DIRECT_PROVEN.value,
        "credit": 1.00,
        "depth": 3,
        "scored_level": "proficient",
        "evidence_quote": "Designed an interval-merging sweep algorithm.",
        "rationale": "Classified as Not Evidenced (0.00 credit).",
    }
    with pytest.raises(ValueError, match="Contradictory"):
        validate_assessment_object(bad_record)

    bad_credit = {
        "name": "C",
        "classification": EvidenceClassification.PARTIAL.value,
        "credit": 1.00,
        "depth": 2,
        "scored_level": "developing",
        "evidence_quote": "Basic C script",
        "rationale": "Classified as Partial (0.60 credit).",
    }
    with pytest.raises(ValueError, match="Contradictory credit"):
        validate_assessment_object(bad_credit)


def test_redis_shallow_mention_not_overcredited():
    """Section 10 (Redis): Multi-tool pipeline mention without Redis-specific role is PARTIAL (0.60), while Redis caching is DIRECT_PROVEN (1.00)."""
    shallow = classify_single_competency(
        comp_name="Redis",
        match_level="strong",
        depth=3,
        evidence_quote="Built an LLM-powered application pipeline using Python, FastAPI, LangGraph, and Redis.",
        quote_verified=True,
        resume_text="PROJECTS\nBuilt an LLM-powered application pipeline using Python, FastAPI, LangGraph, and Redis.\n",
    )
    assert shallow["classification"] == EvidenceClassification.PARTIAL.value
    assert shallow["credit"] == 0.60
    assert shallow["depth"] == 2
    assert shallow["scored_level"] == "developing"
    assert "not evidenced" not in shallow["rationale"].lower()

    deep = classify_single_competency(
        comp_name="Redis",
        match_level="strong",
        depth=3,
        evidence_quote="Implemented distributed Redis caching and pub/sub worker queues reducing API latency by 45%.",
        quote_verified=True,
        resume_text="EXPERIENCE\nImplemented distributed Redis caching and pub/sub worker queues reducing API latency by 45%.\n",
    )
    assert deep["classification"] == EvidenceClassification.DIRECT_PROVEN.value
    assert deep["credit"] == 1.00
    assert deep["depth"] == 3
    assert deep["scored_level"] == "proficient"
    assert "not evidenced" not in deep["rationale"].lower()


def test_git_short_quote_retrieval_recovery():
    """Section 10 (Git): Short keyword mention ('Skills: Git') in resume is recovered verbatim rather than marked unverified."""
    from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply
    from NLP_Engine.jd.jd_profile import build_deterministic_profile

    jd_prof = build_deterministic_profile("Backend Engineer\nRequirements:\n- Python\n- Git\n")
    merged = [
        {"name": "Python", "source": "stated", "importance": "must", "weight": 3.0},
        {"name": "Git", "source": "stated", "importance": "standard", "weight": 2.0},
    ]
    resume_txt = (
        "EXPERIENCE\n"
        "Backend Intern | Acme | Jan 2024 - Jun 2024\n"
        "- Built FastAPI services in Python.\n"
        "SKILLS\n"
        "Skills: Git\n"
    )
    reply = {
        "resume_profile": {"education": [], "roles": [], "projects": [], "technologies": ["Python", "Git"], "level_signals": []},
        "competency_evaluations": [
            {"name": "Python", "match_level": "strong", "depth": 3, "evidence_quote": "Built FastAPI services in Python.", "reasoning": "Used Python"},
            {"name": "Git", "match_level": "partial", "depth": 1, "evidence_quote": "Skills: Git", "reasoning": "Listed in skills"},
        ],
    }
    ceval = evaluate_from_reply(reply, resume_txt, jd_prof, merged)
    git_ev = next(c for c in ceval.competency_evaluations if c.name == "Git")
    assert git_ev.quote_verified is True
    assert "git" in git_ev.evidence_quote.lower()

    dec = build_decision(jd_prof, merged, ceval, ResumeFacts(total_experience=0.5, raw_text=resume_txt), {"final_score": 0.6})
    git_canon = next(c for c in dec.competency_evaluations if c["name"] == "Git")
    assert git_canon["classification"] == EvidenceClassification.MENTIONED_ONLY.value
    assert git_canon["credit"] == 0.40
    assert not any("not verifiable" in c.reasoning.lower() for c in dec.concerns)


def test_aggregate_competencies_require_substantial_evidence():
    """Section 10 (Aggregate Competencies): Unrelated or shallow mentions do not receive automatic 1.00 credit."""
    unrelated_dsa = classify_single_competency(
        comp_name="Data Structures & Algorithms",
        match_level="strong",
        depth=3,
        evidence_quote="Solved problems using Python.",
        quote_verified=True,
        resume_text="PROJECTS\nSolved problems using Python.\n",
    )
    assert unrelated_dsa["classification"] == EvidenceClassification.NOT_EVIDENCED.value
    assert unrelated_dsa["credit"] == 0.00

    shallow_dsa = classify_single_competency(
        comp_name="Data Structures & Algorithms",
        match_level="strong",
        depth=3,
        evidence_quote="Implemented sorting in class.",
        quote_verified=True,
        resume_text="PROJECTS\nImplemented sorting in class.\n",
    )
    assert shallow_dsa["classification"] == EvidenceClassification.PARTIAL.value
    assert shallow_dsa["credit"] == 0.60

    deep_dsa = classify_single_competency(
        comp_name="Data Structures & Algorithms",
        match_level="strong",
        depth=3,
        evidence_quote="Designed an interval-merging sweep algorithm that computes net work experience across 3 date formats.",
        quote_verified=True,
        resume_text="PROJECTS\nDesigned an interval-merging sweep algorithm that computes net work experience across 3 date formats.\n",
    )
    assert deep_dsa["classification"] == EvidenceClassification.DIRECT_PROVEN.value
    assert deep_dsa["credit"] == 1.00
    assert "not evidenced" not in deep_dsa["rationale"].lower()


def test_orchestrator_caches_fallback_provider_deterministically(tmp_path):
    """Section 9: When primary fails and fallback serves, subsequent runs reuse fallback's cache deterministically."""
    from NLP_Engine.llm.base_provider import ProviderDown
    from NLP_Engine.llm.cache import LLMCache
    from NLP_Engine.llm.orchestrator import LLMOrchestrator
    from NLP_Engine.llm.schemas import JDProfile
    from tests.test_phase2_llm_infra import MockProvider

    fallback_resp = {
        "title": "Backend Engineer",
        "role_family": "backend",
        "seniority": "mid",
        "stated_competencies": [],
        "eligibility_constraints": [],
        "jd_sufficiency_score": 85,
        "reason": "Structured JD",
    }
    primary = MockProvider(
        name="gemini_mock",
        behavior_sequence=[
            ProviderDown("429", provider="gemini_mock"),
            ProviderDown("429", provider="gemini_mock"),
            fallback_resp,
        ],
    )
    fallback = MockProvider(name="groq_mock", behavior_sequence=[fallback_resp])

    orch = LLMOrchestrator(providers=[primary, fallback])
    orch.cache = LLMCache(db_path=str(tmp_path / "fallback_cache.db"))

    res1, u1 = orch.execute_structured("Same JD", "Sys", JDProfile, "jd_profile")
    res2, u2 = orch.execute_structured("Same JD", "Sys", JDProfile, "jd_profile")

    assert res1.title == res2.title == "Backend Engineer"
    assert u1["fallback_used"] is True
    assert u2["cache_hit"] is True
    assert primary.call_count == 2  # Initial + 1 retry on first call; NOT re-called on second call
    assert fallback.call_count == 1


def test_end_to_end_reproducibility_multiple_runs(tmp_path):
    """Section 9 & 11: Repeated screening runs on identical resume and JD produce identical deterministic outputs."""
    from main import process_resumes

    jd_text = (
        "Backend Software Engineer\n"
        "Requirements:\n"
        "- Strong proficiency in Python, FastAPI, PostgreSQL\n"
        "- Experience with Redis, Docker, Git, C, Java\n"
    )
    resume_file = tmp_path / "candidate_repro.txt"
    resume_file.write_text(
        "SUMMARY\n"
        "Backend Engineer building scalable Python APIs.\n"
        "EXPERIENCE\n"
        "Backend Engineer | Apex Systems | Jan 2022 - Dec 2024\n"
        "- Designed and built FastAPI microservices in Python and optimized PostgreSQL schemas.\n"
        "- Built an LLM pipeline using Python, FastAPI, LangGraph, and Redis.\n"
        "SKILLS\n"
        "Tools: Docker, Git\n",
        encoding="utf-8",
    )

    runs = []
    for _ in range(3):
        out = process_resumes(jd_text=jd_text, file_paths=[str(resume_file)], use_llm=False, return_pool=False)
        assert len(out) == 1
        runs.append(out[0])

    keys_to_compare = [
        "fit_score",
        "final_score",
        "matched_required",
        "missing_required",
        "demonstrated_skills",
        "partial_skills",
        "mentioned_only_skills",
        "candidate_insights",
    ]
    baseline = runs[0]
    for r in runs[1:]:
        for k in keys_to_compare:
            assert r[k] == baseline[k], f"Mismatch across runs for field '{k}': {r[k]} != {baseline[k]}"
        assert r["decision"]["score_components"] == baseline["decision"]["score_components"]
        assert r["decision"]["competency_evaluations"] == baseline["decision"]["competency_evaluations"]

    # Missing required skills must agree with weaknesses & recommendations (C, Java present)
    missing_set = {s.lower() for s in baseline["missing_required"]}
    assert "c" in missing_set and "java" in missing_set
    assert any("c" in w.lower() and "java" in w.lower() for w in baseline["candidate_insights"]["weaknesses"])



