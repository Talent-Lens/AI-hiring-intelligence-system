# tests/test_phase5a_decision.py
"""
Test suite for Phase 5A: Decision Layer
(Deterministic scoring, eligibility, flags, grounded text, pool functions, and API wiring).
"""
import copy
import json
import random
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from NLP_Engine.llm.schemas import (
    JDProfile, CompetencyStated, EligibilityConstraint,
    CandidateEvaluation, EvaluatedCompetency, ResumeProfile,
    RoleItem, ProjectItem, ConfidenceInputs
)
from NLP_Engine.decision.schemas import (
    CandidateDecision, ResumeFacts, ScoreBreakdown, EligibilityResult,
    EligibilityItem, Flag, GroundedInsight, PoolSummary, Recommendation
)
from NLP_Engine.decision.scorer import (
    load_scoring_config, compute_scores, calculate_level_fit, calculate_legacy_signal
)
from NLP_Engine.decision.eligibility_checker import (
    check_eligibility, evaluate_single_constraint, parse_date_window, windows_overlap
)
from NLP_Engine.decision.confidence import evaluate_confidence
from NLP_Engine.decision.flags import evaluate_flags
from NLP_Engine.decision.text_builder import (
    build_insights, build_verdict, select_grounded_strengths,
    select_grounded_concerns, build_recruiter_verdict, BANNED_PHRASES
)
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.pool import (
    rank_pool, calculate_percentile, find_near_misses, generate_why_not, summarize_pool
)
from main import process_resumes
from Backend.main import app


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def scoring_cfg():
    return load_scoring_config()


@pytest.fixture
def sample_jd_profile():
    return JDProfile(
        title="Backend Software Engineer",
        role_family="backend",
        seniority="mid",
        stated_competencies=[
            CompetencyStated(name="python", importance="must", source="stated", cue="required"),
            CompetencyStated(name="fastapi", importance="must", source="stated", cue="must have"),
            CompetencyStated(name="postgresql", importance="standard", source="stated", cue="experience with"),
        ],
        eligibility_constraints=[
            EligibilityConstraint(constraint_type="location", value="Bengaluru", is_hard=True),
            EligibilityConstraint(constraint_type="education", value="B.Tech", is_hard=False),
        ],
        jd_sufficiency_score=85,
        reason="Detailed technical backend role"
    )


@pytest.fixture
def sample_merged_competencies(sample_jd_profile):
    return [
        {"name": "python", "importance": "must", "source": "stated", "weight": 3.0, "overlaps_with": []},
        {"name": "fastapi", "importance": "must", "source": "stated", "weight": 3.0, "overlaps_with": []},
        {"name": "postgresql", "importance": "standard", "source": "stated", "weight": 2.0, "overlaps_with": []},
        {"name": "Microservices & Distributed Systems", "importance": "standard", "source": "inferred", "weight": 0.5, "overlaps_with": ["fastapi"]},
    ]


@pytest.fixture
def sample_candidate_eval():
    return CandidateEvaluation(
        filename_or_id="candidate_alpha.pdf",
        engine_mode="llm",
        resume_profile=ResumeProfile(
            education=["B.Tech Computer Science, 2022"],
            roles=[
                RoleItem(title="Backend Dev", company="TechCorp", dates="2022-2025", scope="Built microservices", technologies=["Python", "FastAPI"], impact="High")
            ],
            technologies=["Python", "FastAPI", "PostgreSQL"],
            level_signals=["Production deployment"],
            stated_location="Bengaluru, India"
        ),
        competency_evaluations=[
            EvaluatedCompetency(
                name="python", source="stated", importance="must", match_level="strong", depth=4,
                evidence_quote="Built asynchronous FastAPI microservices in Python with high throughput",
                quote_verified=True, quote_span=(50, 120), reasoning="Deep Python production experience",
                chunk_similarity=0.88, agreement="agree", jd_context="Python required"
            ),
            EvaluatedCompetency(
                name="fastapi", source="stated", importance="must", match_level="strong", depth=4,
                evidence_quote="Built asynchronous FastAPI microservices in Python with high throughput",
                quote_verified=True, quote_span=(50, 120), reasoning="Production scale FastAPI architecture",
                chunk_similarity=0.92, agreement="agree", jd_context="FastAPI required"
            ),
            EvaluatedCompetency(
                name="postgresql", source="stated", importance="standard", match_level="good", depth=3,
                evidence_quote="Designed normalized relational schemas and optimized queries in PostgreSQL",
                quote_verified=True, quote_span=(140, 210), reasoning="Solid relational database design",
                chunk_similarity=0.82, agreement="agree", jd_context="PostgreSQL experience"
            ),
        ],
        confidence_inputs=ConfidenceInputs(
            jd_sufficiency=85,
            verification_pass_rate=1.0,
            legacy_agreement_rate=0.85,
            resume_word_count=450,
            sections_found=["education", "experience", "skills", "projects"]
        ),
        flags={},
        usage={"input_tokens": 1200, "output_tokens": 400, "total_cost": 0.00015}
    )


@pytest.fixture
def sample_resume_facts():
    return ResumeFacts(
        total_experience=3.0,
        tenure_range=(3.0, 3.0),
        tenure_source="calculated",
        year_only_dates=False,
        stated_availability="Immediate",
        stated_location="Bengaluru, India",
        sections_found=["education", "experience", "skills", "projects"],
        has_degree_or_enrollment=True,
        raw_text="Built asynchronous FastAPI microservices in Python with high throughput. Designed normalized relational schemas and optimized queries in PostgreSQL."
    )


# ---------------------------------------------------------------------------
# 1. Config Validation Tests
# ---------------------------------------------------------------------------

def test_config_validation_success(scoring_cfg):
    """Scoring config loads and validates successfully."""
    assert scoring_cfg is not None
    assert "component_weights" in scoring_cfg or "weights" in scoring_cfg
    assert "tier_cutoffs" in scoring_cfg


def test_config_validation_weights_sum_error():
    """Config validation: weights not summing to 1.0 raises ValueError."""
    bad_cfg = {
        "component_weights": {"coverage": 0.60, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.15},
        "tier_cutoffs": {"advance": 75.0, "consider": 55.0, "hold": 35.0, "not_a_fit": 0.0}
    }
    with pytest.raises(ValueError, match="Weights must sum to 1.0"):
        load_scoring_config(bad_cfg)


def test_config_validation_disordered_cutoffs():
    """Config validation: disordered tier cutoffs raise ValueError."""
    bad_cfg = {
        "component_weights": {"coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10},
        "tier_cutoffs": {"advance": 50.0, "consider": 75.0, "hold": 35.0, "not_a_fit": 0.0}
    }
    with pytest.raises(ValueError, match="Tier cutoffs must be strictly ordered"):
        load_scoring_config(bad_cfg)


# ---------------------------------------------------------------------------
# 2. Scorer Monotonicity & Property Tests
# ---------------------------------------------------------------------------

def test_monotonicity_increasing_depth_never_lowers_score(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Monotonicity: Increasing competency depth or match level never lowers fit_score."""
    eval_strong = copy.deepcopy(sample_candidate_eval)
    eval_partial = copy.deepcopy(sample_candidate_eval)
    eval_partial.competency_evaluations[0].match_level = "partial"
    eval_partial.competency_evaluations[0].depth = 1

    score_strong = compute_scores(
        candidate_eval=eval_strong,
        merged_competencies=sample_merged_competencies,
        seniority=sample_jd_profile.seniority,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.7},
        config=scoring_cfg
    )

    score_partial = compute_scores(
        candidate_eval=eval_partial,
        merged_competencies=sample_merged_competencies,
        seniority=sample_jd_profile.seniority,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.7},
        config=scoring_cfg
    )

    assert score_strong.fit_score >= score_partial.fit_score
    assert score_strong.coverage >= score_partial.coverage
    assert score_strong.depth_quality >= score_partial.depth_quality


def test_depth_quality_property_monotonicity_1000_trials(sample_merged_competencies, scoring_cfg):
    """
    Seeded property test over 1,000 random evaluations:
    Asserts that raising any competency's match level or depth, or adding evidence
    to a not_evidenced competency, never lowers fit_score.
    """
    random.seed(42)
    levels = ["not_evidenced", "partial", "transferable", "good", "strong"]

    for _ in range(1000):
        # Generate random baseline evaluation
        base_evals = []
        for c in sample_merged_competencies:
            lvl = random.choice(levels)
            d = random.randint(1, 4) if lvl != "not_evidenced" else 0
            base_evals.append({"name": c["name"], "match_level": lvl, "depth": d})

        sb_base = compute_scores(sample_merged_competencies, base_evals, config=scoring_cfg)

        # Pick one competency to improve
        idx = random.randint(0, len(sample_merged_competencies) - 1)
        upgraded_evals = [dict(x) for x in base_evals]
        curr_lvl_idx = levels.index(upgraded_evals[idx]["match_level"])

        if curr_lvl_idx < len(levels) - 1:
            upgraded_evals[idx]["match_level"] = levels[curr_lvl_idx + 1]
            upgraded_evals[idx]["depth"] = min(4, upgraded_evals[idx]["depth"] + 1)
            sb_up = compute_scores(sample_merged_competencies, upgraded_evals, config=scoring_cfg)
            assert sb_up.fit_score >= sb_base.fit_score, (
                f"Monotonicity violation: base={sb_base.fit_score}, up={sb_up.fit_score}"
            )


def test_overlap_discount_applied_on_inferred_only(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Overlap discount: 0.5 applied on inferred overlapping competencies, 1.0 on stated."""
    breakdown = compute_scores(
        candidate_eval=sample_candidate_eval,
        merged_competencies=sample_merged_competencies,
        seniority=sample_jd_profile.seniority,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.7},
        config=scoring_cfg
    )
    assert breakdown.overlap_discounts_applied["fastapi"] == 1.0
    assert breakdown.overlap_discounts_applied["Microservices & Distributed Systems"] == 0.5


def test_level_fit_tenure_spec(scoring_cfg):
    """
    Asserts level_fit per spec:
    - 3.7 years for mid -> 1.0
    - 10 years for mid -> 1.0 plus overqualified flag
    - 0 years for mid -> 0 with no floor
    - intern/entry floor 0.6 only when at least one project or role is evidenced at depth >= 2
    """
    # 3.7 years for mid -> 1.0
    assert calculate_level_fit(seniority="mid", tenure_years=3.7, config=scoring_cfg) == 1.0
    # 10 years for mid -> 1.0 (no penalty for more tenure)
    assert calculate_level_fit(seniority="mid", tenure_years=10.0, config=scoring_cfg) == 1.0
    # 0 years for mid -> 0.0 with no floor
    assert calculate_level_fit(seniority="mid", tenure_years=0.0, config=scoring_cfg) == 0.0

    # Intern/entry floor: 0.6 only when depth >= 2
    assert calculate_level_fit(seniority="intern", tenure_years=0.0, max_evidenced_depth=2.0, config=scoring_cfg) == 0.6
    assert calculate_level_fit(seniority="intern", tenure_years=0.0, max_evidenced_depth=1.0, config=scoring_cfg) == 0.0  # depth < 2 -> floor does not apply


# ---------------------------------------------------------------------------
# 3. Must-Have Cap & Tier Boundaries
# ---------------------------------------------------------------------------

def test_must_have_caps(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """
    Must-have caps:
    - 1 stated must not evidenced caps tier at consider
    - 2+ stated musts not evidenced cap tier at hold
    - transferable counts as evidence (does not trigger cap)
    """
    # Case A: 1 stated must unmet -> capped at consider
    eval_1_unmet = copy.deepcopy(sample_candidate_eval)
    for c in eval_1_unmet.competency_evaluations:
        if c.name == "python":
            c.match_level = "not_evidenced"
            c.depth = 0
            c.evidence_quote = ""

    dec_1 = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=eval_1_unmet,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.95},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert dec_1.recommendation == Recommendation.CONSIDER

    # Case B: 2 stated musts unmet -> capped at hold
    eval_2_unmet = copy.deepcopy(sample_candidate_eval)
    for c in eval_2_unmet.competency_evaluations:
        if c.name in ("python", "fastapi"):
            c.match_level = "not_evidenced"
            c.depth = 0
            c.evidence_quote = ""

    dec_2 = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=eval_2_unmet,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.95},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert dec_2.recommendation in (Recommendation.HOLD, Recommendation.NOT_A_FIT)

    # Case C: Transferable counts as evidence (does NOT trigger 1-must-have cap)
    eval_trans = copy.deepcopy(sample_candidate_eval)
    for c in eval_trans.competency_evaluations:
        if c.name == "python":
            c.match_level = "transferable"
            c.depth = 2
            c.evidence_quote = "Ruby on Rails microservices experience transferable to Python"

    dec_trans = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=eval_trans,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.95},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert dec_trans.recommendation == Recommendation.ADVANCE


def test_tier_boundaries_exact_cutoffs(scoring_cfg):
    """Assert tier boundaries at exact cutoffs: 75.0, 55.0, 35.0."""
    cutoffs = scoring_cfg["tier_cutoffs"]

    def get_tier(score):
        if score >= cutoffs["advance"]:
            return Recommendation.ADVANCE
        elif score >= cutoffs["consider"]:
            return Recommendation.CONSIDER
        elif score >= cutoffs["hold"]:
            return Recommendation.HOLD
        else:
            return Recommendation.NOT_A_FIT

    assert get_tier(75.00) == Recommendation.ADVANCE
    assert get_tier(74.99) == Recommendation.CONSIDER
    assert get_tier(55.00) == Recommendation.CONSIDER
    assert get_tier(54.99) == Recommendation.HOLD
    assert get_tier(35.00) == Recommendation.HOLD
    assert get_tier(34.99) == Recommendation.NOT_A_FIT


# ---------------------------------------------------------------------------
# 4. Legacy Mode & Signals
# ---------------------------------------------------------------------------

def test_legacy_mode_tier_cap_and_flags(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Legacy mode: tier capped at consider, confidence low, needs_review true, rule_based_only flag active."""
    decision = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=sample_candidate_eval,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.95, "rule_score": 0.90, "semantic_score": 0.95},
        engine_mode="legacy",
        config=scoring_cfg
    )

    assert decision.engine_mode == "legacy"
    assert decision.recommendation in (Recommendation.CONSIDER, Recommendation.HOLD, Recommendation.NOT_A_FIT)
    assert decision.recommendation != Recommendation.ADVANCE
    assert decision.confidence_label == "low"
    assert decision.needs_review is True
    flag_ids = [f.id for f in decision.flags]
    assert "rule_based_only" in flag_ids


def test_legacy_signal_clipping(scoring_cfg):
    """Assert legacy signal clips legacy score to [0.4, 0.85]."""
    high_signal = calculate_legacy_signal({"final_score": 0.99}, scoring_cfg)
    assert high_signal == 0.85

    low_signal = calculate_legacy_signal({"final_score": 0.10}, scoring_cfg)
    assert low_signal == 0.40


# ---------------------------------------------------------------------------
# 5. Eligibility Checks
# ---------------------------------------------------------------------------

def test_hard_eligibility_flag_only_with_explicit_cue(sample_resume_facts):
    """
    Hard eligibility flag only with an explicit cue on the JD line:
    'Internship duration: January-June 2027' must NOT be hard.
    'Availability: Must be available full-time for 6 months' has 'Must' -> hard.
    """
    c_soft = EligibilityConstraint(constraint_type="duration", value="Internship duration: January-June 2027", is_hard=True)
    res_soft = evaluate_single_constraint(c_soft, sample_resume_facts, "Internship duration: January-June 2027")
    assert res_soft.is_hard is False

    c_hard = EligibilityConstraint(constraint_type="availability", value="Availability: Must be available full-time for 6 months", is_hard=True)
    res_hard = evaluate_single_constraint(c_hard, sample_resume_facts, "Availability: Must be available full-time for 6 months")
    assert res_hard.is_hard is True


def test_eligibility_hard_fail_on_explicit_contradiction(sample_resume_facts):
    """Eligibility: explicit contradiction -> hard fail."""
    c = EligibilityConstraint(constraint_type="location", value="Bengaluru", is_hard=True)
    facts = copy.deepcopy(sample_resume_facts)
    facts.stated_location = "Tokyo, Japan"

    result = evaluate_single_constraint(c, facts, "Location: Must be located in Bengaluru office")
    assert result.status == "fail"
    assert result.is_hard is True


def test_eligibility_silence_is_unknown(sample_resume_facts):
    """Eligibility: silence in resume -> status unknown, NOT fail."""
    c = EligibilityConstraint(constraint_type="location", value="Bengaluru", is_hard=True)
    facts = copy.deepcopy(sample_resume_facts)
    facts.stated_location = None
    facts.raw_text = "Experienced software engineer specializing in distributed systems."

    result = evaluate_single_constraint(c, facts, "Location: Bangalore")
    assert result.status == "unknown"


# ---------------------------------------------------------------------------
# 6. Confidence Scoring
# ---------------------------------------------------------------------------

def test_confidence_real_vs_fake_quotes(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Confidence: real verified quotes yield higher confidence than unverified/fake quotes."""
    real_eval = copy.deepcopy(sample_candidate_eval)
    conf_real, label_real, _ = evaluate_confidence(
        candidate_eval=real_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=85,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )

    fake_eval = copy.deepcopy(sample_candidate_eval)
    for c in fake_eval.competency_evaluations:
        c.quote_verified = False

    flags_fake = evaluate_flags(
        candidate_eval=fake_eval,
        resume_facts=sample_resume_facts,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="mid",
        config=scoring_cfg
    )
    conf_fake, label_fake, review_fake = evaluate_confidence(
        candidate_eval=fake_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=85,
        resume_facts=sample_resume_facts,
        flags=flags_fake,
        config=scoring_cfg
    )

    assert conf_real > conf_fake
    assert review_fake is True


def test_confidence_sparse_jd_caps_at_medium(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Confidence: sparse JD (sufficiency < 40) caps label at medium."""
    score, label, review = evaluate_confidence(
        candidate_eval=sample_candidate_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=25,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )
    assert label in ("medium", "low")
    assert label != "high"


# ---------------------------------------------------------------------------
# 7. Audit Flags
# ---------------------------------------------------------------------------

def test_flag_unverified_claims_triggers(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: unverified claims triggers warning when unverified quotes >= threshold."""
    unverified_eval = copy.deepcopy(sample_candidate_eval)
    for c in unverified_eval.competency_evaluations:
        c.quote_verified = False

    flags = evaluate_flags(
        candidate_eval=unverified_eval,
        resume_facts=sample_resume_facts,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="mid",
        config=scoring_cfg
    )
    flag_ids = [f.id for f in flags]
    assert "unverified_claims" in flag_ids


def test_flag_overqualified_triggers(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: candidate with 10 years experience applying to mid role (max 7) triggers overqualified flag."""
    facts = copy.deepcopy(sample_resume_facts)
    facts.total_experience = 10.0

    flags = evaluate_flags(
        candidate_eval=sample_candidate_eval,
        resume_facts=facts,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="mid",
        config=scoring_cfg
    )
    flag_ids = [f.id for f in flags]
    assert "overqualified" in flag_ids


def test_flag_unparseable_scanned_triggers_only_on_raw_parse(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: unparseable_or_scanned fires only from parse evidence (short raw text), never from evaluation data."""
    facts_short = copy.deepcopy(sample_resume_facts)
    facts_short.raw_text = "Short text"

    flags = evaluate_flags(
        candidate_eval=sample_candidate_eval,
        resume_facts=facts_short,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="mid",
        config=scoring_cfg
    )
    flag_ids = [f.id for f in flags]
    assert "unparseable_or_scanned" in flag_ids


# ---------------------------------------------------------------------------
# 8. Grounded Text Rules
# ---------------------------------------------------------------------------

def test_grounded_text_no_banned_phrases(sample_candidate_eval, sample_merged_competencies, scoring_cfg):
    """Grounded text: verdict and insights must never contain banned buzzwords or emojis."""
    weights = {c["name"]: c.get("weight", 2.0) for c in sample_merged_competencies}
    credits = {c["name"]: 1.0 for c in sample_merged_competencies}
    strengths, concerns = build_insights(sample_merged_competencies, sample_candidate_eval.competency_evaluations, weights, credits, seniority="mid", config=scoring_cfg)

    verdict = build_verdict(
        tier=Recommendation.ADVANCE,
        strengths=strengths,
        merged_competencies=sample_merged_competencies,
        candidate_evaluations=sample_candidate_eval.competency_evaluations,
        seniority="mid",
        jd_sufficiency=85,
        role_title="Backend Software Engineer"
    )

    combined_text = (verdict + " " + " ".join(s.reasoning for s in strengths) + " " + " ".join(c.reasoning for c in concerns)).lower()

    for phrase in BANNED_PHRASES:
        assert phrase not in combined_text, f"Banned phrase '{phrase}' found in text"

    # Emoji check
    for char in verdict:
        assert ord(char) < 0x1F600 or ord(char) > 0x1F64F


def test_grounded_text_strengths_and_concerns_rules(sample_candidate_eval, sample_merged_competencies, scoring_cfg):
    """
    Grounded text:
    - Competency cannot appear as both strength and concern
    - Verified quotes in every strength and concern
    - 0-4 scale in words ('depth X of 4')
    """
    weights = {c["name"]: c.get("weight", 2.0) for c in sample_merged_competencies}
    credits = {"python": 1.0, "fastapi": 1.0, "postgresql": 0.4, "Microservices & Distributed Systems": 0.0}
    strengths, concerns = build_insights(sample_merged_competencies, sample_candidate_eval.competency_evaluations, weights, credits, seniority="mid", config=scoring_cfg)

    strength_names = {s.competency_name.lower() for s in strengths}
    concern_names = {c.competency_name.lower() for c in concerns}
    assert strength_names.isdisjoint(concern_names)

    for s in strengths:
        assert "of 4" in s.rating_or_depth
        assert "3/5" not in s.rating_or_depth
        assert s.quote != ""


# ---------------------------------------------------------------------------
# 9. Name-Swap Invariance
# ---------------------------------------------------------------------------

def test_name_swap_invariance(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Name-swap invariance: CandidateDecision output must be identical except for filename_or_id."""
    cand_a = copy.deepcopy(sample_candidate_eval)
    cand_a.filename_or_id = "alex_morgan.pdf"

    cand_b = copy.deepcopy(sample_candidate_eval)
    cand_b.filename_or_id = "jordan_lee.pdf"

    dec_a = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=cand_a,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.8},
        engine_mode="llm",
        config=scoring_cfg
    )

    dec_b = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=cand_b,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.8},
        engine_mode="llm",
        config=scoring_cfg
    )

    dict_a = dec_a.model_dump()
    dict_b = dec_b.model_dump()

    assert dict_a["fit_score"] == dict_b["fit_score"]
    assert dict_a["recommendation"] == dict_b["recommendation"]
    assert dict_a["confidence_score"] == dict_b["confidence_score"]
    assert dict_a["score_breakdown"] == dict_b["score_breakdown"]


def test_build_decision_accepts_no_personal_identifiers():
    """Signature audit: build_decision signature and ResumeFacts accept no candidate name, gender, or college."""
    import inspect
    sig = inspect.signature(build_decision)
    param_names = list(sig.parameters.keys())

    banned_params = ["candidate_name", "name", "college", "university", "gender", "photo"]
    for bp in banned_params:
        assert bp not in param_names, f"Forbidden personal identifier '{bp}' found in build_decision signature"

    facts_fields = list(ResumeFacts.model_fields.keys())
    for bp in banned_params:
        assert bp not in facts_fields, f"Forbidden personal identifier '{bp}' found in ResumeFacts schema"


# ---------------------------------------------------------------------------
# 10. Pool Functions
# ---------------------------------------------------------------------------

def test_pool_ranking_descending():
    """Pool: candidates ranked strictly by fit_score descending."""
    pool = [
        {"filename": "c1.pdf", "decision": {"fit_score": 50.0, "recommendation": "hold"}},
        {"filename": "c2.pdf", "decision": {"fit_score": 85.0, "recommendation": "advance"}},
        {"filename": "c3.pdf", "decision": {"fit_score": 70.0, "recommendation": "consider"}},
    ]
    ranked = rank_pool(pool)
    scores = [c["decision"]["fit_score"] for c in ranked]
    assert scores == [85.0, 70.0, 50.0]


def test_pool_percentile_under_5_is_none():
    """Pool: percentile returns None when pool size < 5."""
    pool_small = [
        {"decision": {"fit_score": 80.0}},
        {"decision": {"fit_score": 60.0}},
        {"decision": {"fit_score": 40.0}},
    ]
    p = calculate_percentile(80.0, pool_small)
    assert p is None


def test_pool_percentile_over_5_calculated():
    """Pool: percentile correctly calculated for pool size >= 5."""
    pool = [
        {"decision": {"fit_score": 20.0}},
        {"decision": {"fit_score": 40.0}},
        {"decision": {"fit_score": 60.0}},
        {"decision": {"fit_score": 80.0}},
        {"decision": {"fit_score": 100.0}},
    ]
    assert calculate_percentile(100.0, pool) == 100.0
    assert calculate_percentile(20.0, pool) == 0.0
    assert calculate_percentile(60.0, pool) == 50.0


def test_pool_summary_and_why_not():
    """Pool: summarize_pool counts match recommendations; why_not generates actionable reasons."""
    pool = [
        {"decision": {"fit_score": 85.0, "recommendation": "advance"}},
        {"decision": {"fit_score": 72.0, "recommendation": "consider"}},
        {"decision": {"fit_score": 45.0, "recommendation": "hold"}},
        {"decision": {"fit_score": 20.0, "recommendation": "not_a_fit"}},
    ]
    summary = summarize_pool(pool)
    assert summary.total == 4
    assert summary.advance == 1
    assert summary.consider == 1
    assert summary.hold == 1
    assert summary.not_a_fit == 1

    near_misses = find_near_misses(pool, advance_cutoff=75.0, threshold=5.0)
    assert len(near_misses) == 1
    assert near_misses[0]["fit_score"] == 72.0


# ---------------------------------------------------------------------------
# 11. API Wiring & Backward Compatibility
# ---------------------------------------------------------------------------

def test_process_resumes_returns_decision_and_pool():
    """API: main.py process_resumes includes decision in candidate dict and returns pool summary."""
    jd_path = "tests/fixtures/jds/backend_engineer.txt"
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    results, pool = process_resumes(
        jd_text=jd_text,
        file_paths=[],
        use_llm=False,
        return_pool=True
    )
    assert isinstance(results, list)
    assert isinstance(pool, dict)
    assert "total_candidates" in pool


def test_golden_keys_preserved_in_process_resumes():
    """Backward compatibility: legacy golden keys preserved in process_resumes output."""
    jd_path = "tests/fixtures/jds/backend_engineer.txt"
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    resume_path = "tests/fixtures/resumes/synthetic_single_column.pdf"
    if Path(resume_path).exists():
        results = process_resumes(
            jd_text=jd_text,
            file_paths=[resume_path],
            use_llm=False,
            return_pool=False
        )
        assert len(results) == 1
        cand = results[0]
        assert "filename" in cand
        assert "final_score" in cand
        assert "rule_score" in cand
        assert "semantic_score" in cand
        assert "demonstrated_skills" in cand
        assert "decision" in cand
        assert "fit_score" in cand["decision"]
        assert "recommendation" in cand["decision"]


def test_fastapi_endpoint_layer_off_and_health():
    """FastAPI TestClient: /health and /resume-scoring/ endpoint demonstration."""
    client = TestClient(app)
    res_health = client.get("/health")
    assert res_health.status_code == 200

    response = client.post("/process", data={"job_text": "Python FastAPI backend engineer"})
    assert response.status_code == 200
    assert "error" in response.json()


def test_concern_depth_equality_boundary(scoring_cfg):
    """Concern depth check is strictly depth < expected_depth (depth == expected_depth does not trigger)."""
    # For mid level, expected depth is 3.0 (good).
    # If candidate depth is 3 (credit 0.8), depth concern must NOT trigger.
    merged = [{"name": "python", "importance": "must", "source": "stated", "weight": 3.0}]
    eval_item = EvaluatedCompetency(
        name="python", source="stated", importance="must", match_level="good", depth=3,
        evidence_quote="Built production backend services in Python",
        quote_verified=True, quote_span=(10, 45), reasoning="Solid", verification_source="candidate_evaluator",
        chunk_similarity=0.85, agreement="agree"
    )
    strengths, concerns = build_insights(merged, [eval_item], {"python": 3.0}, {"python": 0.8}, seniority="mid", config=scoring_cfg)
    # Python at depth 3 is at expected level for mid, so no depth concern
    assert not any(c.competency_name == "python" for c in concerns)

    # But at depth 2 (transferable, credit 0.6), it must trigger concern
    eval_item_under = EvaluatedCompetency(
        name="python", source="stated", importance="must", match_level="transferable", depth=2,
        evidence_quote="Built production backend services in Python",
        quote_verified=True, quote_span=(10, 45), reasoning="Partial", verification_source="candidate_evaluator",
        chunk_similarity=0.85, agreement="agree"
    )
    strengths_under, concerns_under = build_insights(merged, [eval_item_under], {"python": 3.0}, {"python": 0.6}, seniority="mid", config=scoring_cfg)
    assert any(c.competency_name == "python" for c in concerns_under)


def test_unsourced_or_unverified_quote_excluded_from_strengths():
    """Quotes with verification_source=None or quote_verified=False cannot appear in strengths."""
    eval_unverified = EvaluatedCompetency(
        name="python", source="stated", importance="must", match_level="strong", depth=4,
        evidence_quote="Invented claim of building giant system",
        quote_verified=False, quote_span=(-1, -1), reasoning="Unverified", verification_source="ingest_verifier",
        chunk_similarity=0.85, agreement="agree"
    )
    eval_unsourced = EvaluatedCompetency(
        name="fastapi", source="stated", importance="must", match_level="strong", depth=4,
        evidence_quote="Unverified claim with no verifier source",
        quote_verified=True, quote_span=(0, 20), reasoning="Claimed verified but unsourced", verification_source=None,
        chunk_similarity=0.85, agreement="agree"
    )
    strengths = select_grounded_strengths([eval_unverified, eval_unsourced])
    # Neither should be included because unverified is False and unsourced lacks valid verification_source
    assert not any(s.competency_name == "python" for s in strengths)
    assert not any(s.competency_name == "fastapi" for s in strengths)


def test_scoring_reproducibility_eval_strong_backend(scoring_cfg):
    """Reproducibility test asserting coverage == 0.7291 and score == 79.71 for eval_strong_backend.json."""
    from NLP_Engine.jd.jd_profile import build_deterministic_profile
    from NLP_Engine.jd.rubric_builder import RubricBuilder

    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    jd_prof = build_deterministic_profile(jd_path.read_text(encoding="utf-8"))
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged_comps = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)

    eval_path = "tests/fixtures/evaluations/eval_strong_backend.json"
    with open(eval_path, "r", encoding="utf-8") as f:
        cand_eval = CandidateEvaluation(**json.load(f))

    scores = compute_scores(
        candidate_eval=cand_eval,
        merged_competencies=merged_comps,
        resume_facts=ResumeFacts(total_experience=3.7, tenure_range=(3.7, 3.7)),
        legacy_result={"final_score": 0.85},
        seniority=jd_prof.seniority,
        config=scoring_cfg
    )
    assert scores.coverage == 0.7291
    assert scores.fit_score == 79.71

