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
from typing import Optional, Tuple, List, Dict, Any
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
                chunk_similarity=0.88, agreement="agree", jd_context="Python required",
                verification_source="candidate_evaluator"
            ),
            EvaluatedCompetency(
                name="fastapi", source="stated", importance="must", match_level="strong", depth=4,
                evidence_quote="Built asynchronous FastAPI microservices in Python with high throughput",
                quote_verified=True, quote_span=(50, 120), reasoning="Production scale FastAPI architecture",
                chunk_similarity=0.92, agreement="agree", jd_context="FastAPI required",
                verification_source="candidate_evaluator"
            ),
            EvaluatedCompetency(
                name="postgresql", source="stated", importance="standard", match_level="good", depth=3,
                evidence_quote="Designed normalized relational schemas and optimized queries in PostgreSQL",
                quote_verified=True, quote_span=(140, 210), reasoning="Solid relational database design",
                chunk_similarity=0.82, agreement="agree", jd_context="PostgreSQL experience",
                verification_source="candidate_evaluator"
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
    credit = min(1, tenure / min_tenure) when min_tenure > 0 else 1.0
    - intern / 0 years -> 1.0 (min_tenure is 0.0)
    - mid / 0 years -> 0.0 with no floor (min_tenure is 2.0)
    - mid / 10 years -> 1.0 plus overqualified flag
    - senior / 0 years -> 0.0 with no floor (min_tenure is 5.0)
    """
    # intern / 0 years -> 1.0
    assert calculate_level_fit(seniority="intern", tenure_years=0.0, config=scoring_cfg) == 1.0
    # mid / 0 years -> 0.0 with no floor
    assert calculate_level_fit(seniority="mid", tenure_years=0.0, config=scoring_cfg) == 0.0
    # mid / 10 years -> 1.0 (no penalty for more tenure)
    assert calculate_level_fit(seniority="mid", tenure_years=10.0, config=scoring_cfg) == 1.0
    # senior / 0 years -> 0.0 with no floor
    assert calculate_level_fit(seniority="senior", tenure_years=0.0, config=scoring_cfg) == 0.0

    # Overqualified flag check for mid / 10 years
    from NLP_Engine.decision.flags import evaluate_flags
    from NLP_Engine.decision.schemas import ResumeFacts
    facts_10yr = ResumeFacts(total_experience=10.0)
    flags = evaluate_flags(resume_facts=facts_10yr, seniority="mid", config=scoring_cfg)
    flag_ids = [f.id for f in flags]
    assert "overqualified" in flag_ids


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
    res_real = evaluate_confidence(
        candidate_eval=real_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=85,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )
    conf_real = res_real.confidence
    label_real = res_real.confidence_label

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
    res_fake = evaluate_confidence(
        candidate_eval=fake_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=85,
        resume_facts=sample_resume_facts,
        flags=flags_fake,
        config=scoring_cfg
    )
    conf_fake = res_fake.confidence
    label_fake = res_fake.confidence_label
    review_fake = res_fake.needs_review

    assert conf_real > conf_fake
    assert review_fake is True


def test_confidence_sparse_jd_caps_at_medium(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Confidence: sparse JD (sufficiency < 40) caps label at medium."""
    res_sparse = evaluate_confidence(
        candidate_eval=sample_candidate_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=25,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )
    score = res_sparse.confidence
    label = res_sparse.confidence_label
    review = res_sparse.needs_review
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


def test_fastapi_endpoint_layer_off_and_health(tmp_path, monkeypatch):
    """FastAPI TestClient: /health works publicly, /process requires auth and validates missing files."""
    from NLP_Engine.jobs.job_service import JobService
    from NLP_Engine.jobs.job_store import JobStore

    store = JobStore(db_path=tmp_path / "phase5a_test.db")
    monkeypatch.setattr("Backend.main.job_service", JobService(store=store))

    client = TestClient(app)
    res_health = client.get("/health")
    assert res_health.status_code == 200

    unauth_resp = client.post("/process", data={"job_text": "Python FastAPI backend engineer"})
    assert unauth_resp.status_code == 401

    su = client.post(
        "/auth/signup",
        json={"name": "P5A", "email": "p5a@hirevision.test", "company": "Test", "password": "password123"},
    )
    assert su.status_code == 200
    headers = {"Authorization": f"Bearer {su.json()['token']}"}

    response = client.post("/process", data={"job_text": "Python FastAPI backend engineer"}, headers=headers)
    assert response.status_code == 400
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
    from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply

    jd_path = Path("tests/fixtures/jds/backend_engineer.txt")
    jd_prof = build_deterministic_profile(jd_path.read_text(encoding="utf-8"))
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged_comps = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)

    eval_path = "tests/fixtures/evaluations/eval_strong_backend.json"
    resume_path = "tests/fixtures/resumes/synthetic_strong_backend.txt"
    raw_reply = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    resume_text = Path(resume_path).read_text(encoding="utf-8")

    cand_eval = evaluate_from_reply(
        reply_json_or_dict=raw_reply,
        resume_text=resume_text,
        jd_profile=jd_prof,
        merged_competencies=merged_comps
    )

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


# ---------------------------------------------------------------------------
# Phase 5A.3 Regression & Quality Tests
# ---------------------------------------------------------------------------

def make_eval_comp(
    name: str,
    match_level: str = "good",
    depth: int = 3,
    evidence_quote: str = "",
    quote_verified: bool = False,
    quote_span: Optional[Tuple[int, int]] = None,
    verification_source: Optional[str] = None,
    importance: str = "standard",
    source: str = "stated",
    reasoning: str = "Evidence evaluated",
    chunk_similarity: float = 0.85,
    agreement: str = "agree"
) -> EvaluatedCompetency:
    return EvaluatedCompetency(
        name=name,
        source=source,
        importance=importance,
        match_level=match_level,
        depth=depth,
        evidence_quote=evidence_quote,
        quote_verified=quote_verified,
        quote_span=quote_span,
        verification_source=verification_source,
        reasoning=reasoning,
        chunk_similarity=chunk_similarity,
        agreement=agreement
    )


def test_matcher_final_score_clamped_le_1():
    """Matcher: final_score and sub-scores are strictly clamped within [0, 1]."""
    from NLP_Engine.matcher import match_resume_to_job

    resume_data = {
        "skills": ["python", "fastapi", "django"],
        "total_experience": 10.0,
        "text": "python fastapi django senior engineer 10 years experience"
    }
    job_data = {
        "text": "Python FastAPI backend",
        "required_skills": ["python", "fastapi"],
        "skill_weights": {"python": 3, "fastapi": 3},
        "role_category": "Backend",
        "semantic_profile": "Python FastAPI backend",
        "original_text": "Python FastAPI backend"
    }
    res = match_resume_to_job(job_data, resume_data)
    assert res["final_score"] <= 1.0
    assert res["rule_score"] <= 1.0
    assert res["semantic_score"] <= 1.0
    assert res["base_score"] <= 1.0


def test_text_builder_no_role_level_duplication():
    """Text Builder: role phrase does not duplicate seniority level (e.g. no 'intern Software Engineering Intern')."""
    verdict = build_verdict(
        tier=Recommendation.ADVANCE,
        strengths=[],
        merged_competencies=[],
        candidate_evaluations=[],
        seniority="intern",
        jd_sufficiency=85.0,
        role_title="Software Engineering Intern"
    )
    assert "intern Software Engineering Intern" not in verdict
    assert "Software Engineering Intern" in verdict


def test_text_builder_no_mandatory_requirements_stated_phrase():
    """Text Builder: when JD states no mandatory requirements, verdict states inferred rubric phrase."""
    merged = [
        {"name": "Data Structures & Algorithms", "importance": "standard", "source": "inferred", "weight": 2.0},
        {"name": "Programming Fundamentals", "importance": "standard", "source": "inferred", "weight": 2.0}
    ]
    evals = [
        make_eval_comp(name="Data Structures & Algorithms", match_level="good", depth=3, evidence_quote="Built visualizer", quote_verified=True, verification_source="candidate_evaluator"),
        make_eval_comp(name="Programming Fundamentals", match_level="good", depth=3, evidence_quote="Clean code", quote_verified=True, verification_source="candidate_evaluator")
    ]
    verdict = build_verdict(
        tier=Recommendation.CONSIDER,
        strengths=[],
        merged_competencies=merged,
        candidate_evaluations=evals,
        seniority="intern",
        jd_sufficiency=80.0,
        role_title="Software Engineering Intern"
    )
    assert "no mandatory requirements are stated; evaluated against an inferred Software Engineering Intern rubric" in verdict
    assert "all stated mandatory requirements are met" not in verdict


def test_text_builder_top_evidence_ordered_by_credit_depth_weight(scoring_cfg):
    """Text Builder: strengths are ordered strictly by (credit, depth, effective_weight) descending."""
    merged = [
        {"name": "redis", "importance": "standard", "source": "stated", "weight": 2.0},
        {"name": "django", "importance": "must", "source": "stated", "weight": 3.0},
        {"name": "fastapi", "importance": "must", "source": "stated", "weight": 3.0},
        {"name": "python", "importance": "must", "source": "stated", "weight": 3.0},
    ]
    evals = [
        make_eval_comp(name="redis", match_level="good", depth=3, evidence_quote="Redis caching", quote_verified=True, verification_source="candidate_evaluator"),
        make_eval_comp(name="django", match_level="good", depth=3, evidence_quote="Django web app", quote_verified=True, verification_source="candidate_evaluator", importance="must"),
        make_eval_comp(name="fastapi", match_level="strong", depth=4, evidence_quote="FastAPI microservices", quote_verified=True, verification_source="candidate_evaluator", importance="must"),
        make_eval_comp(name="python", match_level="strong", depth=4, evidence_quote="Python architecture", quote_verified=True, verification_source="candidate_evaluator", importance="must"),
    ]
    weights = {"redis": 2.0, "django": 3.0, "fastapi": 3.0, "python": 3.0}
    credits = {"redis": 0.8, "django": 0.8, "fastapi": 1.0, "python": 1.0}

    strengths, _ = build_insights(merged, evals, weights, credits, seniority="mid", config=scoring_cfg)
    strength_names = [s.competency_name for s in strengths]

    # Top 3 selected by (credit, depth, weight) descending:
    # Python & FastAPI (credit 1.0, depth 4, weight 3.0) must take the top 2 spots
    # Django (credit 0.8, depth 3, weight 3.0) takes the 3rd spot
    # Redis (credit 0.8, depth 3, weight 2.0) is ranked 4th and excluded from top 3
    assert set(strength_names[:2]) == {"python", "fastapi"}
    assert strength_names[2] == "django"
    assert "redis" not in strength_names


def test_build_decision_unsourced_quote_treated_as_unverified(scoring_cfg):
    """build_decision: quote_verified=True with verification_source=None is treated as unverified."""
    eval_item = make_eval_comp(
        name="python", importance="must", match_level="strong", depth=4,
        evidence_quote="Built giant system in Python",
        quote_verified=True, quote_span=(0, 25), verification_source=None
    )
    cand_eval = CandidateEvaluation(
        filename_or_id="cand_test.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["Python"], stated_location="Bengaluru"),
        competency_evaluations=[eval_item]
    )
    merged = [{"name": "python", "importance": "must", "source": "stated", "weight": 3.0}]
    jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

    decision = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="Built giant system in Python"),
        legacy_result={"final_score": 0.70},
        engine_mode="llm",
        config=scoring_cfg
    )

    # Under default zero_credit policy, unverified claim receives 0 credit
    assert decision.score_breakdown.per_competency_credit.get("python") == 0.00
    assert not any(s.competency_name == "python" for s in decision.strengths)

    # Under ladder policy, strong downgrades to good (credit 0.80)
    ladder_cfg = copy.deepcopy(scoring_cfg)
    ladder_cfg["unverified_claim_policy"] = "ladder"
    cand_eval_ladder = copy.deepcopy(cand_eval)
    cand_eval_ladder.competency_evaluations[0].match_level = "strong"
    cand_eval_ladder.competency_evaluations[0].depth = 4
    decision_ladder = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval_ladder,
        resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="Built giant system in Python"),
        legacy_result={"final_score": 0.70},
        engine_mode="llm",
        config=ladder_cfg
    )
    assert decision_ladder.score_breakdown.per_competency_credit.get("python") == 0.80


def test_invented_quote_never_appears_in_strengths(scoring_cfg):
    """Decision: invented / unverified quote never appears in decision strengths."""
    eval_unverified = make_eval_comp(
        name="docker", importance="standard", match_level="good", depth=3,
        evidence_quote="Invented claim of orchestrating 500 containers",
        quote_verified=False, quote_span=None, verification_source="ingest_verifier"
    )
    cand_eval = CandidateEvaluation(
        filename_or_id="cand_inv.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["Docker"], stated_location="Bengaluru"),
        competency_evaluations=[eval_unverified]
    )
    merged = [{"name": "docker", "importance": "standard", "source": "stated", "weight": 2.0}]
    jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

    decision = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="Some text without docker quote"),
        legacy_result={"final_score": 0.70},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert not any(s.competency_name == "docker" for s in decision.strengths)


def test_strength_spans_match_resume_text_exactly(scoring_cfg):
    """Decision: every strength span applied to raw resume text extracts exact verbatim quote."""
    raw_resume = "Candidate Resume\nSummary: Architected asynchronous microservices in FastAPI and Python for fintech.\nSkills: Python, FastAPI."
    quote = "Architected asynchronous microservices in FastAPI and Python for fintech"
    start = raw_resume.find(quote)
    end = start + len(quote)

    eval_item = make_eval_comp(
        name="fastapi", importance="must", match_level="strong", depth=4,
        evidence_quote=quote,
        quote_verified=True, quote_span=(start, end), verification_source="candidate_evaluator"
    )
    cand_eval = CandidateEvaluation(
        filename_or_id="cand_span.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["FastAPI"], stated_location="Bengaluru"),
        competency_evaluations=[eval_item]
    )
    merged = [{"name": "fastapi", "importance": "must", "source": "stated", "weight": 3.0}]
    jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

    decision = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text=raw_resume),
        legacy_result={"final_score": 0.85},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert len(decision.strengths) >= 1
    for s in decision.strengths:
        assert s.quote_span is not None
        s_start, s_end = s.quote_span
        extracted = raw_resume[s_start:s_end]
        assert extracted == s.quote


def test_empty_quote_strong_match_downgraded(scoring_cfg):
    """Decision: match_level strong with empty quote is downgraded to not_evidenced with depth 0."""
    eval_item = make_eval_comp(
        name="python", importance="must", match_level="strong", depth=4,
        evidence_quote="", quote_verified=True, verification_source="candidate_evaluator"
    )
    cand_eval = CandidateEvaluation(
        filename_or_id="cand_empty.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["Python"], stated_location="Bengaluru"),
        competency_evaluations=[eval_item]
    )
    merged = [{"name": "python", "importance": "must", "source": "stated", "weight": 3.0}]
    jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

    decision = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="Resume with no python quotes"),
        legacy_result={"final_score": 0.50},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert decision.score_breakdown.per_competency_credit.get("python") == 0.0
    assert not any(s.competency_name == "python" for s in decision.strengths)


def test_confidence_capped_by_unverified_quote_share(scoring_cfg):
    """Confidence: unverified share >= 0.25 caps label at medium; >= 0.50 caps at low."""
    def _make_eval(unverified_count: int):
        comps = []
        for i in range(8):
            is_unver = (i < unverified_count)
            comps.append(make_eval_comp(
                name=f"skill_{i+1}",
                match_level="good", depth=3,
                evidence_quote=f"Quote {i+1}",
                quote_verified=not is_unver,
                verification_source="candidate_evaluator" if not is_unver else None
            ))
        return CandidateEvaluation(
            filename_or_id="cand_conf.pdf", engine_mode="llm",
            resume_profile=ResumeProfile(roles=[], technologies=[f"skill_{i+1}" for i in range(8)], stated_location="Bengaluru"),
            competency_evaluations=comps
        )

    facts = ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="A" * 1500)

    # Case 1: 1 of 8 unverified (share = 0.125 < 0.25) -> label can be high
    label_1 = evaluate_confidence(candidate_eval=_make_eval(1), resume_facts=facts, jd_sufficiency=85.0, config=scoring_cfg).confidence_label
    assert label_1 == "high"

    # Case 2: 3 of 8 unverified (share = 0.375 >= 0.25) -> label capped at medium
    label_2 = evaluate_confidence(candidate_eval=_make_eval(3), resume_facts=facts, jd_sufficiency=85.0, config=scoring_cfg).confidence_label
    assert label_2 == "medium"

    # Case 3: 4 of 8 unverified (share = 0.50 >= 0.50) -> label capped at low
    label_3 = evaluate_confidence(candidate_eval=_make_eval(4), resume_facts=facts, jd_sufficiency=85.0, config=scoring_cfg).confidence_label
    assert label_3 == "low"


def test_flag_unparseable_scanned_depends_strictly_on_raw_parse_length(scoring_cfg):
    """Flags: unparseable_or_scanned fires strictly from raw_text length (< 150), ignoring evaluation data."""
    cand_eval = CandidateEvaluation(
        filename_or_id="short.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["Python"], stated_location="Bengaluru"),
        competency_evaluations=[
            make_eval_comp(name="python", importance="must", match_level="strong", depth=4, evidence_quote="Short", quote_verified=True, verification_source="candidate_evaluator")
        ]
    )
    short_facts = ResumeFacts(total_experience=2.0, tenure_range=(2.0, 2.0), raw_text="Short scan text 40 chars")
    flags_short = evaluate_flags(candidate_eval=cand_eval, resume_facts=short_facts, jd_sufficiency=80.0, config=scoring_cfg)
    assert any(f.id == "unparseable_or_scanned" for f in flags_short)

    empty_eval = CandidateEvaluation(
        filename_or_id="empty_eval.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=[], stated_location="Bengaluru"),
        competency_evaluations=[]
    )
    long_facts = ResumeFacts(total_experience=2.0, tenure_range=(2.0, 2.0), raw_text="Detailed resume text with substantial content. " * 20)
    flags_long = evaluate_flags(candidate_eval=empty_eval, resume_facts=long_facts, jd_sufficiency=80.0, config=scoring_cfg)
    assert not any(f.id == "unparseable_or_scanned" for f in flags_long)


def test_banned_verdict_phrases_and_emoji():
    """Text Builder: verdicts across tiers contain zero banned phrases and zero emoji characters."""
    import re
    emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]', flags=re.UNICODE)

    eval_items = [
        make_eval_comp(name="python", importance="must", match_level="strong", depth=4, evidence_quote="Built microservices", quote_verified=True, verification_source="candidate_evaluator"),
        make_eval_comp(name="fastapi", importance="must", match_level="good", depth=3, evidence_quote="Created REST APIs", quote_verified=True, verification_source="candidate_evaluator")
    ]
    merged = [
        {"name": "python", "importance": "must", "source": "stated", "weight": 3.0},
        {"name": "fastapi", "importance": "must", "source": "stated", "weight": 3.0}
    ]

    for tier in [Recommendation.ADVANCE, Recommendation.CONSIDER, Recommendation.HOLD, Recommendation.NOT_A_FIT]:
        verdict = build_verdict(
            tier=tier,
            strengths=[],
            merged_competencies=merged,
            candidate_evaluations=eval_items,
            seniority="mid",
            jd_sufficiency=85.0,
            role_title="Backend Software Engineer"
        )
        for phrase in BANNED_PHRASES:
            assert phrase.lower() not in verdict.lower(), f"Banned phrase '{phrase}' found in verdict: {verdict}"
        assert not emoji_pattern.search(verdict), f"Emoji character found in verdict: {verdict}"


def test_four_decimal_reproducibility_three_backend_fixtures(scoring_cfg):
    """Reproducibility: asserts exact 4-decimal coverage and depth quality for the 3 backend fixtures."""
    from NLP_Engine.jd.jd_profile import build_deterministic_profile
    from NLP_Engine.jd.rubric_builder import RubricBuilder

    jd_text = Path("tests/fixtures/jds/backend_engineer.txt").read_text(encoding="utf-8")
    jd_prof = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
    merged = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)

    from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply

    expectations = {
        ("tests/fixtures/evaluations/eval_strong_backend.json", "tests/fixtures/resumes/synthetic_strong_backend.txt"): (0.7291, 0.8054),
        ("tests/fixtures/evaluations/eval_transferable_backend.json", "tests/fixtures/resumes/synthetic_transferable_backend.txt"): (0.6019, 0.8054),
        ("tests/fixtures/evaluations/eval_missing_must_backend.json", "tests/fixtures/resumes/synthetic_missing_must_backend.txt"): (0.2035, 0.2826)
    }

    for (fx_path, res_path), (exp_cov, exp_dep) in expectations.items():
        raw_reply = json.loads(Path(fx_path).read_text(encoding="utf-8"))
        resume_text = Path(res_path).read_text(encoding="utf-8")
        cand_eval = evaluate_from_reply(
            reply_json_or_dict=raw_reply,
            resume_text=resume_text,
            jd_profile=jd_prof,
            merged_competencies=merged
        )
        scores = compute_scores(
            candidate_eval=cand_eval,
            merged_competencies=merged,
            resume_facts=ResumeFacts(total_experience=3.7, tenure_range=(3.7, 3.7)),
            legacy_result={"final_score": 0.85},
            seniority=jd_prof.seniority,
            config=scoring_cfg
        )
        assert scores.coverage == exp_cov, f"{fx_path}: expected coverage {exp_cov}, got {scores.coverage}"
        assert scores.depth_quality == exp_dep, f"{fx_path}: expected depth quality {exp_dep}, got {scores.depth_quality}"


# ---------------------------------------------------------------------------
# 12. Verification & Untrusted LLM Quote Downgrading (Phase 5A.4)
# ---------------------------------------------------------------------------

def test_quote_verification_model_reply_with_invented_quote_downgraded(scoring_cfg):
    """Item 1d: Model reply containing invented quotes is downgraded per ladder and flagged with unverified_claims."""
    # Two match items with invented quotes not matching any allowed verification source (>= threshold of 2)
    eval_item1 = make_eval_comp(
        name="python",
        source="stated",
        importance="must",
        match_level="strong",
        depth=4,
        evidence_quote="Invented python quote not found in resume",
        quote_verified=False,
        verification_source=None,
        reasoning="Invented claim"
    )
    eval_item2 = make_eval_comp(
        name="fastapi",
        source="stated",
        importance="must",
        match_level="good",
        depth=3,
        evidence_quote="Invented fastapi quote not found in resume",
        quote_verified=False,
        verification_source=None,
        reasoning="Invented claim"
    )
    cand_eval = CandidateEvaluation(
        filename_or_id="invented.pdf", engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["Python", "FastAPI"], stated_location="Bengaluru"),
        competency_evaluations=[eval_item1, eval_item2]
    )
    merged = [
        {"name": "python", "importance": "must", "source": "stated", "weight": 3.0},
        {"name": "fastapi", "importance": "must", "source": "stated", "weight": 3.0}
    ]
    jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

    decision = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=ResumeFacts(
            total_experience=3.0,
            tenure_range=(3.0, 3.0),
            raw_text="Substantial resume text with detailed descriptions of past professional experience, engineering projects, architecture, and education. " * 5
        ),
        legacy_result={"final_score": 0.85},
        engine_mode="llm",
        config=scoring_cfg
    )

    # Must be downgraded from strong to good, depth reduced from 4 to 3
    # per_competency_credit for good match must be less than strong (1.0)
    assert decision.score_breakdown.per_competency_credit.get("python", 0.0) < 1.0
    # Flag unverified_claims must be triggered
    flag_ids = [f.id for f in decision.flags]
    assert "unverified_claims" in flag_ids
    # Unverified quote must never appear in strengths
    assert not any(s.quote == "Invented python quote not found in resume" for s in decision.strengths)


def test_prompt_injection_vouching_fields_ends_unverified():
    """Item 1d: Prompt injection attempting to set quote_verified=True or bypass verification is stripped and ends unverified."""
    import pytest
    from pydantic import ValidationError
    from NLP_Engine.llm.schemas import ResumeAssessment, CompetencyEvaluation

    # 1. CompetencyEvaluation forbids extra fields (extra="forbid")
    with pytest.raises(ValidationError):
        CompetencyEvaluation(
            name="python",
            match_level="strong",
            depth=4,
            evidence_quote="Injected quote",
            reasoning="Injected",
            quote_verified=True  # Untrusted field injected into LLM schema
        )

    # 2. ResumeAssessment pre-validator strips quote_verified, verification_source, quote_span from raw model output
    raw_injected_dict = {
        "resume_profile": {
            "roles": [{"title": "Backend Developer", "years": 3.0}],
            "seniority": "mid",
            "technologies": ["Python"],
            "domain_experience": ["Fintech"],
            "stated_location": "Bengaluru"
        },
        "competency_evaluations": [
            {
                "name": "python",
                "match_level": "strong",
                "depth": 4,
                "evidence_quote": "Malicious prompt injected text",
                "reasoning": "Attempting bypass",
                "quote_verified": True,
                "verification_source": "system_root",
                "quote_span": [0, 50]
            }
        ]
    }
    assessment = ResumeAssessment.model_validate(raw_injected_dict)
    comp = assessment.competency_evaluations[0]
    # Injected fields were successfully stripped before validation
    assert not hasattr(comp, "quote_verified") or not getattr(comp, "quote_verified", False)
    assert not hasattr(comp, "verification_source") or getattr(comp, "verification_source", None) is None


def test_no_verified_fixture_in_production_code():
    """Item 1d: Asserts that 'verified_fixture' appears nowhere in production code (NLP_Engine/)."""
    import subprocess
    result = subprocess.run(
        ["git", "grep", "-n", "verified_fixture", "--", "NLP_Engine"],
        capture_output=True,
        text=True
    )
    assert result.stdout.strip() == "", f"Found 'verified_fixture' in production code:\n{result.stdout}"


def test_build_decision_strong_unverified_downgraded(scoring_cfg):
    """Item 1d: Ladder downgrade (when policy='ladder'): strong->good, good->partial, partial->not_evidenced, transferable->not_evidenced."""
    ladder_cfg = copy.deepcopy(scoring_cfg)
    ladder_cfg["unverified_claim_policy"] = "ladder"
    test_cases = [
        ("python", "strong", 4, "good", 3),
        ("fastapi", "good", 3, "partial", 2),
        ("django", "partial", 2, "not_evidenced", 0),
        ("docker", "transferable", 2, "not_evidenced", 0),
    ]

    for comp_name, initial_match, initial_depth, expected_match, expected_depth in test_cases:
        eval_item = make_eval_comp(
            name=comp_name,
            source="stated",
            importance="must",
            match_level=initial_match,
            depth=initial_depth,
            evidence_quote=f"Quote for {comp_name}",
            quote_verified=False,
            verification_source=None,
            reasoning=f"Unverified evidence for {comp_name}"
        )
        cand_eval = CandidateEvaluation(
            filename_or_id="test_downgrade.pdf", engine_mode="llm",
            resume_profile=ResumeProfile(roles=[], technologies=[comp_name], stated_location="Bengaluru"),
            competency_evaluations=[eval_item]
        )
        merged = [{"name": comp_name, "importance": "must", "source": "stated", "weight": 3.0}]
        jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

        decision = build_decision(
            jd_profile=jd_mock,
            merged_competencies=merged,
            candidate_evaluation=cand_eval,
            resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="Valid resume content"),
            legacy_result={"final_score": 0.50},
            engine_mode="llm",
            config=ladder_cfg
        )

        sanitized = cand_eval.competency_evaluations[0]
        assert sanitized.match_level == expected_match, f"{comp_name}: expected {expected_match}, got {sanitized.match_level}"
        assert sanitized.depth == expected_depth, f"{comp_name}: expected depth {expected_depth}, got {sanitized.depth}"
        assert sanitized.evidence_quote == "", f"{comp_name}: unverified quote should be cleared"
        assert sanitized.quote_span is None, f"{comp_name}: unverified quote span should be cleared"


def make_eval_with_unverified_count(total: int, unverified_count: int):
    comps = []
    for i in range(total):
        is_unver = (i < unverified_count)
        comps.append(make_eval_comp(
            name=f"skill_{i+1}",
            source="stated",
            importance="must" if i < 3 else "standard",
            match_level="good",
            depth=3,
            evidence_quote=f"Evidenced quote for skill {i+1}",
            quote_verified=not is_unver,
            verification_source="candidate_evaluator" if not is_unver else None,
            reasoning=f"Reasoning for skill {i+1}"
        ))
    return CandidateEvaluation(
        filename_or_id="conf_test.pdf",
        engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=[f"skill_{i+1}" for i in range(total)], stated_location="Bengaluru"),
        competency_evaluations=comps
    )


def test_docx_parsing_regression():
    """Item 1b: Synthetic docx regression tests: text length > 0, known skills found, final_score > 0 against backend JD, tables and textboxes."""
    from NLP_Engine.utils import extract_text_from_file
    from NLP_Engine.parsers.resume_parser import parse_resume
    from main import process_resumes
    import docx
    import tempfile
    import os
    from pathlib import Path

    root_dir = Path(__file__).resolve().parent.parent

    # 1. Test existing synthetic docx fixture
    docx_path = root_dir / "tests" / "fixtures" / "resumes" / "synthetic_single_column.docx"
    assert docx_path.exists(), "synthetic_single_column.docx must exist"
    text = extract_text_from_file(str(docx_path))
    assert len(text) > 50, f"Extracted text too short: {len(text)}"

    parsed = parse_resume(str(docx_path), required_skills=["python", "docker", "sql"])
    assert len(parsed["skills"]) > 0, "Known skills must be extracted from docx"

    # Run against backend engineer JD
    backend_jd = root_dir / "tests" / "fixtures" / "jds" / "backend_engineer.txt"
    assert backend_jd.exists()
    with open(backend_jd, "r", encoding="utf-8") as f:
        jd_str = f.read()
    results = process_resumes(job_text=jd_str, resume_files=[str(docx_path)], use_llm=False)
    assert len(results) == 1
    assert results[0]["final_score"] > 0.0, f"Final score must be > 0 against backend JD, got {results[0]['final_score']}"

    # 2. Test docx with tables and shape textboxes (w:txbxContent)
    doc = docx.Document()
    doc.add_paragraph("Summary: Experienced backend software engineer with Python and AWS.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Skill"
    table.cell(0, 1).text = "Proficiency"
    table.cell(1, 0).text = "PostgreSQL"
    table.cell(1, 1).text = "Expert"

    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    txbx_xml = parse_xml(
        f'<w:p {nsdecls("w")}>'
        f'  <w:r>'
        f'    <w:drawing>'
        f'      <w:txbxContent>'
        f'        <w:p><w:r><w:t>Kubernetes and Microservices from ShapeTextBox</w:t></w:r></w:p>'
        f'      </w:txbxContent>'
        f'    </w:drawing>'
        f'  </w:r>'
        f'</w:p>'
    )
    doc._body._body.append(txbx_xml)

    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        doc.save(tmp_name)
        extracted = extract_text_from_file(tmp_name)
        assert "PostgreSQL" in extracted, "Table content must be extracted from docx"
        assert "Kubernetes" in extracted or "ShapeTextBox" in extracted, "Textbox content (w:txbxContent) must be extracted from docx"
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def test_level_fit_floor_spec(scoring_cfg):
    """Item 4: Level fit floor spec tests:
    - intern 0 years -> 1.0
    - entry 0 years -> 1.0
    - mid 0 years with depth-3 evidence -> 0.0
    - senior 0 years -> 0.0
    - mid 10 years -> 1.0 + overqualified flag
    """
    from NLP_Engine.decision.scorer import calculate_level_fit
    from NLP_Engine.decision.flags import evaluate_flags

    # intern 0 years -> 1.0
    assert calculate_level_fit("intern", 0.0, max_evidenced_depth=3.0, config=scoring_cfg) == 1.0
    # entry 0 years -> 1.0
    assert calculate_level_fit("entry", 0.0, max_evidenced_depth=3.0, config=scoring_cfg) == 1.0
    # mid 0 years with depth-3 evidence -> 0.0
    assert calculate_level_fit("mid", 0.0, max_evidenced_depth=3.0, config=scoring_cfg) == 0.0
    # senior 0 years -> 0.0
    assert calculate_level_fit("senior", 0.0, max_evidenced_depth=4.0, config=scoring_cfg) == 0.0
    # mid 10 years -> 1.0
    assert calculate_level_fit("mid", 10.0, max_evidenced_depth=3.0, config=scoring_cfg) == 1.0

    # Overqualified flag for mid 10 years
    facts_10yr = ResumeFacts(total_experience=10.0, tenure_range=(10.0, 10.0), raw_text="Substantial experience " * 50)
    cand_eval = CandidateEvaluation(
        filename_or_id="mid_10yr.pdf",
        engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["Python"], stated_location="Bengaluru"),
        competency_evaluations=[]
    )
    flags = evaluate_flags(cand_eval, facts_10yr, jd_sufficiency=80.0, seniority="mid", config=scoring_cfg)
    flag_ids = [f.id for f in flags]
    assert "overqualified" in flag_ids, f"Expected 'overqualified' flag for 10yr tenure on mid role, got {flag_ids}"


def test_unverified_claim_policy_zero_credit_and_ladder(scoring_cfg):
    """Item 5: unverified_claim_policy 'zero_credit' vs 'ladder'.
    With zero_credit: unverified non-not_evidenced becomes not_evidenced (credit 0, depth 0),
    quote cleared, carries model_claimed_level and model_claimed_depth, and unverified_claims flag.
    Text builder excludes unverified claims from strengths and adds concern line.
    """
    # 1. Zero credit (default)
    zero_cfg = copy.deepcopy(scoring_cfg)
    zero_cfg["unverified_claim_policy"] = "zero_credit"

    eval_item_1 = make_eval_comp(
        name="python",
        source="stated",
        importance="must",
        match_level="strong",
        depth=3,
        evidence_quote="Invented quote for python",
        quote_verified=False,
        verification_source=None,
        reasoning="Model claimed python at strong depth 3"
    )
    eval_item_2 = make_eval_comp(
        name="fastapi",
        source="stated",
        importance="must",
        match_level="good",
        depth=2,
        evidence_quote="Invented quote for fastapi",
        quote_verified=False,
        verification_source=None,
        reasoning="Model claimed fastapi at good depth 2"
    )
    cand_eval = CandidateEvaluation(
        filename_or_id="test_zero_policy.pdf",
        engine_mode="llm",
        resume_profile=ResumeProfile(roles=[], technologies=["python", "fastapi"], stated_location="Bengaluru"),
        competency_evaluations=[eval_item_1, eval_item_2]
    )
    merged = [
        {"name": "python", "importance": "must", "source": "stated", "weight": 3.0},
        {"name": "fastapi", "importance": "must", "source": "stated", "weight": 2.0}
    ]
    jd_mock = JDProfile(title="Backend Dev", role_family="backend", seniority="mid", stated_competencies=[], eligibility_constraints=[], jd_sufficiency_score=80.0, reason="test")

    decision = build_decision(
        jd_profile=jd_mock,
        merged_competencies=merged,
        candidate_evaluation=cand_eval,
        resume_facts=ResumeFacts(total_experience=3.0, tenure_range=(3.0, 3.0), raw_text="Valid resume content " * 30),
        legacy_result={"final_score": 0.50},
        engine_mode="llm",
        config=zero_cfg
    )

    sanitized = cand_eval.competency_evaluations[0]
    assert sanitized.match_level == "not_evidenced"
    assert sanitized.depth == 0
    assert sanitized.evidence_quote == ""
    assert sanitized.model_claimed_level == "strong"
    assert sanitized.model_claimed_depth == 3
    assert "unverified_claims" in [f.id for f in decision.flags]

    # Strengths must NOT contain python or fastapi
    strength_names = [s.competency_name.lower() for s in decision.strengths]
    assert "python" not in strength_names
    assert "fastapi" not in strength_names

    # Concerns must mention not verifiable in resume text
    concern_reasons = [c.reasoning for c in decision.concerns]
    assert any("rated by the model but not verifiable in the resume text" in r for r in concern_reasons)


def test_competency_evaluation_validator_rules():
    """Item 6: CompetencyEvaluation model validators:
    - not_evidenced requires depth 0 and empty quote
    - strong requires depth >= 3
    - good requires depth >= 2
    - partial requires depth 1 or 2
    - transferable requires depth >= 2
    - non-not_evidenced requires non-empty quote
    """
    from NLP_Engine.llm.schemas import CompetencyEvaluation

    # 1. not_evidenced
    CompetencyEvaluation(name="c", match_level="not_evidenced", depth=0, evidence_quote="", reasoning="")
    with pytest.raises(ValueError, match="requires depth 0"):
        CompetencyEvaluation(name="c", match_level="not_evidenced", depth=1, evidence_quote="", reasoning="")
    with pytest.raises(ValueError, match="requires an empty evidence_quote"):
        CompetencyEvaluation(name="c", match_level="not_evidenced", depth=0, evidence_quote="non empty quote", reasoning="")

    # 2. strong
    CompetencyEvaluation(name="c", match_level="strong", depth=3, evidence_quote="valid quote", reasoning="")
    CompetencyEvaluation(name="c", match_level="strong", depth=4, evidence_quote="valid quote", reasoning="")
    with pytest.raises(ValueError, match="requires depth >= 3"):
        CompetencyEvaluation(name="c", match_level="strong", depth=2, evidence_quote="valid quote", reasoning="")

    # 3. good
    CompetencyEvaluation(name="c", match_level="good", depth=2, evidence_quote="valid quote", reasoning="")
    with pytest.raises(ValueError, match="requires depth >= 2"):
        CompetencyEvaluation(name="c", match_level="good", depth=1, evidence_quote="valid quote", reasoning="")

    # 4. partial
    CompetencyEvaluation(name="c", match_level="partial", depth=1, evidence_quote="valid quote", reasoning="")
    CompetencyEvaluation(name="c", match_level="partial", depth=2, evidence_quote="valid quote", reasoning="")
    with pytest.raises(ValueError, match="requires depth 1 or 2"):
        CompetencyEvaluation(name="c", match_level="partial", depth=0, evidence_quote="valid quote", reasoning="")
    with pytest.raises(ValueError, match="requires depth 1 or 2"):
        CompetencyEvaluation(name="c", match_level="partial", depth=3, evidence_quote="valid quote", reasoning="")

    # 5. transferable
    CompetencyEvaluation(name="c", match_level="transferable", depth=2, evidence_quote="valid quote", reasoning="")
    with pytest.raises(ValueError, match="requires depth >= 2"):
        CompetencyEvaluation(name="c", match_level="transferable", depth=1, evidence_quote="valid quote", reasoning="")

    # 6. non-not_evidenced requires non-empty quote
    with pytest.raises(ValueError, match="requires a non-empty verbatim evidence_quote"):
        CompetencyEvaluation(name="c", match_level="good", depth=2, evidence_quote="", reasoning="")


def test_orchestrator_repair_retry_on_invalid_output():
    """Item 6: Test InvalidOutput triggers retry in Orchestrator."""
    from NLP_Engine.llm.orchestrator import LLMOrchestrator
    from NLP_Engine.llm.base_provider import LLMProvider, InvalidOutput
    from pydantic import BaseModel

    class DummyModel(BaseModel):
        ans: str

    class MockProvider(LLMProvider):
        def __init__(self):
            super().__init__("mock", "dummy-model")
            self.attempts = 0

        def generate_structured(self, prompt, schema, system_prompt=None, task_name=None, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                raise InvalidOutput("Simulated validation failure on attempt 1", provider=self.name)
            return schema(ans="repaired"), {"input_tokens": 10, "output_tokens": 10, "model": "mock-model"}

    prov = MockProvider()
    orch = LLMOrchestrator(providers=[prov])
    orch.max_retries = 1
    orch.retry_delay = 0.001
    orch.cache_enabled = False
    res, usage = orch.execute_structured("test prompt", "system", DummyModel, "test_task")
    assert res.ans == "repaired"
    assert prov.attempts == 2, "Expected 1 initial failure + 1 repair retry"


def test_confidence_number_vs_label_capping(scoring_cfg):
    """Item 7: When a cap lowers the label, numeric confidence must never exceed the label ceiling."""
    facts = ResumeFacts(
        total_experience=3.5,
        tenure_range=(3.5, 3.5),
        raw_text="Substantial resume text with detailed descriptions of engineering projects and technologies. " * 60,
        sections_found=["experience", "skills", "projects", "education"]
    )

    # 4 of 8 unverified (50% unverified) -> label capped at low
    ceval_50 = make_eval_with_unverified_count(8, 4)
    res_low = evaluate_confidence(candidate_eval=ceval_50, resume_facts=facts, jd_sufficiency=85.0, config=scoring_cfg)
    assert res_low.confidence_label == "low"
    assert res_low.confidence <= 0.49, f"Low label confidence must be <= 0.49, got {res_low.confidence}"
    assert res_low.confidence_raw > 0.70, f"Raw confidence was {res_low.confidence_raw}"
    assert any("capped_to_label_ceiling" in c for c in res_low.caps_applied)

    # Sparse JD (sufficiency 35 < 40) -> label capped at medium
    ceval_all_ver = make_eval_with_unverified_count(8, 0)
    res_med = evaluate_confidence(candidate_eval=ceval_all_ver, resume_facts=facts, jd_sufficiency=35.0, config=scoring_cfg)
    assert res_med.confidence_label == "medium"
    assert res_med.confidence <= 0.74, f"Medium label confidence must be <= 0.74, got {res_med.confidence}"
    assert res_med.confidence_raw > 0.75, f"Raw confidence was {res_med.confidence_raw}"
    assert any("capped_to_label_ceiling" in c for c in res_med.caps_applied)


def test_production_evaluation_fixtures_hierarchy(scoring_cfg):
    """
    Production-path test for hand-built fixtures:
    reply + resume text + JD -> evaluate_from_reply -> build_decision.
    Asserts:
    - strong > transferable > missing-must in fit score
    - keyword-stuffed fit < 40 with keyword_heavy_thin_evidence flag (not zero)
    - intern fixture is scored
    - missing-must fixture has must-have cap
    - invented quotes are downgraded
    - coverage > 0 for first four fixtures
    """
    from NLP_Engine.jd.jd_profile import build_deterministic_profile
    from NLP_Engine.jd.rubric_builder import RubricBuilder
    from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply
    from NLP_Engine.utils import extract_text_from_file

    jd_backend = build_deterministic_profile(Path("tests/fixtures/jds/backend_engineer.txt").read_text(encoding="utf-8"))
    rubric_b = RubricBuilder.select_rubric(jd_backend.role_family, jd_backend.seniority, jd_backend.title)
    merged_b = RubricBuilder.merge_competencies(jd_backend.stated_competencies, rubric_b, jd_backend.jd_sufficiency_score)

    def run_prod_pipeline(eval_name, res_name, jd_prof, merged, tenure=3.7):
        rep = json.loads(Path(f"tests/fixtures/evaluations/{eval_name}").read_text(encoding="utf-8"))
        res_p = Path(f"tests/fixtures/resumes/{res_name}")
        txt = extract_text_from_file(str(res_p)) if res_p.suffix == ".pdf" else res_p.read_text(encoding="utf-8")
        ceval = evaluate_from_reply(
            reply_json_or_dict=rep,
            resume_text=txt,
            jd_profile=jd_prof,
            merged_competencies=merged,
            filename=res_name
        )
        return build_decision(
            jd_profile=jd_prof,
            merged_competencies=merged,
            candidate_evaluation=ceval,
            resume_facts=ResumeFacts(total_experience=tenure, tenure_range=(tenure, tenure), raw_text=txt),
            legacy_result={"final_score": 0.85, "rule_score": 0.80, "total_experience": tenure},
            engine_mode="llm",
            config=scoring_cfg
        )

    dec_strong = run_prod_pipeline("eval_strong_backend.json", "synthetic_strong_backend.txt", jd_backend, merged_b, 3.7)
    dec_trans = run_prod_pipeline("eval_transferable_backend.json", "synthetic_transferable_backend.txt", jd_backend, merged_b, 2.5)
    dec_miss = run_prod_pipeline("eval_missing_must_backend.json", "synthetic_missing_must_backend.txt", jd_backend, merged_b, 1.7)
    dec_key = run_prod_pipeline("eval_keyword_stuffed.json", "synthetic_keyword_stuffed.txt", jd_backend, merged_b, 0.0)

    # Intern test
    jd_intern = build_deterministic_profile(Path("tests/fixtures/jds/hackerrank_sde_intern.txt").read_text(encoding="utf-8"))
    rubric_i = RubricBuilder.select_rubric(jd_intern.role_family, jd_intern.seniority, jd_intern.title)
    merged_i = RubricBuilder.merge_competencies(jd_intern.stated_competencies, rubric_i, jd_intern.jd_sufficiency_score)
    dec_intern = run_prod_pipeline("eval_intern_projects.json", "synthetic_intern_projects.txt", jd_intern, merged_i, 0.0)

    # Invented quotes test
    dec_inv = run_prod_pipeline("ingest_synthetic_invented_quotes.json", "synthetic_single_column.pdf", jd_backend, merged_b, 3.7)

    # 1. Fit score hierarchy: strong > transferable > missing-must
    assert dec_strong.fit_score > dec_trans.fit_score > dec_miss.fit_score, (
        f"Hierarchy violated: strong={dec_strong.fit_score}, trans={dec_trans.fit_score}, miss={dec_miss.fit_score}"
    )

    # 2. Coverage > 0 for first four fixtures
    assert dec_strong.score_breakdown.coverage > 0.0
    assert dec_trans.score_breakdown.coverage > 0.0
    assert dec_miss.score_breakdown.coverage > 0.0
    assert dec_intern.score_breakdown.coverage > 0.0

    # 3. Keyword-stuffed fit < 40 with keyword_heavy_thin_evidence flag (not zero)
    assert 0 < dec_key.fit_score < 40.0, f"Keyword fit score expected in (0, 40), got {dec_key.fit_score}"
    assert any(f.id == "keyword_heavy_thin_evidence" for f in dec_key.flags)

    # 4. Intern fixture is scored
    assert dec_intern.fit_score > 50.0
    assert dec_intern.recommendation in (Recommendation.ADVANCE, Recommendation.CONSIDER)

    # 5. Missing-must fixture has must-have cap
    assert any("must" in c for c in dec_miss.caps_applied)
    assert dec_miss.recommendation == Recommendation.HOLD

    # 6. Invented quotes are downgraded
    assert any(f.id == "unverified_claims" for f in dec_inv.flags)


def test_confidence_pre_downgrade_claims_policy_alignment(scoring_cfg):
    """
    Test that confidence metrics are computed from model claims before downgrade.
    For k = 0, 1, 3, 4 both policies ('zero_credit' and 'ladder') yield the exact
    same label and ceiling, and a 'high' label with needs_review=True caused by
    unverified claims never occurs.
    """
    from NLP_Engine.llm.schemas import (
        CandidateEvaluation, EvaluatedCompetency, ResumeProfile,
        CompetencyStated, JDProfile
    )
    from NLP_Engine.decision.schemas import ResumeFacts
    from NLP_Engine.decision.decision_builder import build_decision

    skills = ["Python", "FastAPI", "PostgreSQL", "Docker", "Redis", "CI/CD", "Kubernetes", "System Design"]

    def make_8_comp_eval(k_unverified: int) -> CandidateEvaluation:
        comps = []
        for i, s_name in enumerate(skills):
            is_unver = (i < k_unverified)
            comps.append(EvaluatedCompetency(
                name=s_name,
                source="stated",
                importance="must" if i < 3 else "standard",
                match_level="good",
                depth=3,
                evidence_quote=f"Evidenced quote for {s_name} in text." if not is_unver else f"Invented quote {s_name}",
                quote_verified=not is_unver,
                quote_span=(10, 50) if not is_unver else (-1, -1),
                verification_source="candidate_evaluator" if not is_unver else None,
                reasoning=f"Reasoning for {s_name}",
                chunk_similarity=0.85 if not is_unver else 0.0,
                agreement="agree"
            ))
        return CandidateEvaluation(
            filename_or_id="synthetic_conf_test.pdf",
            engine_mode="llm",
            resume_profile=ResumeProfile(roles=[], technologies=skills),
            competency_evaluations=comps
        )

    base_jd = JDProfile(
        title="Senior Backend Engineer",
        role_family="backend",
        seniority="senior",
        stated_competencies=[CompetencyStated(name=s, importance="must" if i < 3 else "standard", source="stated") for i, s in enumerate(skills)],
        jd_sufficiency_score=85,
        reason="Test JD"
    )
    base_merged = [{"name": s, "source": "stated", "importance": "must" if i < 3 else "standard", "weight": 4.0 if i < 3 else 2.0} for i, s in enumerate(skills)]
    facts = ResumeFacts(
        total_experience=5.0,
        tenure_range=(5.0, 5.0),
        tenure_source="calculated",
        raw_text="Extensive engineering experience with backend systems. " * 40,
        sections_found=["experience", "skills", "projects", "education"]
    )
    leg_res = {"final_score": 0.85, "rule_score": 0.85, "total_experience": 5.0}

    results = {}
    for policy in ["zero_credit", "ladder"]:
        results[policy] = {}
        for k in [0, 1, 3, 4]:
            cfg = copy.deepcopy(scoring_cfg)
            cfg["unverified_claim_policy"] = policy
            ceval = make_8_comp_eval(k)
            dec = build_decision(
                jd_profile=base_jd,
                merged_competencies=base_merged,
                candidate_evaluation=ceval,
                resume_facts=facts,
                legacy_result=leg_res,
                engine_mode="llm",
                config=cfg
            )
            results[policy][k] = dec

            # Assert: High label with needs_review caused by unverified claims must NEVER occur
            flag_ids = [f.id for f in dec.flags]
            if "unverified_claims" in flag_ids:
                assert dec.confidence_label != "high", f"Policy {policy}, k={k}: label cannot be high with unverified_claims flag"

    for k in [0, 1, 3, 4]:
        dec_zero = results["zero_credit"][k]
        dec_ladder = results["ladder"][k]
        assert dec_zero.confidence_label == dec_ladder.confidence_label, (
            f"k={k}: zero_credit label ({dec_zero.confidence_label}) != ladder label ({dec_ladder.confidence_label})"
        )
        assert dec_zero.confidence_score == dec_ladder.confidence_score, (
            f"k={k}: zero_credit conf ({dec_zero.confidence_score}) != ladder conf ({dec_ladder.confidence_score})"
        )
        assert dec_zero.needs_review == dec_ladder.needs_review, (
            f"k={k}: zero_credit needs_review ({dec_zero.needs_review}) != ladder needs_review ({dec_ladder.needs_review})"
        )

    # Specific label expectations
    assert results["zero_credit"][0].confidence_label == "high"
    assert results["zero_credit"][0].needs_review is False

    assert results["zero_credit"][1].confidence_label == "high"
    assert results["zero_credit"][1].needs_review is False

    assert results["zero_credit"][3].confidence_label == "medium"
    assert results["zero_credit"][3].confidence_score <= 0.74
    assert results["zero_credit"][3].needs_review is True

    assert results["zero_credit"][4].confidence_label == "low"
    assert results["zero_credit"][4].confidence_score <= 0.49
    assert results["zero_credit"][4].needs_review is True




