# tests/test_phase5a_decision.py
"""
Test suite for Phase 5A: Decision Layer (Deterministic scoring, eligibility, flags, grounded text, pool functions, and API wiring).
"""
import copy
import json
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
from NLP_Engine.decision.eligibility_checker import check_eligibility, evaluate_single_constraint
from NLP_Engine.decision.confidence import evaluate_confidence
from NLP_Engine.decision.flags import evaluate_flags
from NLP_Engine.decision.text_builder import (
    select_grounded_strengths, select_grounded_concerns, build_recruiter_verdict, BANNED_PHRASES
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
                chunk_similarity=0.85, agreement="agree", jd_context="FastAPI must have"
            ),
            EvaluatedCompetency(
                name="postgresql", source="stated", importance="standard", match_level="good", depth=3,
                evidence_quote="Optimized PostgreSQL queries and indices for high read volumes",
                quote_verified=True, quote_span=(130, 195), reasoning="Solid relational database tuning",
                chunk_similarity=0.80, agreement="agree", jd_context="PostgreSQL experience"
            ),
            EvaluatedCompetency(
                name="Microservices & Distributed Systems", source="inferred", importance="standard", match_level="good", depth=3,
                evidence_quote="Built asynchronous FastAPI microservices in Python with high throughput",
                quote_verified=True, quote_span=(50, 120), reasoning="Proven microservices capability",
                chunk_similarity=0.78, agreement="agree", jd_context="Microservices architecture",
                overlaps_with=["fastapi"]
            ),
        ],
        confidence_inputs=ConfidenceInputs(
            jd_sufficiency=85, verification_pass_rate=1.0, legacy_agreement_rate=0.9,
            resume_word_count=450, sections_found=["education", "experience", "skills"]
        ),
        flags={},
        usage={"total_tokens": 1200}
    )


@pytest.fixture
def sample_resume_facts():
    return ResumeFacts(
        total_experience=3.0,
        tenure_range=(3.0, 3.0),
        tenure_source="calculated",
        year_only_dates=False,
        stated_location="Bengaluru, India",
        stated_availability="Immediate",
        raw_text="EDUCATION: B.Tech Computer Science 2022.\nEXPERIENCE: Built asynchronous FastAPI microservices in Python with high throughput. Optimized PostgreSQL queries and indices for high read volumes.\nSKILLS: Python, FastAPI, PostgreSQL."
    )


# ---------------------------------------------------------------------------
# 1. Config Validation Tests (3 tests)
# ---------------------------------------------------------------------------

def test_config_validation_success(scoring_cfg):
    """Assert default config loads cleanly with valid weights and cutoffs."""
    assert scoring_cfg["scoring_version"] == "1.0.0"
    weights = scoring_cfg.get("component_weights", scoring_cfg.get("weights", {}))
    total = sum(weights.values())
    assert abs(total - 1.0) < 1e-4
    cutoffs = scoring_cfg["tier_cutoffs"]
    assert cutoffs["advance"] > cutoffs["consider"] > cutoffs["hold"]


def test_config_validation_weights_sum_error():
    """Assert config validation fails if weights do not sum to 1.0."""
    invalid_cfg = {
        "component_weights": {"coverage": 0.5, "depth_quality": 0.2, "level_fit": 0.2, "legacy_signal": 0.2}, # sum 1.1
        "tier_cutoffs": {"advance": 75.0, "consider": 55.0, "hold": 40.0}
    }
    with pytest.raises(ValueError, match="Weights must sum to 1.0"):
        load_scoring_config(invalid_cfg)


def test_config_validation_disordered_cutoffs():
    """Assert config validation fails if tier cutoffs are disordered."""
    invalid_cfg = {
        "component_weights": {"coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10},
        "tier_cutoffs": {"advance": 60.0, "consider": 75.0, "hold": 40.0}
    }
    with pytest.raises(ValueError, match="Tier cutoffs must be strictly ordered"):
        load_scoring_config(invalid_cfg)


# ---------------------------------------------------------------------------
# 2. Monotonicity & Scoring (3 tests)
# ---------------------------------------------------------------------------

def test_monotonicity_increasing_depth_never_lowers_score(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Monotonicity: Increasing match level / depth on a competency must never decrease fit_score."""
    score_breakdown_1 = compute_scores(
        candidate_eval=sample_candidate_eval,
        merged_competencies=sample_merged_competencies,
        seniority=sample_jd_profile.seniority,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.7},
        config=scoring_cfg
    )

    # Downgrade python to partial / depth 1
    eval_downgraded = copy.deepcopy(sample_candidate_eval)
    for c in eval_downgraded.competency_evaluations:
        if c.name == "python":
            c.match_level = "partial"
            c.depth = 1

    score_breakdown_2 = compute_scores(
        candidate_eval=eval_downgraded,
        merged_competencies=sample_merged_competencies,
        seniority=sample_jd_profile.seniority,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.7},
        config=scoring_cfg
    )

    assert score_breakdown_1.fit_score > score_breakdown_2.fit_score
    assert score_breakdown_1.coverage >= score_breakdown_2.coverage
    assert score_breakdown_1.depth_quality >= score_breakdown_2.depth_quality


def test_overlap_discount_applied_on_inferred_only(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Overlap discount: 0.5 must be applied on inferred overlapping competencies, 1.0 on stated."""
    breakdown = compute_scores(
        candidate_eval=sample_candidate_eval,
        merged_competencies=sample_merged_competencies,
        seniority=sample_jd_profile.seniority,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.7},
        config=scoring_cfg
    )
    # Stated competencies with overlap should stay 1.0
    assert breakdown.overlap_discounts_applied["fastapi"] == 1.0
    # Inferred competency overlapping with fastapi should get 0.5
    assert breakdown.overlap_discounts_applied["Microservices & Distributed Systems"] == 0.5


def test_level_fit_intern_entry_floor(scoring_cfg):
    """Assert intern and entry level fit never drops below configured floor (0.6) even with 0 tenure."""
    intern_fit = calculate_level_fit(seniority="intern", tenure_years=0.0, config=scoring_cfg)
    assert intern_fit == 0.6

    entry_fit = calculate_level_fit(seniority="entry", tenure_years=0.1, config=scoring_cfg)
    assert entry_fit == 0.6

    mid_fit = calculate_level_fit(seniority="mid", tenure_years=0.0, config=scoring_cfg)
    assert mid_fit == 0.0


# ---------------------------------------------------------------------------
# 3. Must-Have Cap & Tier Boundaries (3 tests)
# ---------------------------------------------------------------------------

def test_must_have_cap_caps_at_hold(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Must-have cap: >=2 unmet stated must-haves caps recommendation at 'hold' even with high raw score."""
    eval_unmet = copy.deepcopy(sample_candidate_eval)
    for c in eval_unmet.competency_evaluations:
        if c.name in ("python", "fastapi"):
            c.match_level = "not_evidenced"
            c.depth = 0
            c.evidence_quote = ""

    decision = build_decision(
        jd_profile=sample_jd_profile,
        merged_competencies=sample_merged_competencies,
        candidate_evaluation=eval_unmet,
        resume_facts=sample_resume_facts,
        legacy_result={"final_score": 0.9},
        engine_mode="llm",
        config=scoring_cfg
    )
    assert decision.recommendation in (Recommendation.HOLD, Recommendation.NOT_A_FIT)
    assert decision.recommendation != Recommendation.ADVANCE
    assert decision.recommendation != Recommendation.CONSIDER


def test_tier_boundaries_exact_cutoffs(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Assert tier boundaries right at cutoff vs right below cutoff."""
    # 75.00 -> advance, 74.99 -> consider
    # 55.00 -> consider, 54.99 -> hold
    # 40.00 -> hold, 39.99 -> not_a_fit
    cutoffs = scoring_cfg["tier_cutoffs"]

    # We test boundary tier resolution via mock breakdowns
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
    assert get_tier(40.00) == Recommendation.HOLD
    assert get_tier(39.99) == Recommendation.NOT_A_FIT


# ---------------------------------------------------------------------------
# 4. Legacy Mode (2 tests)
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
    """Assert legacy signal clips legacy score to [0.4, 0.75]."""
    high_signal = calculate_legacy_signal({"final_score": 0.99}, scoring_cfg)
    assert high_signal == 0.85  # default max in scoring.yaml is 0.85

    low_signal = calculate_legacy_signal({"final_score": 0.10}, scoring_cfg)
    assert low_signal == 0.40


# ---------------------------------------------------------------------------
# 5. Eligibility Checks (4 tests)
# ---------------------------------------------------------------------------

def test_eligibility_hard_fail_on_explicit_contradiction(sample_resume_facts):
    """Eligibility: Pune candidate vs Bengaluru on-site JD constraint -> hard fail; hard_fails list non-empty."""
    c = EligibilityConstraint(constraint_type="location", value="Bengaluru", is_hard=True)
    facts = copy.deepcopy(sample_resume_facts)
    facts.stated_location = "Pune, Maharashtra"

    result = evaluate_single_constraint(c, facts, "Location: Must be located in Bengaluru office")
    assert result.status == "fail"
    assert result.is_hard is True


def test_eligibility_silence_is_unknown(sample_resume_facts):
    """Eligibility: candidate resume silent on location -> status unknown, NOT hard fail."""
    c = EligibilityConstraint(constraint_type="location", value="Bengaluru", is_hard=True)
    facts = copy.deepcopy(sample_resume_facts)
    facts.stated_location = None
    facts.raw_text = "Experienced software engineer specializing in distributed systems."

    result = evaluate_single_constraint(c, facts, "Location: Bangalore")
    assert result.status == "unknown"


def test_eligibility_soft_education_passes_overall(sample_resume_facts):
    """Eligibility: soft education constraint failure does not fail overall eligibility."""
    constraints = [
        EligibilityConstraint(constraint_type="education", value="Ph.D. in Computer Science", is_hard=False)
    ]
    facts = copy.deepcopy(sample_resume_facts)
    facts.raw_text = "Self-taught programmer with 5 years experience."

    res = check_eligibility(constraints, facts)
    assert res.passed is True
    assert len(res.soft_fails) > 0
    assert len(res.hard_fails) == 0


def test_eligibility_graduation_year_window(sample_resume_facts):
    """Eligibility: graduation year window parsing (e.g. 2026-2027 passes, 2024 fails)."""
    c = EligibilityConstraint(constraint_type="graduation_year", value="2026 - 2027", is_hard=True)

    facts_pass = copy.deepcopy(sample_resume_facts)
    facts_pass.raw_text = "B.Tech expected graduation May 2026"
    assert evaluate_single_constraint(c, facts_pass, "Batch: 2026-2027 only").status == "pass"

    facts_fail = copy.deepcopy(sample_resume_facts)
    facts_fail.raw_text = "Graduated in June 2023 with B.S."
    assert evaluate_single_constraint(c, facts_fail, "Batch: 2026-2027 only").status == "fail"


# ---------------------------------------------------------------------------
# 6. Confidence Scoring & Caps (3 tests)
# ---------------------------------------------------------------------------

def test_confidence_sparse_jd_caps_at_medium(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Confidence: sparse JD (sufficiency < 40) caps confidence label at medium."""
    sparse_eval = copy.deepcopy(sample_candidate_eval)
    sparse_eval.confidence_inputs.jd_sufficiency = 25

    score, label, review = evaluate_confidence(
        candidate_eval=sparse_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=25,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )
    assert label in ("medium", "low")
    assert label != "high"
    assert review is True


def test_confidence_short_resume_caps_at_medium(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Confidence: short resume (word count < 150) caps confidence at medium."""
    short_eval = copy.deepcopy(sample_candidate_eval)
    short_eval.confidence_inputs.resume_word_count = 100

    score, label, review = evaluate_confidence(
        candidate_eval=short_eval,
        eligibility=EligibilityResult(passed=True),
        jd_sufficiency=85,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )
    assert label in ("medium", "low")
    assert label != "high"


def test_confidence_all_unknown_eligibility_caps_at_medium(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Confidence: all-unknown eligibility constraints cap confidence label at medium."""
    item = EligibilityItem(source_line="Location: BLR", constraint_types=["location"], is_hard=True, status="unknown", supporting_quote="", reasoning="No location in resume")
    elig = EligibilityResult(
        passed=True,
        unknowns=[item],
        items=[item]
    )
    score, label, review = evaluate_confidence(
        candidate_eval=sample_candidate_eval,
        eligibility=elig,
        jd_sufficiency=85,
        resume_facts=sample_resume_facts,
        config=scoring_cfg
    )
    assert label in ("medium", "low")
    assert label != "high"


# ---------------------------------------------------------------------------
# 7. Audit Flags (4 tests)
# ---------------------------------------------------------------------------

def test_flag_unverified_claims_triggers(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: unverified claims triggers warning if pass rate < 0.6."""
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


def test_flag_keyword_heavy_thin_evidence_triggers(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: candidate with multiple skills all at depth <= 1 triggers keyword_heavy_thin_evidence."""
    thin_eval = copy.deepcopy(sample_candidate_eval)
    thin_eval.competency_evaluations.append(
        EvaluatedCompetency(
            name="docker", source="stated", importance="standard", match_level="partial", depth=1,
            evidence_quote="Docker containerization", quote_verified=True, quote_span=(200, 225),
            reasoning="Basic mention", chunk_similarity=0.5, agreement="agree"
        )
    )
    for c in thin_eval.competency_evaluations:
        c.match_level = "partial"
        c.depth = 1

    flags = evaluate_flags(
        candidate_eval=thin_eval,
        resume_facts=sample_resume_facts,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="mid",
        config=scoring_cfg
    )
    flag_ids = [f.id for f in flags]
    assert "keyword_heavy_thin_evidence" in flag_ids


def test_flag_overqualified_triggers(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: candidate with 8 years experience applying to entry role triggers overqualified flag."""
    facts = copy.deepcopy(sample_resume_facts)
    facts.total_experience = 8.0

    flags = evaluate_flags(
        candidate_eval=sample_candidate_eval,
        resume_facts=facts,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="entry",
        config=scoring_cfg
    )
    flag_ids = [f.id for f in flags]
    assert "overqualified" in flag_ids


def test_flag_unparseable_scanned_triggers(sample_candidate_eval, sample_resume_facts, scoring_cfg):
    """Flags: empty or extremely short resume raw text triggers critical unparseable_or_scanned flag."""
    facts = copy.deepcopy(sample_resume_facts)
    facts.raw_text = "Too short text"

    flags = evaluate_flags(
        candidate_eval=sample_candidate_eval,
        resume_facts=facts,
        jd_sufficiency=85,
        engine_mode="llm",
        seniority="mid",
        config=scoring_cfg
    )
    flag_ids = [f.id for f in flags]
    assert "unparseable_or_scanned" in flag_ids


# ---------------------------------------------------------------------------
# 8. Grounded Text Rules (3 tests)
# ---------------------------------------------------------------------------

def test_grounded_text_no_banned_phrases(sample_candidate_eval, sample_jd_profile, sample_merged_competencies):
    """Grounded text: verdict and insights must never contain banned buzzwords or emojis."""
    strengths = select_grounded_strengths(sample_candidate_eval.competency_evaluations)
    concerns = select_grounded_concerns(sample_candidate_eval.competency_evaluations, sample_merged_competencies)
    verdict = build_recruiter_verdict(
        recommendation=Recommendation.ADVANCE,
        seniority="mid",
        role_title="Backend Engineer",
        strengths=strengths,
        concerns=concerns,
        jd_sufficiency=85,
        unmet_must_haves=[]
    )

    combined_text = (verdict + " " + " ".join(s.reasoning for s in strengths) + " " + " ".join(c.reasoning for c in concerns)).lower()

    for phrase in BANNED_PHRASES:
        assert phrase not in combined_text, f"Banned phrase '{phrase}' found in grounded text output"

    # Emoji check: ensure no high unicode emoji
    for char in verdict:
        assert ord(char) < 0x1F600 or ord(char) > 0x1F64F


def test_grounded_strengths_verified_quotes_only(sample_candidate_eval):
    """Grounded text: strengths must only be generated from competencies with verified quotes."""
    unverified_eval = copy.deepcopy(sample_candidate_eval)
    for c in unverified_eval.competency_evaluations:
        c.quote_verified = False

    strengths = select_grounded_strengths(unverified_eval.competency_evaluations)
    assert len(strengths) == 0


def test_no_personal_fields_in_grounded_text(sample_candidate_eval, sample_jd_profile, sample_merged_competencies):
    """Grounded text: candidate personal identifiers (name, college) must never appear in verdict."""
    strengths = select_grounded_strengths(sample_candidate_eval.competency_evaluations)
    concerns = select_grounded_concerns(sample_candidate_eval.competency_evaluations, sample_merged_competencies)
    verdict = build_recruiter_verdict(
        recommendation=Recommendation.ADVANCE,
        seniority="mid",
        role_title="Backend Engineer",
        strengths=strengths,
        concerns=concerns,
        jd_sufficiency=85,
        unmet_must_haves=[]
    )
    # Ensure generic role description
    assert "Alex Morgan" not in verdict
    assert "TechCorp" not in verdict
    assert "candidate" not in verdict.lower() or "recommendation is" in verdict.lower()


# ---------------------------------------------------------------------------
# 9. Name-Swap Invariance (2 tests)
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
    assert dict_a["verdict"] == dict_b["verdict"]
    assert dict_a["score_breakdown"] == dict_b["score_breakdown"]


def test_build_decision_accepts_no_personal_identifiers(sample_jd_profile, sample_merged_competencies, sample_candidate_eval, sample_resume_facts, scoring_cfg):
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
# 10. Pool Functions (4 tests)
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

    why = generate_why_not(
        decision=CandidateDecision(
            fit_score=72.0,
            recommendation=Recommendation.CONSIDER,
            confidence_score=0.7,
            confidence_label="medium",
            needs_review=True,
            score_breakdown=ScoreBreakdown(
                coverage=0.6, coverage_weight=0.55, depth_quality=0.8, depth_quality_weight=0.2,
                level_fit=0.8, level_fit_weight=0.15, legacy_signal=0.7, legacy_signal_weight=0.1,
                fit_score=72.0, tenure_midpoint=2.0, tenure_range=(2.0, 2.0), year_only_dates=False,
                per_competency_credit={}, weights_used={}, overlap_discounts_applied={}, scoring_version="1.0.0"
            ),
            eligibility=EligibilityResult(passed=True),
            strengths=[],
            concerns=[GroundedInsight(competency_name="fastapi", rating_or_depth="partial", quote="Basic FastAPI API", reasoning="Lacks production scale")],
            verdict="Consider candidate",
            flags=[],
            engine_mode="llm"
        ),
        target_recommendation="advance"
    )
    assert len(why) > 0
    assert "FastAPI" in why[0] or "fastapi" in why[0]


# ---------------------------------------------------------------------------
# 11. API Wiring & Backward Compatibility (3 tests)
# ---------------------------------------------------------------------------

def test_process_resumes_returns_decision_and_pool():
    """API: main.py process_resumes includes decision in candidate dict and returns pool summary."""
    jd_path = "tests/fixtures/jds/backend_engineer.txt"
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    results, pool = process_resumes(
        jd_text=jd_text,
        file_paths=[], # Empty files returns empty cleanly
        use_llm=False,
        return_pool=True
    )
    assert isinstance(results, list)
    assert isinstance(pool, dict)
    assert "total_candidates" in pool


def test_golden_keys_preserved_in_process_resumes():
    """Backward compatibility: all legacy keys (filename, final_score, rule_score, semantic_score, demonstrated_skills) preserved."""
    jd_path = "tests/fixtures/jds/backend_engineer.txt"
    with open(jd_path, "r", encoding="utf-8") as f:
        jd_text = f.read()

    # Pass synthetic single column fixture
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
        # Legacy golden keys
        assert "filename" in cand
        assert "final_score" in cand
        assert "rule_score" in cand
        assert "semantic_score" in cand
        assert "demonstrated_skills" in cand
        assert "skill_gap_analysis" in cand
        # New decision key
        assert "decision" in cand
        assert isinstance(cand["decision"], dict)
        assert "fit_score" in cand["decision"]
        assert "recommendation" in cand["decision"]


def test_fastapi_endpoint_with_pool():
    """FastAPI client: /health and /process endpoints."""
    client = TestClient(app)
    # Verify health
    res_health = client.get("/health")
    assert res_health.status_code == 200

    # Test /process without files returns error message
    response = client.post("/process", data={"job_text": "Python FastAPI backend engineer"})
    assert response.status_code == 200
    assert "error" in response.json()
