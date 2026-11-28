# NLP_Engine/decision/schemas.py
from enum import Enum
from typing import List, Dict, Optional, Tuple, Any, Literal
from pydantic import BaseModel, Field, field_validator


class Recommendation(str, Enum):
    ADVANCE = "advance"
    CONSIDER = "consider"
    HOLD = "hold"
    NOT_A_FIT = "not_a_fit"
    NOT_ELIGIBLE = "not_eligible"


class ScoreBreakdown(BaseModel):
    coverage: float = Field(ge=0.0, le=1.0)
    coverage_weight: float = Field(ge=0.0, le=1.0)
    depth_quality: float = Field(ge=0.0, le=1.0)
    depth_quality_weight: float = Field(ge=0.0, le=1.0)
    level_fit: float = Field(ge=0.0, le=1.0)
    level_fit_weight: float = Field(ge=0.0, le=1.0)
    legacy_signal: float = Field(ge=0.0, le=1.0)
    legacy_signal_weight: float = Field(ge=0.0, le=1.0)
    fit_score: float = Field(ge=0.0, le=100.0)
    tenure_midpoint: float = 0.0
    tenure_range: Tuple[float, float] = (0.0, 0.0)
    year_only_dates: bool = False
    per_competency_credit: Dict[str, float] = Field(default_factory=dict)
    weights_used: Dict[str, float] = Field(default_factory=dict)
    overlap_discounts_applied: Dict[str, float] = Field(default_factory=dict)
    scoring_version: str = "1.0.0"
    rounding_policy: str = "half_up_2dp"


class EligibilityItem(BaseModel):
    source_line: str
    constraint_types: List[str]
    is_hard: bool
    status: Literal["pass", "fail", "unknown"]
    supporting_quote: str = ""
    reasoning: str = ""


class EligibilityResult(BaseModel):
    passed: bool = True
    hard_fails: List[EligibilityItem] = Field(default_factory=list)
    soft_fails: List[EligibilityItem] = Field(default_factory=list)
    unknowns: List[EligibilityItem] = Field(default_factory=list)
    items: List[EligibilityItem] = Field(default_factory=list)


class Flag(BaseModel):
    id: str
    severity: Literal["critical", "warning", "info"]
    message: str
    evidence: str = ""


class GroundedInsight(BaseModel):
    competency_name: str
    rating_or_depth: str
    quote: str
    quote_span: Optional[Tuple[int, int]] = None
    reasoning: str = ""
    summary: str = ""


class CandidateDecision(BaseModel):
    fit_score: float = Field(ge=0.0, le=100.0)
    recommendation: Recommendation
    confidence_raw: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_label: Literal["high", "medium", "low"]
    caps_applied: List[str] = Field(default_factory=list)
    needs_review: bool = False
    score_breakdown: ScoreBreakdown
    score_components: Dict[str, float] = Field(default_factory=dict)
    competency_evaluations: List[Dict[str, Any]] = Field(default_factory=list)
    eligibility: EligibilityResult
    strengths: List[GroundedInsight] = Field(default_factory=list)
    concerns: List[GroundedInsight] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    verdict: str
    score_explanation: str = ""
    flags: List[Flag] = Field(default_factory=list)
    engine_mode: str = "llm"


class ResumeFacts(BaseModel):
    """
    Structured candidate resume facts passed to the decision layer.
    Explicitly contains NO name, college, photo, gender, age or personal identifiers.
    """
    total_experience: float = 0.0
    tenure_range: Tuple[float, float] = (0.0, 0.0)
    tenure_source: str = "none"
    year_only_dates: bool = False
    stated_availability: Optional[str] = None
    stated_location: Optional[str] = None
    sections_found: List[str] = Field(default_factory=list)
    has_degree_or_enrollment: bool = False
    raw_text: str = ""


class PoolSummary(BaseModel):
    total_candidates: int
    uploaded_count: int = 0
    unique_count: int = 0
    counts_by_tier: Dict[str, int]
    needs_review_count: int
    parse_failure_count: int = 0
    parse_failures: List[Dict[str, Any]] = Field(default_factory=list)
    duplicate_count: int
    duplicate_groups: List[Dict[str, Any]] = Field(default_factory=list)
    near_misses: List[Dict[str, Any]] = Field(default_factory=list)
    why_not_map: Dict[str, str] = Field(default_factory=dict)
    gaps_map: Dict[str, List[str]] = Field(default_factory=dict)
    legacy_count: int = 0
    needs_llm_evaluation: List[Dict[str, Any]] = Field(default_factory=list)
    mixed_pool_banner: Optional[str] = None

    @property
    def total(self) -> int:
        return self.total_candidates

    @property
    def advance(self) -> int:
        return self.counts_by_tier.get(Recommendation.ADVANCE.value, 0)

    @property
    def consider(self) -> int:
        return self.counts_by_tier.get(Recommendation.CONSIDER.value, 0)

    @property
    def hold(self) -> int:
        return self.counts_by_tier.get(Recommendation.HOLD.value, 0)

    @property
    def not_a_fit(self) -> int:
        return self.counts_by_tier.get(Recommendation.NOT_A_FIT.value, 0)

    @property
    def not_eligible(self) -> int:
        return self.counts_by_tier.get(Recommendation.NOT_ELIGIBLE.value, 0)
