# NLP_Engine/llm/schemas.py
from typing import List, Optional, Literal, Dict, Any, Tuple
from pydantic import BaseModel, Field, field_validator, model_validator, ConfigDict

# Schema Version for cache busting
SCHEMA_VERSION = "1.2.0"

class CompetencyStated(BaseModel):
    name: str = Field(description="Normalized name of competency/skill (e.g., 'Python', 'Distributed Systems')")
    category: str = Field(default="technical", description="Category: technical, soft, domain, tool, etc.")
    importance: Literal["must", "standard", "nice"] = Field(
        default="standard", 
        description="Requirement weight: must (essential), standard (standard requirement), nice (optional bonus)"
    )
    acceptable_alternatives: List[str] = Field(
        default_factory=list,
        description="Transferable skills/alternatives (e.g., for GCP: ['AWS', 'Azure'])"
    )
    source: Literal["stated", "inferred"] = Field(
        default="stated",
        description="Whether explicitly stated in JD or inferred by domain context"
    )
    jd_context: str = Field(
        default="",
        description="The exact JD sentence or bullet where the competency was found (truncated to ~200 characters)"
    )
    cue: str = Field(
        default="",
        description="The deciding cue word or section heuristic that determined importance"
    )

    @field_validator("importance", mode="before")
    @classmethod
    def normalize_importance(cls, v: str) -> str:
        # Backward-compatible alias for legacy/cached data
        if v == "preferred":
            return "standard"
        return v

class QuoteRepairResponse(BaseModel):
    exact_quote: str = Field(default="", description="Verbatim quote located in candidate resume, or empty string if absent")
    found: bool = Field(default=False, description="Whether an exact verbatim quote was located")

class EligibilityConstraint(BaseModel):
    constraint_type: Literal[
        "location", "availability", "work_authorization", "education",
        "graduation_year", "duration", "work_mode"
    ] = Field(
        description="Type of non-skill eligibility filter"
    )
    value: str = Field(description="Constraint specification (e.g., 'Bengaluru', 'Immediate', 'B.Tech', '2027')")
    is_hard: bool = Field(default=True, description="Whether this is a strict dealbreaker")

class JDProfile(BaseModel):
    title: str = Field(description="Role title extracted or inferred from JD")
    role_family: str = Field(description="Engineering domain/family (e.g., 'backend', 'frontend', 'data', 'ml')")
    seniority: str = Field(description="Target seniority (e.g., 'intern', 'entry', 'mid', 'senior', 'lead')")
    stated_competencies: List[CompetencyStated] = Field(default_factory=list)
    alternatives: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Stated competencies that have acceptable alternatives with source line"
    )
    dropped_with_reason: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Extracted terms dropped with explicit reason and source line"
    )
    eligibility_constraints: List[EligibilityConstraint] = Field(default_factory=list)
    jd_sufficiency_score: int = Field(
        ge=0, le=100,
        description="0-100 score indicating whether JD is detailed and technical enough for strict scoring"
    )
    reason: str = Field(default="", description="Justification for sufficiency score and role classification")

class RoleItem(BaseModel):
    title: str = Field(description="Job title/role")
    company: str = Field(default="", description="Company/organization")
    dates: str = Field(default="", description="Duration or dates")
    scope: str = Field(default="", description="Summary of scope/responsibilities")
    technologies: List[str] = Field(default_factory=list, description="Technologies used in this role")
    impact: str = Field(default="", description="Measurable impact or key achievement")

class ProjectItem(BaseModel):
    name: str = Field(description="Project name")
    description: str = Field(default="", description="Summary of project")
    technologies: List[str] = Field(default_factory=list, description="Stack used")
    outcome: str = Field(default="", description="Outcome or metrics achieved")

class ResumeProfile(BaseModel):
    education: List[str] = Field(default_factory=list)
    roles: List[RoleItem] = Field(default_factory=list)
    projects: List[ProjectItem] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    level_signals: List[str] = Field(default_factory=list, description="Signals indicating seniority/level")
    stated_availability: Optional[str] = Field(default=None)
    stated_location: Optional[str] = Field(default=None)

class CompetencyEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Competency name evaluated")
    match_level: Literal["strong", "good", "partial", "transferable", "not_evidenced"] = Field(
        description="Match assessment"
    )
    depth: int = Field(ge=0, le=4, description="Depth score 0 (none) to 4 (expert/production scale)")
    evidence_quote: str = Field(
        default="",
        description="Exact verbatim text from candidate resume proving the competency, or empty string if not evidenced"
    )
    reasoning: str = Field(default="", description="Why this rating was assigned")

    @model_validator(mode="after")
    def validate_quote_and_depth_consistency(self):
        level = self.match_level.lower()
        quote = (self.evidence_quote or "").strip()
        depth = self.depth

        if level == "not_evidenced":
            if depth != 0:
                raise ValueError("match_level 'not_evidenced' requires depth 0")
            if quote != "":
                raise ValueError("match_level 'not_evidenced' requires an empty evidence_quote")
        else:
            if quote == "":
                raise ValueError(f"match_level '{level}' requires a non-empty verbatim evidence_quote")

        if level == "strong" and depth < 3:
            raise ValueError(f"match_level 'strong' requires depth >= 3, got depth {depth}")
        elif level == "good" and depth < 2:
            raise ValueError(f"match_level 'good' requires depth >= 2, got depth {depth}")
        elif level == "partial" and depth not in (1, 2):
            raise ValueError(f"match_level 'partial' requires depth 1 or 2, got depth {depth}")
        elif level == "transferable" and depth < 2:
            raise ValueError(f"match_level 'transferable' requires depth >= 2, got depth {depth}")

        return self

class InsightItem(BaseModel):
    text: str = Field(description="Observation or assessment")
    quote: str = Field(default="", description="Direct grounding quote from candidate resume")

class GroundedInsights(BaseModel):
    strengths: List[InsightItem] = Field(default_factory=list, max_length=3)
    concerns: List[InsightItem] = Field(default_factory=list, max_length=3)

class JDSegmentationResult(BaseModel):
    role_summary: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    requirements: List[str] = Field(default_factory=list)
    nice_to_have: List[str] = Field(default_factory=list)
    benefits_perks: List[str] = Field(default_factory=list)
    logistics_eligibility: List[str] = Field(default_factory=list)
    company_boilerplate: List[str] = Field(default_factory=list)
    legal: List[str] = Field(default_factory=list)

class ResumeAssessment(BaseModel):
    resume_profile: ResumeProfile = Field(description="Structured profile of the candidate's career and projects")
    competency_evaluations: List[CompetencyEvaluation] = Field(
        description="Evidence-grounded evaluations for each requested competency"
    )

    @model_validator(mode="before")
    @classmethod
    def strip_untrusted_verification_fields(cls, data: Any) -> Any:
        """Strips unknown or injected verification fields so the model cannot vouch for its own quotes."""
        if isinstance(data, dict):
            valid_keys = set(CompetencyEvaluation.model_fields.keys())
            if "competency_evaluations" in data and isinstance(data["competency_evaluations"], list):
                stripped_evals = []
                for item in data["competency_evaluations"]:
                    if isinstance(item, dict):
                        stripped_item = {k: v for k, v in item.items() if k in valid_keys}
                        stripped_evals.append(stripped_item)
                    else:
                        stripped_evals.append(item)
                data["competency_evaluations"] = stripped_evals
        return data

class EvaluatedCompetency(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    name: str
    source: str
    importance: str
    match_level: str
    depth: int
    evidence_quote: str
    quote_verified: bool
    quote_span: Optional[Tuple[int, int]] = None
    verification_source: Optional[str] = Field(
        default=None,
        description="Source of quote verification ('candidate_evaluator' or 'ingest_verifier')"
    )
    reasoning: str
    chunk_similarity: float
    agreement: str
    jd_context: Optional[str] = Field(default="")
    overlaps_with: List[str] = Field(default_factory=list)
    model_claimed_level: Optional[str] = Field(default=None, description="Original LLM claimed match level before verification check")
    model_claimed_depth: Optional[int] = Field(default=None, description="Original LLM claimed depth before verification check")

    @field_validator("importance", mode="before")
    @classmethod
    def normalize_importance(cls, v: str) -> str:
        if v == "preferred":
            return "standard"
        return v

class ConfidenceInputs(BaseModel):
    jd_sufficiency: int
    verification_pass_rate: float
    legacy_agreement_rate: float
    resume_word_count: int
    sections_found: List[str] = Field(default_factory=list)

class CandidateEvaluation(BaseModel):
    filename_or_id: str
    engine_mode: str
    resume_profile: Optional[ResumeProfile] = None
    competency_evaluations: List[EvaluatedCompetency] = Field(default_factory=list)
    confidence_inputs: Optional[ConfidenceInputs] = None
    flags: Dict[str, Any] = Field(default_factory=dict)
    usage: Dict[str, Any] = Field(default_factory=dict)
