# NLP_Engine/jd/rubric_builder.py
import re
from typing import List, Dict, Any, Optional
from NLP_Engine.llm.schemas import CompetencyStated, JDProfile
from NLP_Engine.jd.rubric_loader import RubricLoader, RoleRubric, CompetencyRubricItem
from NLP_Engine.llm.orchestrator import LLMOrchestrator

class RubricBuilder:
    """
    Selects role rubrics and merges stated competencies with inferred rubric competencies
    based on the Job Description's sufficiency score.
    """

    @classmethod
    def select_rubric(
        cls,
        role_family: str,
        seniority: str,
        title: str = "",
        orchestrator: Optional[LLMOrchestrator] = None
    ) -> RoleRubric:
        all_rubrics = RubricLoader.load_all_rubrics()

        title_lower = title.lower()
        family_lower = role_family.lower()
        seniority_lower = seniority.lower()

        # 1. Title keyword matching first
        if "intern" in title_lower or seniority_lower == "intern":
            if "sde_intern" in all_rubrics:
                return all_rubrics["sde_intern"]

        if any(k in title_lower for k in ["machine learning", "ml ", "ai ", "computer vision", "nlp"]):
            if "ml_engineer" in all_rubrics:
                return all_rubrics["ml_engineer"]

        if "backend" in title_lower:
            if "backend_engineer" in all_rubrics:
                return all_rubrics["backend_engineer"]

        if "frontend" in title_lower:
            if "frontend_engineer" in all_rubrics:
                return all_rubrics["frontend_engineer"]

        if "fullstack" in title_lower or "full-stack" in title_lower or "full stack" in title_lower:
            if "fullstack_engineer" in all_rubrics:
                return all_rubrics["fullstack_engineer"]

        if "devops" in title_lower or "platform" in title_lower or "sre" in title_lower:
            if "devops_engineer" in all_rubrics:
                return all_rubrics["devops_engineer"]

        if "analyst" in title_lower or "analytics" in title_lower:
            if "data_analyst" in all_rubrics:
                return all_rubrics["data_analyst"]

        # 2. Family + Seniority lookup
        key = f"{family_lower}:{seniority_lower}"
        if key in all_rubrics:
            return all_rubrics[key]

        # 3. Family general lookup
        for r_key, rubric in all_rubrics.items():
            if rubric.role_family.lower() == family_lower:
                return rubric

        # 4. Fallback to generic rubric
        if "generic_fallback" in all_rubrics:
            return all_rubrics["generic_fallback"]

        # Safety fallback if files are empty
        return RoleRubric(
            role_family="general_swe",
            seniority="all",
            rubric_id="emergency_fallback",
            title="General Engineering",
            competencies=[
                CompetencyRubricItem(
                    name="Problem Solving",
                    category="technical",
                    weight=1.5,
                    description="Analytical thinking and technical execution",
                    level_expectation="Competent execution"
                )
            ]
        )

    @classmethod
    def merge_competencies(
        cls,
        stated_competencies: List[CompetencyStated],
        rubric: RoleRubric,
        sufficiency_score: int
    ) -> List[Dict[str, Any]]:
        """
        Merges stated and inferred competencies.
        Sufficiency weighting:
        - 70+: stated dominates, inferred competencies downweighted to 0.1 weight
        - 40-70: balanced mix (~60% stated, ~40% inferred)
        - <40: inferred dominates (inferred keeps full weight, stated gets 0.3 weight)
        """
        merged: List[Dict[str, Any]] = []
        stated_names_lower = set()

        # Weighting factors
        if sufficiency_score >= 70:
            stated_mult = 1.0
            inferred_mult = 0.15
        elif sufficiency_score >= 40:
            stated_mult = 1.0
            inferred_mult = 0.60
        else:
            stated_mult = 0.30
            inferred_mult = 1.0

        # 1. Add Stated Competencies
        for comp in stated_competencies:
            if comp.importance == "must":
                base_weight = 3.0
            elif comp.importance == "standard":
                base_weight = 2.0
            else:  # nice
                base_weight = 1.0
            adjusted_weight = round(base_weight * stated_mult, 2)
            name_lower = comp.name.lower().strip()
            stated_names_lower.add(name_lower)

            ctx = getattr(comp, "jd_context", "") or ""
            desc = ctx if ctx else f"Stated requirement: {comp.name}"

            merged.append({
                "name": comp.name,
                "category": comp.category,
                "source": "stated",
                "importance": comp.importance,
                "weight": adjusted_weight,
                "acceptable_alternatives": comp.acceptable_alternatives,
                "description": desc,
                "jd_context": ctx,
                "overlaps_with": []
            })

        # Genuine taxonomy aliases that must not be double-counted when stated
        TAXONOMY_ALIAS_GROUPS = [
            {"git", "version control (git)", "version control"},
            {"communication", "communication & teamwork"},
        ]

        def _is_alias_already_stated(rubric_name_lower: str) -> bool:
            if rubric_name_lower in stated_names_lower:
                return True
            for grp in TAXONOMY_ALIAS_GROUPS:
                if rubric_name_lower in grp and any(s in grp for s in stated_names_lower):
                    return True
            return False

        # 2. Add Inferred Competencies from Rubric
        for r_comp in rubric.competencies:
            r_name_lower = r_comp.name.lower().strip()
            # Avoid duplicating a competency already stated exactly or via genuine alias
            if _is_alias_already_stated(r_name_lower):
                continue

            adjusted_weight = round(r_comp.weight * inferred_mult, 2)
            if adjusted_weight <= 0.05:
                # Omit near-zero inferred items if JD is very detailed
                continue

            # Compute overlap with stated competencies using strict whole-token matching
            overlaps = []
            for s_comp in stated_competencies:
                s_token = s_comp.name.lower().strip()
                token_pattern = r"(?i)\b" + re.escape(s_token) + r"\b"

                name_match = bool(re.search(token_pattern, r_comp.name))
                alt_match = any(
                    bool(re.search(token_pattern, alt.strip()))
                    for alt in r_comp.acceptable_alternatives
                )

                if name_match or alt_match:
                    overlaps.append(s_comp.name)

            overlaps_deduped = sorted(list(set(overlaps)))

            merged.append({
                "name": r_comp.name,
                "category": r_comp.category,
                "source": "inferred",
                "importance": "standard",
                "weight": adjusted_weight,
                "acceptable_alternatives": r_comp.acceptable_alternatives,
                "description": r_comp.description,
                "evidence_hints": r_comp.evidence_hints,
                "level_expectation": r_comp.level_expectation,
                "jd_context": "",
                "overlaps_with": overlaps_deduped
            })

        return merged
