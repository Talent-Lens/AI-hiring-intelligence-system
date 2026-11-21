# NLP_Engine/jd/rubric_loader.py
import os
import yaml
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError

class CompetencyRubricItem(BaseModel):
    name: str = Field(description="Standard competency name")
    category: str = Field(default="technical", description="technical, domain, tool, soft")
    weight: float = Field(default=1.0, ge=0.1, le=5.0, description="Relative importance weight")
    description: str = Field(description="Semantic description for embedding and matching")
    acceptable_alternatives: List[str] = Field(default_factory=list)
    evidence_hints: List[str] = Field(default_factory=list)
    level_expectation: str = Field(description="Expectation text for this seniority level")

class RoleRubric(BaseModel):
    role_family: str = Field(description="Target engineering family: backend, frontend, ml, data, etc.")
    seniority: str = Field(description="intern, entry, mid, senior, lead, all")
    rubric_id: str = Field(description="Unique identifier for the rubric")
    title: str = Field(default="", description="Human-readable title")
    description: str = Field(default="", description="Overview of the rubric focus")
    competencies: List[CompetencyRubricItem] = Field(min_length=1)

RUBRIC_DIR = Path(__file__).resolve().parent.parent.parent / "config" / "role_rubrics"

class RubricLoader:
    """
    Loads and validates role rubric YAML files using Pydantic.
    """

    _cache: Dict[str, RoleRubric] = {}

    @classmethod
    def load_rubric_file(cls, file_path: Path) -> RoleRubric:
        with open(file_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Rubric file {file_path.name} must be a YAML mapping")
        return RoleRubric.model_validate(data)

    @classmethod
    def load_all_rubrics(cls, directory: Optional[Path] = None) -> Dict[str, RoleRubric]:
        rubric_dir = directory or RUBRIC_DIR
        rubrics = {}
        if not rubric_dir.exists():
            return rubrics

        for yml_file in rubric_dir.glob("*.yaml"):
            try:
                rubric = cls.load_rubric_file(yml_file)
                key = f"{rubric.role_family}:{rubric.seniority}".lower()
                rubrics[key] = rubric
                rubrics[rubric.rubric_id.lower()] = rubric
            except ValidationError as e:
                print(f"[RubricLoader] Validation error in {yml_file.name}: {e}")
                raise e
            except Exception as e:
                print(f"[RubricLoader] Failed to load {yml_file.name}: {e}")
                raise e

        cls._cache = rubrics
        return rubrics
