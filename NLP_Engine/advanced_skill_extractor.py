# advanced_skill_extractor.py
import re
from NLP_Engine.skill_db import ALL_SKILLS

_COMPILED_SKILL_PATTERNS = [
    (skill, skill.lower(), re.compile(r"\b" + re.escape(skill) + r"\b"))
    for skill in ALL_SKILLS
]


def extract_additional_skills(text: str, include_evidence: bool = False):
    text_lower = text.lower()
    skill_evidence = {}
    lines_lower = None

    for skill, skill_lower, regex in _COMPILED_SKILL_PATTERNS:
        # Substring check skips non-matching skills before running word-boundary regex
        if skill_lower not in text_lower:
            continue
        if regex.search(text_lower):
            if include_evidence:
                if lines_lower is None:
                    lines_lower = [(l.strip(), l.strip().lower()) for l in text.split('\n') if l.strip()]
                best_line = next(
                    (orig for orig, low in lines_lower if skill_lower in low and regex.search(low)),
                    skill,
                )
                skill_evidence[skill] = best_line
            else:
                skill_evidence[skill] = True

    return skill_evidence if include_evidence else set(skill_evidence.keys())