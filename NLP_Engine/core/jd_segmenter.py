import os
import re
import yaml

_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config"))

def load_logistics_patterns() -> list:
    path = os.path.join(_CONFIG_DIR, "logistics_keywords.yaml")
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return data.get("logistics_patterns", [])
    except Exception as e:
        print(f"[JDSegmenter] Error loading logistics_keywords.yaml: {e}")
        return []

_LOGISTICS_PATTERNS = load_logistics_patterns()

def is_logistics_or_eligibility(line: str) -> bool:
    """Returns True if the line or clause is purely logistics, location, duration, or eligibility."""
    line_stripped = line.strip().lower()
    if not line_stripped:
        return False
    # Explicit prefix check
    if re.match(r'^(?:location|availability|duration|work authorization|visa|stipend|salary|education|degree)\s*:', line_stripped):
        return True
    # Logistics, location, education, graduation phrasing
    loc_phrases = [
        "work from", "based in", "remote or", "office", "relocate", "relocation",
        "hybrid", "in-person", "onsite", "authorized to work", "eligible to work",
        "months starting", "full-time for", "internship duration", "duration:",
        "pursuing a", "bachelor", "master", "ph.d", "phd", "degree in",
        "graduating in", "graduation year", "final-year student", "batch of", "class of"
    ]
    if any(lp in line_stripped for lp in loc_phrases):
        # Exclude if the clause itself is stating concrete technical skills
        has_tech = bool(re.search(
            r'\b(python|sql|java|c\+\+|javascript|typescript|react|node|docker|kubernetes|aws|database|git)\b',
            line_stripped
        ))
        is_edu_or_elig = any(k in line_stripped for k in [
            "degree", "bachelor", "master", "pursuing", "graduating", "location", "office",
            "duration", "work from", "available", "internship duration", "final-year"
        ])
        if not has_tech or is_edu_or_elig:
            return True
    return False

def is_perks_or_benefits(line: str) -> bool:
    """Returns True if the line discusses company perks, dental, 401k, PTO, etc."""
    line_lower = line.strip().lower()
    # Explicitly protect technical competencies that contain 'vision' (e.g. computer vision)
    if "computer vision" in line_lower:
        return False

    perk_keywords = [
        "benefits", "dental", "vision insurance", "vision coverage", "vision plans", "vision care",
        "401k", "401(k)", "paid time off", "pto", "health insurance", "medical insurance",
        "wellness stipend", "commuter benefits", "maternity leave", "paternity leave",
        "we offer", "our benefits", "perks:"
    ]
    return any(pk in line_lower for pk in perk_keywords)

def detect_role_level(jd_text: str) -> str:
    """Infers the seniority/level of the role from the JD text.

    Returns one of: 'intern', 'entry', 'mid', 'senior', 'lead'.
    """
    text_lower = jd_text.lower()
    if re.search(r'\b(intern|internship|co-op|undergraduate|student)\b', text_lower):
        return "intern"
    if re.search(r'\b(entry[\s\-]level|junior|associate|graduate|freshers?)\b', text_lower):
        return "entry"
    if re.search(r'\b(lead|principal|staff|director|architect|manager)\b', text_lower):
        return "lead"
    if re.search(r'\b(senior|sr\.?)\b', text_lower):
        return "senior"
    return "mid"

def split_line_into_clauses(line: str) -> list:
    """Splits a line into clauses by semicolon, bullet or dash delimiters."""
    if ";" in line:
        return [c.strip() for c in line.split(";") if c.strip()]
    if " - " in line:
        return [c.strip() for c in line.split(" - ") if c.strip()]
    return [line.strip()]

def segment_jd(jd_text: str) -> dict:
    """Segments raw JD text into functional blocks, filtering out perks,

    benefits, and logistics from the competency extraction stream while
    preserving technical requirements that share a line with logistics.
    """
    lines = jd_text.splitlines()
    competency_lines = []
    logistics_lines = []
    perks_lines = []

    current_section = "general"

    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue

        line_lower = line_str.lower()

        # Check for section header transitions
        if re.search(r'\b(benefits|perks|what we offer|our package)\b', line_lower) and line_lower.endswith(":"):
            current_section = "benefits_perks"
            continue
        elif re.search(r'\b(requirements?|qualifications?|what you bring|must have)\b', line_lower) and line_lower.endswith(":"):
            current_section = "requirements"
            competency_lines.append(line_str)
            continue
        elif re.search(r'\b(responsibilities|what you.ll do|role overview)\b', line_lower) and line_lower.endswith(":"):
            current_section = "responsibilities"
            competency_lines.append(line_str)
            continue

        # If a line contains multiple sentences in a narrative paragraph, split them
        # so role summaries are not lumped together with perks sentences
        sentences_in_line = [s.strip() for s in re.split(r'(?<=[.!?])\s+', line_str) if s.strip()]
        if len(sentences_in_line) > 1:
            for s_item in sentences_in_line:
                if is_logistics_or_eligibility(s_item):
                    logistics_lines.append(s_item)
                elif current_section == "benefits_perks" or is_perks_or_benefits(s_item):
                    perks_lines.append(s_item)
                else:
                    competency_lines.append(s_item)
            continue

        # Split line into clauses if separated by semicolon or dash
        clauses = split_line_into_clauses(line_str)
        if len(clauses) > 1:
            for clause in clauses:
                if is_logistics_or_eligibility(clause):
                    logistics_lines.append(clause)
                elif current_section == "benefits_perks" or is_perks_or_benefits(clause):
                    perks_lines.append(clause)
                else:
                    competency_lines.append(clause)
            continue

        # For single clauses: if line has logistics but ALSO explicitly mentions technical requirements/skills
        if is_logistics_or_eligibility(line_str):
            logistics_lines.append(line_str)
            # If the line also mentions concrete skills or technical requirement terms, keep in competency text
            has_tech_content = bool(re.search(
                r'\b(python|sql|java|c\+\+|javascript|typescript|react|node|docker|kubernetes|aws|cloud|api|database|engineer|developer|programming|required)\b',
                line_lower
            ))
            if has_tech_content and not re.match(r'^(?:location|availability|duration|visa|stipend)\s*:\s*[^;\n]+$', line_lower):
                competency_lines.append(line_str)
            continue
        elif current_section == "benefits_perks" or is_perks_or_benefits(line_str):
            perks_lines.append(line_str)
            continue
        else:
            competency_lines.append(line_str)

    role_level = detect_role_level(jd_text)

    return {
        "competency_text": "\n".join(competency_lines),
        "logistics_lines": logistics_lines,
        "perks_lines": perks_lines,
        "role_level": role_level,
    }


def segment_jd_llm(jd_text: str, orchestrator=None) -> dict:
    """
    LLM-powered JD segmenter using JDSegmentationResult schema.
    Falls back gracefully to deterministic segment_jd if LLM is disabled or unavailable.
    """
    if orchestrator is None:
        from NLP_Engine.llm.orchestrator import LLMOrchestrator
        orchestrator = LLMOrchestrator()

    if not orchestrator.is_enabled():
        return segment_jd(jd_text)

    prompt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "prompts", "jd_segment_v1.txt"))
    system_prompt = "You are an expert technical recruiter and job parser."
    if os.path.exists(prompt_path):
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                system_prompt = f.read()
        except Exception:
            pass

    try:
        from NLP_Engine.llm.schemas import JDSegmentationResult
        result, usage = orchestrator.execute_structured(
            prompt=f"Please segment the following Job Description:\n\n{jd_text}",
            system_prompt=system_prompt,
            schema=JDSegmentationResult,
            task_name="jd_segmentation",
            prompt_version="v1.0"
        )

        competency_lines = []
        competency_lines.extend(result.role_summary)
        competency_lines.extend(result.responsibilities)
        competency_lines.extend(result.requirements)
        competency_lines.extend(result.nice_to_have)

        logistics = list(result.logistics_eligibility)
        perks = list(result.benefits_perks)
        role_level = detect_role_level(jd_text)

        return {
            "competency_text": "\n".join(competency_lines) if competency_lines else jd_text,
            "logistics_lines": logistics,
            "perks_lines": perks,
            "role_level": role_level,
            "segmentation_mode": "llm",
            "sections": result.model_dump()
        }
    except Exception:
        # Fallback to rule-based segmentation
        res = segment_jd(jd_text)
        res["segmentation_mode"] = "deterministic_fallback"
        return res

