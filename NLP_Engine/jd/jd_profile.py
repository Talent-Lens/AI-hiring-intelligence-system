# NLP_Engine/jd/jd_profile.py
import os
import re
from pathlib import Path
from typing import Optional, List, Dict, Any

from NLP_Engine.llm.schemas import JDProfile, CompetencyStated, EligibilityConstraint
from NLP_Engine.llm.orchestrator import LLMOrchestrator
from NLP_Engine.core.jd_segmenter import segment_jd, detect_role_level
from NLP_Engine.jd.sufficiency import compute_jd_sufficiency

PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "jd_profile_v1.txt"

def verify_anti_hallucination(profile: JDProfile, jd_text: str) -> JDProfile:
    """
    Checks that every stated competency has grounding evidence in the raw JD text.
    Filters out or flags competencies that were fabricated or hallucinated.
    """
    text_lower = jd_text.lower()
    verified_competencies = []

    for comp in profile.stated_competencies:
        comp_name = comp.name.lower().strip()
        # Direct presence check or token overlap check
        tokens = [t for t in re.split(r'[\s\-_/]+', comp_name) if len(t) > 2]
        is_grounded = (comp_name in text_lower) or any(t in text_lower for t in tokens)

        if is_grounded:
            verified_competencies.append(comp)
        else:
            profile.dropped_with_reason.append({
                "name": comp.name,
                "source_line": "",
                "reason": "Not grounded in JD text (anti-hallucination filter)"
            })
            print(f"[AntiHallucination] Dropping ungrounded stated competency: '{comp.name}'")

    profile.stated_competencies = verified_competencies
    return profile

STRONG_CUE_PATTERNS = [
    r"\bstrong proficiency\b", r"\bproficient in\b", r"\bproficiency in\b",
    r"\bstrong\b", r"\bmust\b", r"\brequired\b", r"\bmandatory\b",
    r"\bessential\b", r"\bminimum\b", r"\bdeep understanding\b",
    r"\bstrong background\b", r"\bexpert(?:ise)? in\b"
]

WEAK_CUE_PATTERNS = [
    r"\bpreferred\b", r"\bplus\b", r"\bbonus\b", r"\bnice to have\b",
    r"\boptional\b", r"\bdesirable\b", r"\bgood to have\b", r"\ba plus\b"
]

SOFT_CUE_PATTERNS = [
    r"\bexperience with\b", r"\bexperience in\b", r"\bworking with\b",
    r"\bsolid understanding\b", r"\bunderstanding of\b", r"\bfamiliarity with\b",
    r"\bfamiliar with\b", r"\bknowledge of\b", r"\bworking knowledge\b",
    r"\bhands[\s\-]?on experience\b", r"\bproven experience\b"
]

MUST_HEADER_PATTERNS = [
    r"^(?:requirements?|must[\s\-]?haves?|minimum qualifications?|basic qualifications?|what you('?ll)? need)\b"
]

STANDARD_HEADER_PATTERNS = [
    r"^(?:responsibilities|qualifications?|what you('?ll)? do|duties|about the role|the role|role overview)\b"
]

NICE_HEADER_PATTERNS = [
    r"^(?:preferred(?: qualifications?)?|nice[\s\-]?to[\s\-]?have|bonus|plus(?:es)?|good to have)\b"
]


def classify_jd_sections_and_cues(jd_lines: List[str]) -> List[Dict[str, Any]]:
    """
    Parses JD lines into sections, tracking each section's default importance
    and whether any line in that section contains a strong cue.
    """
    sections = []
    current_section = {
        "header": "DEFAULT",
        "default": "standard",
        "lines": [],
        "has_strong_cue": False
    }

    for line in jd_lines:
        line_clean = line.strip().lstrip("-•*# ").strip()
        header_clean = line_clean.rstrip(":")

        is_header = False
        new_default = None

        if len(line_clean.split()) <= 6 and (line_clean.endswith(":") or not line.strip().startswith(("-", "•", "*"))):
            for pat in MUST_HEADER_PATTERNS:
                if re.search(pat, header_clean, re.IGNORECASE):
                    is_header = True
                    new_default = "must"
                    break
            if not is_header:
                for pat in NICE_HEADER_PATTERNS:
                    if re.search(pat, header_clean, re.IGNORECASE):
                        is_header = True
                        new_default = "nice"
                        break
            if not is_header:
                for pat in STANDARD_HEADER_PATTERNS:
                    if re.search(pat, header_clean, re.IGNORECASE):
                        is_header = True
                        new_default = "standard"
                        break

        if is_header:
            if current_section["lines"] or current_section["header"] != "DEFAULT":
                sections.append(current_section)
            current_section = {
                "header": header_clean,
                "default": new_default,
                "lines": [],
                "has_strong_cue": False
            }
        else:
            current_section["lines"].append(line)
            if any(re.search(pat, line, re.IGNORECASE) for pat in STRONG_CUE_PATTERNS):
                current_section["has_strong_cue"] = True

    sections.append(current_section)
    return sections


CONCEPT_PHRASES = [
    "large language models", "llms", "deep learning", "nlp", "natural language processing",
    "computer vision", "microservices", "rest apis", "rest api", "data pipelines", "data pipeline",
    "distributed systems", "system design", "graphql", "machine learning"
]

def extract_eligibility_constraints(logistics_lines: List[str], jd_text: str = "") -> List[EligibilityConstraint]:
    """
    Extracts structured EligibilityConstraints covering education, graduation year,
    duration, work_mode/on-site, location, availability, and work authorization.
    """
    constraints: List[EligibilityConstraint] = []
    
    # Load education hard default from scoring.yaml
    education_hard_default = False
    scoring_path = Path(__file__).resolve().parent.parent.parent / "config" / "scoring.yaml"
    if scoring_path.exists():
        try:
            with open(scoring_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                education_hard_default = data.get("thresholds", {}).get("education_is_hard_default", False)
        except Exception:
            pass

    # Process all logistics lines from segmenter plus any explicit eligibility lines in text
    all_lines = list(logistics_lines)
    if jd_text:
        for l in jd_text.splitlines():
            l_str = l.strip()
            if l_str and l_str not in all_lines:
                l_lower = l_str.lower()
                if any(k in l_lower for k in [
                    "pursuing a", "degree in", "graduating in", "final-year",
                    "duration:", "internship duration", "apply only if", "available full-time"
                ]):
                    all_lines.append(l_str)

    seen_signatures = set()

    for line in all_lines:
        line_clean = line.strip().lstrip("-•* ").strip()
        line_lower = line_clean.lower()
        if not line_clean:
            continue

        is_explicit_hard = bool(re.search(r'\b(must|only|required|mandatory|strictly|apply only if)\b', line_lower))

        # 1. Education (degree / field)
        if re.search(r'\b(pursuing a|bachelor|master|ph\.?d|degree in|b\.tech|m\.tech|bs in|ms in)\b', line_lower):
            is_hard = True if is_explicit_hard else education_hard_default
            sig = ("education", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="education", value=line_clean, is_hard=is_hard))

        # 2. Graduation Year
        if re.search(r'\b(graduating in|graduation year|class of|batch of|final[\s\-]?year students?)\s*(?:in\s*)?(\d{4})?\b', line_lower) or ("graduating" in line_lower and re.search(r'\b20\d{2}\b', line_lower)):
            sig = ("graduation_year", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="graduation_year", value=line_clean, is_hard=True))

        # 3. Duration
        if re.search(r'\b(duration[:\s]+[^\n;]+|\b\d+[\s\-]months?\s+(?:internship|contract)|\bjanuary[\s\-]+june\s+\d{4}|\bfor the entire duration)\b', line_lower) or line_lower.startswith("duration"):
            sig = ("duration", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="duration", value=line_clean, is_hard=True))

        # 4. Work Mode / On-Site
        mode_match = re.search(r'\b(work from (?:the\s+)?[a-z\s]+office|on[\s\-]?site|in[\s\-]?office|in[\s\-]?person|hybrid)\b', line_lower)
        if mode_match:
            is_hard = is_explicit_hard or ("only" in line_lower)
            sig = ("work_mode", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="work_mode", value=line_clean, is_hard=is_hard))

        # 5. Location
        loc_match = re.search(r'\b(location[:\s]+[^\n;]+|based in|bengaluru|bangalore|remote office|remote or)\b', line_lower)
        if loc_match:
            sig = ("location", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="location", value=line_clean, is_hard=is_explicit_hard))

        # 6. Availability
        avail_match = re.search(r'\b(available full[\s\-]?time|full[\s\-]?time for \d+ months|availability[:\s]+[^\n;]+|apply only if you are available)\b', line_lower)
        if avail_match:
            sig = ("availability", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="availability", value=line_clean, is_hard=True))

        # 7. Work Authorization
        auth_match = re.search(r'\b(authorized to work|eligible to work|visa sponsorship|work authorization)\b', line_lower)
        if auth_match:
            sig = ("work_authorization", line_clean)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                constraints.append(EligibilityConstraint(constraint_type="work_authorization", value=line_clean, is_hard=is_explicit_hard))

    return constraints


def build_deterministic_profile(jd_text: str) -> JDProfile:
    """
    Generates a fallback JDProfile strictly from deterministic regex and heuristic parsing.
    Captures skills and concepts across both Requirements and Responsibilities without silent loss.
    """
    from NLP_Engine.job_parser import extract_job_title, build_job_data
    seg = segment_jd(jd_text)
    seniority = seg.get("role_level", "mid")
    title = extract_job_title(jd_text) or "Software Engineer"
    job_data = build_job_data(jd_text)

    # Infer role_family from title
    t_lower = title.lower()
    if any(k in t_lower for k in ["ml", "machine learning", "ai", "vision", "nlp"]):
        family = "ml"
    elif any(k in t_lower for k in ["data", "analytics"]):
        family = "data"
    elif any(k in t_lower for k in ["front", "ui", "react"]):
        family = "frontend"
    elif any(k in t_lower for k in ["devops", "cloud", "infra", "sre"]):
        family = "devops"
    elif any(k in t_lower for k in ["full", "fullstack"]):
        family = "fullstack"
    elif any(k in t_lower for k in ["back", "backend", "api"]):
        family = "backend"
    else:
        family = "general_swe"

    eligibility = extract_eligibility_constraints(seg.get("logistics_lines", []), jd_text)

    jd_lines = [l.strip() for l in jd_text.splitlines() if l.strip()]
    sections = classify_jd_sections_and_cues(jd_lines)

    # 1. Gather all candidate skills and concepts detected in text
    detected_candidates = []
    # From skill_weights (covers full JD including responsibilities)
    for s in job_data.get("skill_weights", {}).keys():
        s_clean = s.strip()
        if s_clean and s_clean not in detected_candidates:
            detected_candidates.append(s_clean)

    # From concept phrases
    jd_text_lower = jd_text.lower()
    for cp in CONCEPT_PHRASES:
        if re.search(r'\b' + re.escape(cp) + r'\b', jd_text_lower):
            # Check if already covered by single skill (e.g. 'nlp' vs 'natural language processing')
            if cp not in detected_candidates:
                detected_candidates.append(cp)

    stated = []
    alternatives_list = []
    dropped_list = []
    stated_names_set = set()

    for s in detected_candidates:
        s_lower = s.lower().strip()

        # Locate exact source line from JD
        source_line = ""
        for line in jd_lines:
            if re.search(r'\b' + re.escape(s) + r'\b', line, re.IGNORECASE):
                source_line = line
                break

        # Check if skill matches job title on the title line (e.g. 'Machine Learning Engineer' or 'Machine Learning')
        if s_lower == title.lower() or (source_line == jd_lines[0] and s_lower in title.lower()):
            dropped_list.append({
                "name": s,
                "source_line": source_line,
                "reason": "matches role title / header"
            })
            continue

        # Find section context
        sec = next((sec for sec in sections if source_line in sec["lines"]), None)
        sec_header = sec["header"] if sec else "DEFAULT"
        sec_default = sec["default"] if sec else "standard"
        sec_has_strong = sec["has_strong_cue"] if sec else False

        # Line-level cues
        line_lower = source_line.lower()
        line_weak_match = next((cue for cue in WEAK_CUE_PATTERNS if re.search(cue, line_lower)), None)
        line_strong_match = next((cue for cue in STRONG_CUE_PATTERNS if re.search(cue, line_lower)), None)
        line_soft_match = next((cue for cue in SOFT_CUE_PATTERNS if re.search(cue, line_lower)), None)

        # Clause-level cues
        clauses = [c.strip() for c in re.split(r"[,;]|\band\b", source_line) if c.strip()]
        clause = next((c for c in clauses if re.search(r'\b' + re.escape(s) + r'\b', c, re.IGNORECASE)), source_line)
        clause_lower = clause.lower()
        clause_weak_match = next((cue for cue in WEAK_CUE_PATTERNS if re.search(cue, clause_lower)), None)
        clause_strong_match = next((cue for cue in STRONG_CUE_PATTERNS if re.search(cue, clause_lower)), None)
        clause_soft_match = next((cue for cue in SOFT_CUE_PATTERNS if re.search(cue, clause_lower)), None)

        # Check if section is Responsibilities
        is_resp_section = bool(re.search(r'\b(responsibilities|duties|what you(?:\'ll| will) do|role overview)\b', sec_header, re.IGNORECASE))

        if is_resp_section:
            imp = "standard"
            cue_reason = "responsibility"
        elif clause_weak_match:
            imp = "nice"
            cue_reason = f"clause weak cue '{clause_weak_match}' in {sec_header}"
        elif clause_strong_match:
            imp = "must"
            cue_reason = f"clause strong cue '{clause_strong_match}' in {sec_header}"
        elif clause_soft_match:
            if sec_has_strong:
                imp = "standard"
                cue_reason = f"clause soft cue '{clause_soft_match}' (demoted to standard; section has strong cue)"
            else:
                imp = sec_default
                cue_reason = f"clause soft cue '{clause_soft_match}' (retained section default: {sec_default})"
        elif line_weak_match:
            imp = "nice"
            cue_reason = f"line weak cue '{line_weak_match}' in {sec_header}"
        elif line_strong_match:
            imp = "must"
            cue_reason = f"line strong cue '{line_strong_match}' in {sec_header}"
        elif line_soft_match:
            if sec_has_strong:
                imp = "standard"
                cue_reason = f"line soft cue '{line_soft_match}' (demoted to standard; section has strong cue)"
            else:
                imp = sec_default
                cue_reason = f"line soft cue '{line_soft_match}' (retained section default: {sec_default})"
        else:
            imp = sec_default
            cue_reason = f"section default: '{sec_header}' -> {sec_default}"

        # Check for alternative indicators: parentheses e.g. "large language models (LLMs)", "or", "either"
        has_alt_indicator = bool(re.search(r'\b(or|either|any\s+of|e\.g\.)\b|\([A-Za-z0-9\s]+\)', source_line, re.IGNORECASE)) if source_line else False

        merged = False
        if has_alt_indicator:
            for existing in stated:
                if existing.name.lower() == s_lower:
                    continue
                # 1. Parenthetical alias e.g. "large language models (LLMs)" or "LLMs (large language models)"
                paren_alias = (
                    bool(re.search(r'\b' + re.escape(existing.name) + r'\s*\([^)]*' + re.escape(s) + r'[^)]*\)', source_line, re.IGNORECASE)) or
                    bool(re.search(r'\b' + re.escape(s) + r'\s*\([^)]*' + re.escape(existing.name) + r'[^)]*\)', source_line, re.IGNORECASE))
                )
                # 2. Explicit disjunction e.g. "FastAPI or Django", "PyTorch or TensorFlow"
                or_alias = (
                    bool(re.search(r'\b' + re.escape(existing.name) + r'\s+(?:or|either)\s+' + re.escape(s) + r'\b', source_line, re.IGNORECASE)) or
                    bool(re.search(r'\b' + re.escape(s) + r'\s+(?:or|either)\s+' + re.escape(existing.name) + r'\b', source_line, re.IGNORECASE))
                )
                if paren_alias or or_alias:
                    if s not in existing.acceptable_alternatives:
                        existing.acceptable_alternatives.append(s)
                        alt_entry = next((a for a in alternatives_list if a["name"] == existing.name), None)
                        if alt_entry:
                            alt_entry["alternatives"].append(s)
                        else:
                            alternatives_list.append({
                                "name": existing.name,
                                "source_line": source_line,
                                "alternatives": [s]
                            })
                    merged = True
                    break

        if not merged and s_lower not in stated_names_set:
            stated.append(
                CompetencyStated(
                    name=s,
                    category="technical",
                    importance=imp,
                    acceptable_alternatives=[],
                    source="stated",
                    jd_context=source_line[:200].strip(),
                    cue=cue_reason
                )
            )
            stated_names_set.add(s_lower)

    # Calculate exact concrete count matching final list
    concrete_count = len(stated) + len(alternatives_list)
    suff_score, suff_reason = compute_jd_sufficiency(jd_text, concrete_skill_count=concrete_count)

    return JDProfile(
        title=title,
        role_family=family,
        seniority=seniority,
        stated_competencies=stated,
        alternatives=alternatives_list,
        dropped_with_reason=dropped_list,
        eligibility_constraints=eligibility,
        jd_sufficiency_score=suff_score,
        reason=f"Deterministic heuristic profile: {suff_reason} (Stated competencies: {len(stated)}, alternatives: {len(alternatives_list)})"
    )

def build_jd_profile(jd_text: str, orchestrator: Optional[LLMOrchestrator] = None) -> JDProfile:
    """
    Constructs a validated JDProfile using LLM structured extraction with automatic
    caching and anti-hallucination verification. Falls back gracefully to deterministic logic.
    """
    if orchestrator is None:
        orchestrator = LLMOrchestrator()

    if not orchestrator.is_enabled():
        return build_deterministic_profile(jd_text)

    system_prompt = "You are a senior technical hiring architect."
    if PROMPT_PATH.exists():
        try:
            with open(PROMPT_PATH, "r", encoding="utf-8") as f:
                system_prompt = f.read()
        except Exception:
            pass

    try:
        profile, usage = orchestrator.execute_structured(
            prompt=f"Please analyze this Job Description and produce the JDProfile:\n\n{jd_text}",
            system_prompt=system_prompt,
            schema=JDProfile,
            task_name="jd_profile",
            prompt_version="v1.0"
        )
        return verify_anti_hallucination(profile, jd_text)
    except Exception as e:
        print(f"[JDProfile] LLM profile generation failed ({e}), using deterministic fallback.")
        return build_deterministic_profile(jd_text)
