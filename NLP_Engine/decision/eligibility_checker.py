# NLP_Engine/decision/eligibility_checker.py
import re
from typing import List, Dict, Any, Optional, Tuple
from .schemas import EligibilityItem, EligibilityResult, ResumeFacts
from .scorer import load_scoring_config

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def parse_date_window(text: str) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Extracts ((start_year, start_month), (end_year, end_month)) from text."""
    # Pattern e.g. "January - June 2027" or "Jan 2027 - Jun 2027"
    pat = re.compile(
        r'\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b'
        r'(?:\s+(\d{4}))?\s*(?:-|to|–|—)\s*'
        r'\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b'
        r'\s*(\d{4})\b',
        re.IGNORECASE
    )
    m = pat.search(text)
    if m:
        m1, y1, m2, y2 = m.groups()
        end_year = int(y2)
        start_year = int(y1) if y1 else end_year
        return ((start_year, MONTH_MAP[m1.lower()]), (end_year, MONTH_MAP[m2.lower()]))
    return None


def windows_overlap(w1: Tuple[Tuple[int, int], Tuple[int, int]], w2: Tuple[Tuple[int, int], Tuple[int, int]]) -> bool:
    """Checks whether two ((year, month), (year, month)) windows overlap."""
    start1 = w1[0][0] * 12 + w1[0][1]
    end1 = w1[1][0] * 12 + w1[1][1]
    start2 = w2[0][0] * 12 + w2[0][1]
    end2 = w2[1][0] * 12 + w2[1][1]
    return not (end1 < start2 or end2 < start1)


def check_eligibility(
    jd_constraints: List[Any],
    resume_facts: Any,
    config: Optional[dict] = None
) -> EligibilityResult:
    cfg = config or load_scoring_config()
    location_aliases = cfg.get("location_aliases", {})

    # Extract resume facts
    stated_avail = getattr(resume_facts, "stated_availability", None) if hasattr(resume_facts, "stated_availability") else (resume_facts.get("stated_availability") if isinstance(resume_facts, dict) else None)
    stated_loc = getattr(resume_facts, "stated_location", None) if hasattr(resume_facts, "stated_location") else (resume_facts.get("stated_location") if isinstance(resume_facts, dict) else None)
    raw_text = getattr(resume_facts, "raw_text", "") if hasattr(resume_facts, "raw_text") else (resume_facts.get("raw_text", "") if isinstance(resume_facts, dict) else "")

    combined_resume_text = f"{stated_avail or ''} {stated_loc or ''} {raw_text}".strip()

    # 1. Group constraints by source line
    grouped_by_line: Dict[str, Dict[str, Any]] = {}
    for c in jd_constraints:
        val = getattr(c, "value", c.get("value", "") if isinstance(c, dict) else "")
        ctype = getattr(c, "constraint_type", c.get("constraint_type", "other") if isinstance(c, dict) else "other")
        is_hard = bool(getattr(c, "is_hard", c.get("is_hard", False) if isinstance(c, dict) else False))

        if val not in grouped_by_line:
            grouped_by_line[val] = {
                "source_line": val,
                "types": set(),
                "is_hard": False
            }
        grouped_by_line[val]["types"].add(ctype)
        if is_hard:
            grouped_by_line[val]["is_hard"] = True

    items: List[EligibilityItem] = []
    hard_fails: List[EligibilityItem] = []
    soft_fails: List[EligibilityItem] = []
    unknowns: List[EligibilityItem] = []

    for line_val, grp in grouped_by_line.items():
        types_list = sorted(list(grp["types"]))
        line_lower = line_val.lower()
        has_explicit_cue = bool(re.search(r'\b(must|only|required|mandatory|strictly|apply only if)\b', line_lower))
        is_hard = grp["is_hard"] and has_explicit_cue

        status: str = "unknown"
        quote: str = ""
        reasoning: str = ""

        # A constraint is evaluated per type category:
        # Category A: Location & Work Mode
        if "location" in grp["types"] or "work_mode" in grp["types"]:
            target_city = None
            for city_key, aliases in location_aliases.items():
                if any(alias in line_lower for alias in aliases):
                    target_city = city_key
                    break

            is_onsite_req = bool(re.search(r'\b(on[\s\-]?site|in[\s\-]?office|work from (?:the\s+)?[a-z\s]+office)\b', line_lower))
            is_remote_allowed = bool(re.search(r'\b(remote|remote or|hybrid)\b', line_lower))

            cand_loc = stated_loc or ""
            if not cand_loc and raw_text:
                # Regex fallback on resume header lines for location
                loc_match = re.search(r'(?i)\b(?:location|based in|address)?[:\s]*([A-Za-z\s]+(?:,\s*[A-Za-z\s]+)?)\b(?:\s*\||\n|$)', raw_text[:500])
                if loc_match:
                    cand_loc = loc_match.group(1).strip()

            if cand_loc:
                cand_loc_lower = cand_loc.lower()
                cand_matched_alias = False
                if target_city:
                    target_aliases = location_aliases.get(target_city, [target_city])
                    if any(alias in cand_loc_lower for alias in target_aliases):
                        cand_matched_alias = True

                if cand_matched_alias or (target_city and target_city in cand_loc_lower):
                    status = "pass"
                    quote = f"Stated location: {cand_loc}"
                    reasoning = f"Matches requirement ({target_city or line_val})"
                elif not is_remote_allowed and (is_onsite_req or is_hard):
                    status = "fail"
                    quote = f"Stated location: {cand_loc}"
                    reasoning = f"Stated location '{cand_loc}' conflicts with mandatory location ({target_city or line_val})"
                elif is_remote_allowed:
                    status = "pass"
                    quote = f"Stated location: {cand_loc}"
                    reasoning = f"Remote/hybrid work permitted"
                else:
                    status = "unknown"
                    quote = f"Stated location: {cand_loc}"
                    reasoning = f"Location differs; confirm relocation or remote willingness"
            else:
                status = "unknown"
                quote = ""
                reasoning = "Location not stated in resume; confirm with candidate"

        # Category B: Availability & Duration Window
        elif "availability" in grp["types"] or "duration" in grp["types"]:
            jd_window = parse_date_window(line_val)
            cand_window = parse_date_window(stated_avail or "")
            if not cand_window and raw_text:
                cand_window = parse_date_window(raw_text[:800])

            is_fulltime_req = "full-time" in line_lower or "full time" in line_lower
            cand_fulltime = bool(re.search(r'\bfull[\s\-]?time\b', combined_resume_text, re.I))

            if cand_window and jd_window:
                if windows_overlap(jd_window, cand_window):
                    status = "pass"
                    quote = f"Stated window: {stated_avail or 'Found in text'}"
                    reasoning = "Availability window overlaps required duration"
                else:
                    status = "fail"
                    quote = f"Stated window: {stated_avail or 'Found in text'}"
                    reasoning = "Availability window does not overlap required internship duration"
            elif re.search(r'\b(available|can join|immediate|full[\s\-]?time)\b', combined_resume_text, re.I):
                status = "pass"
                quote = stated_avail or "Available full-time noted in resume"
                reasoning = "Candidate affirms availability for the required engagement"
            else:
                status = "unknown"
                quote = ""
                reasoning = "Specific availability window not stated in resume; confirm with candidate"

        # Category C: Graduation Year / Batch
        elif "graduation_year" in grp["types"]:
            year_match = re.search(r'\b20\d{2}\b', line_val)
            req_year = year_match.group(0) if year_match else None

            cand_years = re.findall(r'\b20\d{2}\b', combined_resume_text)
            if req_year and cand_years:
                if req_year in cand_years:
                    status = "pass"
                    quote = f"Graduation year {req_year} found in education context"
                    reasoning = f"Matches requested batch ({req_year})"
                elif is_hard:
                    # Explicit contradiction: candidate education lists graduation year differing
                    max_cand_year = max(int(y) for y in cand_years)
                    if abs(max_cand_year - int(req_year)) >= 2:
                        status = "fail"
                        quote = f"Latest year in resume: {max_cand_year}"
                        reasoning = f"Graduation timeline ({max_cand_year}) contradicts requested year ({req_year})"
                    else:
                        status = "unknown"
                        quote = f"Latest year in resume: {max_cand_year}"
                        reasoning = f"Graduation year {max_cand_year} vs requested {req_year}; confirm enrollment"
                else:
                    status = "unknown"
                    quote = ""
                    reasoning = f"Graduation year not explicitly affirmed as {req_year}; confirm with candidate"
            else:
                status = "unknown"
                quote = ""
                reasoning = "Graduation year not explicitly stated; confirm with candidate"

        # Category D: Education / Degree Field
        elif "education" in grp["types"]:
            has_cs_degree = bool(re.search(r'\b(computer science|engineering|information technology|b\.?tech|b\.?s\.?|m\.?tech|m\.?s\.?)\b', combined_resume_text, re.I))
            if has_cs_degree:
                status = "pass"
                quote = "Relevant degree/coursework identified in resume"
                reasoning = "Meets degree/field expectations"
            elif is_hard:
                status = "fail"
                quote = ""
                reasoning = "Mandatory degree requirement not evidenced"
            else:
                status = "fail"
                quote = ""
                reasoning = "Education degree not evidenced (soft requirement)"

        else:
            status = "unknown"
            quote = ""
            reasoning = "Constraint specifics unverified; confirm with candidate"

        item = EligibilityItem(
            source_line=line_val,
            constraint_types=types_list,
            is_hard=is_hard,
            status=status,
            supporting_quote=quote,
            reasoning=reasoning
        )
        items.append(item)

        if status == "fail":
            if is_hard:
                hard_fails.append(item)
            else:
                soft_fails.append(item)
        elif status == "unknown":
            unknowns.append(item)

    passed = len(hard_fails) == 0

    return EligibilityResult(
        passed=passed,
        hard_fails=hard_fails,
        soft_fails=soft_fails,
        unknowns=unknowns,
        items=items
    )


def evaluate_single_constraint(
    constraint: Any,
    resume_facts: Any,
    source_line: Optional[str] = None,
    config: Optional[dict] = None
) -> EligibilityItem:
    """Evaluates a single constraint against resume facts and returns an EligibilityItem."""
    if source_line:
        class ConstraintWrapper:
            def __init__(self, c, s_line):
                self.constraint_type = getattr(c, "constraint_type", "other")
                self.value = s_line
                self.is_hard = getattr(c, "is_hard", False)
        c_obj = ConstraintWrapper(constraint, source_line)
    else:
        c_obj = constraint

    res = check_eligibility([c_obj], resume_facts, config)
    if res.items:
        return res.items[0]
    return EligibilityItem(
        source_line=source_line or getattr(constraint, "value", ""),
        constraint_types=[getattr(constraint, "constraint_type", "other")],
        is_hard=getattr(constraint, "is_hard", False),
        status="unknown",
        supporting_quote="",
        reasoning="No evaluation could be performed"
    )
