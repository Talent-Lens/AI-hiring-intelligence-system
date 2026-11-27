import os
import re
from datetime import datetime
from typing import Optional, List, Dict, Tuple, Any


def get_reference_date() -> datetime:
    """
    Returns the reference date for tenure calculations.
    Defaults to datetime.now(), or uses HIREVISION_REFERENCE_DATE environment
    variable if set (e.g. '2026-11-21' or '2026-11').
    """
    ref_env = os.getenv("HIREVISION_REFERENCE_DATE")
    if ref_env:
        try:
            parts = [int(p) for p in re.split(r'[-/]', ref_env.strip())]
            if len(parts) >= 3:
                return datetime(parts[0], parts[1], parts[2])
            elif len(parts) == 2:
                return datetime(parts[0], parts[1], 1)
            elif len(parts) == 1:
                return datetime(parts[0], 11, 1)
        except Exception:
            pass
    return datetime.now()


# =============================================================================
# TOTAL EXPERIENCE EXTRACTION
# =============================================================================

def calculate_total_experience(text: str) -> dict:
    """
    Extracts total years of professional experience from resume text.

    Returns a dict:
        {"years": float, "total_experience": float, "source": "calculated" | "claimed" | "none", "year_only_dates": bool}

    Source meanings:
        "calculated" — real date ranges found and summed (most reliable)
        "claimed"    — only an explicit "X years experience" statement found
        "none"       — no dated work experience found; returns 0.0
    """

    current_date  = get_reference_date()
    current_year  = current_date.year
    current_month = current_date.month

    # ── Normalise dash variants ───────────────────────────────────────────────
    text = (text
            .replace("\u2013", "-")   # en-dash
            .replace("\u2014", "-")   # em-dash
            .replace("\u2212", "-"))  # minus sign

    # =========================================================================
    # 1. SECTION IDENTIFICATION — skip EDUCATION to avoid degree years
    # =========================================================================
    section_headers = [
        ("EXPERIENCE", r"(?m)^[\s•\-\d\.]*(?:WORK EXPERIENCE|PROFESSIONAL EXPERIENCE|EMPLOYMENT HISTORY|WORK HISTORY|EXPERIENCE)\b"),
        ("TRAINING",   r"(?m)^[\s•\-\d\.]*(?:TRAINING|TRAINEESHIP|APPRENTICESHIP)\b"),
        ("INTERNSHIP", r"(?m)^[\s•\-\d\.]*(?:INTERNSHIPS?|TRAINEE)\b"),
        ("EDU",        r"(?m)^[\s•\-\d\.]*(?:EDUCATION|ACADEMIC BACKGROUND|SCHOLASTIC|ACADEMIC QUALIFICATIONS)\b"),
        ("PROJECTS",   r"(?m)^[\s•\-\d\.]*(?:PROJECTS|PERSONAL PROJECTS|ACADEMIC PROJECTS)\b"),
        ("SKILLS",     r"(?m)^[\s•\-\d\.]*(?:SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES)\b"),
        ("SUMMARY",    r"(?m)^[\s•\-\d\.]*(?:SUMMARY|OBJECTIVE|PROFILE|ABOUT ME|CAREER OBJECTIVE)\b"),
        ("CERTS",      r"(?m)^[\s•\-\d\.]*(?:CERTIFICATIONS?|CERTIFICATES?|COURSES?|LICENSES?)\b"),
    ]

    found_headers = []
    for tag, pattern in section_headers:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            found_headers.append((m.start(), tag))
    found_headers.sort()

    segments = []
    if not found_headers:
        segments.append(("UNKNOWN", text))
    else:
        if found_headers[0][0] > 0:
            segments.append(("HEADERLESS", text[:found_headers[0][0]]))
        for i, (start_idx, tag) in enumerate(found_headers):
            end_idx = found_headers[i + 1][0] if i + 1 < len(found_headers) else len(text)
            segments.append((tag, text[start_idx:end_idx]))

    # =========================================================================
    # 2. DATE RANGE PATTERNS
    # =========================================================================

    # Building blocks
    PRESENT_WORDS = (
        r"(?:present|current|now|today"
        r"|till\s+date|to\s+date"
        r"|till\s+now|ongoing|continue[sd]?)"
    )

    month_word = (
        r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?"
        r"|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?"
        r"|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    )
    month_num  = r"(?:0?[1-9]|1[0-2])"
    year_4     = r"(?:19|20)\d{2}"       # strict — avoids matching random numbers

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

    def parse_month(m_str: str, default: int) -> int:
        if not m_str:
            return default
        m_clean = m_str.strip().lower()
        if m_clean.isdigit():
            val = int(m_clean)
            return val if 1 <= val <= 12 else default
        return MONTH_MAP.get(m_clean, default)

    # Separator: –, —, -, "to" (only when not "to date"), "till" (only when not "till date")
    separator = r"(?:–|—|-|\bto(?!\s+date)\b|\btill(?!\s+date)\b)"

    # Optional day of month prefixes and suffixes (e.g., "1 June 2026", "15 Jun 2025", "3 March 2026", "June 1, 2026")
    day_prefix = r"(?:(?:\b(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?[\s\-\./]+))"
    day_suffix = r"(?:(?:[\s\-\./,]+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?))"

    # Pattern A — captures: (sm, sy, em, ey, present_flag)
    main_pattern = (
        rf"(?:{day_prefix}?(?P<sm>{month_word}|{month_num}){day_suffix}?[/\-\.\s]{{1,3}})?"
        rf"(?P<sy>{year_4})"
        rf"\s*{separator}\s*"
        rf"(?:(?:{day_prefix}?(?P<em>{month_word}|{month_num}){day_suffix}?[/\-\.\s]{{1,3}})?(?P<ey>{year_4})|(?P<pres>{PRESENT_WORDS}))"
    )

    # Pattern B — "YEAR till/to date" with no dash separator (common in Indian CVs)
    present_only_pattern = (
        rf"(?:{day_prefix}?(?P<sm>{month_word}|{month_num}){day_suffix}?[/\-\.\s]{{1,3}})?"
        rf"(?P<sy>{year_4})\s+(?P<pres>{PRESENT_WORDS})"
    )

    # Pattern C — apostrophe-prefixed 2-digit years: '12 to '16
    apos_pattern = (
        rf"'(\d{{2}})\s*(?:–|—|-|\bto\b|\btill\b)\s*"
        rf"(?:'(\d{{2}})|({PRESENT_WORDS}))"
    )

    # =========================================================================
    # 3. EXTRACT DATE RANGES
    # =========================================================================
    ranges_max = []
    ranges_min = []
    ft_ranges_max = []
    intern_ranges_max = []
    matched_date_strings = []
    matched_date_details = []
    year_only_dates = False

    def add_range(sy: int, sm_raw: Optional[str], ey: Optional[int], em_raw: Optional[str], pres: bool, section_tag: str = "EXPERIENCE", line_text: str = ""):
        nonlocal year_only_dates
        if not (1950 <= sy <= current_year + 1):
            return
        if not pres and (not ey or not (1950 <= ey <= current_year + 1)):
            return

        has_sm = bool(sm_raw)
        has_em = bool(em_raw) or pres

        if not has_sm:
            year_only_dates = True
        if not has_em:
            year_only_dates = True

        sm_earliest = parse_month(sm_raw, default=1) if has_sm else 1
        sm_latest = parse_month(sm_raw, default=12) if has_sm else 12

        if pres:
            ey_val = current_year
            em_earliest = current_month
            em_latest = current_month
        else:
            ey_val = ey
            if has_em:
                em_val = parse_month(em_raw, default=current_month if ey_val == current_year else 12)
                em_earliest = em_val
                em_latest = em_val
            else:
                em_earliest = 1
                em_latest = current_month if ey_val == current_year else 12

        # Sanity checks against current clock
        if sy > current_year or (sy == current_year and sm_earliest > current_month):
            return
        if ey_val > current_year or (ey_val == current_year and em_latest > current_month):
            ey_val = current_year
            em_latest = current_month
            em_earliest = min(em_earliest, current_month)

        s_max = sy * 12 + sm_earliest
        e_max = ey_val * 12 + em_latest
        if s_max <= e_max:
            ranges_max.append((s_max, e_max))
            is_intern_entry = (section_tag in ("INTERNSHIP", "TRAINING")) or bool(re.search(r"\b(?:intern|internship|trainee|apprentice)\b", line_text, re.IGNORECASE))
            if is_intern_entry:
                intern_ranges_max.append((s_max, e_max))
            else:
                ft_ranges_max.append((s_max, e_max))

        s_min = sy * 12 + sm_latest
        e_min = ey_val * 12 + em_earliest
        if s_min <= e_min:
            ranges_min.append((s_min, e_min))
        else:
            min_dur = max(1, e_min - s_min + 1)
            ranges_min.append((s_min, s_min + min_dur - 1))

    for tag, seg_text in segments:
        # Always skip education section — degree years cause false positives
        if tag in ("EDU", "CERTS", "EDUCATION", "CERTIFICATIONS"):
            continue

        # Also ignore lines mentioning explicit degree / education keywords
        for line in seg_text.splitlines():
            line_l = line.lower()
            if any(edu_kw in line_l for edu_kw in [
                "bachelor", "master", "b.tech", "m.tech", "ph.d", "degree",
                "university", "college", "school", "cgpa", "graduation"
            ]):
                continue

            # Pattern A — main range with separator
            for m in re.finditer(main_pattern, line, re.IGNORECASE):
                try:
                    sy = int(m.group("sy"))
                    sm_raw = m.group("sm")
                    is_pres = bool(m.group("pres"))
                    ey = None if is_pres else int(m.group("ey"))
                    em_raw = m.group("em")
                    add_range(sy, sm_raw, ey, em_raw, is_pres, section_tag=tag, line_text=line)
                    matched_date_strings.append(m.group(0).strip())
                    matched_date_details.append({"date": m.group(0).strip(), "section": tag, "line": line.strip()})
                except Exception:
                    continue

            # Pattern B — "YEAR till/to date" (no dash)
            for m in re.finditer(present_only_pattern, line, re.IGNORECASE):
                try:
                    sy = int(m.group("sy"))
                    sm_raw = m.group("sm")
                    add_range(sy, sm_raw, None, None, True, section_tag=tag, line_text=line)
                    matched_date_strings.append(m.group(0).strip())
                    matched_date_details.append({"date": m.group(0).strip(), "section": tag, "line": line.strip()})
                except Exception:
                    continue

            # Pattern C — apostrophe years '12 to '16
            for m in re.finditer(apos_pattern, line, re.IGNORECASE):
                try:
                    sy = 2000 + int(m.group(1))
                    is_pres = bool(m.group(3))
                    ey = None if is_pres else 2000 + int(m.group(2))
                    add_range(sy, None, ey, None, is_pres, section_tag=tag, line_text=line)
                    matched_date_strings.append(m.group(0).strip())
                    matched_date_details.append({"date": m.group(0).strip(), "section": tag, "line": line.strip()})
                except Exception:
                    continue

    # =========================================================================
    # 4. EXPLICIT "X YEARS EXPERIENCE" FALLBACK
    # =========================================================================
    explicit_val = 0.0
    explicit_match = re.search(
        r"(\d+(?:\.\d+)?)\+?\s*years?\s*(?:of\s*)?(?:relevant\s*|professional\s*)?experience",
        text,
        re.IGNORECASE,
    )
    if explicit_match:
        try:
            explicit_val = float(explicit_match.group(1))
        except Exception:
            pass

    # =========================================================================
    # 5. IF NO DATE RANGES FOUND — use explicit claim or none fallback (0.0)
    # =========================================================================
    if not ranges_max:
        if explicit_val > 0:
            exp_r = round(explicit_val, 1)
            return {
                "years": exp_r,
                "total_experience": exp_r,
                "years_min": exp_r,
                "years_max": exp_r,
                "tenure_range_years": [exp_r, exp_r],
                "source": "claimed",
                "year_only_dates": False
            }
        return {
            "years": 0.0,
            "total_experience": 0.0,
            "years_min": 0.0,
            "years_max": 0.0,
            "tenure_range_years": [0.0, 0.0],
            "source": "none",
            "year_only_dates": False
        }

    # =========================================================================
    # 6. MERGE OVERLAPPING RANGES & COMPUTE MIN, MAX, MIDPOINT
    # =========================================================================
    def merge_and_sum_months(intervals):
        if not intervals:
            return 0
        valid = [(s, e) for s, e in intervals if s <= e]
        if not valid:
            return len(intervals)
        valid.sort()
        total = 0
        curr_s, curr_e = valid[0]
        for next_s, next_e in valid[1:]:
            if next_s <= curr_e:
                curr_e = max(curr_e, next_e)
            else:
                total += (curr_e - curr_s + 1)
                curr_s, curr_e = next_s, next_e
        total += (curr_e - curr_s + 1)
        return total

    total_max_months = merge_and_sum_months(ranges_max)
    total_min_months = merge_and_sum_months(ranges_min)
    full_time_months = merge_and_sum_months(ft_ranges_max)
    internship_months = merge_and_sum_months(intern_ranges_max)

    years_max = round(total_max_months / 12.0, 1)
    years_min = round(total_min_months / 12.0, 1)
    full_time_years = round(full_time_months / 12.0, 1)
    internship_years = round(internship_months / 12.0, 1)

    if year_only_dates:
        final_years = round((years_min + years_max) / 2.0, 1)
    else:
        final_years = years_max
        years_min = final_years
        years_max = final_years

    tenure_range = [years_min, years_max]

    # Detect if all dated experience came strictly from internship/training sections or intern titles
    matched_sections = set(d.get("section") for d in matched_date_details if isinstance(d, dict))
    has_fulltime_exp = (full_time_months > 0) and any(s in ("EXPERIENCE", "EMPLOYMENT HISTORY", "WORK HISTORY") for s in matched_sections)
    is_internship_only = bool(intern_ranges_max and full_time_months == 0)

    if final_years > 0:
        return {
            "years": final_years,
            "total_experience": final_years,
            "full_time_years": full_time_years,
            "internship_years": internship_years,
            "years_min": years_min,
            "years_max": years_max,
            "tenure_range_years": tenure_range,
            "source": "calculated",
            "year_only_dates": year_only_dates,
            "is_internship_only": is_internship_only,
            "date_strings": matched_date_strings,
            "date_details": matched_date_details
        }

    if explicit_val > 0:
        exp_r = round(explicit_val, 1)
        return {
            "years": exp_r,
            "total_experience": exp_r,
            "years_min": exp_r,
            "years_max": exp_r,
            "tenure_range_years": [exp_r, exp_r],
            "source": "claimed",
            "year_only_dates": False,
            "is_internship_only": False,
            "date_strings": [explicit_match.group(0).strip()] if explicit_match else [],
            "date_details": [{"date": explicit_match.group(0).strip(), "section": "CLAIMED"}] if explicit_match else []
        }
    return {
        "years": 0.0,
        "total_experience": 0.0,
        "years_min": 0.0,
        "years_max": 0.0,
        "tenure_range_years": [0.0, 0.0],
        "source": "none",
        "year_only_dates": False,
        "is_internship_only": False,
        "date_strings": [],
        "date_details": []
    }

    return {
        "years": 0.0,
        "total_experience": 0.0,
        "years_min": 0.0,
        "years_max": 0.0,
        "tenure_range_years": [0.0, 0.0],
        "source": "none",
        "year_only_dates": False
    }


# =============================================================================
# SECTION EXTRACTION (used by resume_parser.py)
# =============================================================================

def split_resume_into_sections(text: str) -> dict:
    """
    Splits resume text into logical sections based on common section headers.
    Returns a dict mapping section tag → text content.
    """
    headers = [
        ("EXPERIENCE",     r"(?m)^[\s•\-\d\.]*(?:WORK EXPERIENCE|EXPERIENCE|PROFESSIONAL EXPERIENCE|EMPLOYMENT HISTORY|WORK HISTORY|CAREER HISTORY|TRAINING|TRAINEESHIP|APPRENTICESHIP)\b"),
        ("PROJECTS",       r"(?m)^[\s•\-\d\.]*(?:PROJECTS|PERSONAL PROJECTS|ACADEMIC PROJECTS|RELEVANT PROJECTS|KEY PROJECTS)\b"),
        ("INTERNSHIP",     r"(?m)^[\s•\-\d\.]*(?:INTERNSHIP|INTERNSHIPS|TRAINEE|VOLUNTEER|VOLUNTEERING)\b"),
        ("RESEARCH",       r"(?m)^[\s•\-\d\.]*(?:RESEARCH|PUBLICATIONS|ACHIEVEMENTS|AWARDS|HONORS|HONOURS|ACCOMPLISHMENTS)\b"),
        ("SKILLS",         r"(?m)^[\s•\-\d\.]*(?:SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES|KEY COMPETENCIES|PROFICIENCIES|AREAS OF EXPERTISE)\b"),
        ("EDU",            r"(?m)^[\s•\-\d\.]*(?:EDUCATION|ACADEMIC BACKGROUND|SCHOLASTIC|ACADEMIC QUALIFICATIONS)\b"),
        ("CERTIFICATIONS", r"(?m)^[\s•\-\d\.]*(?:CERTIFICATIONS?|CERTIFICATES?|COURSES?|LICENSES?|QUALIFICATIONS?)\b"),
        ("SUMMARY",        r"(?m)^[\s•\-\d\.]*(?:SUMMARY|OBJECTIVE|PROFILE|ABOUT ME|CAREER OBJECTIVE|PROFESSIONAL SUMMARY|PERSONAL STATEMENT)\b"),
        ("KEYWORDS",       r"(?m)^[\s•\-\d\.]*(?:KEYWORDS|TOOLS|TECHNOLOGIES|TECH STACK)\b"),
    ]

    found_headers = []
    for tag, pattern in headers:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            found_headers.append((m.start(), tag))
    found_headers.sort()

    sections = {}

    if not found_headers:
        sections["UNKNOWN"] = text
        return sections

    if found_headers[0][0] > 0:
        sections["HEADER"] = text[:found_headers[0][0]]

    for i, (start_idx, tag) in enumerate(found_headers):
        end_idx = found_headers[i + 1][0] if i + 1 < len(found_headers) else len(text)
        content = text[start_idx:end_idx].strip()
        if tag in sections:
            sections[tag] += "\n" + content
        else:
            sections[tag] = content

    # Maintain dual alias for EDU / EDUCATION
    if "EDU" in sections and "EDUCATION" not in sections:
        sections["EDUCATION"] = sections["EDU"]
    elif "EDUCATION" in sections and "EDU" not in sections:
        sections["EDU"] = sections["EDUCATION"]

    return sections

    return sections


# =============================================================================
# REQUIRED EXPERIENCE (used by job_parser.py and matcher.py)
# =============================================================================

def extract_required_experience(job_text: str) -> dict:
    """
    Pulls the minimum years of experience required from a job description.

    Returns a dict:
        {"years": int, "source": "stated" | "default"}

    "stated" — the JD explicitly mentions a years-of-experience requirement.
    "default" — nothing was found; falls back to 3 (safe mid-level assumption)
    """
    word_to_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
    }
    
    # Regex matching digit or word number, and allowing descriptive terms like "software engineering" between years and experience
    match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\+?\s*(?:to\s*\d+)?\s*years?\s*(?:of\s*)?(?:\s*[a-zA-Z\s\-]{0,25})?\s*experience",
        job_text,
        re.IGNORECASE
    )
    if match:
        val = match.group(1).lower()
        years = int(val) if val.isdigit() else word_to_num.get(val, 3)
        return {"years": years, "source": "stated"}
        
    return {"years": 3, "source": "default"}


def extract_experience_roles(text: str, required_skills: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Extracts structured role entries (title, company, dates, is_internship, relevance)
    from Experience / Internship sections without fabricating missing dates.
    """
    sections = split_resume_into_sections(text)
    roles: List[Dict[str, Any]] = []
    req_lower = [s.lower().strip() for s in (required_skills or []) if s and s.strip()]

    date_re = re.compile(
        r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{4})"
        r"\s*(?:-|–|—|\bto\b|\btill\b)\s*"
        r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}|\d{4}|present|current|now|today)",
        re.IGNORECASE,
    )

    for tag in ("EXPERIENCE", "INTERNSHIP"):
        sec_text = sections.get(tag, "")
        if not sec_text:
            continue
        lines = [ln.strip() for ln in sec_text.splitlines() if ln.strip()]
        for idx, line in enumerate(lines):
            m = date_re.search(line)
            if not m:
                continue
            dates_str = m.group(0).strip()
            header_part = (line[:m.start()] + " " + line[m.end():]).strip(" |-–—,")
            if not header_part and idx > 0:
                header_part = lines[idx - 1]

            title = header_part
            company = ""
            for sep in (" at ", " @ ", " | ", " - ", " — ", ", "):
                if sep in header_part:
                    parts = [p.strip() for p in header_part.split(sep, 1)]
                    title, company = parts[0], parts[1]
                    break

            is_intern = (tag == "INTERNSHIP") or bool(re.search(r"\b(?:intern|internship|trainee|apprentice)\b", f"{title} {line}", re.IGNORECASE))

            # Collect following bullets until next dated line for JD relevance check
            bullet_lines = []
            for next_ln in lines[idx + 1:]:
                if date_re.search(next_ln):
                    break
                bullet_lines.append(next_ln)
            role_ctx = (header_part + " " + " ".join(bullet_lines)).lower()

            if req_lower:
                hits = sum(1 for sk in req_lower if sk in role_ctx)
                relevance = round(min(1.0, hits / max(min(len(req_lower), 5), 1)), 2)
            else:
                relevance = None

            roles.append({
                "title": title or "Unknown Role",
                "company": company or "Unknown",
                "dates": dates_str,
                "is_internship": is_intern,
                "section": tag,
                "relevance_score": relevance,
            })

    return roles