import os
import sys
import glob
import re
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.experience_extractor import (
    calculate_total_experience,
    get_reference_date
)

def format_yyyymm(month_int):
    y = month_int // 12
    m = month_int % 12
    if m == 0:
        y -= 1
        m = 12
    return f"{y:04d}-{m:02d}"

def merge_intervals(intervals):
    if not intervals:
        return []
    valid = sorted([(s, e) for s, e in intervals if s <= e])
    if not valid:
        return []
    merged = []
    curr_s, curr_e = valid[0]
    for nxt_s, nxt_e in valid[1:]:
        if nxt_s <= curr_e:
            curr_e = max(curr_e, nxt_e)
        else:
            merged.append((curr_s, curr_e))
            curr_s, curr_e = nxt_s, nxt_e
    merged.append((curr_s, curr_e))
    return merged

def main():
    ref_env = os.getenv("HIREVISION_REFERENCE_DATE")
    ref_date = get_reference_date()
    now_date = datetime.now()
    
    print("=" * 100)
    print("HIREVISION REFERENCE DATE & RUNTIME ENVIRONMENT")
    print("=" * 100)
    print(f"HIREVISION_REFERENCE_DATE (env):     {ref_env}")
    print(f"Reference Date seen by process:      {ref_date.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Today's date seen by datetime.now(): {now_date.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    print()

    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
    files = sorted(glob.glob(os.path.join(uploads_dir, "*")))
    files = [f for f in files if os.path.isfile(f) and f.lower().endswith((".pdf", ".docx", ".txt"))]

    print(f"Found {len(files)} resume file(s) in uploads/\n")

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
    year_4     = r"(?:19|20)\d{2}"
    separator  = r"(?:–|—|-|\bto(?!\s+date)\b|\btill(?!\s+date)\b)"

    main_pattern = (
        rf"(?:(?P<sm>{month_word}|{month_num})[/\-\.\s]{{1,3}})?"
        rf"(?P<sy>{year_4})"
        rf"\s*{separator}\s*"
        rf"(?:(?:(?P<em>{month_word}|{month_num})[/\-\.\s]{{1,3}})?(?P<ey>{year_4})|(?P<pres>{PRESENT_WORDS}))"
    )
    present_only_pattern = (
        rf"(?:(?P<sm>{month_word}|{month_num})[/\-\.\s]{{1,3}})?"
        rf"(?P<sy>{year_4})\s+(?P<pres>{PRESENT_WORDS})"
    )
    apos_pattern = (
        rf"'(\d{{2}})\s*(?:–|—|-|\bto\b|\btill\b)\s*"
        rf"(?:'(\d{{2}})|({PRESENT_WORDS}))"
    )

    MONTH_MAP = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
        "aug": 8, "august": 8, "sep": 9, "september": 9, "oct": 10, "october": 10,
        "nov": 11, "november": 11, "dec": 12, "december": 12
    }

    def parse_m(m_str, default):
        if not m_str:
            return default
        m_c = m_str.strip().lower()
        if m_c.isdigit():
            v = int(m_c)
            return v if 1 <= v <= 12 else default
        return MONTH_MAP.get(m_c, default)

    current_year = ref_date.year
    current_month = ref_date.month

    for idx, fpath in enumerate(files, start=1):
        fname = os.path.basename(fpath)
        raw_text = extract_text_from_file(fpath)
        calc = calculate_total_experience(raw_text)

        clean_t = (raw_text
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace("\u2212", "-"))

        found_h = []
        for tag, pat in section_headers:
            for m in re.finditer(pat, clean_t, re.IGNORECASE):
                found_h.append((m.start(), tag))
        found_h.sort()

        segs = []
        if not found_h:
            segs.append(("UNKNOWN", clean_t))
        else:
            if found_h[0][0] > 0:
                segs.append(("HEADERLESS", clean_t[:found_h[0][0]]))
            for i, (st, tag) in enumerate(found_h):
                en = found_h[i + 1][0] if i + 1 < len(found_h) else len(clean_t)
                segs.append((tag, clean_t[st:en]))

        date_records = []
        raw_intervals_max = []

        def add_int(sy, sm_raw, ey, em_raw, pres, tag, match_str):
            if not (1950 <= sy <= current_year + 1):
                return
            if not pres and (not ey or not (1950 <= ey <= current_year + 1)):
                return
            has_sm = bool(sm_raw)
            has_em = bool(em_raw) or pres
            sm_earliest = parse_m(sm_raw, 1) if has_sm else 1
            if pres:
                ey_val, em_latest = current_year, current_month
            else:
                ey_val = ey
                em_latest = parse_m(em_raw, current_month if ey_val == current_year else 12) if has_em else (current_month if ey_val == current_year else 12)

            if sy > current_year or (sy == current_year and sm_earliest > current_month):
                return
            if ey_val > current_year or (ey_val == current_year and em_latest > current_month):
                ey_val = current_year
                em_latest = current_month

            s_max = sy * 12 + sm_earliest
            e_max = ey_val * 12 + em_latest
            if s_max <= e_max:
                raw_intervals_max.append((s_max, e_max))
                inc_m = max(1, e_max - s_max + 1)
                date_records.append({
                    "string": match_str,
                    "section": tag,
                    "start": format_yyyymm(s_max),
                    "end": format_yyyymm(e_max),
                    "inclusive_months": inc_m
                })

        for tag, s_text in segs:
            if tag in ("EDU", "CERTS"):
                continue
            for line in s_text.splitlines():
                line_l = line.lower()
                if any(kw in line_l for kw in ["bachelor", "master", "b.tech", "m.tech", "ph.d", "degree", "university", "college", "school", "cgpa", "graduation"]):
                    continue
                for m in re.finditer(main_pattern, line, re.IGNORECASE):
                    try:
                        add_int(int(m.group("sy")), m.group("sm"), None if m.group("pres") else int(m.group("ey")), m.group("em"), bool(m.group("pres")), tag, m.group(0).strip())
                    except Exception:
                        pass
                for m in re.finditer(present_only_pattern, line, re.IGNORECASE):
                    try:
                        add_int(int(m.group("sy")), m.group("sm"), None, None, True, tag, m.group(0).strip())
                    except Exception:
                        pass
                for m in re.finditer(apos_pattern, line, re.IGNORECASE):
                    try:
                        add_int(2000 + int(m.group(1)), None, None if m.group(3) else 2000 + int(m.group(2)), None, bool(m.group(3)), tag, m.group(0).strip())
                    except Exception:
                        pass

        merged_max = merge_intervals(raw_intervals_max)
        merged_months_sum = sum(e - s + 1 for s, e in merged_max)
        merged_intervals_str = ", ".join(f"[{format_yyyymm(s)} to {format_yyyymm(e)}] ({e-s+1} mos)" for s, e in merged_max) if merged_max else "none"

        print(f"[{idx:02d}/{len(files)}] {fname}")
        print(f"  Tenure:               {calc.get('years', 0.0):.1f} years (source={calc.get('source', 'none')})")
        print(f"  Range:                min={calc.get('years_min', 0.0):.1f}, max={calc.get('years_max', 0.0):.1f}")
        print(f"  Year-Only Dates:      {calc.get('year_only_dates', False)}")
        print(f"  Matched Dates ({len(date_records)} found):")
        if date_records:
            for dr in date_records:
                print(f"    - \"{dr['string']}\" | section: {dr['section']} | start: {dr['start']} | end: {dr['end']} | months: {dr['inclusive_months']}")
        else:
            print("    (no date strings matched outside excluded sections)")
        print(f"  Merged Intervals:     {merged_intervals_str}")
        print(f"  Total Merged Months:  {merged_months_sum} mos -> {merged_months_sum/12.0:.2f} yrs -> rounded {calc.get('years', 0.0):.1f} yrs")
        print("-" * 100)

if __name__ == "__main__":
    main()
