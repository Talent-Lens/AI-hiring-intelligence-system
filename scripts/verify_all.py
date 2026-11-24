#!/usr/bin/env python3
"""
scripts/verify_all.py
Single self-contained verification runner.
Runs verification sections A through H, logs raw outputs to console
and verification/run_<YYYYmmdd_HHMMSS>.txt, automatically masks sensitive
fields (<EMAIL>, <PHONE>, <URL>), wraps long resume lines, and appends
SHA-256 integrity and Git HEAD metadata at the end.
"""

import os
import sys
import glob
import json
import re
import shutil
import tempfile
import inspect
import hashlib
import traceback
import subprocess
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# -----------------------------------------------------------------------------
# AUTOMATIC MASKING & OUTPUT WRITER
# -----------------------------------------------------------------------------

EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
URL_RE = re.compile(
    r'(?:https?://[^\s<>"\'\)]*|(?:\bwww\.)[^\s<>"\'\)]*|\b)[^\s<>"\'\)]*(?:github\.com|linkedin\.com)[^\s<>"\'\)]*',
    re.IGNORECASE
)
PHONE_PATTERN = re.compile(
    r'(?<!\w)(?:\+\d[\d\s\-\(\)\.]{6,}\d|\d{10,})(?!\w)'
)


def mask_text(text: str) -> str:
    if not text:
        return text

    # 1. Mask URLs with github.com or linkedin.com
    text = URL_RE.sub("<URL>", text)

    # 2. Mask Email addresses
    text = EMAIL_RE.sub("<EMAIL>", text)

    # 3. Mask phone numbers: '+' prefix or 10+ contiguous digits not part of date/time
    def phone_repl(m):
        raw = m.group(0)
        # Skip date/time tokens: YYYYMMDD_HHMMSS or timestamps
        if re.search(r'(?:19|20)\d{6}_\d{6}', raw):
            return raw
        # Skip dates like 2026-11-22 or 2026/11/22
        if re.search(r'(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])', raw):
            return raw
        # Skip date ranges like 2019-2023
        if re.search(r'(?:19|20)\d{2}\s*[-–—/]\s*(?:19|20)\d{2}', raw):
            return raw
        digits = re.sub(r'\D', '', raw)
        if raw.startswith('+') and len(digits) >= 7:
            return "<PHONE>"
        if len(digits) >= 10:
            return "<PHONE>"
        return raw

    text = PHONE_PATTERN.sub(phone_repl, text)
    return text


def wrap_resume_text(text: str, max_width: int = 80) -> str:
    """Ensures no line of resume text exceeds 80 characters."""
    if not text:
        return ""
    lines = []
    for line in text.splitlines():
        if len(line) <= max_width:
            lines.append(line)
        else:
            lines.extend(textwrap.wrap(line, width=max_width, break_long_words=True))
    return "\n".join(lines)


class DualLogger:
    """Writes masked output simultaneously to a report file and to stdout."""
    def __init__(self, filepath: str):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.file = open(filepath, "w", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, s: str):
        masked = mask_text(s)
        self.file.write(masked)
        self.file.flush()
        try:
            self.stdout.write(masked)
            self.stdout.flush()
        except Exception:
            pass

    def print(self, *args, **kwargs):
        sep = kwargs.get("sep", " ")
        end = kwargs.get("end", "\n")
        msg = sep.join(str(a) for a in args) + end
        self.write(msg)

    def get_content_bytes_so_far(self) -> bytes:
        self.file.flush()
        with open(self.filepath, "rb") as f:
            return f.read()

    def close(self):
        self.file.close()


def run_shell(cmd_args: List[str], log: DualLogger, cwd: Optional[str] = None) -> str:
    cmd_str = " ".join(cmd_args)
    log.print(f">>> {cmd_str}")
    try:
        res = subprocess.run(
            cmd_args,
            cwd=cwd or str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False
        )
        if res.stdout:
            log.write(res.stdout)
        if res.stderr:
            log.write(res.stderr)
        return res.stdout
    except Exception as e:
        log.print(f"Command execution failed: {e}")
        log.print(traceback.format_exc())
        return ""


# -----------------------------------------------------------------------------
# SECTION A: ENVIRONMENT
# -----------------------------------------------------------------------------

def run_section_a(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION A. ENVIRONMENT")
    log.print("=" * 80)

    # 1. Today's date as seen by Python
    log.print(">>> datetime.now() [Python datetime]")
    now = datetime.now()
    log.print(f"datetime.now(): {now.strftime('%Y-%m-%d %H:%M:%S')}")
    log.print(f"date.today():   {now.strftime('%Y-%m-%d')}")
    log.print()

    # 2. HIREVISION_REFERENCE_DATE (env and any default in code)
    log.print(">>> os.getenv('HIREVISION_REFERENCE_DATE') & NLP_Engine.experience_extractor.get_reference_date()")
    try:
        from NLP_Engine.experience_extractor import get_reference_date
        env_ref = os.getenv("HIREVISION_REFERENCE_DATE")
        default_ref = get_reference_date()
        log.print(f"HIREVISION_REFERENCE_DATE (env):     {env_ref}")
        log.print(f"Reference Date returned by code:    {default_ref.strftime('%Y-%m-%d %H:%M:%S')}")
    except Exception as e:
        log.print(f"Error checking reference date: {e}")
        log.print(traceback.format_exc())
    log.print()

    # 3. python --version
    run_shell([sys.executable, "--version"], log)
    log.print()

    # 4. pip list filtered for pytest, pydantic, fastapi, rapidfuzz, spacy
    log.print(f">>> {sys.executable} -m pip list (filtered for pytest, pydantic, fastapi, rapidfuzz, spacy)")
    try:
        res = subprocess.run([sys.executable, "-m", "pip", "list"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        targets = ["pytest", "pydantic", "fastapi", "rapidfuzz", "spacy"]
        lines = res.stdout.splitlines()
        header = lines[:2] if len(lines) >= 2 else []
        for h in header:
            log.print(h)
        for line in lines[2:]:
            low = line.lower()
            if any(t in low for t in targets):
                log.print(line)
        if res.stderr:
            log.write(res.stderr)
    except Exception as e:
        log.print(f"pip list failed: {e}")
        log.print(traceback.format_exc())
    log.print()

    # 5. git rev-parse HEAD
    run_shell(["git", "rev-parse", "HEAD"], log)
    log.print()

    # 6. git status -sb
    run_shell(["git", "status", "-sb"], log)
    log.print()

    # 7. git log -n 20 --format="%h | %an | %ad | %s"
    run_shell(["git", "log", "-n", "20", "--format=%h | %an | %ad | %s"], log)
    log.print()

    # 8. git branch -a
    run_shell(["git", "branch", "-a"], log)
    log.print()

    # 9. git tag -n1
    run_shell(["git", "tag", "-n1"], log)
    log.print()

    # 10. git show --stat --format="%h | %s" for 9c16ad2 and HEAD
    run_shell(["git", "show", "--stat", "--format=%h | %s", "9c16ad2"], log)
    log.print()
    run_shell(["git", "show", "--stat", "--format=%h | %s", "HEAD"], log)
    log.print()


# -----------------------------------------------------------------------------
# SECTION B: UPLOADS
# -----------------------------------------------------------------------------

def run_section_b(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION B. UPLOADS: File Extraction & Section Splitting Audit")
    log.print(">>> NLP_Engine.utils.extract_text_from_file & NLP_Engine.experience_extractor.split_resume_into_sections")
    log.print("=" * 80)

    from NLP_Engine.utils import extract_text_from_file
    from NLP_Engine.experience_extractor import split_resume_into_sections

    uploads_dir = REPO_ROOT / "uploads"
    if not uploads_dir.exists():
        log.print("uploads/ directory does not exist.")
        return

    all_files = sorted(list(uploads_dir.glob("*")))
    files = [f for f in all_files if f.is_file()]

    log.print(f"Found {len(files)} file(s) in uploads/\n")

    for idx, fpath in enumerate(files, start=1):
        fname = fpath.name
        ext = fpath.suffix.lower()
        size_bytes = fpath.stat().st_size
        sha256_12 = hashlib.sha256(fpath.read_bytes()).hexdigest()[:12]

        log.print(f"[{idx:02d}/{len(files)}] File: {fname}")
        log.print(f"  Extension:              {ext}")
        log.print(f"  Size (bytes):           {size_bytes}")
        log.print(f"  SHA-256 (first 12):     {sha256_12}")

        # Determine extraction function called
        if ext in [".txt", ".md", ".json"]:
            fn_called = "NLP_Engine.utils.extract_text_from_file -> open(read)"
        elif ext in [".docx", ".doc"]:
            fn_called = "NLP_Engine.utils.extract_text_from_file -> docx.Document"
        else:
            fn_called = "NLP_Engine.utils.extract_text_from_file -> extract_text_from_pdf (PyMuPDF / pdfplumber)"
        log.print(f"  Extraction Function:    {fn_called}")

        try:
            raw_text = extract_text_from_file(str(fpath))
            txt_len = len(raw_text)
            num_lines = len(raw_text.splitlines())
            sections_dict = split_resume_into_sections(raw_text)
            found_sections = [k for k, v in sections_dict.items() if v.strip()]

            log.print(f"  Extracted Text Length:  {txt_len}")
            log.print(f"  Number of Lines:        {num_lines}")
            log.print(f"  Sections Found:         {found_sections}")

            if fname in ("Pranjal_Dalal_Resume_AgenticAI.docx", "Pranjal_Dalal_Resume_Exotel.docx", "Prashant_resume.pdf"):
                log.print(f"  Raw Section Keys with First Line ({fname}):")
                for sk, sv in sections_dict.items():
                    if sv.strip():
                        first_l = sv.strip().splitlines()[0][:70]
                        log.print(f"    - [{sk}]: {first_l}")
        except Exception as e:
            log.print(f"  Extraction Failed:      {e}")
            log.print(traceback.format_exc())
        log.print("-" * 80)
    log.print()


# -----------------------------------------------------------------------------
# SECTION C: TENURE
# -----------------------------------------------------------------------------

def format_yyyymm(month_int: int) -> str:
    y = month_int // 12
    m = month_int % 12
    if m == 0:
        y -= 1
        m = 12
    return f"{y:04d}-{m:02d}"


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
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


def run_section_c(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION C. TENURE: Experience Extraction & Date Interval Audit")
    log.print(">>> NLP_Engine.experience_extractor.calculate_total_experience & get_reference_date")
    log.print("=" * 80)

    from NLP_Engine.utils import extract_text_from_file
    from NLP_Engine.experience_extractor import (
        calculate_total_experience,
        get_reference_date
    )

    ref_date = get_reference_date()
    log.print(f"Reference Date used for 'Present': {ref_date.strftime('%Y-%m-%d %H:%M:%S')} (Year={ref_date.year}, Month={ref_date.month})\n")

    uploads_dir = REPO_ROOT / "uploads"
    if not uploads_dir.exists():
        log.print("uploads/ directory does not exist.")
        return

    files = [f for f in sorted(list(uploads_dir.glob("*"))) if f.is_file()]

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
        fname = fpath.name
        log.print(f"[{idx:02d}/{len(files)}] File: {fname}")

        try:
            raw_text = extract_text_from_file(str(fpath))
            calc = calculate_total_experience(raw_text)

            log.print(f"  calculate_total_experience result:")
            log.print(f"    - years:           {calc.get('years', 0.0)}")
            log.print(f"    - years_min:       {calc.get('years_min', 0.0)}")
            log.print(f"    - years_max:       {calc.get('years_max', 0.0)}")
            log.print(f"    - source:          {calc.get('source', 'none')}")
            log.print(f"    - year_only_dates: {calc.get('year_only_dates', False)}")

            # Extract detailed segments and matched dates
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
            merged_intervals_str = ", ".join(f"[{format_yyyymm(s)} to {format_yyyymm(e)}] ({e-s+1} mos)" for s, e in merged_max) if merged_max else "none"

            log.print(f"  Matched Date Strings ({len(date_records)} found):")
            if date_records:
                for dr in date_records:
                    log.print(f"    - \"{dr['string']}\" | section: {dr['section']} | start: {dr['start']} | end: {dr['end']} | months: {dr['inclusive_months']}")
            else:
                log.print("    (no date strings matched outside excluded sections)")

            log.print(f"  Merged Intervals:       {merged_intervals_str}")
        except Exception as e:
            log.print(f"  Tenure calculation failed: {e}")
            log.print(traceback.format_exc())
        log.print("-" * 80)
    log.print()


# -----------------------------------------------------------------------------
# SECTION D: LEGACY SCORES
# -----------------------------------------------------------------------------

def run_section_d(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION D. LEGACY SCORES: Full Pipeline Path (LLM Layer Off)")
    log.print(">>> main.process_resumes(job_text, [fpath], use_llm=False)")
    log.print("=" * 80)

    from main import process_resumes

    jds_dir = REPO_ROOT / "tests" / "fixtures" / "jds"
    uploads_dir = REPO_ROOT / "uploads"
    baseline_dir = REPO_ROOT / "tests" / "baseline"
    has_baseline = baseline_dir.exists() and bool(list(baseline_dir.glob("*.json")))

    jd_files = sorted(list(jds_dir.glob("*.txt")))
    jd_files = [f for f in jd_files if not f.name.lower().startswith("readme")]

    upload_files = [f for f in sorted(list(uploads_dir.glob("*"))) if f.is_file()]

    log.print(f"Testing {len(jd_files)} JD(s) against {len(upload_files)} upload file(s).")
    log.print(f"Baseline directory exists: {has_baseline} ({str(baseline_dir)})\n")

    # CSV Header
    if has_baseline:
        csv_header = "JD,File,final_score,rule_score,rule_score_applicable,semantic_score,total_experience,match_category,golden_final_score,diff"
    else:
        csv_header = "JD,File,final_score,rule_score,rule_score_applicable,semantic_score,total_experience,match_category"
    log.print(csv_header)

    for jd_path in jd_files:
        jd_name = jd_path.name
        jd_text = jd_path.read_text(encoding="utf-8")

        # Map JD to baseline prefix
        if "intern" in jd_name.lower():
            b_prefix = "sde_intern__"
        elif "backend" in jd_name.lower():
            b_prefix = "backend_eng__"
        elif "machine" in jd_name.lower() or "ml" in jd_name.lower():
            b_prefix = "ml_eng__"
        else:
            b_prefix = f"{jd_path.stem}__"

        for fpath in upload_files:
            fname = fpath.name
            try:
                results = process_resumes(job_text=jd_text, resume_files=[str(fpath)], use_llm=False)
                if not results:
                    log.print(f"{jd_name},{fname},ERROR: No results returned")
                    continue
                res = results[0]

                final_sc = res.get("final_score", 0.0)
                rule_sc = res.get("rule_score", "N/A")
                rule_app = res.get("rule_score_applicable", True)
                sem_sc = res.get("semantic_score", "N/A")
                tot_exp = res.get("total_experience", 0.0)
                m_cat = f'"{res.get("match_category", "N/A")}"'

                rule_sc_str = f"{rule_sc:.4f}" if isinstance(rule_sc, (int, float)) else str(rule_sc)
                sem_sc_str = f"{sem_sc:.4f}" if isinstance(sem_sc, (int, float)) else str(sem_sc)
                final_sc_str = f"{final_sc:.4f}" if isinstance(final_sc, (int, float)) else str(final_sc)
                tot_exp_str = f"{tot_exp:.1f}" if isinstance(tot_exp, (int, float)) else str(tot_exp)

                if has_baseline:
                    golden_file = baseline_dir / f"{b_prefix}{fname}.json"
                    if golden_file.exists():
                        try:
                            g_data = json.loads(golden_file.read_text(encoding="utf-8"))
                            g_score = float(g_data.get("final_score", 0.0))
                            g_score_str = f"{g_score:.4f}"
                            diff = round(float(final_sc) - g_score, 4)
                            diff_str = f"{diff:+.4f}"
                        except Exception:
                            g_score_str = "ERR"
                            diff_str = "ERR"
                    else:
                        g_score_str = "N/A"
                        diff_str = "N/A"
                    row = f"{jd_name},{fname},{final_sc_str},{rule_sc_str},{rule_app},{sem_sc_str},{tot_exp_str},{m_cat},{g_score_str},{diff_str}"
                else:
                    row = f"{jd_name},{fname},{final_sc_str},{rule_sc_str},{rule_app},{sem_sc_str},{tot_exp_str},{m_cat}"

                log.print(row)
            except Exception as e:
                log.print(f"{jd_name},{fname},EXCEPTION,{e}")
                log.print(traceback.format_exc())
    log.print()


# -----------------------------------------------------------------------------
# SECTION E: DECISION FIXTURES
# -----------------------------------------------------------------------------

def run_section_e(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION E. DECISION FIXTURES: CandidateDecision Audit & Provenance")
    log.print(">>> NLP_Engine.evaluation.candidate_evaluator.evaluate_from_reply & NLP_Engine.decision.decision_builder.build_decision")
    log.print("=" * 80)

    from NLP_Engine.llm.schemas import CandidateEvaluation
    from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply
    from NLP_Engine.jd.jd_profile import build_deterministic_profile
    from NLP_Engine.jd.rubric_builder import RubricBuilder
    from NLP_Engine.decision.decision_builder import build_decision
    from NLP_Engine.decision.schemas import ResumeFacts
    from NLP_Engine.decision.scorer import load_scoring_config
    from NLP_Engine.utils import extract_text_from_file

    eval_dir = REPO_ROOT / "tests" / "fixtures" / "evaluations"
    jds_dir = REPO_ROOT / "tests" / "fixtures" / "jds"

    if not eval_dir.exists():
        log.print("tests/fixtures/evaluations/ directory does not exist.")
        return

    json_files = sorted(list(eval_dir.glob("*.json")))
    cfg = load_scoring_config()

    for fpath in json_files:
        fname = fpath.name
        try:
            raw_json = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception as e:
            log.print(f"Skipping {fname}: could not read JSON ({e})")
            continue

        eval_data = raw_json.get("evaluation", raw_json)
        if not isinstance(eval_data, dict) or "competency_evaluations" not in eval_data:
            log.print(f"Skipping {fname}: not a CandidateEvaluation JSON fixture.")
            continue

        # Determine JD file
        meta_jd = raw_json.get("metadata", {}).get("jd_name")
        if meta_jd and (jds_dir / meta_jd).exists():
            target_jd_name = meta_jd
        elif "intern" in fname.lower():
            target_jd_name = "hackerrank_sde_intern.txt"
        elif "backend" in fname.lower():
            target_jd_name = "backend_engineer.txt"
        elif "ml" in fname.lower() or "machine" in fname.lower():
            target_jd_name = "machine_learning_engineer.txt"
        else:
            target_jd_name = "backend_engineer.txt"

        jd_path = jds_dir / target_jd_name
        if not jd_path.exists():
            log.print(f"Warning: JD file '{target_jd_name}' not found for fixture '{fname}'.")
            continue

        jd_text = jd_path.read_text(encoding="utf-8")
        jd_prof = build_deterministic_profile(jd_text)
        rubric = RubricBuilder.select_rubric(jd_prof.role_family, jd_prof.seniority, jd_prof.title)
        merged = RubricBuilder.merge_competencies(jd_prof.stated_competencies, rubric, jd_prof.jd_sufficiency_score)

        # Build resume facts & locate resume text
        prof_dict = eval_data.get("resume_profile", {})
        roles_list = prof_dict.get("roles", [])
        tenure_months = sum(r.get("tenure_months", 0) or 0 for r in roles_list if isinstance(r, dict))
        tenure_years = round(tenure_months / 12.0, 1)

        # Synthesize resume text as fallback
        text_parts = []
        if prof_dict.get("education"):
            text_parts.append("EDUCATION:\n" + "\n".join(prof_dict["education"]))
        if prof_dict.get("roles"):
            role_lines = [f"{r.get('title', '')} at {r.get('company', '')} ({r.get('dates', r.get('tenure_dates', ''))}): {' '.join(r.get('responsibilities', []))}" for r in prof_dict["roles"]]
            text_parts.append("EXPERIENCE:\n" + "\n".join(role_lines))
        if prof_dict.get("projects"):
            text_parts.append("PROJECTS:\n" + "\n".join(f"{p.get('name', '')}: {p.get('description', '')}" for p in prof_dict["projects"]))
        if prof_dict.get("technologies"):
            text_parts.append("SKILLS:\n" + ", ".join(prof_dict["technologies"]))
        for c in eval_data.get("competency_evaluations", []):
            if c.get("evidence_quote"):
                text_parts.append(c["evidence_quote"])
        synthesized_text = "\n\n".join(text_parts)

        # Check if actual resume exists in tests/fixtures/resumes/ or uploads/
        file_id = eval_data.get("filename_or_id", "")
        real_resume_path = REPO_ROOT / "tests" / "fixtures" / "resumes" / file_id
        if not real_resume_path.exists() and file_id:
            txt_alt = Path(file_id).stem + ".txt"
            alt_path = REPO_ROOT / "tests" / "fixtures" / "resumes" / txt_alt
            if alt_path.exists():
                real_resume_path = alt_path
        if not real_resume_path.exists() and file_id:
            real_resume_path = REPO_ROOT / "uploads" / file_id

        if real_resume_path.exists() and real_resume_path.is_file():
            try:
                from NLP_Engine.experience_extractor import calculate_total_experience
                if real_resume_path.suffix.lower() in (".pdf", ".docx"):
                    resume_text = extract_text_from_file(str(real_resume_path))
                else:
                    resume_text = real_resume_path.read_text(encoding="utf-8")
                calc = calculate_total_experience(resume_text)
                tenure_years = float(calc.get("years", tenure_years))
            except Exception:
                resume_text = synthesized_text
        else:
            resume_text = synthesized_text
            if tenure_years == 0.0 and resume_text:
                from NLP_Engine.experience_extractor import calculate_total_experience
                calc = calculate_total_experience(resume_text)
                tenure_years = float(calc.get("years", 0.0))

        # Evaluate through the real production evaluate_from_reply function
        try:
            cand_eval = evaluate_from_reply(
                reply_json_or_dict=raw_json,
                resume_text=resume_text,
                jd_profile=jd_prof,
                merged_competencies=merged,
                filename=file_id or fname,
                verification_source_name="candidate_evaluator"
            )
        except Exception as e:
            log.print(f"Skipping {fname}: evaluate_from_reply failed ({e})")
            continue

        facts = ResumeFacts(
            total_experience=tenure_years,
            tenure_range=(tenure_years, tenure_years),
            tenure_source="calculated" if tenure_years > 0 else "none",
            year_only_dates=False,
            raw_text=resume_text,
            sections_found=["experience", "skills", "projects", "education"]
        )

        legacy_res = {
            "final_score": 0.85 if tenure_years > 1 else 0.50,
            "rule_score": 0.80 if tenure_years > 1 else 0.50,
            "rule_score_applicable": True,
            "total_experience": tenure_years
        }

        try:
            dec = build_decision(
                jd_profile=jd_prof,
                merged_competencies=merged,
                candidate_evaluation=cand_eval,
                resume_facts=facts,
                legacy_result=legacy_res,
                engine_mode="llm",
                config=cfg
            )

            sb = dec.score_breakdown
            rec_str = dec.recommendation.value if hasattr(dec.recommendation, "value") else str(dec.recommendation)
            flags_list = [f.id for f in dec.flags]
            weights_tuple = (sb.coverage_weight, sb.depth_quality_weight, sb.level_fit_weight, sb.legacy_signal_weight)

            log.print("-" * 80)
            log.print(f"Fixture:      {fname}")
            log.print(f"JD Evaluated: {target_jd_name}")
            log.print(f"Engine Mode:  {dec.engine_mode}")
            log.print(f"Tenure Used:  {sb.tenure_midpoint:.1f} yrs (range={sb.tenure_range})")
            log.print(f"Coverage:     {sb.coverage:.4f}")
            log.print(f"DepthQuality: {sb.depth_quality:.4f}")
            log.print(f"LevelFit:     {sb.level_fit:.4f}")
            log.print(f"LegacySignal: {sb.legacy_signal:.4f}")
            log.print(f"Weights (C,D,L,S): {weights_tuple}")
            log.print(f"Fit Score:    {dec.fit_score:.2f} / 100")
            log.print(f"Caps Applied: {dec.caps_applied}")
            log.print(f"Tier:         {rec_str}")
            log.print(f"Conf Raw:     {dec.confidence_raw:.2f}")
            log.print(f"Confidence:   {dec.confidence_score:.2f}")
            log.print(f"Label:        {dec.confidence_label}")
            log.print(f"Flags:        {flags_list}")
            log.print()

            # Per-competency table
            log.print("Per-Competency Breakdown:")
            fmt = "{:<28} | {:<8} | {:<10} | {:>6} | {:<14} | {:<14} | {:>6} | {:>5}"
            log.print(fmt.format("Name", "Source", "Importance", "Eff W", "Model-Claimed", "Scored Level", "Credit", "Depth"))
            log.print("-" * 105)

            eval_map = {c.name.lower().strip(): c for c in cand_eval.competency_evaluations}
            for comp in merged:
                c_name = comp["name"]
                c_low = c_name.lower().strip()
                source = comp.get("source", "stated")
                imp = comp.get("importance", "standard")
                eff_w = sb.weights_used.get(c_name, comp.get("weight", 2.0))
                credit = sb.per_competency_credit.get(c_name, 0.0)

                ev = eval_map.get(c_low)
                if ev:
                    claimed_lvl = getattr(ev, "model_claimed_level", None) or ev.match_level
                    scored_lvl = ev.match_level
                    depth = ev.depth
                else:
                    claimed_lvl = "N/A"
                    scored_lvl = "not_evidenced"
                    depth = 0

                log.print(fmt.format(
                    c_name[:28], source, imp, f"{eff_w:.1f}",
                    str(claimed_lvl), str(scored_lvl), f"{credit:.2f}", depth
                ))
            log.print("-" * 105)
            log.print()
        except Exception as e:
            log.print(f"Error building decision for {fname}: {e}")
            log.print(traceback.format_exc())
    log.print()


# -----------------------------------------------------------------------------
# SECTION F: CONFIDENCE
# -----------------------------------------------------------------------------

def run_section_f(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION F. CONFIDENCE: Verification Scenarios & Policy Sensitivity")
    log.print(">>> NLP_Engine.decision.decision_builder.build_decision & NLP_Engine.decision.confidence.evaluate_confidence")
    log.print("=" * 80)

    from NLP_Engine.llm.schemas import (
        CandidateEvaluation,
        EvaluatedCompetency,
        ResumeProfile,
        CompetencyStated,
        JDProfile
    )
    from NLP_Engine.decision.schemas import ResumeFacts
    from NLP_Engine.decision.decision_builder import build_decision
    from NLP_Engine.decision.scorer import load_scoring_config

    skills = ["Python", "FastAPI", "PostgreSQL", "Docker", "Redis", "CI/CD", "Kubernetes", "System Design"]

    def make_8_comp_eval(k_unverified: int) -> CandidateEvaluation:
        comps = []
        for i, s_name in enumerate(skills):
            is_unver = (i < k_unverified)
            comps.append(EvaluatedCompetency(
                name=s_name,
                source="stated",
                importance="must" if i < 3 else "standard",
                match_level="good",
                depth=3,
                evidence_quote=f"Evidenced quote for {s_name} verified in text." if not is_unver else f"Invented claim for {s_name} not in text.",
                quote_verified=not is_unver,
                verification_source="candidate_evaluator" if not is_unver else None,
                reasoning=f"Reasoning for {s_name}",
                chunk_similarity=0.85 if not is_unver else 0.0,
                agreement="agree"
            ))
        return CandidateEvaluation(
            filename_or_id="synthetic_conf_test.pdf",
            engine_mode="llm",
            resume_profile=ResumeProfile(
                roles=[],
                technologies=skills,
                stated_location="Seattle, WA"
            ),
            competency_evaluations=comps
        )

    # Base JD Profile
    stated_comps = [
        CompetencyStated(name=s, importance="must" if i < 3 else "standard", source="stated")
        for i, s in enumerate(skills)
    ]
    base_jd = JDProfile(
        title="Senior Backend Engineer",
        role_family="backend",
        seniority="senior",
        stated_competencies=stated_comps,
        jd_sufficiency_score=85,
        reason="Comprehensive test JD profile."
    )
    base_merged = [
        {"name": s, "source": "stated", "importance": "must" if i < 3 else "standard", "weight": 4.0 if i < 3 else 2.0}
        for i, s in enumerate(skills)
    ]

    facts = ResumeFacts(
        total_experience=5.0,
        tenure_range=(5.0, 5.0),
        tenure_source="calculated",
        year_only_dates=False,
        raw_text="Extensive engineering experience with backend systems. " * 30,
        sections_found=["experience", "skills", "projects", "education"]
    )
    leg_res = {"final_score": 0.85, "rule_score": 0.85, "total_experience": 5.0}

    header = f"{'Policy':<12} | {'k':<3} | {'Scenario':<28} | {'Claimed Unver%':<14} | {'Code Meas Unver%':<16} | {'RawConf':<8} | {'FinalConf':<9} | {'Label':<7} | {'NeedsReview':<11} | {'Caps Applied'}"
    log.print(header)
    log.print("-" * 140)

    for policy in ["zero_credit", "ladder"]:
        for k in [0, 1, 3, 4]:
            cfg = load_scoring_config()
            cfg["unverified_claim_policy"] = policy

            ceval = make_8_comp_eval(k)
            claimed_share = k / 8.0

            dec = build_decision(
                jd_profile=base_jd,
                merged_competencies=base_merged,
                candidate_evaluation=ceval,
                resume_facts=facts,
                legacy_result=leg_res,
                engine_mode="llm",
                config=cfg
            )

            # Measure what code saw (from model claims before downgrade)
            model_claims = [c for c in ceval.competency_evaluations if (getattr(c, "model_claimed_level", None) or c.match_level) != "not_evidenced"]
            verif_count = sum(1 for c in model_claims if c.quote_verified and c.verification_source in ("candidate_evaluator", "ingest_verifier"))
            code_meas_share = (len(model_claims) - verif_count) / float(len(model_claims)) if model_claims else 0.0

            caps_str = ", ".join(dec.caps_applied) if dec.caps_applied else "None"
            scenario_name = f"{k}/8 unverified quotes ({k*12.5:.1f}%)"

            log.print(
                f"{policy:<12} | {k:<3} | {scenario_name:<28} | "
                f"{claimed_share:<14.3f} | {code_meas_share:<16.3f} | "
                f"{dec.confidence_raw:<8.2f} | {dec.confidence_score:<9.2f} | "
                f"{dec.confidence_label:<7} | {str(dec.needs_review):<11} | {caps_str}"
            )

    # Additional row: Sparse JD (sufficiency 35)
    sparse_jd = base_jd.model_copy(update={"jd_sufficiency_score": 35})
    cfg_sparse = load_scoring_config()
    ceval_sparse = make_8_comp_eval(0)
    dec_sparse = build_decision(
        jd_profile=sparse_jd,
        merged_competencies=base_merged,
        candidate_evaluation=ceval_sparse,
        resume_facts=facts,
        legacy_result=leg_res,
        engine_mode="llm",
        config=cfg_sparse
    )
    caps_sparse_str = ", ".join(dec_sparse.caps_applied) if dec_sparse.caps_applied else "None"
    log.print(
        f"{'zero_credit':<12} | {0:<3} | {'Sparse JD (sufficiency 35)':<28} | "
        f"{0.0:<14.3f} | {0.0:<16.3f} | "
        f"{dec_sparse.confidence_raw:<8.2f} | {dec_sparse.confidence_score:<9.2f} | "
        f"{dec_sparse.confidence_label:<7} | {str(dec_sparse.needs_review):<11} | {caps_sparse_str}"
    )

    # Additional row: Legacy Mode
    dec_legacy = build_decision(
        jd_profile=base_jd,
        merged_competencies=base_merged,
        candidate_evaluation=None,
        resume_facts=facts,
        legacy_result=leg_res,
        engine_mode="legacy",
        config=cfg
    )
    caps_leg_str = ", ".join(dec_legacy.caps_applied) if dec_legacy.caps_applied else "None"
    log.print(
        f"{'legacy':<12} | {'-':<3} | {'Legacy mode (no LLM)':<28} | "
        f"{'N/A':<14} | {'N/A':<16} | "
        f"{dec_legacy.confidence_raw:<8.2f} | {dec_legacy.confidence_score:<9.2f} | "
        f"{dec_legacy.confidence_label:<7} | {str(dec_legacy.needs_review):<11} | {caps_leg_str}"
    )
    log.print()


# -----------------------------------------------------------------------------
# SECTION G: TESTS
# -----------------------------------------------------------------------------

def parse_collect_only(output: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for line in output.splitlines():
        line = line.strip()
        if "::" in line:
            fpart = line.split("::")[0].strip()
            counts[fpart] = counts.get(fpart, 0) + 1
    return counts


def run_section_g(log: DualLogger, skip_clone: bool = False):
    log.print("=" * 80)
    log.print("SECTION G. TESTS: Pytest Suite & Clean-Clone Execution")
    log.print(">>> python -m pytest -q & python -m pytest --collect-only -q")
    log.print("=" * 80)

    # 1. python -m pytest -q (last 15 lines)
    log.print(">>> [1/3] python -m pytest -q (full run)")
    try:
        res = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        out_lines = (res.stdout + res.stderr).splitlines()
        last_15 = out_lines[-15:] if len(out_lines) >= 15 else out_lines
        log.print("Pytest stdout/stderr (last 15 lines):")
        for l in last_15:
            log.print(f"  {l}")
    except Exception as e:
        log.print(f"Pytest run failed: {e}")
        log.print(traceback.format_exc())
    log.print()

    # 2. python -m pytest --collect-only -q (per-file counts)
    log.print(">>> [2/3] python -m pytest --collect-only -q (per-file test counts)")
    try:
        res_c = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        counts = parse_collect_only(res_c.stdout)
        total_collected = sum(counts.values())
        fmt = "{:<55} | {:>10}"
        log.print(fmt.format("Test File", "Test Count"))
        log.print("-" * 68)
        for tfile, cnt in sorted(counts.items()):
            log.print(fmt.format(tfile, cnt))
        log.print("-" * 68)
        log.print(fmt.format("TOTAL COLLECTED TESTS", total_collected))
    except Exception as e:
        log.print(f"Pytest collect failed: {e}")
        log.print(traceback.format_exc())
    log.print()

    # 3. Clean-clone run
    if skip_clone:
        log.print(">>> [3/3] Clean-Clone Run (SKIPPED via --skip-clone)")
        log.print()
        return

    log.print(">>> [3/3] Clean-Clone Run (git clone into temp dir without uploads/ or .env)")
    temp_dir = tempfile.mkdtemp(prefix="hirevision_clean_clone_")
    try:
        log.print(f"Cloning repo into temp folder: {temp_dir} ...")
        clone_res = subprocess.run(["git", "clone", str(REPO_ROOT), temp_dir], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if clone_res.returncode != 0:
            log.print(f"Git clone failed: {clone_res.stderr}")
        else:
            # Verify no uploads or .env
            cloned_uploads = Path(temp_dir) / "uploads"
            if cloned_uploads.exists():
                shutil.rmtree(cloned_uploads, ignore_errors=True)
            cloned_env = Path(temp_dir) / ".env"
            if cloned_env.exists():
                cloned_env.unlink(missing_ok=True)

            log.print("Clean clone prepared. Running pytest in clean clone...")
            res_clean = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=temp_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            clean_lines = (res_clean.stdout + res_clean.stderr).splitlines()
            clean_last_15 = clean_lines[-15:] if len(clean_lines) >= 15 else clean_lines
            log.print("Clean-clone pytest output (last 15 lines):")
            for l in clean_last_15:
                log.print(f"  {l}")

            log.print("\nClean-clone per-file test counts:")
            res_clean_c = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=temp_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            clean_counts = parse_collect_only(res_clean_c.stdout)
            clean_total = sum(clean_counts.values())
            log.print(fmt.format("Test File", "Test Count"))
            log.print("-" * 68)
            for tfile, cnt in sorted(clean_counts.items()):
                log.print(fmt.format(tfile, cnt))
            log.print("-" * 68)
            log.print(fmt.format("TOTAL COLLECTED TESTS (CLEAN CLONE)", clean_total))
    except Exception as e:
        log.print(f"Clean-clone testing failed: {e}")
        log.print(traceback.format_exc())
    finally:
        # Safe deletion on Windows (handles read-only files like git objects)
        def handle_remove_readonly(func, path, exc):
            import stat
            os.chmod(path, stat.S_IWRITE)
            func(path)
        shutil.rmtree(temp_dir, onerror=handle_remove_readonly)
        log.print("Temporary clean-clone directory deleted successfully.")
    log.print()


# -----------------------------------------------------------------------------
# SECTION H: SCHEMA CODE
# -----------------------------------------------------------------------------

def run_section_h(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION H. SCHEMA CODE: Verbatim Source Code Inspection")
    log.print(">>> inspect.getsource for CompetencyEvaluation, strip_untrusted_verification_fields, build_decision")
    log.print("=" * 80)

    # 1. CompetencyEvaluation class
    log.print("--- [1/3] inspect.getsource(CompetencyEvaluation) ---")
    try:
        from NLP_Engine.llm.schemas import CompetencyEvaluation
        log.print(inspect.getsource(CompetencyEvaluation))
    except Exception as e:
        log.print(f"Error inspecting CompetencyEvaluation: {e}")
        log.print(traceback.format_exc())
    log.print()

    # 2. strip_untrusted_verification_fields
    log.print("--- [2/3] inspect.getsource(ResumeAssessment.strip_untrusted_verification_fields) ---")
    try:
        from NLP_Engine.llm.schemas import ResumeAssessment
        log.print(inspect.getsource(ResumeAssessment.strip_untrusted_verification_fields))
    except Exception as e:
        log.print(f"Error inspecting strip_untrusted_verification_fields: {e}")
        log.print(traceback.format_exc())
    log.print()

    # 3. Unverified-claim handling block in build_decision
    log.print("--- [3/3] Unverified-Claim Handling Block in NLP_Engine.decision.decision_builder.build_decision ---")
    try:
        from NLP_Engine.decision.decision_builder import build_decision
        bd_source = inspect.getsource(build_decision)
        start_marker = "# Sanitize evaluations under strict quote verification policy"
        end_marker = "comp_evals.append(c)"

        start_idx = bd_source.find(start_marker)
        if start_idx != -1:
            end_idx = bd_source.find(end_marker, start_idx)
            if end_idx != -1:
                end_idx += len(end_marker)
                snippet = bd_source[start_idx:end_idx]
                log.print(snippet)
            else:
                log.print(bd_source[start_idx:])
        else:
            log.print("Start marker not found, printing full build_decision source:")
            log.print(bd_source)
    except Exception as e:
        log.print(f"Error inspecting build_decision unverified-claim block: {e}")
        log.print(traceback.format_exc())
    log.print()


# -----------------------------------------------------------------------------
# SECTION I: LEGACY SCORE DRIFT (HEAD ONLY)
# -----------------------------------------------------------------------------

def run_section_i(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION I. LEGACY SCORE DRIFT: Evaluation Table for HEAD Commit")
    log.print(">>> NLP_Engine.matcher.match_resume_to_job on backend_engineer.txt")
    log.print("=" * 80)

    from NLP_Engine.job_parser import build_job_data
    from NLP_Engine.parsers.resume_parser import parse_resume
    from NLP_Engine.matcher import match_resume_to_job

    jd_path = REPO_ROOT / "tests" / "fixtures" / "jds" / "backend_engineer.txt"
    if not jd_path.exists():
        log.print(f"JD file '{jd_path}' not found.")
        return

    jd_text = jd_path.read_text(encoding="utf-8")
    job_data = build_job_data(jd_text)
    req_skills = sorted(list(job_data.get("skill_weights", {}).keys()))
    mandatory_skills = [s for s, w in job_data.get("skill_weights", {}).items() if w == 3]

    target_resumes = [
        REPO_ROOT / "uploads" / "Pranjal_Dalal_Resume_AgenticAI.docx",
        REPO_ROOT / "uploads" / "Pranjal_Dalal_Resume_Exotel.docx",
        REPO_ROOT / "uploads" / "Prashant_resume.pdf"
    ]

    header = f"{'Commit':<10} | {'File':<35} | {'Rule':<7} | {'Semantic':<8} | {'Base':<7} | {'ExpBonus':<8} | {'MandBonus':<9} | {'Penalty':<7} | {'Final':<7} | {'Required Skills'}"
    log.print(header)
    log.print("-" * 160)

    for r_path in target_resumes:
        if not r_path.exists():
            log.print(f"File not found: {r_path.name}")
            continue
        try:
            resume_data = parse_resume(str(r_path), required_skills=job_data.get("required_skills", req_skills))
            match_res = match_resume_to_job(job_data, resume_data)

            missing_req = match_res.get("missing_required", [])
            mand_missing = [s for s in missing_req if s in mandatory_skills]
            mand_bonus = 0.05 if mandatory_skills and len(mand_missing) == 0 else 0.0

            expl = match_res.get("explanation", {})
            pen_mult = expl.get("penalty_multiplier", 1.0)

            log.print(
                f"{'HEAD':<10} | {r_path.name[:35]:<35} | {match_res.get('rule_score', 0.0):<7.4f} | "
                f"{match_res.get('semantic_score', 0.0):<8.4f} | {match_res.get('base_score', 0.0):<7.4f} | "
                f"{match_res.get('experience_bonus', 0.0):<8.4f} | {mand_bonus:<9.4f} | "
                f"{pen_mult:<7.4f} | {match_res.get('final_score', 0.0):<7.4f} | {', '.join(req_skills)}"
            )
        except Exception as e:
            log.print(f"Failed to score {r_path.name}: {e}")
            log.print(traceback.format_exc())
    log.print()


# -----------------------------------------------------------------------------
# SECTION J: ASYNC BULK JOBS & RE-RANKING SMOKE TEST
# -----------------------------------------------------------------------------

def run_section_j(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION J. ASYNC BULK JOBS & CRITERIA RE-RANKING")
    log.print(">>> NLP_Engine.jobs.job_service.JobService lifecycle and re-ranking")
    log.print("=" * 80)

    import io
    from unittest.mock import patch, MagicMock
    from fastapi.testclient import TestClient
    from Backend.main import app
    from NLP_Engine.jobs.job_store import JobStore
    from NLP_Engine.jobs.job_service import JobService

    test_db = REPO_ROOT / "cache" / "verify_jobs.db"
    if test_db.exists():
        test_db.unlink()

    store = JobStore(db_path=test_db)
    service = JobService(store=store)

    with patch("Backend.main.job_service", service):
        client = TestClient(app)
        jd_path = REPO_ROOT / "tests" / "fixtures" / "jds" / "backend_engineer.txt"
        resume_path = REPO_ROOT / "tests" / "fixtures" / "resumes" / "synthetic_strong_backend.txt"

        if not jd_path.exists() or not resume_path.exists():
            log.print("Missing JD or resume fixture for Section J.")
            return

        jd_content = jd_path.read_text(encoding="utf-8")
        resume_bytes = resume_path.read_bytes()

        files = [("files", ("synthetic_strong_backend.txt", io.BytesIO(resume_bytes), "text/plain"))]
        data = {"job_text": jd_content, "blind_mode": "false"}

        submit_resp = client.post("/screen-jobs", data=data, files=files)
        log.print(f"POST /screen-jobs -> status: {submit_resp.status_code}, response: {submit_resp.json()}")
        job_id = submit_resp.json().get("job_id")

        status_resp = client.get(f"/screen-jobs/{job_id}")
        log.print(f"GET /screen-jobs/{job_id} -> status: {status_resp.status_code}, state: {status_resp.json().get('status')}")

        # Criteria re-ranking test
        mock_eval = MagicMock()
        with patch("NLP_Engine.jobs.job_service.evaluate_candidate", mock_eval):
            new_crit = [{"name": "Python", "importance": "must", "weight": 1.5}]
            rerank_res = service.reevaluate_criteria(job_id, new_crit)
            log.print(f"Criteria Re-evaluation: status={rerank_res.get('status')}, LLM eval calls={mock_eval.call_count}")

        # Recruiter action & export test
        act_resp = client.post(f"/screen-jobs/{job_id}/actions", json={
            "candidate_id": "cand_001",
            "action": "shortlist",
            "reason_tag": "strong_technical_evidence",
            "notes": "Verified backend depth."
        })
        log.print(f"POST /screen-jobs/{job_id}/actions -> status: {act_resp.status_code}, res: {act_resp.json()}")

        export_resp = client.get(f"/screen-jobs/{job_id}/export")
        log.print(f"GET /screen-jobs/{job_id}/export -> status: {export_resp.status_code}, lines={len(export_resp.text.splitlines())}")

    if test_db.exists():
        test_db.unlink()
    log.print()


# -----------------------------------------------------------------------------
# SECTION K: BLIND-MODE PRIVACY LEAK SCAN
# -----------------------------------------------------------------------------

def run_section_k(log: DualLogger):
    log.print("=" * 80)
    log.print("SECTION K. BLIND-MODE PRIVACY LEAK SCAN")
    log.print(">>> Verification of PII stripping in blind mode across API endpoints")
    log.print("=" * 80)

    import io
    import json
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from Backend.main import app
    from NLP_Engine.jobs.job_store import JobStore
    from NLP_Engine.jobs.job_service import JobService

    test_db = REPO_ROOT / "cache" / "verify_blind.db"
    if test_db.exists():
        test_db.unlink()

    store = JobStore(db_path=test_db)
    service = JobService(store=store)

    with patch("Backend.main.job_service", service):
        client = TestClient(app)
        jd_content = "Software Engineer position with Python experience."
        resume_text = "Johnathan Doe-Smith\nEmail: john.doe@example.com\nPhone: +1-555-123-4567\nExperience: Senior Engineer at Acme Corp"

        files = [("files", ("John_Doe_Resume.txt", io.BytesIO(resume_text.encode("utf-8")), "text/plain"))]
        data = {"job_text": jd_content, "blind_mode": "true"}

        submit_resp = client.post("/screen-jobs", data=data, files=files)
        job_id = submit_resp.json().get("job_id")

        results_resp = client.get(f"/screen-jobs/{job_id}/results?blind_mode=true")
        results_str = json.dumps(results_resp.json())

        leaks = []
        for forbidden in ["Johnathan", "Doe-Smith", "john.doe@example.com", "555-123-4567", "John_Doe_Resume"]:
            if forbidden in results_str:
                leaks.append(forbidden)

        if leaks:
            log.print(f"FAILED: Blind mode leaked sensitive tokens: {leaks}")
        else:
            log.print("PASSED: Zero PII leaks detected in blind-mode results.")
            cands = results_resp.json().get("candidates", [])
            if cands:
                log.print(f"Display Name Scrubbed To: {cands[0].get('display_name')}")

    if test_db.exists():
        test_db.unlink()
    log.print()


# -----------------------------------------------------------------------------
# MAIN RUNNER
# -----------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="HireVision Comprehensive Verification Suite")
    parser.add_argument("--sections", default="A,B,C,D,E,F,G,H,I,J,K", help="Comma-separated list of sections to run (e.g. A,B,C,D,E,F,G,H,I,J,K)")
    parser.add_argument("--skip-clone", action="store_true", help="Skip clean-clone git test run in Section G")
    args = parser.parse_args()

    active_sections = {s.strip().upper() for s in args.sections.split(",") if s.strip()}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"run_{timestamp}.txt"
    report_path = REPO_ROOT / "verification" / report_filename

    log = DualLogger(str(report_path))
    log.print(f"HireVision Comprehensive Verification Suite")
    log.print(f"Timestamp:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.print(f"Report File:     {report_path}")
    log.print(f"Active Sections: {', '.join(sorted(list(active_sections)))}")
    log.print(f"Skip Clone Run:  {args.skip_clone}")
    log.print()

    try:
        if "A" in active_sections:
            run_section_a(log)
        if "B" in active_sections:
            run_section_b(log)
        if "C" in active_sections:
            run_section_c(log)
        if "D" in active_sections:
            run_section_d(log)
        if "E" in active_sections:
            run_section_e(log)
        if "F" in active_sections:
            run_section_f(log)
        if "G" in active_sections:
            run_section_g(log, skip_clone=args.skip_clone)
        if "H" in active_sections:
            run_section_h(log)
        if "I" in active_sections:
            run_section_i(log)
        if "J" in active_sections:
            run_section_j(log)
        if "K" in active_sections:
            run_section_k(log)
    except Exception as e:
        log.print(f"FATAL ERROR during verification execution: {e}")
        log.print(traceback.format_exc())

    # Final Integrity Section
    content_bytes = log.get_content_bytes_so_far()
    report_sha256 = hashlib.sha256(content_bytes).hexdigest()

    try:
        head_res = subprocess.run(["git", "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        git_head = head_res.stdout.strip()
    except Exception:
        git_head = "UNKNOWN"

    log.print("=" * 80)
    log.print("VERIFICATION RUN INTEGRITY & METADATA")
    log.print("=" * 80)
    log.print(f"Report File:                     {report_path}")
    log.print(f"Report SHA-256 (content so far): {report_sha256}")
    log.print(f"Git HEAD Hash:                   {git_head}")
    log.print("=" * 80)

    log.close()


if __name__ == "__main__":
    main()
