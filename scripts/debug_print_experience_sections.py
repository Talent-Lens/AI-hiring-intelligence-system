#!/usr/bin/env python3
"""
scripts/debug_print_experience_sections.py
Extracts and prints the first 20 lines of the experience section for 3 resume profiles:
(1) One with 'Present'
(2) One with Training/no work exp section
(3) One two-column ML resume
"""
import sys
import re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.utils import extract_text_from_file

section_headers = [
    ("EXP",      r"(?m)^[\s•\-\d\.]*(?:WORK EXPERIENCE|PROFESSIONAL EXPERIENCE|EMPLOYMENT HISTORY|WORK HISTORY|EXPERIENCE|INTERNSHIPS?|TRAINING|TRAINEESHIP|APPRENTICESHIP)\b"),
    ("EDU",      r"(?m)^[\s•\-\d\.]*(?:EDUCATION|ACADEMIC BACKGROUND|SCHOLASTIC|ACADEMIC QUALIFICATIONS)\b"),
    ("PROJECTS", r"(?m)^[\s•\-\d\.]*(?:PROJECTS|PERSONAL PROJECTS|ACADEMIC PROJECTS)\b"),
    ("SKILLS",   r"(?m)^[\s•\-\d\.]*(?:SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES)\b"),
    ("SUMMARY",  r"(?m)^[\s•\-\d\.]*(?:SUMMARY|OBJECTIVE|PROFILE|ABOUT ME|CAREER OBJECTIVE)\b"),
    ("CERTS",    r"(?m)^[\s•\-\d\.]*(?:CERTIFICATIONS?|CERTIFICATES?|COURSES?|LICENSES?)\b"),
]

def print_section(p: Path, label: str):
    text = extract_text_from_file(str(p))
    norm_text = (text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-"))
    
    found_headers = []
    for tag, pattern in section_headers:
        for m in re.finditer(pattern, norm_text, re.IGNORECASE):
            found_headers.append((m.start(), tag))
    found_headers.sort()

    segments = []
    if not found_headers:
        segments.append(("UNKNOWN", norm_text))
    else:
        if found_headers[0][0] > 0:
            segments.append(("HEADERLESS", norm_text[:found_headers[0][0]]))
        for i, (start_idx, tag) in enumerate(found_headers):
            end_idx = found_headers[i + 1][0] if i + 1 < len(found_headers) else len(norm_text)
            segments.append((tag, norm_text[start_idx:end_idx]))

    print("=" * 80)
    print(f"FILE: {p.name} [{label}]")
    print("=" * 80)
    exp_seg = None
    for tag, seg in segments:
        if tag == "EXP":
            exp_seg = seg
            break
    if exp_seg:
        lines = exp_seg.strip().splitlines()[:20]
        print(f"EXP SECTION (First {len(lines)} lines):")
        for line in lines:
            print(f"  {line}")
    else:
        print("NO 'EXP' SECTION FOUND. Sections identified:")
        for tag, _ in segments:
            print(f"  - {tag}")
        print("\nFull Text Preview (First 20 lines):")
        for line in norm_text.strip().splitlines()[:20]:
            print(f"  {line}")
    print("")

def main():
    uploads_dir = Path("uploads")
    if not uploads_dir.exists():
        print("uploads/ directory not found.")
        return

    files = sorted([f for f in uploads_dir.iterdir() if f.suffix.lower() in (".pdf", ".docx")])
    present_file = None
    training_file = None
    ml_file = None

    for f in files:
        txt = extract_text_from_file(str(f))
        if not present_file and "present" in txt.lower() and f.suffix.lower() == ".docx":
            present_file = f
        if not training_file and ("objective" in txt.lower() or "training" in txt.lower()) and "work experience" not in txt.lower() and "experience\nai/ml" not in txt.lower() and f.suffix.lower() == ".pdf":
            training_file = f
        if not ml_file and "machine learning architect" in txt.lower():
            ml_file = f

    if present_file:
        print_section(present_file, "With 'Present'")
    if training_file:
        print_section(training_file, "Training Section / No Work Exp")
    if ml_file:
        print_section(ml_file, "Two-column ML Resume")

if __name__ == "__main__":
    main()
