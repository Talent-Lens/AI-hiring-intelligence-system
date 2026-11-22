import sys
import re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.experience_extractor import calculate_total_experience, get_reference_date

section_headers = [
    ("EXP",      r"(?m)^[\s•\-\d\.]*(?:WORK EXPERIENCE|PROFESSIONAL EXPERIENCE|EMPLOYMENT HISTORY|WORK HISTORY|EXPERIENCE|INTERNSHIPS?|TRAINING|TRAINEESHIP|APPRENTICESHIP)\b"),
    ("EDU",      r"(?m)^[\s•\-\d\.]*(?:EDUCATION|ACADEMIC BACKGROUND|SCHOLASTIC|ACADEMIC QUALIFICATIONS)\b"),
    ("PROJECTS", r"(?m)^[\s•\-\d\.]*(?:PROJECTS|PERSONAL PROJECTS|ACADEMIC PROJECTS)\b"),
    ("SKILLS",   r"(?m)^[\s•\-\d\.]*(?:SKILLS|TECHNICAL SKILLS|CORE COMPETENCIES)\b"),
    ("SUMMARY",  r"(?m)^[\s•\-\d\.]*(?:SUMMARY|OBJECTIVE|PROFILE|ABOUT ME|CAREER OBJECTIVE)\b"),
    ("CERTS",    r"(?m)^[\s•\-\d\.]*(?:CERTIFICATIONS?|CERTIFICATES?|COURSES?|LICENSES?)\b"),
]

def analyze_file(p: Path):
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

    calc = calculate_total_experience(text)
    date_details = calc.get("date_details") or []
    if date_details:
        date_section_map = [f"{item['date']} ({item['section']})" for item in date_details]
    else:
        matched_dates = calc.get("date_strings") or []
        date_section_map = []
        for d in matched_dates:
            sec_found = "UNKNOWN"
            for tag, seg in segments:
                if tag in ("EDU", "CERTS"):
                    continue
                if d in seg:
                    sec_found = tag
                    break
            date_section_map.append(f"{d} ({sec_found})")

    return {
        "filename": p.name,
        "years": calc.get("years"),
        "min": calc.get("tenure_range_years", [0, 0])[0],
        "max": calc.get("tenure_range_years", [0, 0])[1],
        "year_only": calc.get("year_only_dates"),
        "source": calc.get("source"),
        "dates_with_section": date_section_map,
        "text": text,
        "segments": segments
    }

uploads_dir = Path("uploads")
files = sorted([f for f in uploads_dir.iterdir() if f.suffix.lower() in [".pdf", ".docx"]])

print(f"{'File Name':<50} | {'Tenure':<6} | {'Min':<5} | {'Max':<5} | {'YrOnly':<6} | {'Source':<10} | {'Matched Dates (Section)'}")
print("-" * 120)
results = []
for f in files:
    r = analyze_file(f)
    results.append(r)
    dates_str = ", ".join(r["dates_with_section"]) if r["dates_with_section"] else "None"
    print(f"{r['filename']:<50} | {r['years']:<6.1f} | {r['min']:<5.1f} | {r['max']:<5.1f} | {str(r['year_only']):<6} | {r['source']:<10} | {dates_str}")
