#!/usr/bin/env python3
"""
scripts/generate_tenure_golden.py
Generates local, gitignored tenure expectations for private resumes in uploads/.
"""
import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.experience_extractor import calculate_total_experience

UPLOADS_DIR = ROOT_DIR / "uploads"
OUT_FILE = ROOT_DIR / "tests" / "private_tenure_golden.json"

def main():
    if not UPLOADS_DIR.exists():
        print("uploads/ directory does not exist. Skipping.")
        return

    files = sorted([f for f in UPLOADS_DIR.iterdir() if f.suffix.lower() in [".pdf", ".docx"]])
    if not files:
        print("No files found in uploads/. Skipping.")
        return

    golden = {}
    for f in files:
        raw_text = extract_text_from_file(str(f))
        calc = calculate_total_experience(raw_text)
        golden[f.name] = {
            "years": calc.get("years"),
            "tenure_range_years": calc.get("tenure_range_years"),
            "source": calc.get("source"),
            "year_only_dates": calc.get("year_only_dates", False),
            "date_strings": calc.get("date_strings") or []
        }

    OUT_FILE.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"Generated tenure golden for {len(golden)} files at: {OUT_FILE}")

if __name__ == "__main__":
    main()
