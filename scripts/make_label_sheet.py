#!/usr/bin/env python3
"""
scripts/make_label_sheet.py
Generates a blind label sheet CSV for human calibration without revealing candidate identities.
Columns: id, jd_id, label [hire|maybe|no], notes.
Writes a separate gitignored key mapping file (in data/) for deanonymization.
"""
import os
import sys
import csv
import json
import hashlib
import argparse
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def generate_blind_label_sheet(resumes_dir: Path, jd_path: Path, out_csv: Path, key_out: Path = None):
    if not resumes_dir.exists():
        print(f"Error: Resumes directory '{resumes_dir}' does not exist.")
        sys.exit(1)
    if not jd_path.exists():
        print(f"Error: JD file '{jd_path}' does not exist.")
        sys.exit(1)

    jd_id = jd_path.stem
    valid_exts = {".pdf", ".docx", ".txt"}
    resume_files = sorted([f for f in resumes_dir.iterdir() if f.suffix.lower() in valid_exts])

    if not resume_files:
        print(f"No resume files found in '{resumes_dir}'.")
        sys.exit(1)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not key_out:
        key_out = REPO_ROOT / "data" / f"label_key_{jd_id}_{ts}.json"
    key_out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    key_mapping = {}

    for idx, f in enumerate(resume_files):
        # Stable anonymous ID
        blind_id = f"cand_{idx+1:03d}"
        rows.append({
            "id": blind_id,
            "jd_id": jd_id,
            "label": "",  # To be filled by recruiter: hire, maybe, or no
            "notes": ""
        })
        key_mapping[blind_id] = {
            "file_name": f.name,
            "file_path": str(f.resolve()),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        }

    # Write blind CSV
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["id", "jd_id", "label", "notes"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Write private key mapping (gitignored path in data/)
    with open(key_out, "w", encoding="utf-8") as kf:
        json.dump(key_mapping, kf, indent=2)

    print(f"Generated blind label sheet ({len(rows)} candidates) -> {out_csv}")
    print(f"Private key file saved to gitignored path -> {key_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Blind Recruiter Label Sheet")
    parser.add_argument("--resumes-dir", required=True, help="Path to resumes folder")
    parser.add_argument("--jd", required=True, help="Path to JD file (.txt)")
    parser.add_argument("--out", default="data/label_sheet.csv", help="Destination blind CSV")
    parser.add_argument("--key-out", default=None, help="Destination key mapping JSON (gitignored)")
    args = parser.parse_args()

    generate_blind_label_sheet(Path(args.resumes_dir), Path(args.jd), Path(args.out), Path(args.key_out) if args.key_out else None)
