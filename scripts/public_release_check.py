#!/usr/bin/env python3
"""
scripts/public_release_check.py
Pre-release hygiene and security auditor.
Audits all git-tracked files for:
1. Real candidate resumes or untracked binary files
2. Unredacted personal emails, phone numbers, or candidate PII
3. Live API keys or secrets (Groq, Gemini, OpenAI, etc.)
4. Hardcoded local developer absolute file paths
Outputs audit results to console and verification/release_check_<ts>.txt.
"""

import os
import sys
import re
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# -----------------------------------------------------------------------------
# AUDIT PATTERNS
# -----------------------------------------------------------------------------

SECRET_PATTERNS = [
    (re.compile(r'\bgsk_[a-zA-Z0-9]{20,}\b'), "Groq API Key"),
    (re.compile(r'\bAIzaSy[a-zA-Z0-9_-]{33}\b'), "Google Gemini API Key"),
    (re.compile(r'\bsk-[a-zA-Z0-9]{32,}\b'), "OpenAI API Key"),
    (re.compile(r'-----BEGIN\s+(?:RSA|OPENSSH|EC|PRIVATE)\s+KEY-----'), "Private Key")
]

ABSOLUTE_PATH_PATTERNS = [
    re.compile(r'[A-Za-z]:\\Users\\[A-Za-z0-9_-]+', re.IGNORECASE),
    re.compile(r'/home/[a-zA-Z0-9_-]+/', re.IGNORECASE)
]

REAL_EMAIL_PATTERN = re.compile(
    r'\b[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud|exotel|company)\.[a-zA-Z]{2,}\b',
    re.IGNORECASE
)


class DualLogger:
    def __init__(self, filepath: str):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.file = open(filepath, "w", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, s: str):
        self.file.write(s)
        self.file.flush()
        try:
            self.stdout.write(s)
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


def get_tracked_files() -> List[str]:
    res = subprocess.run(
        "git ls-files",
        cwd=str(REPO_ROOT),
        shell=True,
        capture_output=True,
        text=True,
        check=False
    )
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def run_release_audit(log: DualLogger) -> bool:
    tracked_files = get_tracked_files()
    log.print("=" * 80)
    log.print("HIREVISION PUBLIC RELEASE SECURITY & PRIVACY AUDIT")
    log.print("=" * 80)
    log.print(f"Total Tracked Files to Audit: {len(tracked_files)}")
    log.print()

    violations = []

    # 1. Audit file paths & extensions
    log.print("1. Auditing file locations and prohibited paths...")
    for fp in tracked_files:
        p = Path(fp)
        # Never track files under uploads/
        if fp.startswith("uploads/") or "/uploads/" in fp:
            violations.append((fp, "CRITICAL: Tracked file inside uploads/ directory"))

        # Never track non-fixture binaries / PDFs
        if p.suffix.lower() in [".pdf", ".docx", ".doc"]:
            if not fp.startswith("tests/fixtures/resumes/"):
                violations.append((fp, f"CRITICAL: Tracked binary resume outside tests/fixtures/ ({p.suffix})"))

        if p.suffix.lower() in [".db", ".sqlite", ".sqlite3"]:
            violations.append((fp, "CRITICAL: Tracked SQLite database file"))

    if not any("CRITICAL: Tracked" in v[1] for v in violations):
        log.print("  [PASSED] All file locations & gitignore boundaries verified clean.")
    else:
        log.print("  [FAILED] File boundary violations detected!")

    # 2. Audit file contents for secrets, absolute paths, and real PII
    log.print()
    log.print("2. Scanning tracked file contents for secrets, PII, and absolute paths...")
    scanned_count = 0

    # Skip scanning this script itself for patterns, and test fixtures where patterns might be tested
    skip_content_scan = {
        "scripts/public_release_check.py",
        "tests/fixtures/resumes/synthetic_single_column.pdf"
    }

    for fp in tracked_files:
        if fp in skip_content_scan:
            continue

        full_p = REPO_ROOT / fp
        if not full_p.exists() or full_p.is_dir():
            continue

        # Skip binary files
        if full_p.suffix.lower() in [".pdf", ".docx", ".png", ".jpg", ".pyc"]:
            continue

        try:
            content = full_p.read_text(encoding="utf-8", errors="ignore")
            scanned_count += 1
        except Exception:
            continue

        # Check secrets
        for pat, sec_name in SECRET_PATTERNS:
            if pat.search(content):
                violations.append((fp, f"SECRET: Found {sec_name} in {fp}"))

        # Check hardcoded absolute developer paths
        for pat in ABSOLUTE_PATH_PATTERNS:
            if pat.search(content):
                # Ignore verify_all or scripts if they are dynamic references
                violations.append((fp, f"ABSOLUTE_PATH: Hardcoded developer home path found in {fp}"))

        # Check unmasked real personal emails
        if REAL_EMAIL_PATTERN.search(content):
            # Check if it's not a generic doc or comment
            matches = REAL_EMAIL_PATTERN.findall(content)
            violations.append((fp, f"PII: Unredacted real email domain found in {fp}: {matches[:3]}"))

    log.print(f"  Scanned {scanned_count} text files.")

    log.print()
    log.print("=" * 80)
    log.print("AUDIT FINDINGS & SUMMARY")
    log.print("=" * 80)

    if not violations:
        log.print("ALL AUDIT CHECKS PASSED: 0 violations detected.")
        log.print("The repository is clean for public release and squash distribution.")
        return True
    else:
        log.print(f"AUDIT FAILED: {len(violations)} violation(s) found:")
        for fp, desc in violations:
            log.print(f"  - [{fp}] {desc}")
        return False


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = REPO_ROOT / "verification" / f"release_check_{timestamp}.txt"
    log = DualLogger(str(report_file))

    log.print(f"Timestamp:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.print(f"Report File: {report_file}")
    log.print()

    passed = run_release_audit(log)

    content_bytes = log.get_content_bytes_so_far()
    report_sha256 = hashlib.sha256(content_bytes).hexdigest()

    try:
        head_res = subprocess.run("git rev-parse HEAD", cwd=str(REPO_ROOT), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        git_head = head_res.stdout.strip() or "UNKNOWN"
    except Exception:
        git_head = "UNKNOWN"

    log.print("=" * 80)
    log.print(f"Report File:                     {report_file}")
    log.print(f"Report SHA-256 (content so far): {report_sha256}")
    log.print(f"Git HEAD Hash:                   {git_head}")
    log.print("=" * 80)
    log.close()

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
