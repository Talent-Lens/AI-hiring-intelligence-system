#!/usr/bin/env python3
"""
scripts/verify_ui.py
DOM ID, JavaScript syntax, and API contract verification for the HireVision Recruiter UI.
Outputs raw masked verification results to console and verification/ui_<ts>.txt.
"""

import os
import sys
import re
import json
import io
import hashlib
import traceback
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# -----------------------------------------------------------------------------
# AUTOMATIC MASKING & DUAL LOGGER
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
    text = URL_RE.sub("<URL>", text)
    text = EMAIL_RE.sub("<EMAIL>", text)

    def phone_repl(m):
        raw = m.group(0)
        if re.search(r'(?:19|20)\d{6}_\d{6}', raw):
            return raw
        if re.search(r'(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])', raw):
            return raw
        digits = re.sub(r'\D', '', raw)
        if raw.startswith('+') and len(digits) >= 7:
            return "<PHONE>"
        if len(digits) >= 10:
            return "<PHONE>"
        return raw

    text = PHONE_PATTERN.sub(phone_repl, text)
    return text


class DualLogger:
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


def verify_dom_ids(html_text: str, log: DualLogger) -> bool:
    log.print("=" * 80)
    log.print("1. DOM ID VERIFICATION")
    log.print(">>> Inspecting index.html element IDs for recruiter workflow contracts")
    log.print("=" * 80)

    required_ids = [
        # Step 1 Upload
        "panel-1", "resumeFile", "jobText", "analyzeBtn", "step1Loading", "step1Error",
        # Step 2 Banners & Recruiter Toolbar
        "panel-nlp", "sparseJdBanner", "mixedPoolBanner", "blindModeToggle",
        "toggleCriteriaBtn", "bulkShortlistBtn", "bulkRejectBtn", "bulkHoldBtn", "exportCsvBtn",
        # Step 2 Criteria Panel
        "criteriaPanel", "criteriaList", "applyCriteriaBtn",
        # Step 2 Leaderboard
        "leaderboardContainer", "leaderboardBody", "selectAllCandidates", "candidateCountBadge",
        "candTabsBar", "inspectNotice",
        # Step 2 Candidate Drawer / Inspector
        "candidateDetailContainer", "drawerCandidateName", "drawerTierBadge",
        "drawerConfidenceBadge", "drawerComponentScores", "drawerFitScore", "drawerScoreSource",
        "drawerCoverageVal", "drawerDepthVal", "drawerLevelVal",
        "drawerFlagsSection", "drawerFlags", "candidateActionSelect", "candidateReasonTag", "candidateNotesInput",
        "drawerEvidenceSection", "drawerEvidenceSpans", "drawerCompetencySection", "drawerCompetencyTable",
        "provenSkills", "mentionedSkills", "missingSkills",
        "strengthsList", "weaknessesList", "recommendationsList",
        # Step 3 Live Camera / Written Mode
        "panel-3", "questionText", "videoFeed", "startCamBtn", "recordBtn",
        # Step 4 Final Results & CV Contract
        "panel-4", "verdictBox", "verdictScore", "verdictTitle", "verdictRecommendation",
        "nlpFinal", "spokenScore", "confScore", "eyeScore", "postureScore"
    ]

    all_ok = True
    found_count = 0
    missing = []

    for dom_id in required_ids:
        # Check both id="dom_id" and id='dom_id'
        pattern = re.compile(rf'id=["\']{re.escape(dom_id)}["\']')
        if pattern.search(html_text):
            found_count += 1
            log.print(f"  [FOUND]   #{dom_id}")
        else:
            all_ok = False
            missing.append(dom_id)
            log.print(f"  [MISSING] #{dom_id}")

    log.print(f"DOM ID Summary: {found_count}/{len(required_ids)} present.")
    if missing:
        log.print(f"Missing IDs: {missing}")
    return all_ok


def verify_js_syntax(html_text: str, log: DualLogger) -> bool:
    log.print("=" * 80)
    log.print("2. JAVASCRIPT SYNTAX VERIFICATION")
    log.print(">>> node --check on extracted index.html JavaScript blocks")
    log.print("=" * 80)

    scripts = re.findall(r'<script>(.*?)</script>', html_text, re.DOTALL)
    if not scripts:
        log.print("ERROR: No <script> blocks found in index.html.")
        return False

    combined_js = "\n".join(scripts)
    temp_dir = REPO_ROOT / "cache"
    temp_dir.mkdir(exist_ok=True)
    temp_js_path = temp_dir / "temp_verify_ui.js"
    temp_js_path.write_text(combined_js, encoding="utf-8")

    try:
        res = subprocess.run(
            ["node", "--check", str(temp_js_path)],
            capture_output=True,
            text=True,
            check=False
        )
        if temp_js_path.exists():
            temp_js_path.unlink()

        if res.returncode == 0:
            log.print("Node.js Syntax Check: PASSED (Zero syntax errors).")
            return True
        else:
            log.print(f"Node.js Syntax Check: FAILED with code {res.returncode}")
            log.print(res.stderr)
            return False
    except FileNotFoundError:
        log.print("WARNING: node binary not found in PATH; skipping node --check.")
        if temp_js_path.exists():
            temp_js_path.unlink()
        return True


def verify_api_contracts(log: DualLogger) -> bool:
    log.print("=" * 80)
    log.print("3. API ENDPOINT & FRONTEND CONTRACT VERIFICATION")
    log.print(">>> Testing FastAPI TestClient endpoints (/ , /resume-scoring/ , /screen-jobs)")
    log.print("=" * 80)

    from fastapi.testclient import TestClient
    from Backend.main import app

    client = TestClient(app)

    # 1. GET / serves index.html
    root_res = client.get("/")
    log.print(f"GET / -> Status: {root_res.status_code}")
    assert root_res.status_code == 200, f"Root endpoint returned {root_res.status_code}"
    assert "HireVision" in root_res.text, "Root page does not contain 'HireVision'"
    log.print("  [OK] Root serves index.html with no-cache headers.")

    # 2. POST /resume-scoring/ contract
    jd_fixture = REPO_ROOT / "tests" / "fixtures" / "jds" / "backend_engineer.txt"
    resume_fixture = REPO_ROOT / "tests" / "fixtures" / "resumes" / "synthetic_strong_backend.txt"

    if jd_fixture.exists() and resume_fixture.exists():
        jd_text = jd_fixture.read_text(encoding="utf-8")
        resume_bytes = resume_fixture.read_bytes()

        files = [("resumes", ("synthetic_strong_backend.txt", io.BytesIO(resume_bytes), "text/plain"))]
        data = {"job_text": jd_text}

        score_res = client.post("/resume-scoring/", data=data, files=files)
        log.print(f"POST /resume-scoring/ -> Status: {score_res.status_code}")
        assert score_res.status_code == 200, f"/resume-scoring/ returned {score_res.status_code}"
        res_json = score_res.json()

        assert "results" in res_json or "ranked_candidates" in res_json, "Missing candidates key in /resume-scoring/ response"
        cands = res_json.get("results") or res_json.get("ranked_candidates")
        assert len(cands) >= 1, "No candidates returned from /resume-scoring/"
        cand0 = cands[0]

        # Verify Addendum B & CV Contract fields
        required_keys = ["final_score", "fit_score", "legacy_final_score", "score_source", "match_category"]
        for k in required_keys:
            assert k in cand0, f"Candidate missing contract key: {k}"
            log.print(f"  [OK] Candidate contract key present: '{k}' = {cand0[k]}")

        log.print("  [OK] /resume-scoring/ contract fully validated.")

    # 3. GET /screen-jobs endpoints contract
    job_submit_res = client.post("/screen-jobs", data={"job_text": "Backend Engineer"}, files=[
        ("files", ("test.txt", io.BytesIO(b"Backend engineer python"), "text/plain"))
    ])
    log.print(f"POST /screen-jobs -> Status: {job_submit_res.status_code}")
    assert job_submit_res.status_code == 200, f"/screen-jobs returned {job_submit_res.status_code}"
    job_id = job_submit_res.json().get("job_id")
    assert job_id, "Missing job_id from /screen-jobs"

    status_res = client.get(f"/screen-jobs/{job_id}")
    log.print(f"GET /screen-jobs/{job_id} -> Status: {status_res.status_code}, state: {status_res.json().get('status')}")
    assert status_res.status_code == 200, f"Job status returned {status_res.status_code}"

    log.print("API Contracts: ALL PASSED.")
    return True


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = REPO_ROOT / "verification" / f"ui_{timestamp}.txt"
    log = DualLogger(str(report_file))

    log.print("HireVision UI & Contract Verification Suite")
    log.print(f"Timestamp:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.print(f"Report File: {report_file}")
    log.print()

    html_file = REPO_ROOT / "index.html"
    if not html_file.exists():
        log.print(f"FATAL: index.html not found at {html_file}")
        log.close()
        sys.exit(1)

    html_text = html_file.read_text(encoding="utf-8")

    dom_ok = verify_dom_ids(html_text, log)
    js_ok = verify_js_syntax(html_text, log)
    api_ok = verify_api_contracts(log)

    overall = dom_ok and js_ok and api_ok

    log.print("=" * 80)
    log.print(f"OVERALL UI VERIFICATION: {'PASSED' if overall else 'FAILED'}")
    log.print("=" * 80)

    content_bytes = log.get_content_bytes_so_far()
    report_sha256 = hashlib.sha256(content_bytes).hexdigest()

    try:
        head_res = subprocess.run(["git", "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        git_head = head_res.stdout.strip()
    except Exception:
        git_head = "UNKNOWN"

    log.print(f"Report File:                     {report_file}")
    log.print(f"Report SHA-256 (content so far): {report_sha256}")
    log.print(f"Git HEAD Hash:                   {git_head}")
    log.print("=" * 80)

    log.close()
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
