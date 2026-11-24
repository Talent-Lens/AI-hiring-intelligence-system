#!/usr/bin/env python3
"""
scripts/investigate_legacy_drift.py
Runs legacy matching on 3 resumes across historical commits using git worktrees.
Outputs commit, required skills with weights, matched, missing, mandatory missing,
rule, semantic, base, experience bonus, mandatory bonus, penalty multiplier, final.
"""
import os
import sys
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

COMMITS = ["e1941d0", "05bb0b5", "7fceec2", "6f23e57", "24ca4f5", "HEAD"]
RESUMES = [
    REPO_ROOT / "uploads" / "Pranjal_Dalal_Resume_AgenticAI.docx",
    REPO_ROOT / "uploads" / "Pranjal_Dalal_Resume_Exotel.docx",
    REPO_ROOT / "uploads" / "Prashant_resume.pdf"
]
JD_PATH = REPO_ROOT / "tests" / "fixtures" / "jds" / "backend_engineer.txt"

RUNNER_SCRIPT = """
import sys
import json
from pathlib import Path

repo_root = Path(sys.argv[1])
sys.path.insert(0, str(repo_root))

jd_file = Path(sys.argv[2])
jd_text = jd_file.read_text(encoding="utf-8")

from NLP_Engine.job_parser import build_job_data
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.matcher import match_resume_to_job

job_data = build_job_data(jd_text)
skill_weights = job_data.get("skill_weights", {})
req_skills = sorted(list(skill_weights.keys()))
mandatory_skills = [s for s, w in skill_weights.items() if w == 3]

results = []
for r_arg in sys.argv[3:]:
    r_path = Path(r_arg)
    resume_data = parse_resume(str(r_path), required_skills=job_data.get("required_skills", req_skills))
    match_res = match_resume_to_job(job_data, resume_data)
    
    missing_req = match_res.get("missing_required", [])
    matched_req = match_res.get("matched_required", [])
    mand_missing = [s for s in missing_req if s in mandatory_skills]
    mand_bonus = 0.05 if mandatory_skills and len(mand_missing) == 0 else 0.0
    
    expl = match_res.get("explanation", {})
    pen_mult = expl.get("penalty_multiplier", 1.0)
    
    weights_str = ", ".join(f"{s}:{skill_weights.get(s, 2)}" for s in req_skills)
    
    results.append({
        "file": r_path.name,
        "req_weights": weights_str,
        "matched": ", ".join(matched_req),
        "missing": ", ".join(missing_req),
        "mand_missing": ", ".join(mand_missing),
        "rule": match_res.get("rule_score", 0.0),
        "semantic": match_res.get("semantic_score", 0.0),
        "base": match_res.get("base_score", 0.0),
        "exp_bonus": match_res.get("experience_bonus", 0.0),
        "mand_bonus": mand_bonus,
        "penalty_mult": pen_mult,
        "final": match_res.get("final_score", 0.0)
    })

print(json.dumps(results))
"""

def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = REPO_ROOT / "verification" / f"legacy_drift_{timestamp}.txt"
    
    rows = []
    
    for commit in COMMITS:
        print(f"Evaluating commit: {commit}...")
        if commit == "HEAD":
            wt_dir = REPO_ROOT
            cleanup = False
        else:
            wt_dir = REPO_ROOT / f"_wt_{commit}"
            cleanup = True
            if wt_dir.exists():
                subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=str(REPO_ROOT), check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if wt_dir.exists():
                    shutil.rmtree(str(wt_dir), ignore_errors=True)
            subprocess.run(["git", "worktree", "add", "--detach", str(wt_dir), commit], cwd=str(REPO_ROOT), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        try:
            cmd = [
                sys.executable,
                "-c",
                RUNNER_SCRIPT,
                str(wt_dir),
                str(JD_PATH),
                str(RESUMES[0]),
                str(RESUMES[1]),
                str(RESUMES[2])
            ]
            res = subprocess.run(cmd, cwd=str(wt_dir), capture_output=True, text=True, check=True)
            data = json.loads(res.stdout.strip())
            for item in data:
                rows.append({
                    "commit": commit,
                    "file": item["file"],
                    "req_weights": item["req_weights"],
                    "matched": item["matched"],
                    "missing": item["missing"],
                    "mand_missing": item["mand_missing"],
                    "rule": item["rule"],
                    "semantic": item["semantic"],
                    "base": item["base"],
                    "exp_bonus": item["exp_bonus"],
                    "mand_bonus": item["mand_bonus"],
                    "penalty_mult": item["penalty_mult"],
                    "final": item["final"]
                })
        except Exception as e:
            print(f"Error evaluating commit {commit}: {e}", file=sys.stderr)
            if hasattr(e, "stderr"):
                print(e.stderr, file=sys.stderr)
        finally:
            if cleanup and wt_dir.exists():
                subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=str(REPO_ROOT), check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if wt_dir.exists():
                    shutil.rmtree(str(wt_dir), ignore_errors=True)

    header = (
        f"{'Commit':<10} | {'File':<35} | {'Rule':<7} | {'Semantic':<8} | {'Base':<7} | "
        f"{'ExpBonus':<8} | {'MandBonus':<9} | {'Penalty':<7} | {'Final':<7} | "
        f"{'MandMissing':<25} | {'Matched':<35} | {'Missing':<35} | {'Required Skills with Weights'}"
    )
    lines = [
        "=" * 220,
        "LEGACY SCORE DRIFT INVESTIGATION: backend_engineer.txt",
        "=" * 220,
        "CAUSE ANALYSIS:",
        "1. In early commits (e1941d0..24ca4f5), docx parsing returned empty text causing rule=0 for docx resumes.",
        "2. When golden baselines were captured, bullet points under 'Requirements:' did not trigger mandatory weighting (weight=3);",
        "   all skills had equal default weight (2) and mandatory_skills was empty, resulting in penalty_multiplier=1.0.",
        "3. Commit d31cd54 introduced sentence_context tracking and expanded MANDATORY_KEYWORDS to include 'requirements',",
        "   which set all 8 requirements to weight=3 (mandatory). Candidates missing 3/8 or 4/8 mandatory skills thus incurred",
        "   tiered penalties (0.8 and 0.6).",
        "4. Concepts from Responsibilities (e.g. 'microservices') were also included in skill_weights.",
        "   With 'legacy_include_concepts: false' in config/scoring.yaml, concept phrases are excluded from the legacy rule score",
        "   and mandatory penalties, while remaining visible in displays and candidate insights.",
        "=" * 220,
        header,
        "-" * 220
    ]
    
    for r in rows:
        lines.append(
            f"{r['commit']:<10} | {r['file'][:35]:<35} | {r['rule']:<7.4f} | {r['semantic']:<8.4f} | {r['base']:<7.4f} | "
            f"{r['exp_bonus']:<8.4f} | {r['mand_bonus']:<9.4f} | {r['penalty_mult']:<7.4f} | {r['final']:<7.4f} | "
            f"{r['mand_missing'][:25]:<25} | {r['matched'][:35]:<35} | {r['missing'][:35]:<35} | {r['req_weights']}"
        )
    lines.append("=" * 220)
    
    content = "\n".join(lines) + "\n"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(content, encoding="utf-8")
    print(content)
    print(f"Wrote results to {out_file}")

if __name__ == "__main__":
    main()
