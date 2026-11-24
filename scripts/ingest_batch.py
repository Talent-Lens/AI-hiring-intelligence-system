#!/usr/bin/env python3
"""
scripts/ingest_batch.py
Batch ingestion tool: evaluates a folder of model reply JSONs against corresponding resumes
and a job description using evaluate_from_reply and build_decision, producing a combined
verification report.
"""
import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.matcher import match_resume_to_job
from NLP_Engine.job_parser import build_job_data
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.experience_extractor import calculate_total_experience
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.evaluation.candidate_evaluator import evaluate_from_reply, strip_markdown_fences_and_prose
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config


def ingest_batch(replies_dir: Path, resumes_dir: Path, jd_path: Path, out_file: Path = None):
    if not replies_dir.exists():
        print(f"Error: replies directory '{replies_dir}' does not exist.")
        sys.exit(1)
    if not resumes_dir.exists():
        print(f"Error: resumes directory '{resumes_dir}' does not exist.")
        sys.exit(1)
    if not jd_path.exists():
        print(f"Error: JD file '{jd_path}' does not exist.")
        sys.exit(1)

    jd_text = jd_path.read_text(encoding="utf-8")
    job_data = build_job_data(jd_text)
    jd_profile = build_deterministic_profile(jd_text)
    rubric = RubricBuilder.select_rubric(jd_profile.role_family, jd_profile.seniority, jd_profile.title)
    merged_competencies = RubricBuilder.merge_competencies(
        jd_profile.stated_competencies, rubric, jd_profile.jd_sufficiency_score
    )
    scoring_cfg = load_scoring_config()

    reply_files = sorted(list(replies_dir.glob("*.json")))
    if not reply_files:
        print(f"No JSON reply files found in '{replies_dir}'.")
        return

    # Index resumes by stem and base filename
    resume_files = {}
    for rf in resumes_dir.iterdir():
        if rf.suffix.lower() in [".pdf", ".docx", ".txt"]:
            resume_files[rf.stem.lower()] = rf
            # Also stripped of common prefixes
            clean_stem = rf.stem.lower().replace("eval_", "").replace("synthetic_", "").replace("_prompt", "")
            resume_files[clean_stem] = rf

    results = []
    for rep in reply_files:
        stem = rep.stem.lower().replace("reply_", "").replace("eval_", "").replace("synthetic_", "")
        matched_res = resume_files.get(stem)
        if not matched_res:
            # Try fuzzy match
            for k, f in resume_files.items():
                if k in stem or stem in k:
                    matched_res = f
                    break

        if not matched_res:
            print(f"[Warning] Could not find matching resume for reply: {rep.name}")
            continue

        raw_resume = extract_text_from_file(str(matched_res))
        raw_reply_text = rep.read_text(encoding="utf-8")
        clean_json_str = strip_markdown_fences_and_prose(raw_reply_text)
        reply_dict = json.loads(clean_json_str)

        cand_eval = evaluate_from_reply(
            reply_json_or_dict=reply_dict,
            resume_text=raw_resume,
            jd_profile=jd_profile,
            merged_competencies=merged_competencies,
            verification_source="ingest_batch"
        )

        resume_data = parse_resume(str(matched_res), required_skills=job_data.get("required_skills", []))
        match_res = match_resume_to_job(job_data, resume_data)

        tenure_facts = calculate_total_experience(raw_resume)
        years = float(tenure_facts.get("years", resume_data.get("total_experience", 0.0)))
        tenure_range = tuple(tenure_facts.get("tenure_range_years", (years, years)))
        year_only = bool(tenure_facts.get("year_only_dates", False))
        source = str(tenure_facts.get("source", resume_data.get("experience_source", "none")))

        resume_facts = ResumeFacts(
            total_experience=years,
            tenure_range=(float(tenure_range[0]), float(tenure_range[1])),
            tenure_source=source,
            year_only_dates=year_only,
            raw_text=raw_resume
        )

        decision = build_decision(
            jd_profile=jd_profile,
            merged_competencies=merged_competencies,
            candidate_evaluation=cand_eval,
            resume_facts=resume_facts,
            legacy_result=match_res,
            engine_mode="llm",
            config=scoring_cfg
        )

        results.append({
            "reply_file": rep.name,
            "resume_file": matched_res.name,
            "tier": decision.recommendation.value,
            "fit_score": decision.fit_score,
            "confidence": decision.confidence.score,
            "confidence_label": decision.confidence.label,
            "coverage": decision.score_components.coverage,
            "depth_quality": decision.score_components.depth_quality,
            "level_fit": decision.score_components.level_fit,
            "legacy_signal": decision.score_components.legacy_signal,
            "caps": [c.cap_type for c in decision.caps_applied],
            "flags": [f.id for f in decision.flags]
        })

    # Format report
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out_file:
        out_file = REPO_ROOT / "verification" / f"ingest_batch_{ts}.txt"

    lines = [
        "=" * 120,
        f"BATCH INGESTION EVALUATION REPORT: {jd_path.name}",
        f"Timestamp: {ts} | Replies: {len(results)}",
        "=" * 120,
        f"{'Reply File':<30} | {'Resume File':<30} | {'Tier':<12} | {'FitScore':<8} | {'Conf':<6} | {'Caps Applied'}",
        "-" * 120
    ]
    for r in results:
        caps_str = ", ".join(r["caps"]) if r["caps"] else "none"
        lines.append(
            f"{r['reply_file'][:30]:<30} | {r['resume_file'][:30]:<30} | {r['tier']:<12} | "
            f"{r['fit_score']:<8.2f} | {r['confidence']:<6.2f} | {caps_str}"
        )
    lines.append("=" * 120)

    report_content = "\n".join(lines) + "\n"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report_content, encoding="utf-8")
    print(report_content)
    print(f"Wrote batch ingestion report to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Ingestion Evaluation Tool")
    parser.add_argument("--replies-dir", required=True, help="Directory containing LLM reply JSON files")
    parser.add_argument("--resumes-dir", required=True, help="Directory containing resumes")
    parser.add_argument("--jd", required=True, help="Path to job description text file")
    parser.add_argument("--out", default=None, help="Output verification file path")
    args = parser.parse_args()

    ingest_batch(
        Path(args.replies_dir),
        Path(args.resumes_dir),
        Path(args.jd),
        Path(args.out) if args.out else None
    )
