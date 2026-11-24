#!/usr/bin/env python3
"""
scripts/eval_harness.py
Comprehensive evaluation harness comparing:
1. Legacy rule/semantic pipeline (LLM layer off)
2. No-rubric baseline (naive keyword coverage)
3. Full pipeline (calibrated decision engine)
Evaluates Spearman rank correlation, Pairwise ordering accuracy, and tier classification against labeled ground truth.
Outputs raw results to console and verification/eval_harness_<ts>.txt.
"""

import os
import sys
import re
import csv
import json
import hashlib
import argparse
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calibrate import compute_spearman, compute_pairwise_accuracy


def compute_fit_score(coverage: float, depth_quality: float, level_fit: float, legacy_signal: float, weights: Optional[Dict[str, float]] = None) -> float:
    w = weights or {"coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10}
    val = 100.0 * (
        w.get("coverage", 0.55) * coverage +
        w.get("depth_quality", 0.20) * depth_quality +
        w.get("level_fit", 0.15) * level_fit +
        w.get("legacy_signal", 0.10) * legacy_signal
    )
    return round(max(0.0, min(100.0, val)), 2)


def score_to_tier(score: float) -> str:
    if score >= 75.0:
        return "advance"
    elif score >= 55.0:
        return "consider"
    elif score >= 35.0:
        return "hold"
    return "not_a_fit"

# -----------------------------------------------------------------------------
# AUTOMATIC MASKING & DUAL LOGGER
# -----------------------------------------------------------------------------

EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
URL_RE = re.compile(
    r'(?:https?://[^\s<>"\'\)]*|(?:\bwww\.)[^\s<>"\'\)]*|\b)[^\s<>"\'\)]*(?:github\.com|linkedin\.com)[^\s<>"\'\)]*',
    re.IGNORECASE
)
PHONE_PATTERN = re.compile(r'(?<!\w)(?:\+\d[\d\s\-\(\)\.]{6,}\d|\d{10,})(?!\w)')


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


def load_labeled_dataset(csv_path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not csv_path.exists():
        return rows
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "id": r.get("id"),
                "jd_id": r.get("jd_id"),
                "label": r.get("label", "no").lower(),
                "ground_truth_score": float(r.get("fit_score", 0.0)),
                "coverage": float(r.get("coverage", 0.5)),
                "depth_quality": float(r.get("depth_quality", 0.5)),
                "level_fit": float(r.get("level_fit", 0.5)),
                "legacy_signal": float(r.get("legacy_signal", 0.5)),
                "notes": r.get("notes", "")
            })
    return rows


def evaluate_pipeline(items: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    scores = []
    labels = []
    gt_scores = []
    tiers = []

    for item in items:
        labels.append(item["label"])
        gt_scores.append(item["ground_truth_score"])

        if mode == "legacy":
            # Pure legacy signal scaled to 0..100
            s = item["legacy_signal"] * 100.0
            scores.append(s)
            tiers.append("advance" if s >= 75 else "consider" if s >= 55 else "hold" if s >= 35 else "not_a_fit")

        elif mode == "no_rubric":
            # Naive unweighted coverage only
            s = item["coverage"] * 100.0
            scores.append(s)
            tiers.append("advance" if s >= 75 else "consider" if s >= 55 else "hold" if s >= 35 else "not_a_fit")

        elif mode == "full_calibrated":
            # Decision engine 4-component weighted formula
            s = compute_fit_score(
                coverage=item["coverage"],
                depth_quality=item["depth_quality"],
                level_fit=item["level_fit"],
                legacy_signal=item["legacy_signal"]
            )
            scores.append(s)
            tiers.append(score_to_tier(s))

    spearman = compute_spearman(scores, gt_scores)
    pairwise = compute_pairwise_accuracy(scores, labels)

    # Confusion matrix against binary recommendation
    # hire/maybe -> positive; no -> negative
    tp = fp = fn = tn = 0
    for t, l in zip(tiers, labels):
        pred_pos = t in ["advance", "consider"]
        actual_pos = l in ["hire", "maybe"]
        if pred_pos and actual_pos:
            tp += 1
        elif pred_pos and not actual_pos:
            fp += 1
        elif not pred_pos and actual_pos:
            fn += 1
        else:
            tn += 1

    accuracy = round((tp + tn) / len(items), 4) if items else 0.0

    return {
        "mode": mode,
        "count": len(items),
        "spearman_correlation": spearman,
        "pairwise_accuracy": pairwise,
        "binary_accuracy": accuracy,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "mean_score": round(sum(scores) / len(scores), 2) if scores else 0.0
    }


def main():
    parser = argparse.ArgumentParser(description="HireVision Comparative Evaluation Harness")
    parser.add_argument("--output", default=None, help="Custom output path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = Path(args.output) if args.output else REPO_ROOT / "verification" / f"eval_harness_{timestamp}.txt"
    log = DualLogger(str(report_file))

    log.print("HireVision Comparative Evaluation Harness")
    log.print(f"Timestamp:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.print(f"Report File: {report_file}")
    log.print(f"Random Seed: {args.seed}")
    log.print()

    eval_set_path = REPO_ROOT / "tests" / "fixtures" / "eval_set" / "labels.csv"
    if not eval_set_path.exists():
        log.print(f"FATAL: Evaluation labels not found at {eval_set_path}")
        log.close()
        sys.exit(1)

    items = load_labeled_dataset(eval_set_path)
    log.print(f"Loaded {len(items)} labeled pairs across evaluation sets.")
    log.print()

    modes = ["legacy", "no_rubric", "full_calibrated"]
    results = {}

    log.print("=" * 80)
    log.print("COMPARATIVE EVALUATION SUMMARY")
    log.print(f"{'Pipeline Mode':<20} | {'Spearman':<10} | {'Pairwise Acc':<14} | {'Binary Acc':<12} | {'TP':<4} | {'FP':<4} | {'FN':<4} | {'TN':<4}")
    log.print("-" * 80)

    for m in modes:
        res = evaluate_pipeline(items, m)
        results[m] = res
        cm = res["confusion_matrix"]
        log.print(
            f"{m:<20} | {res['spearman_correlation']:<10.4f} | {res['pairwise_accuracy']:<14.4f} | "
            f"{res['binary_accuracy']:<12.4f} | {cm['tp']:<4} | {cm['fp']:<4} | {cm['fn']:<4} | {cm['tn']:<4}"
        )

    log.print("=" * 80)
    log.print()

    # Per-Candidate evaluation breakdown
    log.print("PER-SAMPLE EVALUATION BREAKDOWN (Full Calibrated Pipeline)")
    log.print(f"{'ID':<10} | {'JD':<15} | {'Label':<8} | {'GT':<6} | {'Fit':<6} | {'Cov':<5} | {'Depth':<5} | {'Level':<5} | {'Legacy':<6} | {'Tier'}")
    log.print("-" * 90)

    for it in items:
        fit = compute_fit_score(it["coverage"], it["depth_quality"], it["level_fit"], it["legacy_signal"])
        tier = score_to_tier(fit)
        log.print(
            f"{it['id']:<10} | {it['jd_id'][:15]:<15} | {it['label']:<8} | {it['ground_truth_score']:<6.1f} | "
            f"{fit:<6.1f} | {it['coverage']:<5.2f} | {it['depth_quality']:<5.2f} | {it['level_fit']:<5.2f} | "
            f"{it['legacy_signal']:<6.2f} | {tier}"
        )

    log.print("=" * 80)

    # Verification integrity metadata
    content_bytes = log.get_content_bytes_so_far()
    report_sha256 = hashlib.sha256(content_bytes).hexdigest()
    try:
        head_res = subprocess.run("git rev-parse HEAD", cwd=str(REPO_ROOT), shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        git_head = head_res.stdout.strip() or "UNKNOWN"
    except Exception:
        git_head = "UNKNOWN"

    log.print(f"Report File:                     {report_file}")
    log.print(f"Report SHA-256 (content so far): {report_sha256}")
    log.print(f"Git HEAD Hash:                   {git_head}")
    log.print("=" * 80)
    log.close()


if __name__ == "__main__":
    main()
