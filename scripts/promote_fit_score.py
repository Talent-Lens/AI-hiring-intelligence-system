#!/usr/bin/env python3
"""
scripts/promote_fit_score.py
Evaluates promotion gates for making fit_score the primary final_score under policy 'auto'.
Writes config/calibration_status.json containing only aggregates and gate status.
Never edits scoring weights.
"""
import os
import sys
import csv
import json
import glob
import argparse
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STATUS_FILE = REPO_ROOT / "config" / "calibration_status.json"
VERIFICATION_DIR = REPO_ROOT / "verification"


def check_promotion_gates(labels_csv: Path = None) -> dict:
    passed_gates = []
    failed_gates = []
    metrics = {}
    pair_count = 0

    # Gate 1: Live validation completed with no unresolved anomalies
    live_runs = sorted(list(VERIFICATION_DIR.glob("live_run_*.txt")))
    if not live_runs:
        failed_gates.append("live_validation_incomplete (no live_run_*.txt found)")
    else:
        latest_live = live_runs[-1].read_text(encoding="utf-8")
        if "ANOMALY DETECTED" in latest_live or "TRIGGERED ANOMALY" in latest_live:
            failed_gates.append("unresolved_anomalies_in_live_run")
        else:
            passed_gates.append("live_validation_clean")

    # Gate 2: At least 30 labeled pairs with >=10 sparse-JD and >=10 intern/entry
    if not labels_csv or not labels_csv.exists():
        default_csv = REPO_ROOT / "data" / "labeled" / "labels.csv"
        if default_csv.exists():
            labels_csv = default_csv

    if not labels_csv or not labels_csv.exists():
        failed_gates.append("insufficient_labeled_pairs (no labels.csv provided or found in data/labeled/)")
    else:
        with open(labels_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            pair_count = len(rows)
            sparse_count = sum(1 for r in rows if "sparse" in r.get("jd_id", "").lower())
            intern_count = sum(1 for r in rows if "intern" in r.get("jd_id", "").lower() or "entry" in r.get("jd_id", "").lower())

            if pair_count >= 30 and sparse_count >= 10 and intern_count >= 10:
                passed_gates.append(f"dataset_volume_met ({pair_count} pairs: {sparse_count} sparse, {intern_count} intern/entry)")
            else:
                failed_gates.append(f"insufficient_labeled_pairs ({pair_count}/30 pairs: {sparse_count}/10 sparse, {intern_count}/10 intern/entry)")

    # Gate 3: Accuracy metrics from calibration report
    calib_reports = sorted(list(VERIFICATION_DIR.glob("calibration_*.txt")))
    if not calib_reports:
        failed_gates.append("no_calibration_run_found")
    else:
        latest_calib = calib_reports[-1].read_text(encoding="utf-8")
        # Check pairwise and spearman
        metrics["calibration_report"] = calib_reports[-1].name
        if "Pairwise Ranking Acc:   " in latest_calib:
            try:
                line = [l for l in latest_calib.splitlines() if "Pairwise Ranking Acc:   " in l][0]
                val = float(line.split("Pairwise Ranking Acc:   ")[1].split()[0])
                metrics["pairwise_accuracy"] = val
                if val >= 0.75:
                    passed_gates.append(f"pairwise_accuracy_met ({val:.4f} >= 0.75)")
                else:
                    failed_gates.append(f"pairwise_accuracy_below_bar ({val:.4f} < 0.75)")
            except Exception:
                failed_gates.append("could_not_parse_pairwise_accuracy")

        if "Spearman Correlation:   " in latest_calib:
            try:
                line = [l for l in latest_calib.splitlines() if "Spearman Correlation:   " in l][0]
                val = float(line.split("Spearman Correlation:   ")[1].split()[0])
                metrics["spearman_correlation"] = val
                if val >= 0.50:
                    passed_gates.append(f"spearman_met ({val:.4f} >= 0.50)")
                else:
                    failed_gates.append(f"spearman_below_bar ({val:.4f} < 0.50)")
            except Exception:
                failed_gates.append("could_not_parse_spearman")

    # Gate 4: Fairness suite passed
    fairness_reports = sorted(list(VERIFICATION_DIR.glob("fairness_*.txt")))
    if not fairness_reports:
        failed_gates.append("fairness_suite_not_run")
    else:
        content = fairness_reports[-1].read_text(encoding="utf-8")
        if "FAIRNESS AUDIT: PASS" in content:
            passed_gates.append("fairness_suite_passed")
        else:
            failed_gates.append("fairness_suite_failed")

    # Gate 5: Consistency suite passed
    consistency_reports = sorted(list(VERIFICATION_DIR.glob("consistency_*.txt")))
    if not consistency_reports:
        failed_gates.append("consistency_suite_not_run")
    else:
        content = consistency_reports[-1].read_text(encoding="utf-8")
        if "CONSISTENCY AUDIT: PASS" in content:
            passed_gates.append("consistency_suite_passed")
        else:
            failed_gates.append("consistency_suite_failed")

    # Overall promotion decision
    promoted = (len(failed_gates) == 0 and len(passed_gates) >= 5)

    status_data = {
        "promoted": promoted,
        "date": datetime.now().isoformat() if promoted else None,
        "labeled_pairs_count": pair_count,
        "metrics": metrics,
        "passed_gates": passed_gates,
        "failed_gates": failed_gates
    }

    with open(STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(status_data, f, indent=2)

    print("=" * 80)
    print(f"FIT SCORE PROMOTION GATE EVALUATION: {'PROMOTED' if promoted else 'NOT PROMOTED'}")
    print("=" * 80)
    print(f"Passed Gates ({len(passed_gates)}):")
    for g in passed_gates:
        print(f"  [PASS] {g}")
    print(f"Failed / Blocking Gates ({len(failed_gates)}):")
    for g in failed_gates:
        print(f"  [FAIL] {g}")
    print(f"Wrote status to {STATUS_FILE}")

    return status_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Fit Score Promotion Gates")
    parser.add_argument("--labels", default=None, help="Path to local labeled dataset CSV")
    args = parser.parse_args()

    check_promotion_gates(Path(args.labels) if args.labels else None)
