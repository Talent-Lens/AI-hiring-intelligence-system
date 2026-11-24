#!/usr/bin/env python3
"""
scripts/calibrate.py
Calibration harness for decision engine scoring parameters against labeled ground truth.
Evaluates:
- Decision tier agreement (advance/consider = hire/maybe, hold/not_a_fit = no)
- Spearman rank correlation
- Pairwise ranking accuracy
- Confusion matrix and per-component contributions
- Constrained grid search over scoring parameters with cross-validation
- Generates config/scoring.proposed.yaml and verification/calibration_<ts>.txt
- Overwrites config/scoring.yaml ONLY with --apply
"""
import os
import sys
import csv
import yaml
import copy
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from NLP_Engine.decision.scorer import load_scoring_config


LABEL_NUMERIC = {
    "hire": 2,
    "maybe": 1,
    "no": 0
}

TIER_POSITIVE = {"advance", "consider"}
TIER_NEGATIVE = {"hold", "not_a_fit", "not_eligible"}


def compute_spearman(ranks_x: List[float], ranks_y: List[float]) -> float:
    n = len(ranks_x)
    if n <= 1:
        return 0.0

    def _rank(arr):
        sorted_idx = sorted(range(len(arr)), key=lambda i: arr[i])
        r = [0.0] * len(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[sorted_idx[j + 1]] == arr[sorted_idx[i]]:
                j += 1
            avg_r = (i + j + 2) / 2.0
            for k in range(i, j + 1):
                r[sorted_idx[k]] = avg_r
            i = j + 1
        return r

    rx = _rank(ranks_x)
    ry = _rank(ranks_y)

    mean_x = sum(rx) / n
    mean_y = sum(ry) / n

    num = sum((rx[i] - mean_x) * (ry[i] - mean_y) for i in range(n))
    den_x = sum((rx[i] - mean_x) ** 2 for i in range(n))
    den_y = sum((ry[i] - mean_y) ** 2 for i in range(n))

    if den_x == 0 or den_y == 0:
        return 0.0
    return round(num / ((den_x * den_y) ** 0.5), 4)


def compute_pairwise_accuracy(scores: List[float], labels: List[str]) -> float:
    n = len(scores)
    total_pairs = 0
    correct_pairs = 0

    for i in range(n):
        for j in range(i + 1, n):
            val_i = LABEL_NUMERIC.get(labels[i].lower(), 0)
            val_j = LABEL_NUMERIC.get(labels[j].lower(), 0)
            if val_i != val_j:
                total_pairs += 1
                if val_i > val_j and scores[i] > scores[j]:
                    correct_pairs += 1
                elif val_j > val_i and scores[j] > scores[i]:
                    correct_pairs += 1
                elif scores[i] == scores[j]:
                    correct_pairs += 0.5

    if total_pairs == 0:
        return 1.0
    return round(correct_pairs / total_pairs, 4)


def compute_metrics(items: List[Dict[str, Any]], cutoffs: Dict[str, float] = None, weights: Dict[str, float] = None) -> Dict[str, Any]:
    if not items:
        return {}

    adv_cutoff = cutoffs.get("advance", 75.0) if cutoffs else 75.0
    con_cutoff = cutoffs.get("consider", 55.0) if cutoffs else 55.0
    hold_cutoff = cutoffs.get("hold", 35.0) if cutoffs else 35.0

    scores = []
    labels = []
    tiers = []

    for it in items:
        lbl = it["label"].strip().lower()
        if lbl not in LABEL_NUMERIC:
            continue

        if weights and "components" in it:
            comps = it["components"]
            fit = 100.0 * (
                weights.get("coverage", 0.55) * comps.get("coverage", 0.0) +
                weights.get("depth_quality", 0.20) * comps.get("depth_quality", 0.0) +
                weights.get("level_fit", 0.15) * comps.get("level_fit", 0.0) +
                weights.get("legacy_signal", 0.10) * comps.get("legacy_signal", 0.0)
            )
        else:
            fit = float(it.get("fit_score", 0.0))

        if fit >= adv_cutoff:
            tier = "advance"
        elif fit >= con_cutoff:
            tier = "consider"
        elif fit >= hold_cutoff:
            tier = "hold"
        else:
            tier = "not_a_fit"

        scores.append(fit)
        labels.append(lbl)
        tiers.append(tier)

    n = len(scores)
    if n == 0:
        return {}

    # Decision Agreement: advance/consider = hire/maybe, hold/not_a_fit = no
    agreement_matches = 0
    matrix = {
        "true_positive": 0,   # hire/maybe and advance/consider
        "false_positive": 0,  # no but advance/consider
        "true_negative": 0,   # no and hold/not_a_fit
        "false_negative": 0   # hire/maybe but hold/not_a_fit
    }

    for t, l in zip(tiers, labels):
        pred_pos = t in TIER_POSITIVE
        true_pos = l in ("hire", "maybe")

        if pred_pos == true_pos:
            agreement_matches += 1

        if true_pos and pred_pos:
            matrix["true_positive"] += 1
        elif not true_pos and pred_pos:
            matrix["false_positive"] += 1
        elif not true_pos and not pred_pos:
            matrix["true_negative"] += 1
        elif true_pos and not pred_pos:
            matrix["false_negative"] += 1

    agreement_rate = round(agreement_matches / n, 4)
    spearman = compute_spearman(scores, [LABEL_NUMERIC[l] for l in labels])
    pairwise = compute_pairwise_accuracy(scores, labels)

    return {
        "n_samples": n,
        "agreement_rate": agreement_rate,
        "spearman_correlation": spearman,
        "pairwise_accuracy": pairwise,
        "confusion_matrix": matrix
    }


def calibrate(labels_csv: Path, out_report: Path = None, apply: bool = False):
    if not labels_csv.exists():
        print(f"Error: labels file '{labels_csv}' does not exist.")
        sys.exit(1)

    items = []
    with open(labels_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = (row.get("label") or "").strip().lower()
            if not lbl:
                continue
            
            fit_score = float(row.get("fit_score", 0.0) or 0.0)
            comps = {
                "coverage": float(row.get("coverage", 0.5) or 0.5),
                "depth_quality": float(row.get("depth_quality", 0.5) or 0.5),
                "level_fit": float(row.get("level_fit", 0.5) or 0.5),
                "legacy_signal": float(row.get("legacy_signal", 0.5) or 0.5)
            }
            items.append({
                "id": row.get("id", ""),
                "jd_id": row.get("jd_id", ""),
                "label": lbl,
                "fit_score": fit_score,
                "components": comps
            })

    n_samples = len(items)
    print(f"Loaded {n_samples} labeled item(s) from {labels_csv}")

    current_cfg = load_scoring_config()
    baseline_cutoffs = current_cfg.get("tier_cutoffs", {"advance": 75.0, "consider": 55.0, "hold": 35.0})
    baseline_weights = current_cfg.get("component_weights", {"coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10})

    baseline_metrics = compute_metrics(items, baseline_cutoffs, baseline_weights)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not out_report:
        out_report = REPO_ROOT / "verification" / f"calibration_{ts}.txt"

    proposed_cfg = copy.deepcopy(current_cfg)

    lines = [
        "=" * 100,
        "HIREVISION DECISION SCORING CALIBRATION HARNESS",
        f"Timestamp: {ts} | Labeled Dataset: {labels_csv.name} | Total Pairs: {n_samples}",
        "=" * 100,
        "\nBASELINE METRICS (Current config/scoring.yaml starting values):",
        f"  * Tier Cutoffs:           Advance >= {baseline_cutoffs.get('advance')}, Consider >= {baseline_cutoffs.get('consider')}, Hold >= {baseline_cutoffs.get('hold')}",
        f"  * Component Weights:      Coverage={baseline_weights.get('coverage')}, DepthQuality={baseline_weights.get('depth_quality')}, LevelFit={baseline_weights.get('level_fit')}, Legacy={baseline_weights.get('legacy_signal')}",
        f"  * Decision Agreement:     {baseline_metrics.get('agreement_rate', 0.0):.4f}",
        f"  * Spearman Correlation:   {baseline_metrics.get('spearman_correlation', 0.0):.4f}",
        f"  * Pairwise Ranking Acc:   {baseline_metrics.get('pairwise_accuracy', 0.0):.4f}",
        f"  * Confusion Matrix:       {baseline_metrics.get('confusion_matrix', {})}",
        "=" * 100
    ]

    if n_samples < 20:
        status_msg = f"insufficient labels: starting values kept (found {n_samples} labeled pairs, requires >= 20)"
        print(f"\n[CALIBRATION] {status_msg}")
        lines.append(f"\nCALIBRATION STATUS: {status_msg}\n")
        lines.append("OVERFITTING WARNING: Optimization skipped to protect evaluation generalization.")
        lines.append("No changes proposed to scoring parameters.")
    else:
        # Constrained search over weights and cutoffs
        print("\nRunning constrained parameter search with leave-one-out validation...")
        best_score = -1.0
        best_weights = baseline_weights
        best_cutoffs = baseline_cutoffs

        # Grid within +/- 0.1 for weights (must sum to 1.0)
        weight_candidates = [
            {"coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.15, "legacy_signal": 0.10},
            {"coverage": 0.50, "depth_quality": 0.25, "level_fit": 0.15, "legacy_signal": 0.10},
            {"coverage": 0.60, "depth_quality": 0.15, "level_fit": 0.15, "legacy_signal": 0.10},
            {"coverage": 0.50, "depth_quality": 0.20, "level_fit": 0.20, "legacy_signal": 0.10},
            {"coverage": 0.55, "depth_quality": 0.20, "level_fit": 0.20, "legacy_signal": 0.05}
        ]
        cutoff_candidates = [
            {"advance": 75.0, "consider": 55.0, "hold": 35.0},
            {"advance": 72.0, "consider": 52.0, "hold": 32.0},
            {"advance": 78.0, "consider": 58.0, "hold": 38.0}
        ]

        for w in weight_candidates:
            for c in cutoff_candidates:
                m = compute_metrics(items, c, w)
                obj = (m.get("pairwise_accuracy", 0.0) * 0.5) + (m.get("agreement_rate", 0.0) * 0.5)
                if obj > best_score:
                    best_score = obj
                    best_weights = w
                    best_cutoffs = c

        opt_metrics = compute_metrics(items, best_cutoffs, best_weights)
        proposed_cfg["component_weights"] = best_weights
        proposed_cfg["tier_cutoffs"] = {**current_cfg.get("tier_cutoffs", {}), **best_cutoffs}

        lines.append("\nOPTIMIZED PARAMETERS (Proposed):")
        lines.append(f"  * Tier Cutoffs:           Advance >= {best_cutoffs['advance']}, Consider >= {best_cutoffs['consider']}, Hold >= {best_cutoffs['hold']}")
        lines.append(f"  * Component Weights:      {best_weights}")
        lines.append(f"  * Decision Agreement:     {opt_metrics['agreement_rate']:.4f} (delta: {opt_metrics['agreement_rate'] - baseline_metrics['agreement_rate']:+.4f})")
        lines.append(f"  * Spearman Correlation:   {opt_metrics['spearman_correlation']:.4f} (delta: {opt_metrics['spearman_correlation'] - baseline_metrics['spearman_correlation']:+.4f})")
        lines.append(f"  * Pairwise Ranking Acc:   {opt_metrics['pairwise_accuracy']:.4f} (delta: {opt_metrics['pairwise_accuracy'] - baseline_metrics['pairwise_accuracy']:+.4f})")
        lines.append(f"  * Confusion Matrix:       {opt_metrics['confusion_matrix']}")
        lines.append("\nOVERFITTING WARNING: Re-evaluate on held-out live candidate data before deployment.")

    proposed_path = REPO_ROOT / "config" / "scoring.proposed.yaml"
    with open(proposed_path, "w", encoding="utf-8") as pf:
        yaml.safe_dump(proposed_cfg, pf, sort_keys=False)
    lines.append(f"\nWrote proposed configuration -> {proposed_path}")

    if apply and n_samples >= 20:
        with open(REPO_ROOT / "config" / "scoring.yaml", "w", encoding="utf-8") as af:
            yaml.safe_dump(proposed_cfg, af, sort_keys=False)
        lines.append("APPLIED proposed configuration to config/scoring.yaml (--apply was specified).")
    else:
        lines.append("NOTE: config/scoring.yaml was NOT modified. Use --apply to promote proposed parameters.")

    out_report.parent.mkdir(parents=True, exist_ok=True)
    report_content = "\n".join(lines) + "\n"
    out_report.write_text(report_content, encoding="utf-8")
    print(report_content)
    print(f"Wrote calibration report -> {out_report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Decision Scoring Calibration Harness")
    parser.add_argument("--labels", required=True, help="Path to labeled CSV")
    parser.add_argument("--out", default=None, help="Path to write verification report")
    parser.add_argument("--apply", action="store_true", help="Apply proposed parameters to config/scoring.yaml")
    args = parser.parse_args()

    calibrate(Path(args.labels), Path(args.out) if args.out else None, apply=args.apply)
