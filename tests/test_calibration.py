import os
import csv
import pytest
from pathlib import Path

from scripts.calibrate import (
    compute_spearman,
    compute_pairwise_accuracy,
    compute_metrics,
    calibrate
)
from scripts.make_label_sheet import generate_blind_label_sheet

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_SET_DIR = REPO_ROOT / "tests" / "fixtures" / "eval_set"


def test_spearman_and_pairwise_accuracy_math():
    # Perfect alignment
    scores_asc = [10.0, 20.0, 30.0, 40.0]
    labels_asc = ["no", "no", "maybe", "hire"]
    spearman = compute_spearman(scores_asc, [0, 0, 1, 2])
    pairwise = compute_pairwise_accuracy(scores_asc, labels_asc)
    
    assert spearman >= 0.90
    assert pairwise == 1.0

    # Inverted alignment
    scores_desc = [40.0, 30.0, 20.0, 10.0]
    spearman_inv = compute_spearman(scores_desc, [0, 0, 1, 2])
    assert spearman_inv <= -0.90


def test_make_label_sheet(tmp_path):
    resumes_dir = tmp_path / "resumes"
    resumes_dir.mkdir()
    (resumes_dir / "cand1.txt").write_text("Resume 1 Python", encoding="utf-8")
    (resumes_dir / "cand2.txt").write_text("Resume 2 Java", encoding="utf-8")

    jd_file = tmp_path / "test_jd.txt"
    jd_file.write_text("Job Description", encoding="utf-8")

    out_csv = tmp_path / "label_sheet.csv"
    key_out = tmp_path / "key.json"

    generate_blind_label_sheet(resumes_dir, jd_file, out_csv, key_out)

    assert out_csv.exists()
    assert key_out.exists()

    with open(out_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]["id"] == "cand_001"
        assert rows[1]["id"] == "cand_002"
        assert rows[0]["jd_id"] == "test_jd"


def test_calibration_harness_insufficient_labels_safety(tmp_path):
    labels_file = EVAL_SET_DIR / "labels.csv"
    assert labels_file.exists()

    report_out = tmp_path / "calibration_report.txt"
    proposed_cfg = REPO_ROOT / "config" / "scoring.proposed.yaml"

    # Run on 12 starter samples (< 20 threshold)
    calibrate(labels_file, out_report=report_out, apply=False)

    assert report_out.exists()
    report_content = report_out.read_text(encoding="utf-8")
    assert "insufficient labels: starting values kept" in report_content
    assert proposed_cfg.exists()


def test_calibration_harness_sufficient_labels_optimization(tmp_path):
    # Create synthetic dataset with 24 rows (>= 20 threshold)
    synth_csv = tmp_path / "synth_24.csv"
    rows = []
    for i in range(24):
        tier = "hire" if i >= 16 else ("maybe" if i >= 8 else "no")
        fit = 20.0 + (i * 3.2)
        rows.append({
            "id": f"c_{i+1}",
            "jd_id": "test_role",
            "label": tier,
            "fit_score": fit,
            "coverage": min(1.0, 0.2 + (i * 0.035)),
            "depth_quality": min(1.0, 0.1 + (i * 0.038)),
            "level_fit": min(1.0, 0.3 + (i * 0.03)),
            "legacy_signal": min(1.0, 0.2 + (i * 0.03))
        })

    with open(synth_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "jd_id", "label", "fit_score", "coverage", "depth_quality", "level_fit", "legacy_signal"])
        writer.writeheader()
        writer.writerows(rows)

    report_out = tmp_path / "opt_report.txt"
    calibrate(synth_csv, out_report=report_out, apply=False)

    assert report_out.exists()
    report_content = report_out.read_text(encoding="utf-8")
    assert "OPTIMIZED PARAMETERS (Proposed):" in report_content
    assert "OVERFITTING WARNING:" in report_content
