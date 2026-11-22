import os
import sys
import json
import glob

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import process_resumes
from scripts.generate_baseline import TEST_JDS

def main():
    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
    if not os.path.exists(uploads_dir) or not glob.glob(os.path.join(uploads_dir, "*.*")):
        print(f"Uploads directory '{uploads_dir}' is empty or missing. Skipping full baseline diff.")
        return

    baseline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests", "baseline"))
    if not os.path.exists(baseline_dir) or not glob.glob(os.path.join(baseline_dir, "*.json")):
        print(f"Baseline directory '{baseline_dir}' is empty or missing. Skipping full baseline diff.")
        return

    baseline_files = sorted(glob.glob(os.path.join(baseline_dir, "*.json")))
    baseline_files = [f for f in baseline_files if not os.path.basename(f).startswith("summary")]

    print(f"Loaded {len(baseline_files)} baseline golden files.\n")
    
    diff_records = []
    uncompared_files = []

    for bpath in baseline_files:
        bname = os.path.basename(bpath)
        with open(bpath, "r", encoding="utf-8") as f:
            old = json.load(f)

        if bname.startswith("sde_intern__"):
            jd_key = "hackerrank_sde_intern"
            res_fname = bname.replace("sde_intern__", "").replace(".json", "")
        elif bname.startswith("ml_eng__"):
            jd_key = "machine_learning_engineer"
            res_fname = bname.replace("ml_eng__", "").replace(".json", "")
        elif bname.startswith("backend_eng__"):
            jd_key = "backend_engineer"
            res_fname = bname.replace("backend_eng__", "").replace(".json", "")
        else:
            uncompared_files.append((bname, "Excluded: report summary file, not a candidate evaluation golden"))
            continue

        res_path = os.path.join(uploads_dir, res_fname)
        if not os.path.exists(res_path):
            matches = glob.glob(os.path.join(uploads_dir, f"*{res_fname}*"))
            if matches:
                res_path = matches[0]
            else:
                uncompared_files.append((bname, f"File not found in uploads: {res_path}"))
                continue

        new_results = process_resumes(TEST_JDS[jd_key], [res_path], use_llm=False)
        if not new_results:
            continue
        new = new_results[0]

        old_score = float(old.get("final_score", 0.0))
        new_score = float(new.get("final_score", 0.0))
        diff = round(new_score - old_score, 4)
        old_cat = old.get("match_category", "N/A")
        new_cat = new.get("match_category", "N/A")
        changed = "CHANGED" if (diff != 0.0 or old_cat != new_cat) else "identical"

        diff_records.append({
            "case": bname,
            "old_score": old_score,
            "new_score": new_score,
            "diff": diff,
            "old_cat": old_cat,
            "new_cat": new_cat,
            "changed": changed
        })

    # Print COMPLETE 22 comparison rows
    fmt = "{:<55} | {:<9} | {:<9} | {:<7} | {:<16} | {:<16} | {}"
    print("=" * 135)
    print(fmt.format("Baseline Golden Case", "Old Score", "New Score", "Diff", "Old Category", "New Category", "Status"))
    print("-" * 135)
    for r in diff_records:
        print(fmt.format(
            r["case"][:55],
            f"{r['old_score']:.4f}",
            f"{r['new_score']:.4f}",
            f"{r['diff']:+.4f}",
            r["old_cat"][:16],
            r["new_cat"][:16],
            r["changed"]
        ))
    print("=" * 135)
    print(f"\nSuccessfully processed {len(diff_records)} comparisons.")

    if uncompared_files:
        print(f"\nFiles not compared out of {len(baseline_files)} loaded:")
        for uf, reason in uncompared_files:
            print(f"  * {uf}: {reason}")

    # Check for scores > 1.0
    cases_gt_1_old = [r for r in diff_records if r["old_score"] > 1.0]
    cases_gt_1_new = [r for r in diff_records if r["new_score"] > 1.0]
    print(f"\nCases with final_score > 1.0 in golden baseline (before clamp): {len(cases_gt_1_old)}")
    print(f"Cases with final_score > 1.0 in current evaluation (after clamp):   {len(cases_gt_1_new)}")

if __name__ == "__main__":
    main()
