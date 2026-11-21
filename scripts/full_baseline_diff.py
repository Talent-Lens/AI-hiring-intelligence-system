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
            continue

        res_path = os.path.join(uploads_dir, res_fname)
        if not os.path.exists(res_path):
            matches = glob.glob(os.path.join(uploads_dir, f"*{res_fname}*"))
            if matches:
                res_path = matches[0]
            else:
                print(f"Skipping {bname}: {res_path} not found")
                continue

        new_results = process_resumes(TEST_JDS[jd_key], [res_path])
        if not new_results:
            continue
        new = new_results[0]

        diff_records.append({
            "case": bname,
            "old_score": old.get("final_score"),
            "new_score": new.get("final_score"),
            "diff": round(new.get("final_score", 0) - old.get("final_score", 0), 4)
        })

    print(f"Successfully processed {len(diff_records)} comparisons.")

if __name__ == "__main__":
    main()
