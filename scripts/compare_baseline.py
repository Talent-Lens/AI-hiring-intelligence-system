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
        print(f"Uploads directory '{uploads_dir}' is empty or missing. Skipping baseline comparison.")
        return

    baseline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests", "baseline"))
    if not os.path.exists(baseline_dir) or not glob.glob(os.path.join(baseline_dir, "*.json")):
        print(f"Baseline directory '{baseline_dir}' is empty or missing. Skipping baseline comparison.")
        return
    
    # Run the HackerRank SDE Intern case with the first available PDF
    pdf_resumes = glob.glob(os.path.join(uploads_dir, "*.pdf"))
    if not pdf_resumes:
        print("No PDF resumes found in uploads/. Skipping comparison.")
        return
        
    sde_resumes = [pdf_resumes[0]]
    new_sde = process_resumes(TEST_JDS["hackerrank_sde_intern"], sde_resumes)[0]
    
    baseline_sde_candidates = glob.glob(os.path.join(baseline_dir, "sde_intern__*.json"))
    if not baseline_sde_candidates:
        print("No sde_intern baseline files found in tests/baseline/. Skipping comparison.")
        return
        
    baseline_sde_path = baseline_sde_candidates[0]
    with open(baseline_sde_path, "r", encoding="utf-8") as f:
        old_sde = json.load(f)
        
    print("================================================================================")
    print(f"CASE: HackerRank SDE Intern JD vs {os.path.basename(sde_resumes[0])}")
    print("================================================================================")
    print(f"1. Required / Missing Skills:")
    print(f"   - Baseline: {old_sde.get('missing_required')}")
    print(f"   - Upgraded: {new_sde.get('missing_required')}")
    print(f"\n2. Rule Score & Applicability:")
    print(f"   - Baseline: rule_score={old_sde.get('rule_score')} (applicable={old_sde.get('rule_score_applicable', 'N/A')})")
    print(f"   - Upgraded: rule_score={new_sde.get('rule_score')} (display={new_sde.get('rule_score_display')}, applicable={new_sde.get('rule_score_applicable')})")
    print(f"\n3. Final Score & Category:")
    print(f"   - Baseline: final_score={old_sde.get('final_score')} ({old_sde.get('match_category')})")
    print(f"   - Upgraded: final_score={new_sde.get('final_score')} ({new_sde.get('match_category')})")
    print(f"\n4. Candidate Weaknesses Text:")
    print(f"   - Baseline: {old_sde.get('candidate_insights', {}).get('weaknesses')}")
    print(f"   - Upgraded: {new_sde.get('candidate_insights', {}).get('weaknesses')}")
    print("================================================================================")

if __name__ == "__main__":
    main()
