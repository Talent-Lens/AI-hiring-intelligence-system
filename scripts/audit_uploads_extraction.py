import os
import sys
import glob

# Ensure LLM layer and decision layer don't interfere with legacy extraction audit
os.environ["USE_LLM_LAYER"] = "false"
os.environ["ENABLE_DECISION_LAYER"] = "false"

# Allow running from either current repo or passing a repo root
repo_root = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)

from main import process_resumes
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.experience_extractor import split_resume_into_sections, calculate_total_experience
from scripts.generate_baseline import TEST_JDS

uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
files = sorted(glob.glob(os.path.join(uploads_dir, "*")))
files = [f for f in files if os.path.isfile(f) and f.lower().endswith((".pdf", ".docx", ".txt"))]

print(f"Auditing extraction on {len(files)} files in uploads/ using codebase at: {repo_root}\n")

for idx, fpath in enumerate(files, start=1):
    fname = os.path.basename(fpath)
    ext = os.path.splitext(fpath)[1].lower()
    
    parsed = parse_resume(fpath, required_skills=[])
    raw_text = parsed.get("text", "")
    txt_len = len(raw_text)
    first_200_repr = repr(raw_text[:200])
    
    sections_dict = split_resume_into_sections(raw_text)
    found_sections = [k for k, v in sections_dict.items() if v.strip()]
    
    tenure_info = calculate_total_experience(raw_text)
    tenure_result = f"years={tenure_info.get('years', 0.0)}, source={tenure_info.get('source', 'none')}, range={tenure_info.get('tenure_range_years')}"
    
    # Legacy score against SDE Intern and Backend Engineer
    sde_res = process_resumes(TEST_JDS["hackerrank_sde_intern"], [fpath])
    sde_score = sde_res[0].get("final_score", 0.0) if sde_res else 0.0
    
    be_res = process_resumes(TEST_JDS["backend_engineer"], [fpath])
    be_score = be_res[0].get("final_score", 0.0) if be_res else 0.0
    
    print(f"[{idx:02d}/{len(files)}] File: {fname}")
    print(f"  Extension:            {ext}")
    print(f"  Extracted Text Length:{txt_len}")
    print(f"  Repr First 200 Chars: {first_200_repr}")
    print(f"  Sections Found:       {found_sections}")
    print(f"  Tenure Result:        {tenure_result}")
    print(f"  Legacy Final Score:   SDE Intern={sde_score:.4f} | Backend Engineer={be_score:.4f}")
    print("-" * 100)
