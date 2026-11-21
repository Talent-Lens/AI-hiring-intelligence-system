import os
import sys
import json
import glob

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import process_resumes

TEST_JDS = {
    "hackerrank_sde_intern": (
        "Software Engineering Intern\n"
        "About the role:\n"
        "Join our engineering team for a 6-month internship. You will go make a real difference building user-facing products. "
        "We offer top tier benefits, full dental coverage, vision insurance, wellness stipends, and commuter benefits.\n"
        "Responsibilities:\n"
        "- Collaborate with engineers to design, build, and deploy web services\n"
        "- Write clean and maintainable code\n"
        "Requirements:\n"
        "- Pursuing a Bachelor's or Master's degree in Computer Science or related field\n"
        "- Basic understanding of programming concepts\n"
        "- Location: Remote or Bangalore office\n"
        "- Availability: Must be available full-time for 6 months"
    ),
    "machine_learning_engineer": (
        "Machine Learning Engineer\n"
        "Responsibilities:\n"
        "- Build and optimize deep learning and NLP models\n"
        "- Deploy models using Docker, Kubernetes, and AWS infrastructure\n"
        "Requirements:\n"
        "- Hands-on experience with Python, PyTorch, and TensorFlow\n"
        "- Strong foundation in scikit-learn, SQL, and data pipelines\n"
        "- Experience with large language models (LLMs) and computer vision"
    ),
    "backend_engineer": (
        "Backend Software Engineer\n"
        "Responsibilities:\n"
        "- Design, develop, and scale REST APIs and microservices\n"
        "- Optimize database queries and schema designs\n"
        "Requirements:\n"
        "- Strong proficiency in Python, FastAPI, and Django\n"
        "- Experience with PostgreSQL, Redis, and message queues\n"
        "- Solid understanding of Git, Docker, and CI/CD pipelines"
    )
}

def main():
    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
    if not os.path.exists(uploads_dir) or not glob.glob(os.path.join(uploads_dir, "*.*")):
        print(f"Uploads directory '{uploads_dir}' is empty or missing. Skipping baseline generation.")
        return

    baseline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests", "baseline"))
    os.makedirs(baseline_dir, exist_ok=True)
    
    resume_files = sorted(glob.glob(os.path.join(uploads_dir, "*")))
    resume_files = [f for f in resume_files if f.lower().endswith((".pdf", ".docx", ".txt"))]
    print(f"Found {len(resume_files)} resume files in uploads/")
    
    captured_cases = 0
    
    # 1. Run all resumes against the HackerRank SDE Intern JD
    print("\n--- Running all resumes against hackerrank_sde_intern ---")
    results_sde = process_resumes(TEST_JDS["hackerrank_sde_intern"], resume_files)
    for res in results_sde:
        fname = res["filename"]
        out_name = f"sde_intern__{fname}.json"
        out_path = os.path.join(baseline_dir, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        captured_cases += 1
        
    # 2. Run ML resumes against machine_learning_engineer JD
    ml_files = [f for f in resume_files if "machine-learning" in f.lower()]
    if ml_files:
        print("\n--- Running ML resumes against machine_learning_engineer ---")
        results_ml = process_resumes(TEST_JDS["machine_learning_engineer"], ml_files)
        for res in results_ml:
            fname = res["filename"]
            out_name = f"ml_eng__{fname}.json"
            out_path = os.path.join(baseline_dir, out_name)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
            captured_cases += 1

    # 3. Run Backend resumes against backend_engineer JD
    be_files = [f for f in resume_files if any(k in f.lower() for k in ["backend", "engineer", "resume"])]
    if be_files:
        print("\n--- Running Backend resumes against backend_engineer ---")
        results_be = process_resumes(TEST_JDS["backend_engineer"], be_files)
        for res in results_be:
            fname = res["filename"]
            out_name = f"backend_eng__{fname}.json"
            out_path = os.path.join(baseline_dir, out_name)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
            captured_cases += 1
            
    summary_path = os.path.join(baseline_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_captured": captured_cases,
            "jds": list(TEST_JDS.keys()),
            "resumes_count": len(resume_files)
        }, f, indent=2)

    print(f"\nSuccessfully generated {captured_cases} golden baseline cases in {baseline_dir}")

if __name__ == "__main__":
    main()
