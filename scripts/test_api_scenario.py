import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure NO API keys are in the environment
for k in list(os.environ.keys()):
    if "API_KEY" in k.upper() or "GROQ" in k.upper() or "GEMINI" in k.upper():
        os.environ.pop(k, None)

from fastapi.testclient import TestClient
from Backend.main import app

client = TestClient(app)

res1_path = "tests/fixtures/resumes/synthetic_single_column.pdf"
res2_path = "tests/fixtures/resumes/synthetic_two_column.pdf"
jd_path = "tests/fixtures/jds/backend_engineer.txt"

# 1. Decision Layer ENABLED
os.environ["ENABLE_DECISION_LAYER"] = "true"
os.environ["USE_LLM_LAYER"] = "true"
with open(res1_path, "rb") as f1, open(res2_path, "rb") as f2, open(jd_path, "rb") as fj:
    files = [
        ("resumes", ("res1.pdf", f1.read(), "application/pdf")),
        ("resumes", ("res2.pdf", f2.read(), "application/pdf")),
    ]
    data = {"job_text": fj.read().decode("utf-8")}
    resp_on = client.post("/resume-scoring/", files=files, data=data)

# 2. Decision Layer DISABLED
os.environ["ENABLE_DECISION_LAYER"] = "false"
with open(res1_path, "rb") as f1, open(res2_path, "rb") as f2, open(jd_path, "rb") as fj:
    files = [
        ("resumes", ("res1.pdf", f1.read(), "application/pdf")),
        ("resumes", ("res2.pdf", f2.read(), "application/pdf")),
    ]
    data = {"job_text": fj.read().decode("utf-8")}
    resp_off = client.post("/resume-scoring/", files=files, data=data)

print("=== 6c. FASTAPI ENDPOINT VERIFICATION ===")
print("Response Status (Layer ON):", resp_on.status_code)
print("Response Status (Layer OFF):", resp_off.status_code)

json_on = resp_on.json()
json_off = resp_off.json()

res_on_keys = list(json_on["results"][0].keys())
res_off_keys = list(json_off["results"][0].keys())

print("\nKeys of one candidate result (Decision Layer ON):", res_on_keys)
print("Keys of one candidate result (Decision Layer OFF):", res_off_keys)
print("Decision key present when ON:", "decision" in res_on_keys)
print("Decision key present when OFF:", "decision" in res_off_keys)

if "pool" in json_on:
    print("\nKeys of the 'pool' object (Layer ON):", list(json_on["pool"].keys()))
else:
    print("\n'pool' object present when ON: False")

# Check that core legacy metrics are identical in both
keys_to_compare = [
    "final_score", "rule_score", "semantic_score", "total_experience",
    "demonstrated_skills", "candidate_insights"
]
print("\nLegacy core metrics comparison between ON and OFF runs:")
for k in keys_to_compare:
    val_on = json_on["results"][0].get(k)
    val_off = json_off["results"][0].get(k)
    is_match = (val_on == val_off)
    print(f"  {k}: match={is_match} (ON={val_on!r}, OFF={val_off!r})")

# 3. All providers failing -> legacy fallback mode decision
from unittest.mock import patch
from NLP_Engine.llm.base_provider import LLMUnavailable

with patch("NLP_Engine.evaluation.candidate_evaluator.LLMOrchestrator.execute_structured", side_effect=LLMUnavailable("All providers failed")):
    os.environ["ENABLE_DECISION_LAYER"] = "true"
    with open(res1_path, "rb") as f1, open(jd_path, "rb") as fj:
        files = [("resumes", ("res1.pdf", f1.read(), "application/pdf"))]
        data = {"job_text": fj.read().decode("utf-8")}
        resp_fail = client.post("/resume-scoring/", files=files, data=data)

print("\nAll Providers Failing Fallback Test:")
print("  Response status code:", resp_fail.status_code)
dec_fail = resp_fail.json()["results"][0].get("decision", {})
print("  Engine mode returned:", dec_fail.get("engine_mode"))
print("  Recommendation returned:", dec_fail.get("recommendation"))
print("  Confidence label returned:", dec_fail.get("confidence_label"))
