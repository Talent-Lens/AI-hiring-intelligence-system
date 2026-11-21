# HireVision Utility and Verification Scripts

This directory contains standalone CLI scripts for system diagnosis, prompt exporting, manual LLM interaction, and baseline diffing.

### LLM Diagnosis & Preview
- `check_llm_setup.py`: Verifies `.env` presence, API key validity across providers, connectivity, token count estimation, and rate limits.
- `list_models.py`: Queries Gemini API for accessible models using header-based authentication.
- `preview_jd_profile.py`: Runs JD profiling, segmentation, and role rubric selection on an input JD file.
- `preview_candidate_eval.py`: Previews the candidate assessment prompt and evaluates schema mapping.
- `export_prompt.py`: Exports the full structured LLM prompt for manual testing in AI Studio or Groq Console.
- `ingest_llm_output.py`: Validates and parses raw model responses with hallucination and quote verification against candidate resumes.

### Baseline Diff & Regression Scripts
- `generate_baseline.py`: Runs deterministic extraction across private resumes in `uploads/` and generates golden baseline files in `tests/baseline/`.
- `compare_baseline.py`: Runs detailed diff comparison on a sample case between golden baseline and upgraded engine.
- `full_baseline_diff.py`: Iterates across all golden baseline files in `tests/baseline/` and computes score diffs against current engine.

> **Note**: The baseline scripts (`generate_baseline.py`, `compare_baseline.py`, `full_baseline_diff.py`) process private resumes from `uploads/` and read/write to `tests/baseline/` (which is excluded from Git tracking via `.gitignore`). If `uploads/` is empty or missing, these scripts skip execution with an informative message.
