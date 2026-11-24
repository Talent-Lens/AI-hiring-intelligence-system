# HireVision NLP Engine Upgrade Progress & Roadmap

**Active Branch**: `upgarde0` (local only, never pushed)  
**Python Version**: 3.9 (Windows, PowerShell)  
**Head Commit Prior to Phase 0**: `817a945`

---

## 1. Executive Summary & Design Invariants
HireVision is upgrading its NLP resume-screening engine to support bulk resume triage against single (including sparse/generic) JDs with explainable decisions, strict privacy controls, deterministic scoring, and robust fallback paths.

### Invariants Maintained:
- **LLM Boundary**: The LLM never outputs a numerical final score. It outputs structured per-competency ratings (`match_level`), depth (`0..4`), and verbatim quotes. Code verifies quotes against raw text via `evaluate_from_reply` and computes all scores deterministically.
- **Scoring Formula**: `fit_score = 100 * (0.55 * coverage + 0.20 * depth_quality + 0.15 * level_fit + 0.10 * legacy_signal)`. Tiers: `advance` (>= 75), `consider` (55..<75), `hold` (35..<55), `not_a_fit` (<35), `not_eligible` (explicit contradiction of hard constraint).
- **Dual Score Contract**: Every result maintains `fit_score` (0..100) and `legacy_final_score` (0..1). `final_score` and `score_source` are selected per `config/scoring.yaml` policy (`legacy`, `fit`, `auto`).
- **CV Module Contract**: `/resume-scoring/` and `CV_Engine/interview_evaluator.py` receive `resume_score` (0..1) matching `final_score` unchanged in shape.
- **Privacy & Public Repo Rules**: No real PII in any committed file, prompt, fixture, log, or doc. Real resume data restricted to gitignored directories (`uploads/`, `data/`, `tests/live_outputs/`, `verification/`).

---

## 2. Phase-by-Phase Checklist & Status

| Phase | Description | Status | Commit / Notes |
|---|---|---|---|
| **Phase 0** | Close Open Items (Legacy drift, Parse failures, CV contract test, EDU label) | **DONE** | Commits: `0fbacf1`, `7ac5922`, `817a945`, and Phase 0 commit |
| **Phase 1** | Live LLM Validation (Prerequisite-gated, anomaly detectors, fallback batch ingest) | **PENDING** (Gate A: Requires user `.env` API keys and real JD `data/sample_jds/hackerrank_real.txt`) | Tools implemented: `scripts/check_llm_setup.py`, `scripts/ingest_batch.py` |
| **Phase 2** | Calibration Tooling (Blind label sheet, calibration harness, starter eval set) | **PENDING** (Gate B: PENDING my labels; need >= 30 resume/JD pairs, at least 10 with sparse JDs, at least 10 intern/entry) | Tools & starter fixtures implemented: `scripts/make_label_sheet.py`, `scripts/calibrate.py`, `tests/fixtures/eval_set/` |
| **Phase 3** | Recruiter Product Backend & Final Score Policy (Addendum B, Async SQLite jobs, mixed pools) | **DONE** | Implemented async job store, `/screen-jobs` lifecycle, criteria re-ranking without LLM calls, blind mode scrubbing, mixed-pool separation, Addendum B final score policies (`legacy`, `fit`, `auto`), CV multi-factor overrides. Tests: `tests/test_phase3_jobs.py` (6 tests). |
| **Phase 4** | Recruiter UI (`index.html` overhaul, candidate drawer, criteria panel, UI contract check) | **DONE** | Updated `index.html` with recruiter triage leaderboard, candidate drawer with highlighted evidence spans, criteria re-ranking panel, sparse JD & mixed-pool banners, blind mode toggle, bulk shortlist/reject/hold actions, CSV export. Created `scripts/verify_ui.py` and `docs/UI_CHECKLIST.md`. |
| **Phase 5** | Evaluation, Fairness & Adversarial Suite (Eval harness, fairness tests, adversarial suite, perf bench) | **DONE** | Implemented `scripts/eval_harness.py` (Spearman, pairwise, binary accuracy), `tests/test_adversarial.py` (6 tests: demographic name invariance, college prestige invariance, prompt injection defense, keyword stuffing penalty, homoglyph tolerance, corrupted/empty input safety), and `scripts/perf_test.py` (200 synthetic resume throughput & latency percentiles). |
| **Phase 6** | Release Hardening & Addendum A (Public release check, docs, squash release branch `nlp-v2-release`) | **DONE** | Created comprehensive documentation (`Docs/NLP_ENGINE.md`, `Docs/RUNBOOK.md`, `Docs/PRIVACY.md`, `Docs/LIMITATIONS.md`, `Docs/PR_DESCRIPTION.md`), CI workflow (`.github/workflows/tests.yml`), pre-release auditor (`scripts/public_release_check.py`), and release branch `nlp-v2-release` with tag `nlp-v2-rc1`. |
| **Post-V2 Polish** | Active LLM model routing, tenure labeling, criteria re-ranking, and UI polish | **DONE** | Configured active models in `config/llm.yaml`, resolved `model_name` provider variable, added internship-only tenure detection in `NLP_Engine/experience_extractor.py`, resolved `[object Object]` flag rendering, added responsive legacy-mode metrics, and polished leaderboard in `index.html`. |

---

## 3. Phase 0 Details & Resolution of Open Items
- **0.1 Legacy score drift**:
  - Identified cause: In early commits (`e1941d0..24ca4f5`), docx files parsed to empty text (rule score 0). In golden baseline, `Requirements:` heading was not recognized as a mandatory header, so all 9 skills had equal default weight 2 and mandatory skills were empty (penalty = 1.0). In `d31cd54`, `sentence_context` recognized `Requirements:` as mandatory keywords, setting 8 skills to weight 3 (mandatory) and triggering tiered penalties (0.8 and 0.6) for candidates missing 3 or 4 skills.
  - Added `legacy_include_concepts: false` to `config/scoring.yaml`. In `NLP_Engine/matcher.py`, concepts (`microservices`, `rest apis`) are excluded from rule score and mandatory penalties, keeping them visible in candidate insights and skill gap analysis.
  - Generated full audit table via `scripts/investigate_legacy_drift.py` saving to `verification/legacy_drift_<ts>.txt`.
- **0.2 Rejected uploads & parse failures**:
  - `main.process_resumes` catches `UnsupportedFileType` and extraction errors, records them in `parse_failures` with per-file error types and reasons, and returns `pool.parse_failure_count`. Never returns "No results returned" and never raises.
- **0.3 Education label & tenure exclusion**:
  - Both `EDU` and `CERTS` (along with `EDUCATION` and `CERTIFICATIONS`) are mapped to dedicated section labels and explicitly excluded from tenure date range calculations in `NLP_Engine/experience_extractor.py`.
- **0.4 Verification masking**:
  - Output writer preserves ISO and run timestamps while masking emails, phone numbers, and portfolio URLs. CLI supports `--sections` and `--skip-clone`.
- **0.5 CV contract test**:
  - Created `tests/test_cv_contract.py` verifying `process_resumes` (LLM off and LLM mocked) and `Backend/main.py` return `final_score` / `resume_score` within `[0.0, 1.0]` with identical response structure.

---

## 4. How to Resume
1. Ensure on branch `upgarde0`.
2. Run `pytest -q` to verify existing tests.
3. To inspect legacy drift: `python scripts/investigate_legacy_drift.py`.
4. Proceed through Phases 1 to 6 as outlined in the master plan.
