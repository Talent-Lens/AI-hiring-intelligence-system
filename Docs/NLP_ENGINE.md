# HireVision NLP Resume-Screening Engine v2.0

## 1. Architectural Overview & Design Invariants

HireVision v2.0 is an evidence-grounded resume screening and intelligence system designed for bulk recruiter triage against structured and unstructured job descriptions. It addresses the fundamental flaw of generative resume parsers: models hallucinating scores, ignoring mandatory constraints, or exhibiting demographic bias.

```
                      +-----------------------------+
                      | Job Description / Brief     |
                      +--------------+--------------+
                                     |
                                     v
                       +---------------------------+
                       | Deterministic Profile /   |
                       | Competency Rubric Builder |
                       +-------------+-------------+
                                     |
    +-----------------------+        |
    | Uploaded Resume(s)    |        |
    +-----------+-----------+        |
                |                    |
                v                    |
    +-----------------------+        |
    | Text Extraction &     |        |
    | Pre-LLM PII Redaction |        |
    +-----------+-----------+        |
                |                    |
                v                    v
    +-----------------------------------------------+
    | LLM Layer: Structured Competency Assessment   |
    | (Ratings, Depths, and Exact Verbatim Quotes)  |
    +-----------------------+-----------------------+
                            |
                            v
    +-----------------------------------------------+
    | evaluate_from_reply()                         |
    | (Verbatim Quote Verification against Raw Text)|
    +-----------------------+-----------------------+
                            |
                            v
    +-----------------------------------------------+
    | Deterministic Scoring & Decision Builder      |
    | (4-Component Formula, Caps, Eligibility, Tier)|
    +-----------------------+-----------------------+
                            |
                            v
    +-----------------------------------------------+
    | Recruiter Leaderboard, Deep Inspection Drawer,|
    | Criteria Re-Ranking & Async SQLite Job Store  |
    +-----------------------------------------------+
```

### Core Design Invariants
1. **The LLM Never Calculates the Final Score**:
   The LLM provider outputs structured qualitative observations: per-competency `match_level` (`strong`, `good`, `partial`, `weak`, `none`), an observed technical depth (`0..4`), and verbatim evidence quotes. All mathematical scoring is computed deterministically in code.
2. **Deterministic Quote Verification (`evaluate_from_reply`)**:
   Every quote claimed by the model is verified against the raw resume text using `QuoteVerifier`. Unverified or hallucinated quotes are downgraded according to the active claim policy (`zero_credit` or `ladder`).
3. **Four-Component Scoring Formula**:
   $$\text{fit\_score} = 100 \times (0.55 \times \text{coverage} + 0.20 \times \text{depth\_quality} + 0.15 \times \text{level\_fit} + 0.10 \times \text{legacy\_signal})$$
   - **Coverage (55%)**: Normalized credit over all competencies weighted by importance (`must` = 3.0, `should` = 2.0, `nice` = 1.0).
   - **Depth Quality (20%)**: Observed technical depth normalized against the expected depth for the target seniority level.
   - **Level Fit (15%)**: Compatibility between verified candidate tenure (or academic level for interns) and the target role expectations.
   - **Legacy Signal (10%)**: Grounding anchor from rule-based keyword match and semantic sentence embeddings.
4. **Recommendation Tiers**:
   - `advance` ($\ge 75.0$): Strong evidence across all must-have competencies with verified depth.
   - `consider` ($55.0 \dots < 75.0$): Relevant technical capabilities; may require bridging minor skill gaps.
   - `hold` ($35.0 \dots < 55.0$): Missing key must-haves or shallow evidence.
   - `not_a_fit` ($< 35.0$): Minimal alignment with core role competencies.
   - `not_eligible`: Explicit contradiction of hard eligibility constraints (work authorization, degree status).
5. **Score Policies (`config/scoring.yaml`)**:
   - `legacy`: Uses rule-based legacy score ($0.0 \dots 1.0$) as `final_score`.
   - `fit`: Uses deterministic fit score ($0.0 \dots 1.0$ scaled from $0 \dots 100$) as `final_score`.
   - `auto`: Automatically promotes `fit_score` to `final_score` only when calibration promotion gates pass.

---

## 2. Component Reference

### `NLP_Engine/jd/`
- `jd_profile.py`: `build_deterministic_profile()` parses raw JD text, identifies role family, seniority level, stated competencies, and hard constraints.
- `rubric_builder.py`: Selects standardized competencies from role taxonomy and merges them with user-stated requirements.
- `sufficiency.py`: Assesses whether the JD is sufficiently descriptive or generic/sparse, adjusting scoring bounds accordingly.

### `NLP_Engine/parsers/`
- `resume_parser.py`: Multi-format text extraction (PDF, DOCX, TXT) with section boundary detection (Experience, Education, Skills, Projects).
- `experience_extractor.py`: Extracts and normalizes employment date intervals, excluding education and certification dates from professional tenure calculations.

### `NLP_Engine/llm/`
- `orchestrator.py`: LLM orchestration with primary/fallback routing, exponential backoff, rate limiting, and SQLite prompt caching.
- `schemas.py`: Pydantic V2 data contracts (`JDProfile`, `ResumeAssessment`, `CandidateEvaluation`, `EvaluatedCompetency`).

### `NLP_Engine/evaluation/`
- `candidate_evaluator.py`: Implements `evaluate_from_reply()`, the single production entrypoint that enforces schema validation, verifies quotes via `QuoteVerifier`, and sets verification provenance.

### `NLP_Engine/decision/`
- `decision_builder.py`: Computes the 4-component score, applies must-have caps, evaluates review flags, and constructs the `CandidateDecision`.
- `pool.py`: Ranks candidate pools, segregates mixed legacy/AI evaluations, identifies near-miss candidates, and produces pool summaries.

### `NLP_Engine/jobs/`
- `job_store.py`: Thread-safe SQLite job repository (`cache/jobs.db`) storing job criteria, candidate processing status, and recruiter audit trails.
- `job_service.py`: Orchestrates async screening jobs, criteria re-ranking without LLM calls, blind screening anonymization, and CSV export.
