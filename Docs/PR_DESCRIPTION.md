# Pull Request: HireVision NLP Engine v2.0 Architecture & Recruiter Triage Platform

## Summary of Changes

This release delivers the complete HireVision NLP resume-screening engine upgrade, transforming the platform into a production-ready, explainable bulk candidate triage system.

### Key Capabilities Introduced
1. **Evidence-Grounded Triage (No LLM Scoring)**:
   - The LLM never computes numeric scores. It outputs structured competency match levels and verbatim resume evidence.
   - Deterministic quote verification (`evaluate_from_reply()`) validates every claim against raw text before credit is awarded.
2. **Four-Component Scoring & Tiering**:
   - `fit_score` based on Coverage (55%), Depth Quality (20%), Level Fit (15%), and Legacy Signal (10%).
   - Explicit recommendation tiers: `advance`, `consider`, `hold`, `not_a_fit`, `not_eligible`.
3. **Score Policy Resolution (Addendum B)**:
   - Configurable `final_score_policy` (`legacy`, `fit`, `auto`) with automated promotion gates.
   - Dual-score contracts guarantee backward compatibility with CV interview modules.
4. **Recruiter Decision UI & Async Bulk Jobs**:
   - Overhauled `index.html` with comparative leaderboard, candidate drawer with highlighted evidence spans, blind screening mode, bulk triage actions, and 1-click criteria re-ranking without provider API calls.
   - Persistent SQLite async job store (`cache/jobs.db`) with endpoints for `/screen-jobs`, `/screen-jobs/{id}/criteria`, and CSV export.
5. **Fairness, Adversarial & Performance Suite**:
   - Automated tests verifying demographic name invariance, educational prestige invariance, prompt injection immunity, homoglyph safety, and keyword stuffing detection.
   - High-throughput benchmark executing 200 synthetic profiles at >15 resumes/sec.

---

## Testing & Verification
- **Automated Tests**: All unit and integration test suites passing.
- **Fairness & Adversarial**: Zero score drift on demographic swaps (`tests/test_adversarial.py`).
- **UI Contract**: DOM element validation and JavaScript syntax verification passing clean (`scripts/verify_ui.py`).
- **Release Audit**: Clean release verification with zero PII leaks (`scripts/public_release_check.py`).
