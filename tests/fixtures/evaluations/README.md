# Synthetic Evaluation Fixtures

All files in this directory (`eval_strong_backend.json`, `eval_keyword_stuffed.json`, `eval_intern_projects.json`) are **100% SYNTHETIC test fixtures**.

None of the data, names, projects, companies, or quotes correspond to any real person or candidate.

## Fixtures Overview
- `eval_strong_backend.json`: A strong mid-level backend engineer matching 8 stated competencies at depth 3-4 with verified quotes. Used to test `advance` tier calibration.
- `eval_keyword_stuffed.json`: A candidate with superficial keyword mentions across many skills at depth 1 with unverified quotes and missing projects. Used to test `not_a_fit`/`hold` tier calibration and `keyword_heavy_thin_evidence` flags.
- `eval_intern_projects.json`: An early-career SDE intern with 2 verified projects at depth 3 evaluated against the sparse HackerRank intern JD with inferred competencies from `config/role_rubrics/sde_intern.yaml`. Used to test intern level-fit floor (0.6) and `consider` tier calibration.
