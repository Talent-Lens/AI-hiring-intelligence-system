# HireVision Privacy & Public Repository Security Architecture

## 1. Principles & Threat Model

HireVision is engineered to handle candidate resumes while maintaining strict compliance with privacy standards and open-source hygiene.

### Privacy Invariants
1. **Mandatory Pre-LLM Redaction**:
   Candidate text is scrubbed of direct identifiers before transmission to any external provider.
2. **Runtime Privacy Assertion**:
   Before any payload leaves the host environment, an automated assertion verifies that candidate names, phone numbers, and email patterns are absent. A violation immediately halts transmission and falls back to local processing.
3. **Public Repository Hygiene**:
   Real candidate resumes, personal data, and proprietary client JDs are restricted strictly to gitignored local directories (`uploads/`, `data/`, `tests/live_outputs/`, `verification/`).

---

## 2. Redacted Identifier Scope

| Identifier Type | Redaction Pattern | Scrubbed Output |
|---|---|---|
| **Candidate Name** | Extracted from header / contact block | `[CANDIDATE_NAME_REDACTED]` |
| **Email Address** | Standard RFC 5322 regex | `<EMAIL>` |
| **Phone Number** | International & regional phone formats | `<PHONE>` |
| **Portfolio / Social Links** | GitHub, LinkedIn, personal domains | `<URL>` |
| **Street Address** | Address regex & city/state token matches | `[LOCATION_REDACTED]` |

---

## 3. Blind Screening Mode

In the recruiter UI and API, recruiters can activate **Blind Screening Mode**:
- Candidate real names are replaced with anonymous identifiers (`Candidate #1 [Scrubbed]`).
- Educational institutions, contact info, and employer names are masked in the candidate inspection drawer.
- Mitigates unconscious bias during initial stage resume triage.

---

## 4. Verification and Release Gate

Before code is promoted or released, the audit tool `scripts/public_release_check.py` verifies:
- Zero committed real resumes or PDFs (outside synthetic test fixtures).
- Zero unmasked phone numbers or emails in tracked files.
- Zero API keys or secrets in code or git history.
- Zero hardcoded local absolute file system paths.
