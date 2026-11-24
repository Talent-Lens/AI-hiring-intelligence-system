# HireVision Recruiter UI Manual Verification Checklist

This checklist documents the complete recruiter triage workflow, UI screens, DOM elements, and manual verification steps for the upgraded NLP engine.

---

## Screen 1: Resume Upload & Configuration
- **Path / Trigger**: Initial landing page (`GET /`)
- **Key Elements**:
  - File Dropzone (`#fileDrop`, `#resumeFile`): Supports drag-and-drop or file browser multi-selection (PDF, DOCX, TXT).
  - Selected File Chips (`#filePreviewContainer`): Shows uploaded filenames with removal controls.
  - Job Description Input (`#jobText`): Textarea for full job description or brief.
  - Action Button (`#analyzeBtn`): Initiates batch processing with loading spinner (`#step1Loading`).
- **Verification Steps**:
  1. Drag multiple synthetic resume fixtures (`tests/fixtures/resumes/synthetic_*.txt`) into the dropzone.
  2. Paste job description text from `tests/fixtures/jds/backend_engineer.txt`.
  3. Click "Analyze & Rank Resumes".
  4. Ensure loading state appears and screen transitions to Step 2 upon completion.

---

## Screen 2: Candidate Ranking Leaderboard & Intelligence
- **Path / Trigger**: Rendered in `#panel-nlp` after analysis or job retrieval.
- **Key Elements**:
  - **Sparse JD Alert Banner** (`#sparseJdBanner`): Displays when generic or brief JD is detected; explains broadened evidence rubric.
  - **Mixed-Pool Alert Banner** (`#mixedPoolBanner`): Displays when pool contains both AI-evaluated and rule-based fallback profiles; clarifies score segregation.
  - **Blind Screening Toggle** (`#blindModeToggle`): Checkbox that scrubs candidate names to `Candidate #<rank> [Scrubbed]` and masks emails, phones, and portfolio URLs.
  - **Recruiter Action Buttons**:
    - "Shortlist Selected" (`#bulkShortlistBtn`)
    - "Reject Selected" (`#bulkRejectBtn`)
    - "Hold Selected" (`#bulkHoldBtn`)
    - "Export CSV" (`#exportCsvBtn`)
  - **Criteria Re-Ranking Panel** (`#criteriaPanel`):
    - Toggled via "Adjust Criteria" (`#toggleCriteriaBtn`).
    - Adjust importance (`must`, `should`, `nice`) and weight (`0.5..2.0`).
    - Click "Apply & Re-Rank" (`#applyCriteriaBtn`) for instant re-scoring without LLM provider calls.
  - **Leaderboard Table** (`#leaderboardContainer`, `#leaderboardBody`):
    - Select All checkbox (`#selectAllCandidates`).
    - Columns: Rank, Candidate File / Name, Tier (`advance`, `consider`, `hold`, `not_a_fit`, `not_eligible`), Fit Score, Score Source (`FIT` vs `LEGACY`), Confidence (`high`, `medium`, `low`), Experience (years), Recruiter Status, Inspect Button.
- **Verification Steps**:
  1. Toggle Blind Screening Mode: confirm real candidate names become anonymous pseudonyms.
  2. Select 2 candidates using row checkboxes and click "Shortlist Selected": confirm status column updates to `SHORTLIST`.
  3. Click "Export CSV": confirm CSV file downloads with valid triage headers.
  4. Open "Adjust Criteria", change a requirement weight, and click "Apply & Re-Rank": confirm table re-sorts immediately.

---

## Screen 2 Drawer: Candidate Detail & Evidence Inspector
- **Path / Trigger**: Clicking any row or "Inspect" button in the Leaderboard opens `#candidateDetailContainer`.
- **Key Elements**:
  - Candidate Switcher Tabs (`#candTabsBar`): 1-click tab switching across all candidates.
  - Header: Candidate Name / ID (`#drawerCandidateName`), Tier badge (`#drawerTierBadge`), Confidence badge (`#drawerConfidenceBadge`).
  - 4-Component Score Grid (`#drawerComponentScores`):
    - Fit Score (`#drawerFitScore`)
    - Skill Coverage (55%) (`#drawerCoverageVal`)
    - Depth & Quality (20%) (`#drawerDepthVal`)
    - Level Fit (15%) (`#drawerLevelVal`)
    - Experience & Legacy (`#nlpExperience`)
  - Audit & Review Flags (`#drawerFlags`): Displays chips for audit flags (e.g. `unverified_claims`, `sparse_jd`, `needs_review`).
  - Recruiter Decision Form:
    - Action dropdown (`#candidateActionSelect`): Shortlist, Hold, Reject.
    - Reason Tag input (`#candidateReasonTag`).
    - Recruiter Notes (`#candidateNotesInput`).
    - "Save Decision" button saving to candidate store.
  - Evidence Quotes with Highlighted Spans (`#drawerEvidenceSpans`):
    - Displays verbatim resume quotes with matching text highlighted in `<mark class="evidence-highlight">`.
    - Verification status indicator (`[VERIFIED SPAN]` vs `[UNVERIFIED CLAIM]`).
  - Competency Evaluation Table (`#drawerCompetencyTable`):
    - Columns: Competency, Claimed Level, Scored Level, Verification Status, Depth, Credit.
  - Demonstrated / Mentioned / Missing Skills tags (`#provenSkills`, `#mentionedSkills`, `#missingSkills`).
  - Candidate Insights (`#strengthsList`, `#weaknessesList`, `#recommendationsList`).
- **Verification Steps**:
  1. Click "Inspect" on Candidate #1: verify drawer loads with complete score cards and highlighted evidence spans.
  2. Verify evidence quote spans show green highlight and verification tags.
  3. Set Action to "Shortlist", enter note "Strong technical depth", and click "Save Decision".
  4. Verify confirmation message appears and leaderboard row reflects updated action.

---

## Screen 3: Live Interview Assessment Mode
- **Path / Trigger**: Step 3 (`#panel-3`) accessed via "Proceed to Camera Interview".
- **Key Elements**:
  - Technical Interview Question (`#questionText`).
  - Mode Switcher: Speak on Camera vs Type Written Response.
  - Camera Viewfinder (`#videoFeed`) with recording indicator and volume meter.
  - Written Answer Textarea (`#writtenAnswerInput`) with 2-minute countdown timer.
- **Verification Steps**:
  1. Click "Proceed to Camera Interview": ensure tailored question is displayed.
  2. Switch between camera mode and written response mode.
  3. Submit answer to proceed to Final Results.

---

## Screen 4: Multi-Factor AI Verdict
- **Path / Trigger**: Step 4 (`#panel-4`).
- **Key Elements**:
  - Verdict Banner (`#verdictBox`, `#verdictScore`, `#verdictTitle`).
  - Multi-Factor Signal Breakdown:
    - NLP Resume Match (`#nlpFinal`)
    - Spoken Answer Relevance (`#spokenScore`)
    - CV Visual Confidence (`#confScore`)
    - Eye Contact Ratio (`#eyeScore`)
    - Head Posture Stability (`#postureScore`)
  - Executive Report Modal (`openExecutiveReportModal()`): Printable view of candidate assessment.
- **Verification Steps**:
  1. Ensure all score signals render within [0..100] scale.
  2. Open Executive Report: verify comprehensive summary matches candidate data.
