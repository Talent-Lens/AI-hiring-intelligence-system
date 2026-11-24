# HireVision Engine Known Limitations & Operational Constraints

## 1. Document Extraction & OCR Boundaries

- **Scanned Image PDFs**: Resumes that are purely image scans without an embedded text layer (OCR) cannot be parsed by standard text extractors. They are flagged with `parse_failures: UnsupportedFormat_NoTextLayer` and routed for manual document review.
- **Complex Multi-Column Tables**: Multi-column text layouts are reconstructed sequentially. While section detection reliably segments Experience and Education, non-standard column layouts may occasionally merge adjacent column lines.

---

## 2. Language & Internationalization

- **Primary Language**: Technical competency rubrics, keyword matching taxonomies, and quote verifiers are calibrated for English-language resumes.
- **Multilingual Support**: Non-English resumes will fall back to rule-based keyword extraction or require manual recruiter inspection.

---

## 3. Experience & Tenure Assumptions

- **Year-Only Employment Dates**: When a resume lists only years (e.g., `2021 - 2023`), the engine computes conservative min-max intervals (1.0 to 3.0 years) and calculates midpoint tenure with the flag `year_only_dates_detected`.
- **Concurrent Roles**: Overlapping employment intervals are merged to avoid artificial tenure inflation.

---

## 4. Sparse & Generic Job Descriptions

- When job descriptions lack detailed responsibilities or specific framework requirements (sufficiency score $< 60$), the engine activates broadened competency inference. Scores are anchored more heavily on fundamental software engineering capabilities, and the recruiter UI displays the `Sparse Job Description Detected` notice.
