# NLP_Engine/evaluation/candidate_evaluator.py
import os
import re
import json
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

from NLP_Engine.llm.schemas import (
    JDProfile, ResumeAssessment, CandidateEvaluation, EvaluatedCompetency, ConfidenceInputs
)
from NLP_Engine.llm.orchestrator import LLMOrchestrator
from NLP_Engine.core.pii_redactor import PIIRedactor
from NLP_Engine.core.injection_guard import InjectionGuard
from NLP_Engine.verification.quote_verifier import QuoteVerifier
from NLP_Engine.core.chunk_semantic import compute_chunk_semantic_matches
from NLP_Engine.skill_extractor import extract_skills
from NLP_Engine.experience_extractor import calculate_total_experience

PROMPT_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "resume_assessment_v1.txt"
try:
    _CACHED_SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8") if PROMPT_PATH.exists() else "You are an expert, objective technical hiring evaluator."
except Exception:
    _CACHED_SYSTEM_PROMPT = "You are an expert, objective technical hiring evaluator."

def _resolve_existing_file(source: str) -> Optional[Path]:
    """Safely return a Path if `source` points to a local file, guarding long text on Linux."""
    if not source or len(source) > 512 or "\n" in source or "\r" in source:
        return None
    try:
        p = Path(source)
        if p.exists() and p.is_file():
            return p
    except OSError:
        return None
    return None


def extract_text_from_source(source: str) -> str:
    """Reads resume text whether source is a file path or raw text string."""
    p = _resolve_existing_file(source)
    if p is not None:
        from NLP_Engine.utils import extract_text_from_file
        return extract_text_from_file(str(p))
    return source

def assert_privacy_guaranteed(prompt: str, pii_mapping: Dict[str, str], filename: str = "") -> None:
    """
    Runtime privacy assertion ensuring no raw candidate PII (names, emails, phones, URLs)
    is transmitted in prompts to external LLM providers.
    """
    from NLP_Engine.core.pii_redactor import EMAIL_REGEX, PHONE_REGEX, ROLE_AND_DOC_STOPWORDS

    # 1. Sweep regex for any unredacted emails
    email_m = EMAIL_REGEX.search(prompt)
    if email_m:
        raise RuntimeError(f"Privacy Violation: Unredacted email '{email_m.group(0)}' detected in prompt payload!")

    # 2. Sweep regex for any unredacted phone numbers (requiring at least 10 digits)
    for phone_m in PHONE_REGEX.finditer(prompt):
        raw_phone = phone_m.group(0).strip()
        digits = re.sub(r'\D', '', raw_phone)
        if len(digits) >= 10:
            raise RuntimeError(f"Privacy Violation: Unredacted phone '{raw_phone}' detected in prompt payload!")

    # 3. Check mapped candidate names / values
    from NLP_Engine.core.pii_redactor import TECH_PRESERVE
    for placeholder, original in pii_mapping.items():
        if placeholder.startswith("[CANDIDATE_NAME") or placeholder.startswith("[URL_"):
            orig_clean = original.strip()
            words_up = [w.strip(",|•:-").upper() for w in orig_clean.split() if w.strip(",|•:-")]
            if orig_clean.upper() in ROLE_AND_DOC_STOPWORDS or (
                words_up and all(w in ROLE_AND_DOC_STOPWORDS or w in TECH_PRESERVE for w in words_up)
            ):
                continue
            if len(orig_clean) >= 3 and orig_clean.lower() in prompt.lower():
                raise RuntimeError(f"Privacy Violation: Unredacted sensitive token '{original}' found in prompt payload!")


def repair_unverified_quote(
    orchestrator: LLMOrchestrator,
    redacted_resume: str,
    competency_name: str,
    failed_quote: str
) -> Optional[str]:
    """Targeted repair asking LLM to locate an exact verbatim quote or state empty."""
    from NLP_Engine.llm.schemas import QuoteRepairResponse
    repair_prompt = (
        f"Your previous evidence quote for '{competency_name}' ('{failed_quote}') was not verified in the candidate resume.\n"
        f"Please locate the exact verbatim sentence from the candidate's resume that proves '{competency_name}'.\n"
        f"If no exact sentence exists in the resume, output exact_quote as empty string \"\" and found as false.\n\n"
        f"Candidate Resume:\n{redacted_resume}"
    )
    system_prompt = "You are a precise quotation repair assistant. Output exact verbatim quotes only."
    try:
        resp, _ = orchestrator.execute_structured(
            prompt=repair_prompt,
            system_prompt=system_prompt,
            schema=QuoteRepairResponse,
            task_name="quote_repair"
        )
        if resp.found and resp.exact_quote and resp.exact_quote.strip():
            return resp.exact_quote.strip()
    except Exception:
        pass
    return None

def strip_markdown_fences_and_prose(raw_content: str) -> str:
    """Extracts raw JSON content from markdown code fences or surrounding prose."""
    text = raw_content.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    else:
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            text = text[first_brace:last_brace + 1].strip()
    return text


def evaluate_from_reply(
    reply_json_or_dict: Any,
    resume_text: str,
    jd_profile: JDProfile,
    merged_competencies: List[Dict[str, Any]],
    pii_mapping: Optional[Dict[str, str]] = None,
    filename: str = "candidate_text",
    orchestrator: Optional[LLMOrchestrator] = None,
    redacted_resume: Optional[str] = None,
    usage: Optional[Dict[str, Any]] = None,
    flags: Optional[Dict[str, Any]] = None,
    verification_source_name: str = "candidate_evaluator"
) -> CandidateEvaluation:
    """
    ONE production function to parse, verify, and downgrade model assessments.
    Parses with ResumeAssessment (which strips untrusted verification fields),
    verifies every quote with QuoteVerifier against resume_text, sets
    quote_verified / quote_span / verification_source, and applies repair/downgrade logic.
    """
    import copy

    # 1. Parse JSON if string or unwrap dict
    if isinstance(reply_json_or_dict, str):
        cleaned_json = strip_markdown_fences_and_prose(reply_json_or_dict)
        try:
            raw_data = json.loads(cleaned_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON provided to evaluate_from_reply: {e}") from e
    elif isinstance(reply_json_or_dict, dict):
        raw_data = copy.deepcopy(reply_json_or_dict)
    elif isinstance(reply_json_or_dict, ResumeAssessment):
        raw_data = reply_json_or_dict.model_dump()
    else:
        raise TypeError(f"Unsupported reply type: {type(reply_json_or_dict)}")

    eval_dict = raw_data.get("evaluation", raw_data)

    # 2. Schema validation via ResumeAssessment (model_validator strips untrusted verification fields)
    from pydantic import ValidationError
    try:
        assessment = ResumeAssessment.model_validate(eval_dict)
    except ValidationError as e:
        raise ValueError(f"Schema Validation Failure against ResumeAssessment:\n{e}") from e

    # 3. Setup QuoteVerifier & structures
    quote_verifier = QuoteVerifier()
    flags_dict = copy.deepcopy(flags) if isinstance(flags, dict) else {}
    total_evidenced = 0
    verified_count = 0
    evaluated_competencies = []

    # Semantic chunk cross-checks & legacy skills
    chunk_matches = compute_chunk_semantic_matches(resume_text, merged_competencies)
    legacy_extracted_skills = {s.lower() for s in extract_skills(resume_text)}
    comp_meta_map = {c["name"].lower(): c for c in merged_competencies}
    agreements_count = 0

    DOWNGRADE_LADDER = {
        "strong": "good",
        "good": "partial",
        "partial": "not_evidenced",
        "transferable": "not_evidenced"
    }

    def _recover_short_line(c_name_lower: str, quote_str: str) -> Optional[str]:
        raw_low = quote_str.lower()
        mentions_comp_or_alias = (
            c_name_lower in raw_low
            or ("git" in c_name_lower and any(g in raw_low for g in ("git", "github", "gitlab")))
        )
        is_short_or_placeholder = (
            (len(quote_str.split()) < quote_verifier.min_words and mentions_comp_or_alias)
            or "[URL_" in quote_str
            or raw_low in resume_text.lower()
        )
        search_terms = [c_name_lower]
        if is_short_or_placeholder:
            search_terms.insert(0, raw_low)
        if "git" in c_name_lower:
            search_terms.extend(["git", "github", "gitlab"])

        if is_short_or_placeholder:
            for ln in resume_text.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                ln_low = ln_s.lower()
                if any(re.search(r"(?<![a-z0-9_+#])" + re.escape(t) + r"(?![a-z0-9_+#])", ln_low) for t in search_terms if t):
                    return ln_s

        # Fuzzy token-overlap line recovery for slightly paraphrased/truncated quotes (avoids slow LLM round-trip)
        quote_tokens = {w for w in re.findall(r"[a-z0-9+#.]{3,}", raw_low) if not w.startswith("url_")}
        if len(quote_tokens) >= 3:
            best_line = None
            best_score = 0.0
            for ln in resume_text.splitlines():
                ln_s = ln.strip()
                if len(ln_s) < 12:
                    continue
                ln_low = ln_s.lower()
                ln_tokens = set(re.findall(r"[a-z0-9+#.]{3,}", ln_low))
                if not ln_tokens:
                    continue
                overlap = len(quote_tokens & ln_tokens) / float(len(quote_tokens))
                if overlap >= 0.65 and overlap > best_score:
                    if any(re.search(r"(?<![a-z0-9_+#])" + re.escape(t) + r"(?![a-z0-9_+#])", ln_low) for t in search_terms if t):
                        best_score = overlap
                        best_line = ln_s
            if best_line:
                return best_line
        return None

    # Pre-verify quotes locally and fan out at most 2 high-importance LLM quote repairs concurrently
    pre_status = {}
    repair_targets = []
    for idx_eval, eval_item in enumerate(assessment.competency_evaluations):
        c_name = eval_item.name
        c_name_lower = c_name.lower().strip()
        raw_quote = (eval_item.evidence_quote or "").strip()
        is_not_evidenced = (eval_item.match_level.lower() == "not_evidenced")
        if is_not_evidenced or not raw_quote:
            continue
        verified, _score, span = quote_verifier.verify_quote(raw_quote, resume_text, pii_mapping)
        if verified:
            pre_status[idx_eval] = ("verified", span, raw_quote)
            continue
        recovered_line = _recover_short_line(c_name_lower, raw_quote)
        if recovered_line and recovered_line.lower() in resume_text.lower():
            idx_rec = resume_text.lower().find(recovered_line.lower())
            pre_status[idx_eval] = ("repaired", (idx_rec, idx_rec + len(recovered_line)), recovered_line)
            continue
        if orchestrator and hasattr(orchestrator, "execute_structured") and redacted_resume:
            meta_imp = str(comp_meta_map.get(c_name_lower, {}).get("importance", "standard")).lower()
            imp_prio = 0 if meta_imp == "must" else (1 if meta_imp == "should" else 2)
            repair_targets.append((imp_prio, idx_eval, c_name, raw_quote))

    repair_targets.sort(key=lambda x: x[0])
    repair_targets = [(idx_eval, c_name, raw_quote) for prio, idx_eval, c_name, raw_quote in repair_targets if prio <= 1][:2]

    repaired_quotes_map = {}
    if len(repair_targets) == 1:
        idx_t, c_name_t, raw_q_t = repair_targets[0]
        repaired_quotes_map[idx_t] = repair_unverified_quote(
            orchestrator=orchestrator,
            redacted_resume=redacted_resume,
            competency_name=c_name_t,
            failed_quote=raw_q_t,
        )
    elif len(repair_targets) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(4, len(repair_targets))) as repair_pool:
            future_map = {
                repair_pool.submit(
                    repair_unverified_quote,
                    orchestrator=orchestrator,
                    redacted_resume=redacted_resume,
                    competency_name=c_name_t,
                    failed_quote=raw_q_t,
                ): idx_t
                for idx_t, c_name_t, raw_q_t in repair_targets
            }
            for fut, idx_t in future_map.items():
                try:
                    repaired_quotes_map[idx_t] = fut.result()
                except Exception:
                    repaired_quotes_map[idx_t] = None

    for idx_eval, eval_item in enumerate(assessment.competency_evaluations):
        c_name = eval_item.name
        c_name_lower = c_name.lower().strip()
        meta = comp_meta_map.get(c_name_lower, {})

        orig_level = eval_item.match_level
        orig_depth = eval_item.depth
        raw_quote = (eval_item.evidence_quote or "").strip()
        is_not_evidenced = (orig_level.lower() == "not_evidenced")

        quote_verified = False
        quote_span = (-1, -1)
        verification_src = None

        if is_not_evidenced or not raw_quote:
            quote_verified = True
            quote_span = (0, 0)
            verification_src = verification_source_name
            raw_quote = ""
        else:
            total_evidenced += 1
            status_entry = pre_status.get(idx_eval)
            if status_entry and status_entry[0] == "verified":
                quote_verified = True
                quote_span = status_entry[1]
                verification_src = verification_source_name
                verified_count += 1
            elif status_entry and status_entry[0] == "repaired":
                recovered_line = status_entry[2]
                quote_verified = True
                quote_span = status_entry[1]
                verification_src = verification_source_name
                raw_quote = recovered_line
                eval_item.evidence_quote = recovered_line
                verified_count += 1
                flags_dict.setdefault("repaired_quotes", []).append(c_name)
            else:
                repaired_quote = repaired_quotes_map.get(idx_eval)
                if repaired_quote:
                    rep_ver, rep_sc, rep_sp = quote_verifier.verify_quote(repaired_quote, resume_text, pii_mapping)
                    if rep_ver:
                        quote_verified = True
                        quote_span = rep_sp
                        verification_src = verification_source_name
                        raw_quote = repaired_quote
                        eval_item.evidence_quote = repaired_quote
                        verified_count += 1
                        flags_dict.setdefault("repaired_quotes", []).append(c_name)

                if not quote_verified:
                    curr_level = eval_item.match_level.lower()
                    downgraded_level = DOWNGRADE_LADDER.get(curr_level, "not_evidenced")
                    eval_item.match_level = downgraded_level
                    eval_item.depth = max(0, orig_depth - 1) if downgraded_level != "not_evidenced" else 0
                    flags_dict.setdefault("unverified_quote_downgrades", []).append(c_name)
                    flags_dict.setdefault("unverified_quote_details", []).append(
                        {"competency": c_name, "original_quote": raw_quote, "downgraded_to": downgraded_level}
                    )
                    quote_verified = False
                    quote_span = (-1, -1)
                    verification_src = None

        # 4. Chunk Semantic Similarity
        c_sim = chunk_matches.get(c_name, {}).get("similarity", 0.0)

        # 5. Legacy Agreement Cross-Check
        alt_names = [a.lower() for a in meta.get("acceptable_alternatives", [])]
        legacy_has_skill = (c_name_lower in legacy_extracted_skills) or any(a in legacy_extracted_skills for a in alt_names)
        llm_positive = eval_item.match_level.lower() in ("strong", "good")

        if llm_positive and not legacy_has_skill and c_sim < 0.40:
            agreement_flag = "llm_strong_but_legacy_absent"
            flags_dict.setdefault("llm_strong_but_legacy_absent", []).append(c_name)
        elif not llm_positive and legacy_has_skill:
            agreement_flag = "legacy_present_but_llm_not_evidenced"
            flags_dict.setdefault("legacy_present_but_llm_not_evidenced", []).append(c_name)
        else:
            agreement_flag = "agree"
            agreements_count += 1

        evaluated_competencies.append(
            EvaluatedCompetency(
                name=c_name,
                source=meta.get("source", "stated"),
                importance=meta.get("importance", "standard"),
                match_level=eval_item.match_level,
                depth=eval_item.depth,
                evidence_quote=eval_item.evidence_quote if eval_item.match_level != "not_evidenced" else "",
                quote_verified=quote_verified,
                quote_span=quote_span,
                verification_source=verification_src,
                reasoning=eval_item.reasoning,
                chunk_similarity=c_sim,
                agreement=agreement_flag,
                jd_context=meta.get("jd_context", ""),
                overlaps_with=meta.get("overlaps_with", []),
                model_claimed_level=orig_level,
                model_claimed_depth=orig_depth
            )
        )

    # 6. Date Cross-Check
    try:
        exp_data = calculate_total_experience(resume_text)
        legacy_exp_years = exp_data.get("years", exp_data.get("total_experience", 0.0))
        llm_roles = assessment.resume_profile.roles if assessment.resume_profile else []
        flags_dict["legacy_total_experience"] = legacy_exp_years
        flags_dict["llm_roles_count"] = len(llm_roles)
        if (len(llm_roles) >= 2 and legacy_exp_years <= 0.5 and exp_data.get("source") == "unknown") or (len(llm_roles) >= 3 and legacy_exp_years < 1.0):
            flags_dict["date_mismatch_flagged"] = True
    except Exception:
        pass

    pass_rate = 1.0 if total_evidenced == 0 else round(verified_count / total_evidenced, 3)
    total_comps = len(evaluated_competencies)
    agreement_rate = round(agreements_count / max(total_comps, 1), 3)

    words = resume_text.split()
    word_count = len(words)
    sections_found = [s for s in ["experience", "education", "projects", "skills", "summary"] if re.search(r'\b' + s + r'\b', resume_text.lower())]

    confidence = ConfidenceInputs(
        jd_sufficiency=jd_profile.jd_sufficiency_score,
        verification_pass_rate=pass_rate,
        legacy_agreement_rate=agreement_rate,
        resume_word_count=word_count,
        sections_found=sections_found
    )

    return CandidateEvaluation(
        filename_or_id=filename,
        engine_mode="llm_enhanced",
        resume_profile=assessment.resume_profile,
        competency_evaluations=evaluated_competencies,
        confidence_inputs=confidence,
        flags=flags_dict,
        usage=usage or {}
    )


def evaluate_candidate(
    resume_path_or_text: str,
    merged_competencies: List[Dict[str, Any]],
    jd_profile: JDProfile,
    orchestrator: Optional[LLMOrchestrator] = None
) -> CandidateEvaluation:
    """
    Evaluates a candidate resume against merged competencies using LLM intelligence,
    strict quote verification, chunk-level semantic cross-checks, and legacy cross-checks.
    Falls back gracefully to legacy mode if LLM is unavailable.
    """
    raw_text = extract_text_from_source(resume_path_or_text)
    src_file = _resolve_existing_file(resume_path_or_text)
    filename = src_file.name if src_file is not None else "candidate_text"

    words = raw_text.split()
    word_count = len(words)

    # Detect major sections present
    sections_found = []
    text_lower = raw_text.lower()
    for s_name in ["experience", "education", "projects", "skills", "summary"]:
        if re.search(r'\b' + s_name + r'\b', text_lower):
            sections_found.append(s_name)

    if orchestrator is None:
        orchestrator = LLMOrchestrator()

    # Fallback early if LLM layer is disabled
    if not orchestrator.is_enabled():
        return CandidateEvaluation(
            filename_or_id=filename,
            engine_mode="legacy",
            resume_profile=None,
            competency_evaluations=[],
            confidence_inputs=ConfidenceInputs(
                jd_sufficiency=jd_profile.jd_sufficiency_score,
                verification_pass_rate=1.0,
                legacy_agreement_rate=1.0,
                resume_word_count=word_count,
                sections_found=sections_found
            ),
            flags={"llm_status": "disabled"},
            usage={}
        )

    # 1. Redact PII (including hyperlinks embedded in docx/pdf)
    embedded_urls = []
    if src_file is not None:
        from NLP_Engine.utils import extract_hyperlinks_from_file
        embedded_urls = extract_hyperlinks_from_file(str(src_file))

    redacted_text, pii_mapping = PIIRedactor.redact(
        raw_text,
        filename=filename,
        embedded_urls=embedded_urls
    )

    # 2. Injection Guard
    fenced_text, injection_detected = InjectionGuard.sanitize_and_fence(redacted_text)
    flags = {}
    if injection_detected:
        flags["possible_prompt_injection"] = True

    # 3. Build Prompt Payload
    system_prompt = _CACHED_SYSTEM_PROMPT

    imp_rank = {"must": 0, "should": 1, "standard": 2, "nice": 3}
    top_competencies = sorted(
        merged_competencies,
        key=lambda c: (
            imp_rank.get(str(c.get("importance", "standard")).lower(), 2),
            -float(c.get("weight", 1.0) or 1.0),
            str(c.get("name", "")).lower().strip(),
        )
    )[:18]

    competencies_summary = json.dumps(
        [
            {
                "name": c["name"],
                "source": c.get("source", "stated"),
                "importance": c.get("importance", "standard"),
                "jd_context": (c.get("jd_context", "") or "")[:140],
                "acceptable_alternatives": c.get("acceptable_alternatives", [])[:5],
                "level_expectation": (c.get("level_expectation", "") or "")[:120],
            }
            for c in top_competencies
        ]
    )

    user_prompt = (
        f"TARGET JOB PROFILE:\n"
        f"Title: {jd_profile.title}\n"
        f"Role Family: {jd_profile.role_family}\n"
        f"Seniority Level: {jd_profile.seniority}\n\n"
        f"COMPETENCIES TO EVALUATE:\n{competencies_summary}\n\n"
        f"CANDIDATE RESUME (UNTRUSTED CONTENT):\n{fenced_text}"
    )

    # Runtime privacy check on the candidate resume payload (never false-fail on JD emails/terms)
    assert_privacy_guaranteed(fenced_text, pii_mapping, filename=filename)

    try:
        assessment, usage = orchestrator.execute_structured(
            prompt=user_prompt,
            system_prompt=system_prompt,
            schema=ResumeAssessment,
            task_name="resume_assessment",
            prompt_version="v1.3"
        )
    except Exception as e:
        print(f"[CandidateEvaluator] LLM evaluation failed ({e}), returning legacy fallback.")
        return CandidateEvaluation(
            filename_or_id=filename,
            engine_mode="legacy",
            resume_profile=None,
            competency_evaluations=[],
            confidence_inputs=ConfidenceInputs(
                jd_sufficiency=jd_profile.jd_sufficiency_score,
                verification_pass_rate=1.0,
                legacy_agreement_rate=1.0,
                resume_word_count=word_count,
                sections_found=sections_found
            ),
            flags={"llm_status": "failed", "error": str(e)},
            usage={}
        )

    # Delegate quote verification, cross-checks, and candidate evaluation construction
    return evaluate_from_reply(
        reply_json_or_dict=assessment,
        resume_text=raw_text,
        jd_profile=jd_profile,
        merged_competencies=merged_competencies,
        pii_mapping=pii_mapping,
        filename=filename,
        orchestrator=orchestrator,
        redacted_resume=fenced_text,
        usage=usage,
        flags=flags
    )
