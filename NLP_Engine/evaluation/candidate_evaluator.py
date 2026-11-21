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

def extract_text_from_source(source: str) -> str:
    """Reads resume text whether source is a file path or raw text string."""
    p = Path(source)
    if p.exists() and p.is_file():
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
    for placeholder, original in pii_mapping.items():
        if placeholder.startswith("[CANDIDATE_NAME") or placeholder.startswith("[URL_"):
            orig_clean = original.strip()
            if orig_clean.upper() in ROLE_AND_DOC_STOPWORDS:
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
    filename = Path(resume_path_or_text).name if Path(resume_path_or_text).exists() else "candidate_text"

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
    p_src = Path(resume_path_or_text)
    if p_src.exists() and p_src.is_file():
        from NLP_Engine.utils import extract_hyperlinks_from_file
        embedded_urls = extract_hyperlinks_from_file(str(p_src))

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
    system_prompt = "You are an expert, objective technical hiring evaluator."
    if PROMPT_PATH.exists():
        try:
            with open(PROMPT_PATH, "r", encoding="utf-8") as f:
                system_prompt = f.read()
        except Exception:
            pass

    competencies_summary = json.dumps(
        [
            {
                "name": c["name"],
                "source": c.get("source", "stated"),
                "importance": c.get("importance", "standard"),
                "jd_context": c.get("jd_context", ""),
                "description": c.get("description", ""),
                "acceptable_alternatives": c.get("acceptable_alternatives", []),
                "level_expectation": c.get("level_expectation", ""),
                "overlaps_with": c.get("overlaps_with", [])
            }
            for c in merged_competencies
        ],
        indent=2
    )

    user_prompt = (
        f"TARGET JOB PROFILE:\n"
        f"Title: {jd_profile.title}\n"
        f"Role Family: {jd_profile.role_family}\n"
        f"Seniority Level: {jd_profile.seniority}\n\n"
        f"COMPETENCIES TO EVALUATE:\n{competencies_summary}\n\n"
        f"CANDIDATE RESUME (UNTRUSTED CONTENT):\n{fenced_text}"
    )

    # Runtime privacy check
    assert_privacy_guaranteed(user_prompt, pii_mapping, filename=filename)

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

    # 4. Quote Verification & Targeted Repair
    quote_verifier = QuoteVerifier()
    total_evidenced = 0
    verified_count = 0

    evaluated_competencies = []
    # Compute chunk semantic matches
    chunk_matches = compute_chunk_semantic_matches(raw_text, merged_competencies)
    # Legacy extracted skills
    legacy_extracted_skills = {s.lower() for s in extract_skills(raw_text)}

    comp_meta_map = {c["name"].lower(): c for c in merged_competencies}

    agreements_count = 0

    for eval_item in assessment.competency_evaluations:
        c_name = eval_item.name
        c_name_lower = c_name.lower().strip()
        meta = comp_meta_map.get(c_name_lower, {})

        is_not_evidenced = (eval_item.match_level.lower() == "not_evidenced")
        raw_quote = eval_item.evidence_quote.strip()

        quote_verified = False
        quote_span = (-1, -1)

        if is_not_evidenced or not raw_quote:
            quote_verified = True
            quote_span = (0, 0)
        else:
            total_evidenced += 1
            verified, score, span = quote_verifier.verify_quote(raw_quote, raw_text, pii_mapping)
            if verified:
                quote_verified = True
                quote_span = span
                verified_count += 1
            else:
                # Targeted repair retry
                repaired_quote = None
                if orchestrator and hasattr(orchestrator, "execute_structured"):
                    repaired_quote = repair_unverified_quote(
                        orchestrator=orchestrator,
                        redacted_resume=fenced_text,
                        competency_name=c_name,
                        failed_quote=raw_quote
                    )

                if repaired_quote:
                    rep_ver, rep_sc, rep_sp = quote_verifier.verify_quote(repaired_quote, raw_text, pii_mapping)
                    if rep_ver:
                        quote_verified = True
                        quote_span = rep_sp
                        raw_quote = repaired_quote
                        eval_item.evidence_quote = repaired_quote
                        verified_count += 1
                        flags.setdefault("repaired_quotes", []).append(c_name)

                if not quote_verified:
                    # Downgrade when repair also fails
                    downgrade_ladder = {
                        "strong": "good",
                        "good": "marginal",
                        "marginal": "not_evidenced"
                    }
                    curr_level = eval_item.match_level.lower()
                    eval_item.match_level = downgrade_ladder.get(curr_level, "not_evidenced")
                    eval_item.depth = max(0, eval_item.depth - 1)
                    flags.setdefault("unverified_quote_downgrades", []).append(c_name)
                    quote_verified = False
                    quote_span = (-1, -1)

        # 5. Chunk Semantic Similarity
        c_sim = chunk_matches.get(c_name, {}).get("similarity", 0.0)

        # 6. Legacy Agreement Cross-Check
        # Check if skill or its acceptable alternatives were detected in legacy extractor
        alt_names = [a.lower() for a in meta.get("acceptable_alternatives", [])]
        legacy_has_skill = (c_name_lower in legacy_extracted_skills) or any(a in legacy_extracted_skills for a in alt_names)

        llm_positive = eval_item.match_level.lower() in ("strong", "good")

        if llm_positive and not legacy_has_skill and c_sim < 0.40:
            agreement_flag = "llm_strong_but_legacy_absent"
            flags.setdefault("llm_strong_but_legacy_absent", []).append(c_name)
        elif not llm_positive and legacy_has_skill:
            agreement_flag = "legacy_present_but_llm_not_evidenced"
            flags.setdefault("legacy_present_but_llm_not_evidenced", []).append(c_name)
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
                verification_source="candidate_evaluator" if quote_verified else None,
                reasoning=eval_item.reasoning,
                chunk_similarity=c_sim,
                agreement=agreement_flag,
                jd_context=meta.get("jd_context", ""),
                overlaps_with=meta.get("overlaps_with", [])
            )
        )

    # 7. Date Cross-Check
    try:
        exp_data = calculate_total_experience(raw_text)
        legacy_exp_years = exp_data.get("years", exp_data.get("total_experience", 0.0))
        llm_roles = assessment.resume_profile.roles if assessment.resume_profile else []
        flags["legacy_total_experience"] = legacy_exp_years
        flags["llm_roles_count"] = len(llm_roles)
        if (len(llm_roles) >= 2 and legacy_exp_years <= 0.5 and exp_data.get("source") == "unknown") or (len(llm_roles) >= 3 and legacy_exp_years < 1.0):
            flags["date_mismatch_flagged"] = True
    except Exception:
        pass

    pass_rate = 1.0 if total_evidenced == 0 else round(verified_count / total_evidenced, 3)
    total_comps = len(evaluated_competencies)
    agreement_rate = round(agreements_count / max(total_comps, 1), 3)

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
        flags=flags,
        usage=usage
    )
