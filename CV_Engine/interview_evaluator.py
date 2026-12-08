import os
import random
import re
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from NLP_Engine.model_singleton import get_model
from sklearn.metrics.pairwise import cosine_similarity

ROLE_QUESTIONS = {
    "Engineering": [
        "Can you explain your experience building scalable microservices and APIs with Python, FastAPI, and Docker?",
        "How do you handle database indexing, connection pooling, and caching with PostgreSQL and Redis?",
        "Describe a challenging technical architecture problem you solved in your recent backend projects."
    ],
    "Data_AI": [
        "How do you approach training and deploying deep learning models with PyTorch and MLOps pipelines?",
        "Can you walk through your data preprocessing, feature engineering, and evaluation steps for machine learning models?",
        "How do you handle model latency, optimization, and real-time inference in production?"
    ],
    "Finance": [
        "Walk us through your process for building financial models, forecasting revenue, and performing enterprise valuation.",
        "How do you ensure GAAP compliance and accuracy when analyzing financial statements and SQL data reports?",
        "Describe a time when your financial forecasting directly influenced a key strategic business decision."
    ],
    "Marketing": [
        "How do you design content strategies and SEO campaign structures to optimize organic growth and conversion funnels?",
        "What metrics in Google Analytics do you prioritize when evaluating multi-channel campaign ROI?",
        "Can you describe a high-performing digital marketing campaign you launched and its key performance metrics?"
    ],
    "General": [
        "Please describe your core technical strengths, relevant project experience, and how you approach solving complex problems.",
        "Walk us through a major project you led, highlighting your technical contributions and key engineering decisions."
    ]
}

def generate_interview_question(domain="Engineering", candidate_skills=None):
    """
    Generates a targeted, domain-matched interview question suited to any profession.
    """
    skills_str = ""
    if candidate_skills and isinstance(candidate_skills, (list, set)) and len(candidate_skills) > 0:
        top_s = list(candidate_skills)[:3]
        skills_str = f" using your key competencies in {', '.join(top_s)}"

    domain_prompts = {
        "Engineering": [
            f"As a Software & Systems Engineering professional{skills_str}, walk us through a major project or backend problem you solved. Describe your technical approach, architecture decisions, and measurable outcomes.",
            f"Describe how you design, test, and optimize production applications{skills_str} for performance, scalability, and reliability."
        ],
        "Data_AI": [
            f"As a Data Science & AI Specialist{skills_str}, describe a machine learning pipeline or analytics project you developed. Explain your data preprocessing, model evaluation, and deployment methodology.",
            f"Walk us through how you leverage data models and analytical tools{skills_str} to extract insights and solve business problems."
        ],
        "Finance": [
            f"As a Finance & Valuation Specialist{skills_str}, walk us through a financial modeling or forecasting project you completed. How did your analysis guide executive strategic decisions?",
            f"Describe how you handle financial data reporting, audit compliance, and revenue analysis{skills_str}."
        ],
        "Marketing": [
            f"As a Digital Marketing Specialist{skills_str}, describe a strategic campaign you executed. How did you structure your strategy, measure analytics, and optimize conversion performance?",
            f"Walk us through how you leverage digital tools and market strategy{skills_str} to drive organic growth and brand engagement."
        ],
        "Sales": [
            f"As a Sales & Business Development professional{skills_str}, describe a major client deal or pipeline strategy you managed from lead discovery to closing.",
            f"How do you build customer relationships, manage account pipelines, and achieve revenue milestones{skills_str}?"
        ],
        "HR": [
            f"As a Talent Acquisition & People Operations professional{skills_str}, describe how you source top talent, build onboarding workflows, and manage performance strategy.",
            f"Walk us through a complex HR strategy or organizational challenge you managed{skills_str}."
        ],
        "Design": [
            f"As a Product & UI/UX Design Specialist{skills_str}, walk us through a user research or product prototyping project. How did user feedback shape your design decisions?",
            f"Describe your end-to-end design workflow from wireframing to high-fidelity user interface delivery{skills_str}."
        ]
    }

    prompts = domain_prompts.get(domain, [
        f"As a professional candidate{skills_str}, walk us through a significant project or complex challenge you successfully solved. Explain your strategy, tools used, and the final results achieved.",
        f"Describe your primary technical/professional strengths{skills_str} and how you apply them to deliver high-impact results."
    ])

    return random.choice(prompts)


class InterviewQuestionItem(BaseModel):
    id: str = Field(..., description="Short identifier like q1, q2")
    type: str = Field(..., description="gap_probe | depth_verification | role_scenario")
    target_competency: str = Field(..., description="Competency or skill being tested")
    question: str = Field(..., description="Clear interview question for the candidate")
    rationale: str = Field(..., description="Why this question is asked based on JD/resume")


class InterviewQuestionSet(BaseModel):
    questions: List[InterviewQuestionItem]


class SpokenAnswerAssessment(BaseModel):
    accuracy_score: float = Field(..., ge=0.0, le=1.0)
    depth_score: int = Field(..., ge=0, le=4)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    gap_closed: bool = False
    feedback: str = Field(..., description="Concise, objective recruiter feedback")


def _build_deterministic_questions(
    jd_text: str,
    candidate_decision: Optional[Dict[str, Any]] = None,
    resume_data: Optional[Dict[str, Any]] = None,
    num_questions: int = 4,
) -> List[Dict[str, str]]:
    """Builds 3-5 targeted questions deterministically from NLP decision gaps and verified quotes."""
    questions: List[Dict[str, str]] = []
    dec = candidate_decision or {}
    concerns = dec.get("concerns") or []
    strengths = dec.get("strengths") or []
    comp_evals = dec.get("competency_evaluations") or []

    # 1. Gap / Must-Have Probes
    gap_names: List[str] = []
    for c in concerns:
        cname = c.get("competency_name") if isinstance(c, dict) else getattr(c, "competency_name", "")
        if cname and cname not in gap_names:
            gap_names.append(cname)
    for ev in comp_evals:
        lvl = (ev.get("match_level") if isinstance(ev, dict) else getattr(ev, "match_level", "")).lower()
        cname = ev.get("name") if isinstance(ev, dict) else getattr(ev, "name", "")
        if lvl in ("not_evidenced", "partial") and cname and cname not in gap_names:
            gap_names.append(cname)

    for g_name in gap_names[:2]:
        questions.append({
            "id": f"q{len(questions)+1}",
            "type": "gap_probe",
            "target_competency": g_name,
            "question": f"Your resume shows limited direct evidence in {g_name}. Walk us through how you would approach a real-world problem requiring {g_name}, including key trade-offs and edge cases.",
            "rationale": f"Probes unverified or partial competency in {g_name}."
        })

    # 2. Verification / Depth Probe on strongest evidenced quote or project
    verified_quote = None
    verified_comp = None
    for ev in comp_evals:
        q_str = ev.get("evidence_quote") if isinstance(ev, dict) else getattr(ev, "evidence_quote", "")
        is_v = ev.get("quote_verified") if isinstance(ev, dict) else getattr(ev, "quote_verified", False)
        cname = ev.get("name") if isinstance(ev, dict) else getattr(ev, "name", "")
        if q_str and is_v:
            verified_quote = q_str[:160]
            verified_comp = cname
            break

    if verified_quote:
        questions.append({
            "id": f"q{len(questions)+1}",
            "type": "depth_verification",
            "target_competency": verified_comp or "Core Execution",
            "question": f"On your resume, you highlighted: \"{verified_quote}\". Walk us through your exact design decisions, how you validated correctness, and what you would improve today.",
            "rationale": f"Verifies real ownership and depth behind cited {verified_comp or 'resume'} evidence."
        })
    elif strengths:
        s0 = strengths[0]
        sname = s0.get("competency_name") if isinstance(s0, dict) else getattr(s0, "competency_name", "your primary domain")
        questions.append({
            "id": f"q{len(questions)+1}",
            "type": "depth_verification",
            "target_competency": sname,
            "question": f"Describe the most challenging project where you applied {sname}. What specific bottlenecks did you encounter and how did you measure the outcome?",
            "rationale": f"Verifies practical depth in {sname}."
        })

    # 3. Role / Scenario Question
    jd_snippet = (jd_text or "").strip().splitlines()[0][:100] if jd_text else "this role"
    questions.append({
        "id": f"q{len(questions)+1}",
        "type": "role_scenario",
        "target_competency": "Role Execution & Problem Solving",
        "question": f"For {jd_snippet}, imagine you are handed an ambiguous, high-priority deliverable with a tight deadline. How do you scope, execute, and verify quality?",
        "rationale": "Evaluates structured problem solving and role readiness."
    })

    # Pad up to num_questions (min 3) with distinct behavioral/execution questions
    extra_pool = [
        ("Collaboration & Ownership", "Tell us about a time you caught a critical mistake or disagreement in a project. How did you resolve it and what changed afterward?"),
        ("Debugging & Root Cause", "Describe a difficult bug or bottleneck you had to diagnose under pressure. What tools or steps did you use to isolate the root cause?"),
        ("Learning & Adaptability", "Tell us about a new technology, process, or domain requirement you had to learn quickly on a project. How did you validate your solution?"),
    ]
    pool_idx = 0
    while len(questions) < max(3, min(num_questions, 5)) and pool_idx < len(extra_pool):
        idx = len(questions) + 1
        comp_t, q_t = extra_pool[pool_idx]
        questions.append({
            "id": f"q{idx}",
            "type": "role_scenario",
            "target_competency": comp_t,
            "question": q_t,
            "rationale": f"Assesses {comp_t.lower()} and execution mindset."
        })
        pool_idx += 1

    return questions[:max(3, min(num_questions, 5))]


def generate_interview_questions(
    jd_text: str,
    candidate_decision: Optional[Dict[str, Any]] = None,
    resume_data: Optional[Dict[str, Any]] = None,
    num_questions: int = 4,
) -> List[Dict[str, str]]:
    """
    Generates 3-5 NLP-targeted interview questions grounded in the JD,
    candidate skill gaps, and verified resume quotes. Falls back deterministically
    if LLM is disabled or rate-limited.
    """
    num_questions = max(3, min(int(num_questions or 4), 5))
    use_llm = os.getenv("USE_LLM_LAYER", "true").lower() in ("true", "1", "yes")

    if use_llm:
        try:
            from NLP_Engine.llm.orchestrator import LLMOrchestrator
            from NLP_Engine.core.pii_redactor import PIIRedactor

            dec = candidate_decision or {}
            redacted_jd, _ = PIIRedactor.redact(jd_text or "")
            summary_payload = {
                "jd_excerpt": redacted_jd[:1200],
                "strengths": dec.get("strengths", [])[:3],
                "concerns": dec.get("concerns", [])[:3],
                "evidence_quotes": [
                    {
                        "competency": ev.get("name"),
                        "match_level": ev.get("match_level"),
                        "quote": PIIRedactor.redact(ev.get("evidence_quote", ""))[0][:180]
                    }
                    for ev in (dec.get("competency_evaluations") or [])[:6]
                    if isinstance(ev, dict)
                ]
            }
            prompt = (
                f"Generate exactly {num_questions} tailored interview questions for a candidate based on this redacted JD & NLP evaluation:\n"
                f"{summary_payload}\n"
                f"Include: (1) gap_probe questions for missing/partial competencies, "
                f"(2) depth_verification probing a cited resume quote, and (3) role_scenario.\n"
                f"Each question object MUST include all 5 non-empty string fields: "
                f"id (e.g. 'q1'), type ('gap_probe' | 'depth_verification' | 'role_scenario'), "
                f"target_competency, question, and rationale."
            )
            system_prompt = (
                "You are an expert technical & domain interviewer. Return strictly conforming JSON "
                "matching InterviewQuestionSet with keys: questions -> [{id, type, target_competency, question, rationale}]. "
                "No emojis, no candidate PII."
            )
            orch = LLMOrchestrator()
            res_obj, _ = orch.execute_structured(
                prompt=prompt,
                system_prompt=system_prompt,
                schema=InterviewQuestionSet,
                task_name="interview_question_gen",
                prompt_version="iq_v1",
            )
            if res_obj and res_obj.questions:
                return [q.model_dump() for q in res_obj.questions[:num_questions]]
        except Exception as err:
            print(f"[InterviewEvaluator] Question gen LLM fallback: {err}")

    return _build_deterministic_questions(jd_text, candidate_decision, resume_data, num_questions=num_questions)

def evaluate_spoken_answer(
    question_text: str,
    spoken_transcript: str,
    target_competency: Optional[str] = None,
    expected_depth: int = 3,
):
    """
    Evaluates candidate's spoken/written transcript against the interview question
    using LLM rubric grading (Accuracy, Depth 0-4, Relevance) with deterministic
    SentenceTransformer cosine similarity fallback.
    """
    if not spoken_transcript or "No spoken response recorded" in spoken_transcript or len(spoken_transcript.strip()) < 5:
        return {
            "spoken_answer_score": 0.0,
            "relevance_percentage": 0.0,
            "depth_score": 0,
            "gap_closed": False,
            "evaluation_source": "empty",
            "evaluation_feedback": "Candidate did not provide a spoken answer (0% relevance)."
        }

    use_llm = os.getenv("USE_LLM_LAYER", "true").lower() in ("true", "1", "yes")
    if use_llm and len(spoken_transcript.strip()) >= 15:
        try:
            from NLP_Engine.llm.orchestrator import LLMOrchestrator
            from NLP_Engine.core.pii_redactor import PIIRedactor

            redacted_ans, _ = PIIRedactor.redact_text(spoken_transcript)
            comp_label = target_competency or "Role Competency"
            prompt = (
                f"Question ({comp_label}, expected depth {expected_depth}/4): {question_text}\n"
                f"Candidate Answer: {redacted_ans[:2000]}\n"
                f"Score accuracy_score (0-1), depth_score (0=none, 1=buzzwords, 2=basic, 3=solid real-world, 4=production mastery), "
                f"relevance_score (0-1), gap_closed (true if depth_score >= {expected_depth}), and concise objective feedback."
            )
            system_prompt = (
                "You are an objective hiring evaluator. Grade strictly on concrete technical/domain substance, "
                "not fluff. Return JSON matching SpokenAnswerAssessment."
            )
            orch = LLMOrchestrator()
            res_obj, _ = orch.run_task(
                task_name="spoken_answer_eval",
                prompt=prompt,
                system_prompt=system_prompt,
                schema=SpokenAnswerAssessment,
                prompt_version="sa_v1",
            )
            combined = round((0.45 * res_obj.accuracy_score) + (0.35 * (res_obj.depth_score / 4.0)) + (0.20 * res_obj.relevance_score), 4)
            combined = max(0.0, min(1.0, combined))
            return {
                "spoken_answer_score": combined,
                "relevance_percentage": round(combined * 100, 1),
                "depth_score": res_obj.depth_score,
                "gap_closed": bool(res_obj.gap_closed),
                "evaluation_source": "llm_rubric",
                "evaluation_feedback": res_obj.feedback,
            }
        except Exception as err:
            print(f"[InterviewEvaluator] LLM answer grading fallback: {err}")

    # Calibrated semantic fallback: MiniLM Q->A cosine similarity typically spans ~0.12 (off-topic)
    # to ~0.58+ (strong technical alignment). Gate length credit by topicality so off-topic essays
    # never earn points for rambling, while real concise answers are scored fairly.
    word_count = len(re.findall(r"\w+", spoken_transcript))
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "your", "have", "how",
        "did", "you", "what", "when", "where", "why", "which", "about", "into",
        "were", "was", "are", "can", "will", "would", "could", "should", "they",
        "their", "them", "been", "being", "than", "then", "also", "more", "some",
    }
    q_terms = {
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9_+#.-]{3,}", f"{question_text} {target_competency or ''}")
        if w.lower() not in stopwords
    }
    a_terms = {
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9_+#.-]{3,}", spoken_transcript)
        if w.lower() not in stopwords
    }
    kw_overlap = (len(q_terms & a_terms) / max(min(len(q_terms), 5), 1)) if q_terms else 0.0
    kw_score = min(1.0, kw_overlap)

    eval_source = "semantic_fallback"
    try:
        model = get_model()
        embeddings = model.encode([question_text, spoken_transcript], show_progress_bar=False)
        raw_cos = float(cosine_similarity([embeddings[0]], [embeddings[1]])[0][0])
        cos_norm = max(0.0, min(1.0, (raw_cos - 0.12) / 0.44))
        substance = min(1.0, word_count / 22.0)
        gated_substance = substance * min(1.0, cos_norm / 0.35)
        sim = max(0.04, min(1.0, (0.65 * cos_norm) + (0.15 * kw_score) + (0.20 * gated_substance)))
    except Exception as e:
        print(f"[InterviewEvaluator] Embedding calculation fallback: {e}")
        eval_source = "keyword_fallback"
        substance = min(1.0, word_count / 22.0) if kw_score > 0.1 else 0.0
        sim = max(0.0, min(0.85, (0.70 * kw_score) + (0.30 * substance)))

    relevance_pct = round(sim * 100, 1)
    est_depth = 4 if relevance_pct >= 85 else 3 if relevance_pct >= 70 else 2 if relevance_pct >= 45 else 1

    if relevance_pct >= 70:
        feedback = "Strong relevance: Candidate directly addressed key domain & technical requirements."
    elif relevance_pct >= 45:
        feedback = "Moderate relevance: Candidate covered foundational aspects with partial technical depth."
    else:
        feedback = "Low relevance: Candidate's response lacked alignment or concrete technical substance."

    return {
        "spoken_answer_score": round(sim, 4),
        "relevance_percentage": relevance_pct,
        "depth_score": est_depth,
        "gap_closed": relevance_pct >= 70,
        "evaluation_source": eval_source,
        "evaluation_feedback": feedback,
    }

def calculate_multifactor_verdict(
    resume_nlp_score=0.75,
    spoken_answer_score=0.80,
    visual_confidence_score=82.0,
    is_written_mode=False,
    nlp_tier=None,
    nlp_confidence_label=None,
    score_source=None,
    cv_metrics: Optional[Dict[str, Any]] = None,
):
    """
    Aggregates multi-factor signals into a final objective HireVision hiring recommendation.
    Camera Mode:  Resume NLP Match (40%) + Spoken Answer Quality (40%) + CV Visual Confidence (20%).
    Written Mode: Resume NLP Match (55%) + Written Technical Answer (45%). (CV Visual metrics N/A).
    Addendum B5 + Proctoring Integrity:
    - If nlp_tier == 'not_eligible': verdict cannot be a positive recommendation whatever other scores are.
    - If nlp_confidence_label == 'low' or score_source == 'legacy': verdict carries a needs-human-review note.
    - If CV/browser proctoring detects suspicious activity (multiple faces, phone, tab switches, camera drops),
      the verdict flags integrity_flagged / integrity_status and alerts the recruiter.
    """
    if is_written_mode:
        final_weighted_score = round(
            (0.55 * resume_nlp_score) +
            (0.45 * spoken_answer_score),
            4
        )
    else:
        vis_norm = visual_confidence_score / 100.0 if visual_confidence_score > 1.0 else visual_confidence_score
        final_weighted_score = round(
            (0.40 * resume_nlp_score) +
            (0.40 * spoken_answer_score) +
            (0.20 * vis_norm),
            4
        )

    final_score_pct = round(final_weighted_score * 100, 1)

    if final_score_pct >= 70.0:
        verdict = "STRONG HIRE"
        verdict_badge = "strong"
        recommendation = "Proceed to Final Executive / Management Round"
    elif final_score_pct >= 55.0:
        verdict = "PROCEED TO TECHNICAL SCREENING"
        verdict_badge = "moderate"
        recommendation = "Schedule follow-up technical deep-dive on missing skills"
    else:
        verdict = "WEAK MATCH / REJECT"
        verdict_badge = "weak"
        recommendation = "Candidate does not meet minimum technical & interview criteria"

    # Addendum B5: Not eligible hard constraint override
    is_not_eligible = (nlp_tier and str(nlp_tier).strip().lower() == "not_eligible")
    if is_not_eligible:
        verdict = "NOT ELIGIBLE - REJECT"
        verdict_badge = "not_eligible"
        recommendation = "Candidate failed mandatory job eligibility constraints; cannot proceed to interview rounds"

    # Addendum B5: Low confidence or legacy fallback human-review note
    needs_human_review = False
    review_reasons = []
    if nlp_confidence_label and str(nlp_confidence_label).strip().lower() == "low":
        needs_human_review = True
        review_reasons.append("low NLP confidence")
    if score_source and str(score_source).strip().lower() == "legacy":
        needs_human_review = True
        review_reasons.append("rule-based legacy scoring fallback")

    # Proctoring / Anti-Cheating Integrity Check
    cvm = cv_metrics or {}
    integrity_status = str(cvm.get("integrity_status") or "VERIFIED").upper()
    proctoring_flags = [
        f for f in (cvm.get("proctoring_flags") or [])
        if f and f != "Clean session"
    ]
    multi_face = bool(cvm.get("multi_face_detected", False))
    phone_det = bool(cvm.get("phone_detected", False))
    tab_sw = int(cvm.get("tab_switches", 0) or 0)
    cam_dr = int(cvm.get("camera_drops", 0) or 0)

    integrity_flagged = (
        integrity_status == "FLAGGED"
        or multi_face
        or phone_det
        or cam_dr > 0
        or tab_sw >= 2
    )
    if integrity_flagged and integrity_status != "FLAGGED":
        integrity_status = "FLAGGED"

    if integrity_flagged or integrity_status == "REVIEW_RECOMMENDED" or tab_sw > 0:
        needs_human_review = True
        flag_summary = "; ".join(proctoring_flags) if proctoring_flags else f"Integrity status: {integrity_status}"
        if integrity_flagged and not is_not_eligible:
            verdict = "FLAGGED - HUMAN REVIEW REQUIRED"
            verdict_badge = "flagged"
            recommendation = f"INTEGRITY ALERT ({flag_summary}). {recommendation}"
        elif not is_not_eligible:
            recommendation += f" [PROCTORING REVIEW: {flag_summary}]"

    if needs_human_review and not is_not_eligible and review_reasons:
        review_note = f" [NEEDS HUMAN REVIEW: Scored with {', '.join(review_reasons)}]"
        recommendation += review_note

    return {
        "final_hiring_score": final_score_pct,
        "verdict": verdict,
        "verdict_badge": verdict_badge,
        "recommendation": recommendation,
        "is_written_mode": is_written_mode,
        "needs_human_review": needs_human_review,
        "integrity_status": integrity_status,
        "integrity_flagged": integrity_flagged,
        "proctoring_flags": proctoring_flags or ["Clean session"],
        "proctoring_evidence": cvm.get("proctoring_evidence") or [],
        "nlp_tier": nlp_tier,
        "nlp_confidence_label": nlp_confidence_label,
        "score_source": score_source,
        "signal_breakdown": {
            "resume_nlp_score_pct": round(resume_nlp_score * 100, 1),
            "spoken_answer_score_pct": round(spoken_answer_score * 100, 1),
            "visual_confidence_score_pct": None if is_written_mode else round(visual_confidence_score, 1)
        }
    }

if __name__ == "__main__":
    q = generate_interview_question("Engineering")
    print("Generated Question:", q)
    ans_eval = evaluate_spoken_answer(q, "I built backend services using Python FastAPI and Docker on AWS.")
    print("Answer Eval:", ans_eval)
    verdict = calculate_multifactor_verdict(0.85, 0.78, 83.5)
    print("Final Verdict:", verdict)
