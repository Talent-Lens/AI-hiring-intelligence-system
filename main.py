import os
import re
import yaml
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from NLP_Engine.job_parser import build_job_data
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.utils import UnsupportedFileType
from NLP_Engine.matcher import match_resume_to_job
from NLP_Engine.skill_gap_analyzer import analyze_skill_gap
from NLP_Engine.explanation_engine import generate_candidate_insights
from NLP_Engine.experience_extractor import calculate_total_experience
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.pool import summarize_pool, calculate_percentile
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config

ROOT_DIR = Path(__file__).resolve().parent


def is_llm_layer_enabled() -> bool:
    env_flag = os.getenv("USE_LLM_LAYER")
    if env_flag is not None:
        return env_flag.lower() in ("true", "1", "yes")

    cfg_file = ROOT_DIR / "config" / "llm.yaml"
    if cfg_file.exists():
        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                llm_cfg = yaml.safe_load(f)
            return bool(llm_cfg.get("feature_flags", {}).get("use_llm_layer", True))
        except Exception:
            return False
    return False


def is_decision_layer_enabled() -> bool:
    env_flag = os.getenv("ENABLE_DECISION_LAYER")
    if env_flag is not None:
        return env_flag.lower() in ("true", "1", "yes")

    cfg_file = ROOT_DIR / "config" / "scoring.yaml"
    if cfg_file.exists():
        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                sc_cfg = yaml.safe_load(f) or {}
            return bool(sc_cfg.get("settings", {}).get("enable_decision_layer", True))
        except Exception:
            return True
    return True


def process_resumes(
    job_text: str = "",
    resume_files: Optional[list] = None,
    return_pool: bool = False,
    jd_text: Optional[str] = None,
    job_description: Optional[str] = None,
    file_paths: Optional[list] = None,
    use_llm: Optional[bool] = None
):
    if not job_text:
        job_text = jd_text or job_description or ""
    if resume_files is None:
        resume_files = file_paths or []

    job_data = build_job_data(job_text)
    scoring_cfg = load_scoring_config()
    settings_cfg = scoring_cfg.get("settings", {})
    max_sync = int(settings_cfg.get("max_sync_llm_resumes", 10))
    use_fit_as_final = bool(settings_cfg.get("use_fit_score_as_final_score", False))
    enable_decision = is_decision_layer_enabled()

    if use_llm is None:
        use_llm = is_llm_layer_enabled()

    # Pre-build JD profile and rubrics once per batch
    jd_profile = build_deterministic_profile(job_text)
    rubric = RubricBuilder.select_rubric(jd_profile.role_family, jd_profile.seniority, jd_profile.title)
    merged_competencies = RubricBuilder.merge_competencies(
        jd_profile.stated_competencies, rubric, jd_profile.jd_sufficiency_score
    )

    results = []
    decisions = []
    candidate_texts = []

    print(f"[NLP Engine] Processing {len(resume_files)} resume file(s) (LLM Layer={use_llm})...")

    # Lazy-import candidate_evaluator to avoid circular dependencies
    candidate_evaluator_fn = None
    if use_llm:
        try:
            from NLP_Engine.evaluation.candidate_evaluator import evaluate_candidate
            candidate_evaluator_fn = evaluate_candidate
        except Exception as e:
            print(f"[NLP Engine] Candidate evaluator import failed: {e}. Falling back to legacy decision mode.")
            use_llm = False

    parse_failures = []
    for idx, file_path in enumerate(resume_files):
        try:
            resume_data = parse_resume(
                file_path,
                required_skills=job_data["required_skills"]
            )
            raw_text = resume_data.get("text", "")
            candidate_texts.append(raw_text)

            match_result = match_resume_to_job(job_data, resume_data)
            skill_gap = analyze_skill_gap(job_data, resume_data)
            insights = match_result.get("candidate_insights") or generate_candidate_insights(match_result, skill_gap, job_data=job_data)

            # Extract rich tenure metrics for decision layer
            tenure_facts = calculate_total_experience(raw_text)
            years = float(tenure_facts.get("years", resume_data.get("total_experience", 0.0)))
            tenure_range = tuple(tenure_facts.get("tenure_range_years", (years, years)))
            year_only = bool(tenure_facts.get("year_only_dates", False))
            source = str(tenure_facts.get("source", resume_data.get("experience_source", "none")))

            resume_facts = ResumeFacts(
                total_experience=years,
                tenure_range=(float(tenure_range[0]), float(tenure_range[1])),
                tenure_source=source,
                year_only_dates=year_only,
                raw_text=raw_text
            )

            decision = None
            if enable_decision:
                if use_llm and candidate_evaluator_fn is not None and idx < max_sync:
                    try:
                        cand_eval = candidate_evaluator_fn(raw_text, merged_competencies, jd_profile)
                        eval_mode = getattr(cand_eval, "engine_mode", "llm")
                        decision = build_decision(
                            jd_profile=jd_profile,
                            merged_competencies=merged_competencies,
                            candidate_evaluation=cand_eval if eval_mode != "legacy" else None,
                            resume_facts=resume_facts,
                            legacy_result=match_result,
                            engine_mode=eval_mode,
                            config=scoring_cfg
                        )
                    except Exception as eval_err:
                        print(f"[NLP Engine] LLM evaluation failed for {file_path}: {eval_err}. Fallback to legacy decision.")
                        decision = None

                if decision is None:
                    decision = build_decision(
                        jd_profile=jd_profile,
                        merged_competencies=merged_competencies,
                        candidate_evaluation=None,
                        resume_facts=resume_facts,
                        legacy_result=match_result,
                        engine_mode="legacy",
                        config=scoring_cfg
                    )

                decisions.append(decision)

            clean_filename = re.sub(r'^\d+_', '', os.path.basename(file_path))
            cand_res = {
                "filename": clean_filename,
                **match_result,
                "total_experience": resume_data.get("total_experience", 0),
                "skill_gap_analysis": skill_gap,
                "candidate_insights": insights
            }

            if enable_decision and decision is not None:
                cand_res["decision"] = decision.model_dump()
                if use_fit_as_final:
                    cand_res["legacy_final_score"] = cand_res["final_score"]
                    cand_res["final_score"] = round(decision.fit_score / 100.0, 4)

            results.append(cand_res)

        except UnsupportedFileType as uft:
            clean_filename = re.sub(r'^\d+_', '', os.path.basename(file_path))
            parse_failures.append({
                "filename": clean_filename,
                "reason": str(uft),
                "error_type": "unsupported_file_type"
            })
            print(f"[NLP Engine] Skipped unsupported file {file_path}: {uft}")
            continue

        except Exception as e:
            clean_filename = re.sub(r'^\d+_', '', os.path.basename(file_path))
            parse_failures.append({
                "filename": clean_filename,
                "reason": str(e),
                "error_type": "parse_failure"
            })
            import traceback
            print(f"Error processing {file_path}")
            traceback.print_exc()
            continue

    if not results:
        empty_pool = summarize_pool([], config=scoring_cfg, parse_failures=parse_failures)
        return ([], empty_pool.model_dump()) if return_pool else []

    # Sort candidates by final_score in descending order (maintaining legacy contract)
    results.sort(key=lambda x: x["final_score"], reverse=True)

    # Assign fair rank position, relative percentile, and fairness metrics
    total_candidates = len(results)
    for idx, candidate in enumerate(results):
        candidate["rank"] = idx + 1
        candidate["total_candidates"] = total_candidates
        if total_candidates > 1:
            candidate["percentile_legacy"] = round(((total_candidates - idx) / total_candidates) * 100, 1)
        else:
            candidate["percentile_legacy"] = 100.0

        if enable_decision and decisions:
            # Spec percentile: share of other candidates with lower fit_score; None if < 5 candidates
            target_dec = candidate.get("decision")
            candidate["percentile"] = calculate_percentile(target_dec, decisions) if target_dec else None
        else:
            candidate["percentile"] = candidate["percentile_legacy"]

    if enable_decision:
        pool_summary = summarize_pool(decisions, candidate_texts=candidate_texts, config=scoring_cfg, parse_failures=parse_failures)
        if return_pool:
            return results, pool_summary.model_dump()
    else:
        if return_pool:
            return results, {}
    return results
