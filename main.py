import os
import re
import json
import yaml
from concurrent.futures import ThreadPoolExecutor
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
from NLP_Engine.decision.competency_classifier import derive_skill_buckets, derive_insights_from_canonical
from NLP_Engine.decision.pool import summarize_pool, calculate_percentile
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config

ROOT_DIR = Path(__file__).resolve().parent

TIER_TO_MATCH_CATEGORY = {
    "advance": "Strong Match",
    "consider": "Moderate Match",
    "hold": "Weak Match",
    "not_a_fit": "Very Weak Match",
    "not_eligible": "Not Eligible"
}


def is_fit_score_promoted() -> bool:
    status_file = ROOT_DIR / "config" / "calibration_status.json"
    if status_file.exists():
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return bool(data.get("promoted", False))
        except Exception:
            return False
    return False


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

    # Pre-warm embedding singleton once before concurrent workers
    try:
        from NLP_Engine.model_singleton import get_model
        get_model()
    except Exception:
        pass

    fast_legacy_prep = bool(enable_decision and use_llm)
    parse_failures = []
    prepared_items = []

    def _prepare_one(idx_p: int, fp: str):
        r_data = parse_resume(fp, required_skills=job_data["required_skills"])
        raw_txt = r_data.get("text", "")
        m_res = match_resume_to_job(job_data, r_data, fast_mode=fast_legacy_prep)
        s_gap = m_res.get("skill_gap_analysis") or analyze_skill_gap(job_data, r_data)
        ins = m_res.get("candidate_insights") or {}
        t_facts = calculate_total_experience(raw_txt)
        yrs = float(t_facts.get("years", r_data.get("total_experience", 0.0)))
        t_range = tuple(t_facts.get("tenure_range_years", (yrs, yrs)))
        y_only = bool(t_facts.get("year_only_dates", False))
        src = str(t_facts.get("source", r_data.get("experience_source", "none")))
        r_facts = ResumeFacts(
            total_experience=yrs,
            tenure_range=(float(t_range[0]), float(t_range[1])),
            tenure_source=src,
            year_only_dates=y_only,
            raw_text=raw_txt,
        )
        return {
            "idx": idx_p,
            "file_path": fp,
            "resume_data": r_data,
            "raw_text": raw_txt,
            "match_result": m_res,
            "skill_gap": s_gap,
            "insights": ins,
            "resume_facts": r_facts,
            "tenure_facts": t_facts,
        }

    prep_results = {}
    if len(resume_files) > 1:
        with ThreadPoolExecutor(max_workers=min(6, len(resume_files))) as prep_pool:
            future_prep = {
                prep_pool.submit(_prepare_one, idx, fp): (idx, fp)
                for idx, fp in enumerate(resume_files)
            }
            for fut, (idx_p, fp) in future_prep.items():
                try:
                    prep_results[idx_p] = (fut.result(), None)
                except Exception as exc:
                    prep_results[idx_p] = (None, exc)
    elif len(resume_files) == 1:
        try:
            prep_results[0] = (_prepare_one(0, resume_files[0]), None)
        except Exception as exc:
            prep_results[0] = (None, exc)

    for idx, file_path in enumerate(resume_files):
        try:
            item, prep_err = prep_results.get(idx, (None, RuntimeError("Missing preparation result")))
            if prep_err is not None:
                raise prep_err
            candidate_texts.append(item["raw_text"])
            prepared_items.append(item)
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

    # Run LLM evaluations concurrently for eligible resumes with a single shared orchestrator
    llm_eval_map = {}
    if enable_decision and use_llm and candidate_evaluator_fn is not None:
        from NLP_Engine.llm.orchestrator import LLMOrchestrator
        shared_orchestrator = LLMOrchestrator()
        llm_targets = [it for it in prepared_items if it["idx"] < max_sync]
        if len(llm_targets) > 1:
            def _run_llm(it):
                return it["idx"], candidate_evaluator_fn(
                    it["raw_text"],
                    merged_competencies,
                    jd_profile,
                    orchestrator=shared_orchestrator,
                )

            with ThreadPoolExecutor(max_workers=min(6, len(llm_targets))) as pool_exec:
                futures = {pool_exec.submit(_run_llm, it): it for it in llm_targets}
                for fut, it in futures.items():
                    try:
                        r_idx, cand_eval = fut.result()
                        llm_eval_map[r_idx] = cand_eval
                    except Exception as eval_err:
                        print(f"[NLP Engine] LLM evaluation failed for {it['file_path']}: {eval_err}. Fallback to legacy decision.")
        elif len(llm_targets) == 1:
            it = llm_targets[0]
            try:
                llm_eval_map[it["idx"]] = candidate_evaluator_fn(
                    it["raw_text"],
                    merged_competencies,
                    jd_profile,
                    orchestrator=shared_orchestrator,
                )
            except Exception as eval_err:
                print(f"[NLP Engine] LLM evaluation failed for {it['file_path']}: {eval_err}. Fallback to legacy decision.")

    for it in prepared_items:
        idx = it["idx"]
        file_path = it["file_path"]
        resume_data = it["resume_data"]
        match_result = it["match_result"]
        skill_gap = it["skill_gap"]
        insights = it["insights"]
        resume_facts = it["resume_facts"]

        decision = None
        if enable_decision:
            cand_eval = llm_eval_map.get(idx)
            if cand_eval is not None:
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

        if not insights:
            insights = generate_candidate_insights(match_result, skill_gap, job_data=job_data)

        clean_filename = re.sub(r'^\d+_', '', os.path.basename(file_path))
        legacy_score = float(match_result.get("final_score", 0.0))
        cand_res = {
            "filename": clean_filename,
            **match_result,
            "legacy_final_score": legacy_score,
            "total_experience": resume_data.get("total_experience", 0),
            "candidate_email": resume_data.get("candidate_email"),
            "skill_gap_analysis": skill_gap,
            "candidate_insights": insights
        }

        final_score_policy = str(settings_cfg.get("final_score_policy", "auto")).lower()
        promoted = is_fit_score_promoted()

        if enable_decision and decision is not None:
            cand_res["decision"] = decision.model_dump()
            fit_score = float(decision.fit_score)
            cand_res["fit_score"] = fit_score
            cand_res["nlp_tier"] = decision.recommendation.value
            cand_res["nlp_confidence_label"] = getattr(decision, "confidence_label", "medium")
            cand_res["score_explanation"] = getattr(decision, "score_explanation", "")

            # Single Source of Truth: derive skill buckets, gaps, evidence, and insights from canonical competencies
            if decision.competency_evaluations:
                buckets = derive_skill_buckets(decision.competency_evaluations)
                cand_res["demonstrated_skills"] = buckets["demonstrated_skills"]
                cand_res["partial_skills"] = buckets["partial_skills"]
                cand_res["mentioned_only_skills"] = buckets["mentioned_only_skills"]
                cand_res["missing_required"] = buckets["missing_required"]
                cand_res["missing_skills"] = buckets["missing_required"]
                cand_res["matched_required"] = (
                    list(buckets["demonstrated_skills"].keys())
                    + list(buckets["partial_skills"].keys())
                    + list(buckets["mentioned_only_skills"].keys())
                )
                cand_res["skill_evidence"] = {
                    **buckets["mentioned_only_skills"],
                    **buckets["partial_skills"],
                    **buckets["demonstrated_skills"],
                }
                missing_set_low = {m.lower().strip() for m in buckets["missing_required"]}
                cand_res["skill_gap_analysis"] = {
                    "matched_skills": cand_res["matched_required"],
                    "missing_skills": buckets["missing_required"],
                    "critical_skill_gaps": [
                        c["name"] for c in decision.competency_evaluations
                        if c.get("classification") == "NOT_EVIDENCED" and c.get("importance") == "must"
                        and c["name"].lower().strip() in missing_set_low
                    ],
                    "moderate_skill_gaps": [
                        c["name"] for c in decision.competency_evaluations
                        if c.get("classification") == "NOT_EVIDENCED" and c.get("importance") == "standard"
                        and c["name"].lower().strip() in missing_set_low
                    ],
                    "minor_skill_gaps": [
                        c["name"] for c in decision.competency_evaluations
                        if c.get("classification") == "NOT_EVIDENCED" and c.get("importance") == "nice"
                        and c["name"].lower().strip() in missing_set_low
                    ],
                }
                cand_res["candidate_insights"] = derive_insights_from_canonical(
                    decision.competency_evaluations,
                    role_title=jd_profile.title,
                    seniority=jd_profile.seniority,
                    merged_competencies=merged_competencies,
                    experience_info={
                        "total_experience": resume_facts.total_experience,
                        "source": resume_facts.tenure_source,
                        "is_internship_only": bool(it.get("tenure_facts", {}).get("is_internship_only", False)) if isinstance(it.get("tenure_facts"), dict) else False,
                    },
                )

            eval_mode = getattr(decision, "engine_mode", "legacy")
            if eval_mode == "legacy":
                score_src = "legacy"
                resolved_score = legacy_score
            elif final_score_policy == "fit":
                score_src = "fit_score"
                resolved_score = round(fit_score / 100.0, 4)
            elif final_score_policy == "legacy":
                score_src = "legacy"
                resolved_score = legacy_score
            else:  # "auto"
                if promoted:
                    score_src = "fit_score"
                    resolved_score = round(fit_score / 100.0, 4)
                else:
                    score_src = "legacy"
                    resolved_score = legacy_score

            cand_res["score_source"] = score_src
            cand_res["final_score"] = resolved_score

            # Addendum B4: match_category derived from tier when final_score comes from fit_score
            if score_src == "fit_score":
                tier_val = decision.recommendation.value
                cand_res["match_category"] = TIER_TO_MATCH_CATEGORY.get(tier_val, cand_res.get("match_category", "Moderate Match"))
        else:
            cand_res["fit_score"] = round(legacy_score * 100.0, 2)
            cand_res["score_source"] = "legacy"
            cand_res["final_score"] = legacy_score

        results.append(cand_res)

    if not results:
        empty_pool = summarize_pool([], config=scoring_cfg, parse_failures=parse_failures)
        return ([], empty_pool.model_dump()) if return_pool else []

    # Segregate into fit-score candidates and legacy fallback candidates (Addendum B3)
    fit_candidates = [c for c in results if c.get("score_source") == "fit_score"]
    legacy_candidates = [c for c in results if c.get("score_source") == "legacy"]

    # Fit-score candidates are ranked among themselves
    fit_candidates.sort(key=lambda x: x["final_score"], reverse=True)
    fit_decisions = [c.get("decision") for c in fit_candidates if c.get("decision")]

    for idx, candidate in enumerate(fit_candidates):
        candidate["rank"] = idx + 1
        candidate["total_candidates"] = len(fit_candidates)
        if len(fit_candidates) > 1:
            candidate["percentile_legacy"] = round(((len(fit_candidates) - idx) / len(fit_candidates)) * 100, 1)
        else:
            candidate["percentile_legacy"] = 100.0

        target_dec = candidate.get("decision")
        candidate["percentile"] = calculate_percentile(target_dec, fit_decisions) if target_dec else None

    # Legacy candidates are never cross-ranked against fit-score candidates (Addendum B3)
    legacy_candidates.sort(key=lambda x: x["final_score"], reverse=True)
    for idx, candidate in enumerate(legacy_candidates):
        candidate["rank"] = idx + 1
        candidate["total_candidates"] = len(legacy_candidates)
        candidate["percentile"] = None  # Never cross-ranked against fit candidates
        candidate["percentile_legacy"] = round(((len(legacy_candidates) - idx) / max(len(legacy_candidates), 1)) * 100, 1)

    ordered_results = fit_candidates + legacy_candidates if fit_candidates else legacy_candidates

    if enable_decision:
        pool_summary = summarize_pool(
            fit_decisions if fit_candidates else decisions,
            candidate_texts=candidate_texts,
            config=scoring_cfg,
            parse_failures=parse_failures,
            legacy_candidates=legacy_candidates if fit_candidates else None
        )
        if return_pool:
            return ordered_results, pool_summary.model_dump()
    else:
        if return_pool:
            return ordered_results, {}
    return ordered_results
