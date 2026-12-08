# NLP_Engine/jobs/job_service.py
import copy
import csv
import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from Backend.redis_client import get_redis_url, publish_job_event_sync
from Backend.storage import get_storage_service
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.pool import summarize_pool
from NLP_Engine.decision.schemas import CandidateDecision, ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.evaluation.candidate_evaluator import evaluate_candidate
from NLP_Engine.experience_extractor import calculate_total_experience
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.job_parser import build_job_data
from NLP_Engine.matcher import match_resume_to_job
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.utils import extract_text_from_file
from .job_store import JobStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class JobService:
    def __init__(self, store: Optional[JobStore] = None):
        self.store = store or JobStore()
        self.executor = ThreadPoolExecutor(max_workers=2)

    def create_screen_job(
        self,
        jd_text: str,
        file_paths: Optional[List[str]] = None,
        hiring_brief: Optional[dict] = None,
        blind_mode: bool = False,
        owner_user_id: Optional[str] = None,
        storage_items: Optional[List[Dict[str, str]]] = None,
        enqueue: bool = True,
    ) -> str:
        """
        Creates a bulk screening job in PostgreSQL/SQLite and dispatches pending candidates.
        `storage_items` is a list of `{"storage_key": ..., "filename": ...}` for S3/R2/MinIO items.
        `file_paths` remains supported for local/legacy callers and tests.
        """
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"

        jd_profile = build_deterministic_profile(jd_text)
        rubric = RubricBuilder.select_rubric(jd_profile.role_family, jd_profile.seniority, jd_profile.title)

        if hiring_brief:
            if isinstance(hiring_brief, str):
                hiring_brief = {"notes": hiring_brief}
            if hiring_brief.get("title"):
                jd_profile.title = hiring_brief["title"]
            if hiring_brief.get("level"):
                jd_profile.seniority = hiring_brief["level"]
            for bm in hiring_brief.get("must_haves", []):
                found = False
                for sc in jd_profile.stated_competencies:
                    if sc.name.lower() == bm.lower():
                        sc.importance = "must"
                        found = True
                        break
                if not found:
                    from NLP_Engine.llm.schemas import CompetencyStated

                    jd_profile.stated_competencies.append(
                        CompetencyStated(name=bm, importance="must", category="technical", source="brief")
                    )

        merged_competencies = RubricBuilder.merge_competencies(
            jd_profile.stated_competencies, rubric, jd_profile.jd_sufficiency_score
        )

        items: List[Dict[str, Optional[str]]] = []
        if storage_items:
            for it in storage_items:
                items.append(
                    {
                        "storage_key": it.get("storage_key"),
                        "file_path": it.get("file_path"),
                        "filename": it.get("filename") or Path(it.get("storage_key") or "resume.pdf").name,
                    }
                )
        else:
            for fp in file_paths or []:
                items.append(
                    {
                        "storage_key": None,
                        "file_path": str(fp),
                        "filename": Path(fp).name,
                    }
                )

        self.store.create_job(
            job_id=job_id,
            title=jd_profile.title,
            jd_text=jd_text,
            hiring_brief=hiring_brief,
            total_resumes=len(items),
            criteria=merged_competencies,
            blind_mode=blind_mode,
            owner_user_id=owner_user_id,
        )

        storage = get_storage_service()
        for idx, item in enumerate(items):
            cid = f"cand_{idx+1:03d}"
            fp = item["file_path"]
            sk = item["storage_key"]
            fname = item["filename"] or f"resume_{idx+1}.pdf"
            raw_text = ""

            if sk and storage.exists(sk):
                tmp_path = None
                try:
                    tmp_path = storage.download_to_temp_file(sk, suffix=Path(fname).suffix or ".pdf")
                    raw_text = extract_text_from_file(tmp_path)
                except Exception:
                    raw_text = ""
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.unlink(tmp_path)
                        except Exception:
                            pass
            elif fp and Path(fp).exists():
                try:
                    raw_text = extract_text_from_file(fp)
                except Exception:
                    raw_text = ""

            h = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            self.store.add_candidate(
                job_id=job_id,
                candidate_id=cid,
                filename=fname,
                resume_hash=h,
                raw_text=raw_text,
                status="pending",
                storage_key=sk,
                file_path=fp,
                blind_mode=blind_mode,
            )

        if enqueue:
            self._dispatch_job(job_id)

        return job_id

    def _dispatch_job(self, job_id: str) -> None:
        """Enqueues via ARQ when Redis is enabled; falls back to local ThreadPoolExecutor otherwise."""
        if get_redis_url() and os.getenv("DISABLE_ARQ_ENQUEUE", "").lower() not in ("1", "true", "yes"):
            try:
                from Backend.worker import dispatch_screen_job_sync

                if dispatch_screen_job_sync(job_id):
                    return
            except Exception as exc:
                print(f"[JobService] ARQ dispatch fallback to local executor: {exc}")
        self.executor.submit(self._process_job, job_id)

    def process_single_candidate(
        self,
        job_id: str,
        candidate_id: str,
        job_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Idempotently processes ONE candidate if and only if its DB status is 'pending'.
        Safe under concurrency and crash recovery: completed/failed/claimed rows are skipped.
        """
        job = self.store.get_job(job_id)
        if not job or job.get("status") == "cancelled":
            return {"candidate_id": candidate_id, "skipped": "cancelled_or_missing"}

        cand = self.store.claim_pending_candidate(job_id, candidate_id)
        if cand is None:
            return {"candidate_id": candidate_id, "skipped": "already_processed_or_claimed"}

        ctx = job_ctx or {
            "jd_text": job["jd_text"],
            "job_data": build_job_data(job["jd_text"]),
            "jd_profile": build_deterministic_profile(job["jd_text"]),
            "criteria": job.get("criteria", []),
            "scoring_cfg": load_scoring_config(),
        }

        tmp_path = None
        try:
            raw_text = cand.get("raw_text") or ""
            fname = cand.get("filename") or f"{candidate_id}.pdf"
            sk = cand.get("storage_key")
            fp = cand.get("file_path")

            parse_target = fp if (fp and Path(fp).exists()) else None
            if parse_target is None and sk:
                storage = get_storage_service()
                if storage.exists(sk):
                    tmp_path = storage.download_to_temp_file(sk, suffix=Path(fname).suffix or ".pdf")
                    parse_target = tmp_path

            if not raw_text and parse_target:
                raw_text = extract_text_from_file(parse_target)

            if parse_target:
                resume_data = parse_resume(parse_target, required_skills=ctx["job_data"]["required_skills"])
            else:
                from NLP_Engine.skill_extractor import extract_skills

                resume_data = {
                    "text": raw_text,
                    "skills": extract_skills(raw_text),
                    "total_experience": 0.0,
                    "experience_source": "none",
                }

            match_res = match_resume_to_job(ctx["job_data"], resume_data, fast_mode=True)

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
                raw_text=raw_text,
            )

            try:
                cand_eval = evaluate_candidate(raw_text, ctx["criteria"], ctx["jd_profile"])
                eval_mode = getattr(cand_eval, "engine_mode", "llm")
            except Exception as eval_err:
                print(f"[JobService] LLM eval failed for {fname}: {eval_err}. Fallback to legacy.")
                cand_eval = None
                eval_mode = "legacy"

            decision = build_decision(
                jd_profile=ctx["jd_profile"],
                merged_competencies=ctx["criteria"],
                candidate_evaluation=cand_eval if eval_mode != "legacy" else None,
                resume_facts=resume_facts,
                legacy_result=match_res,
                engine_mode=eval_mode,
                config=ctx["scoring_cfg"],
            )

            evidence_spans = []
            if cand_eval:
                for comp in getattr(cand_eval, "competency_evaluations", []) or []:
                    q = comp.evidence_quote
                    if q and comp.quote_verified:
                        start = raw_text.lower().find(q.lower().strip())
                        if start != -1:
                            evidence_spans.append(
                                {
                                    "competency": comp.name,
                                    "start": start,
                                    "end": start + len(q),
                                    "quote": q,
                                    "verified": True,
                                }
                            )
                    elif q and not comp.quote_verified:
                        evidence_spans.append(
                            {
                                "competency": comp.name,
                                "start": -1,
                                "end": -1,
                                "quote": q,
                                "verified": False,
                            }
                        )

            res_obj = {
                "candidate_id": candidate_id,
                "filename": fname,
                "final_score": round(decision.fit_score / 100.0, 4) if eval_mode != "legacy" else match_res["final_score"],
                "fit_score": decision.fit_score,
                "legacy_final_score": match_res["final_score"],
                "score_source": "fit_score" if eval_mode != "legacy" else "legacy",
                "decision": decision.model_dump(),
                "tenure_years": years,
                "evidence_spans": evidence_spans,
            }

            self.store.update_candidate_result(
                job_id,
                candidate_id,
                status="completed",
                result=res_obj,
                evidence_spans=evidence_spans,
            )
            progress_info = self.store.recompute_job_progress(job_id)
            publish_job_event_sync(
                job_id,
                {"event": "candidate_completed", "candidate_id": candidate_id, **progress_info},
            )
            return {"candidate_id": candidate_id, "status": "completed"}

        except Exception as e:
            fail_obj = {"candidate_id": candidate_id, "filename": cand.get("filename", candidate_id), "error": str(e)}
            self.store.update_candidate_result(
                job_id,
                candidate_id,
                status="failed",
                result=fail_obj,
                error_message=str(e),
            )
            progress_info = self.store.recompute_job_progress(job_id)
            publish_job_event_sync(
                job_id,
                {"event": "candidate_failed", "candidate_id": candidate_id, "error": str(e), **progress_info},
            )
            return {"candidate_id": candidate_id, "status": "failed", "error": str(e)}
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    def finalize_screen_job(self, job_id: str) -> Dict[str, Any]:
        """Aggregates pool summary across ALL completed candidates (including pre-crash ones)."""
        job = self.store.get_job(job_id)
        if not job or job.get("status") == "cancelled":
            return {"job_id": job_id, "status": "cancelled"}

        scoring_cfg = load_scoring_config()
        candidates = self.store.get_candidates(job_id)
        decisions = []
        candidate_texts = []
        completed = 0
        failed = 0

        for c in candidates:
            if c.get("status") == "completed" and c.get("result"):
                completed += 1
                if c.get("raw_text"):
                    candidate_texts.append(c["raw_text"])
                dec_dict = c["result"].get("decision")
                if dec_dict:
                    try:
                        decisions.append(CandidateDecision.model_validate(dec_dict))
                    except Exception:
                        pass
            elif c.get("status") == "failed":
                failed += 1

        pool_summary = summarize_pool(decisions, candidate_texts=candidate_texts, config=scoring_cfg)
        pool_dict = pool_summary.model_dump()
        self.store.update_job_status(
            job_id,
            status="completed",
            progress=1.0,
            completed=completed,
            failed=failed,
            pool_summary=pool_dict,
        )
        publish_job_event_sync(
            job_id,
            {
                "event": "job_completed",
                "job_id": job_id,
                "status": "completed",
                "progress": 1.0,
                "completed_resumes": completed,
                "failed_resumes": failed,
            },
        )
        return {"job_id": job_id, "status": "completed", "completed": completed, "failed": failed}

    def _process_job(self, job_id: str, file_paths: Optional[List[str]] = None):
        """Processes all currently pending candidates for a job and finalizes the pool."""
        job = self.store.get_job(job_id)
        if not job or job.get("status") == "cancelled":
            return

        self.store.reset_stuck_processing_candidates(job_id)
        pending_ids = self.store.get_pending_candidate_ids(job_id)
        if not pending_ids:
            self.finalize_screen_job(job_id)
            return

        self.store.update_job_status(job_id, status="running")
        job_ctx = {
            "jd_text": job["jd_text"],
            "job_data": build_job_data(job["jd_text"]),
            "jd_profile": build_deterministic_profile(job["jd_text"]),
            "criteria": job.get("criteria", []),
            "scoring_cfg": load_scoring_config(),
        }

        for cid in pending_ids:
            cur_job = self.store.get_job(job_id)
            if cur_job and cur_job.get("status") == "cancelled":
                print(f"[JobService] Job {job_id} cancelled during execution.")
                return
            self.process_single_candidate(job_id, cid, job_ctx=job_ctx)

        self.finalize_screen_job(job_id)

    def reconcile_interrupted_jobs(self) -> List[str]:
        """Finds interrupted queued/running jobs on startup and resumes ONLY pending candidates."""
        requeued = []
        for job in self.store.list_interrupted_jobs():
            job_id = job["id"]
            self.store.reset_stuck_processing_candidates(job_id)
            pending_ids = self.store.get_pending_candidate_ids(job_id)
            if not pending_ids:
                self.finalize_screen_job(job_id)
            else:
                self._dispatch_job(job_id)
                requeued.append(job_id)
        return requeued

    def get_job_results(self, job_id: str, blind_mode: Optional[bool] = None) -> Dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            return {"error": "Job not found"}

        use_blind = job.get("blind_mode", False) if blind_mode is None else blind_mode
        candidates = self.store.get_candidates(job_id)

        results = []
        for c in candidates:
            if c.get("result"):
                res = copy.deepcopy(c["result"])
                if use_blind:
                    res = self._strip_identifying_data(res, c["candidate_id"])
                res["actions"] = c.get("actions", [])
                results.append(res)

        results.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        for idx, r in enumerate(results):
            r["rank"] = idx + 1

        return {
            "job_id": job_id,
            "owner_user_id": job.get("owner_user_id"),
            "title": job.get("title", ""),
            "status": job.get("status"),
            "progress": job.get("progress"),
            "blind_mode": use_blind,
            "pool_summary": job.get("pool_summary", {}),
            "results": results,
        }

    def _strip_identifying_data(self, cand_result: dict, blind_id: str) -> dict:
        """Removes personal name, original filename, and contact data from candidate result."""
        res = copy.deepcopy(cand_result)
        res["display_name"] = f"Candidate {blind_id.replace('cand_', '')}"
        res["filename"] = f"{blind_id}.pdf"
        res["candidate_email"] = None

        if "decision" in res and isinstance(res["decision"], dict):
            dec = res["decision"]
            if "resume_facts" in dec and isinstance(dec["resume_facts"], dict):
                dec["resume_facts"]["raw_text"] = "[REDACTED IN BLIND MODE]"
        return res

    def reevaluate_criteria(self, job_id: str, criteria_updates: List[dict]) -> Dict[str, Any]:
        """Re-weights, removes, or marks criteria as must, re-ranking INSTANTLY without repeat LLM calls."""
        job = self.store.get_job(job_id)
        if not job:
            return {"error": "Job not found"}

        candidates = self.store.get_candidates(job_id)
        scoring_cfg = load_scoring_config()
        jd_text = job["jd_text"]
        jd_profile = build_deterministic_profile(jd_text)

        existing_criteria = {c["name"].lower(): c for c in job.get("criteria", [])}
        for upd in criteria_updates:
            c_name = upd.get("name", "")
            key = c_name.lower()
            if key in existing_criteria:
                if upd.get("removed"):
                    del existing_criteria[key]
                else:
                    if "importance" in upd:
                        existing_criteria[key]["importance"] = upd["importance"]
                    if "weight" in upd:
                        existing_criteria[key]["weight"] = upd["weight"]
            else:
                existing_criteria[key] = {
                    "name": c_name,
                    "category": upd.get("category", "technical"),
                    "importance": upd.get("importance", "standard"),
                    "source": "recruiter_added",
                }

        updated_criteria_list = list(existing_criteria.values())
        self.store.update_job_criteria(job_id, updated_criteria_list)

        updated_decisions = []
        for c in candidates:
            if not c.get("result") or not c["result"].get("decision"):
                continue
            raw_text = c.get("raw_text", "")
            resume_facts = ResumeFacts(
                total_experience=c["result"].get("tenure_years", 0.0),
                tenure_range=(c["result"].get("tenure_years", 0.0), c["result"].get("tenure_years", 0.0)),
                tenure_source="calculated",
                year_only_dates=False,
                raw_text=raw_text,
            )
            decision = build_decision(
                jd_profile=jd_profile,
                merged_competencies=updated_criteria_list,
                candidate_evaluation=None,
                resume_facts=resume_facts,
                legacy_result=c["result"],
                engine_mode="llm",
                config=scoring_cfg,
            )
            c["result"]["decision"] = decision.model_dump()
            c["result"]["fit_score"] = decision.fit_score
            c["result"]["final_score"] = round(decision.fit_score / 100.0, 4)
            self.store.update_candidate_result(job_id, c["candidate_id"], status="completed", result=c["result"])
            updated_decisions.append(decision)

        pool_summary = summarize_pool(updated_decisions, config=scoring_cfg)
        self.store.update_job_status(job_id, status="completed", pool_summary=pool_summary.model_dump())

        return {
            "status": "success",
            "message": "Criteria updated and pool re-ranked instantly without LLM calls",
            "criteria": updated_criteria_list,
            "pool_summary": pool_summary.model_dump(),
        }

    def compare_candidates(self, job_id: str, candidate_ids: List[str]) -> Dict[str, Any]:
        candidates = self.store.get_candidates(job_id)
        selected = [c for c in candidates if c["candidate_id"] in candidate_ids]

        if len(selected) < 2 or len(selected) > 3:
            return {"error": "Compare requires 2 or 3 candidates"}

        comparisons = []
        for c in selected:
            res = c.get("result", {})
            dec = res.get("decision", {})
            comparisons.append(
                {
                    "candidate_id": c["candidate_id"],
                    "filename": c["filename"],
                    "fit_score": res.get("fit_score", 0.0),
                    "tier": dec.get("recommendation", {}).get("value", "hold")
                    if isinstance(dec.get("recommendation"), dict)
                    else dec.get("recommendation", "hold"),
                    "confidence": dec.get("confidence", {}).get("score", 0.0),
                    "tenure_years": res.get("tenure_years", 0.0),
                    "strengths": dec.get("strengths", []),
                    "concerns": dec.get("concerns", []),
                    "components": dec.get("score_components", {}),
                }
            )

        return {"job_id": job_id, "comparison": comparisons}

    def export_leaderboard_csv(self, job_id: str, blind_mode: bool = False) -> str:
        results_data = self.get_job_results(job_id, blind_mode=blind_mode)
        results = results_data.get("results", [])

        output = io.StringIO()
        fieldnames = ["rank", "candidate_id", "display_name", "tier", "fit_score", "tenure_years", "score_source", "confidence"]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        for r in results:
            dec = r.get("decision", {})
            rec = dec.get("recommendation")
            tier_val = rec.get("value") if isinstance(rec, dict) else (rec or "hold")
            writer.writerow(
                {
                    "rank": r.get("rank", 0),
                    "candidate_id": r.get("candidate_id", ""),
                    "display_name": r.get("display_name", r.get("filename", "")),
                    "tier": tier_val,
                    "fit_score": r.get("fit_score", 0.0),
                    "tenure_years": r.get("tenure_years", 0.0),
                    "score_source": r.get("score_source", "legacy"),
                    "confidence": dec.get("confidence", {}).get("score", 0.0),
                }
            )

        return output.getvalue()
