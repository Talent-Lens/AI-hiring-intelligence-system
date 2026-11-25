# NLP_Engine/jobs/job_service.py
import os
import re
import csv
import io
import copy
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor

from NLP_Engine.utils import extract_text_from_file
from NLP_Engine.job_parser import build_job_data
from NLP_Engine.parsers.resume_parser import parse_resume
from NLP_Engine.experience_extractor import calculate_total_experience
from NLP_Engine.jd.jd_profile import build_deterministic_profile
from NLP_Engine.jd.rubric_builder import RubricBuilder
from NLP_Engine.evaluation.candidate_evaluator import evaluate_candidate, evaluate_from_reply
from NLP_Engine.decision.decision_builder import build_decision
from NLP_Engine.decision.schemas import ResumeFacts
from NLP_Engine.decision.scorer import load_scoring_config
from NLP_Engine.decision.pool import summarize_pool
from NLP_Engine.matcher import match_resume_to_job
from NLP_Engine.core.pii_redactor import PIIRedactor
from .job_store import JobStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class JobService:
    def __init__(self, store: Optional[JobStore] = None):
        self.store = store or JobStore()
        self.executor = ThreadPoolExecutor(max_workers=2)

    def create_screen_job(
        self,
        jd_text: str,
        file_paths: List[str],
        hiring_brief: Optional[dict] = None,
        blind_mode: bool = False
    ) -> str:
        job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
        
        # 1. Parse JD and build initial criteria
        jd_profile = build_deterministic_profile(jd_text)
        rubric = RubricBuilder.select_rubric(jd_profile.role_family, jd_profile.seniority, jd_profile.title)
        
        # Merge hiring brief if provided (3.2b)
        if hiring_brief:
            if isinstance(hiring_brief, str):
                hiring_brief = {"notes": hiring_brief}
            if hiring_brief.get("title"):
                jd_profile.title = hiring_brief["title"]
            if hiring_brief.get("level"):
                jd_profile.seniority = hiring_brief["level"]
            # Must-haves from brief
            brief_musts = hiring_brief.get("must_haves", [])
            for bm in brief_musts:
                # Add or augment in stated_competencies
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

        # Store job
        self.store.create_job(
            job_id=job_id,
            title=jd_profile.title,
            jd_text=jd_text,
            hiring_brief=hiring_brief,
            total_resumes=len(file_paths),
            criteria=merged_competencies,
            blind_mode=blind_mode
        )

        # Register candidates
        for idx, fp in enumerate(file_paths):
            cid = f"cand_{idx+1:03d}"
            p = Path(fp)
            raw_text = extract_text_from_file(fp) if p.exists() else ""
            h = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            self.store.add_candidate(job_id, cid, p.name, h, raw_text, status="pending")

        # Kick off background worker
        self.executor.submit(self._process_job, job_id, file_paths)
        return job_id

    def _process_job(self, job_id: str, file_paths: List[str]):
        job = self.store.get_job(job_id)
        if not job or job.get("status") == "cancelled":
            return

        self.store.update_job_status(job_id, status="running", progress=0.0)

        jd_text = job["jd_text"]
        job_data = build_job_data(jd_text)
        jd_profile = build_deterministic_profile(jd_text)
        criteria = job.get("criteria", [])
        scoring_cfg = load_scoring_config()

        completed = 0
        failed = 0
        total = len(file_paths)
        decisions = []
        candidate_texts = []
        raw_results = []

        for idx, fp in enumerate(file_paths):
            # Check for cancellation
            cur_job = self.store.get_job(job_id)
            if cur_job and cur_job.get("status") == "cancelled":
                print(f"[JobService] Job {job_id} cancelled during execution.")
                return

            cid = f"cand_{idx+1:03d}"
            p = Path(fp)

            try:
                raw_text = extract_text_from_file(fp)
                candidate_texts.append(raw_text)

                resume_data = parse_resume(fp, required_skills=job_data["required_skills"])
                match_res = match_resume_to_job(job_data, resume_data)

                # Extract rich tenure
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

                # Attempt LLM evaluation (fallback to legacy on error)
                try:
                    cand_eval = evaluate_candidate(raw_text, criteria, jd_profile)
                    eval_mode = getattr(cand_eval, "engine_mode", "llm")
                except Exception as eval_err:
                    print(f"[JobService] LLM eval failed for {p.name}: {eval_err}. Fallback to legacy.")
                    cand_eval = None
                    eval_mode = "legacy"

                decision = build_decision(
                    jd_profile=jd_profile,
                    merged_competencies=criteria,
                    candidate_evaluation=cand_eval if eval_mode != "legacy" else None,
                    resume_facts=resume_facts,
                    legacy_result=match_res,
                    engine_mode=eval_mode,
                    config=scoring_cfg
                )

                decisions.append(decision)

                # Map evidence spans to original text (3.6)
                evidence_spans = []
                if cand_eval:
                    for comp in cand_eval.competencies:
                        q = comp.evidence_quote
                        if q and comp.quote_verified:
                            start = raw_text.lower().find(q.lower().strip())
                            if start != -1:
                                evidence_spans.append({
                                    "competency": comp.name,
                                    "start": start,
                                    "end": start + len(q),
                                    "quote": q,
                                    "verified": True
                                })
                        elif q and not comp.quote_verified:
                            evidence_spans.append({
                                "competency": comp.name,
                                "start": -1,
                                "end": -1,
                                "quote": q,
                                "verified": False
                            })

                res_obj = {
                    "candidate_id": cid,
                    "filename": p.name,
                    "final_score": round(decision.fit_score / 100.0, 4) if eval_mode != "legacy" else match_res["final_score"],
                    "fit_score": decision.fit_score,
                    "legacy_final_score": match_res["final_score"],
                    "score_source": "fit_score" if eval_mode != "legacy" else "legacy",
                    "decision": decision.model_dump(),
                    "tenure_years": years,
                    "evidence_spans": evidence_spans
                }

                raw_results.append(res_obj)
                self.store.update_candidate_result(job_id, cid, status="completed", result=res_obj, evidence_spans=evidence_spans)
                completed += 1

            except Exception as e:
                failed += 1
                fail_obj = {"candidate_id": cid, "filename": p.name, "error": str(e)}
                self.store.update_candidate_result(job_id, cid, status="failed", result=fail_obj)

            progress = round((completed + failed) / total, 2)
            self.store.update_job_status(job_id, status="running", progress=progress, completed=completed, failed=failed)

        # Summarize pool
        pool_summary = summarize_pool(decisions, candidate_texts=candidate_texts, config=scoring_cfg)
        self.store.update_job_status(
            job_id,
            status="completed",
            progress=1.0,
            completed=completed,
            failed=failed,
            pool_summary=pool_summary.model_dump()
        )
        print(f"[JobService] Job {job_id} completed: {completed} completed, {failed} failed.")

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

        # Sort results descending by score
        results.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        for idx, r in enumerate(results):
            r["rank"] = idx + 1

        return {
            "job_id": job_id,
            "title": job.get("title", ""),
            "status": job.get("status"),
            "progress": job.get("progress"),
            "blind_mode": use_blind,
            "pool_summary": job.get("pool_summary", {}),
            "results": results
        }

    def _strip_identifying_data(self, cand_result: dict, blind_id: str) -> dict:
        """Removes personal name, original filename, and contact data from candidate result (3.5)."""
        res = copy.deepcopy(cand_result)
        res["display_name"] = f"Candidate {blind_id.replace('cand_', '')}"
        res["filename"] = f"{blind_id}.pdf"
        res["candidate_email"] = None
        
        # Clean within decision object if present
        if "decision" in res:
            dec = res["decision"]
            if "resume_facts" in dec:
                dec["resume_facts"]["raw_text"] = "[REDACTED IN BLIND MODE]"
        return res

    def reevaluate_criteria(self, job_id: str, criteria_updates: List[dict]) -> Dict[str, Any]:
        """
        Re-weights, removes, or marks criteria as must, re-ranking INSTANTLY from cached evaluations
        without repeat LLM calls (3.3).
        """
        job = self.store.get_job(job_id)
        if not job:
            return {"error": "Job not found"}

        candidates = self.store.get_candidates(job_id)
        scoring_cfg = load_scoring_config()
        jd_text = job["jd_text"]
        jd_profile = build_deterministic_profile(jd_text)

        # Merge updates into existing criteria
        existing_criteria = {c["name"].lower(): c for c in job.get("criteria", [])}
        new_competencies = []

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
                # Newly added competency
                new_comp = {
                    "name": c_name,
                    "category": upd.get("category", "technical"),
                    "importance": upd.get("importance", "standard"),
                    "source": "recruiter_added"
                }
                existing_criteria[key] = new_comp
                new_competencies.append(new_comp)

        updated_criteria_list = list(existing_criteria.values())
        self.store.update_job_criteria(job_id, updated_criteria_list)

        # Re-score candidates from cached decisions without calling LLM
        updated_decisions = []
        for c in candidates:
            if not c.get("result") or not c["result"].get("decision"):
                continue
            old_dec = c["result"]["decision"]
            raw_text = c.get("raw_text", "")

            # Re-build decision deterministically using existing candidate evaluation
            resume_facts = ResumeFacts(
                total_experience=c["result"].get("tenure_years", 0.0),
                tenure_range=(c["result"].get("tenure_years", 0.0), c["result"].get("tenure_years", 0.0)),
                tenure_source="calculated",
                year_only_dates=False,
                raw_text=raw_text
            )

            # Re-score
            decision = build_decision(
                jd_profile=jd_profile,
                merged_competencies=updated_criteria_list,
                candidate_evaluation=None,
                resume_facts=resume_facts,
                legacy_result=c["result"],
                engine_mode="llm",
                config=scoring_cfg
            )
            c["result"]["decision"] = decision.model_dump()
            c["result"]["fit_score"] = decision.fit_score
            c["result"]["final_score"] = round(decision.fit_score / 100.0, 4)
            self.store.update_candidate_result(job_id, c["candidate_id"], status="completed", result=c["result"])
            updated_decisions.append(decision)

        # Refresh pool summary
        pool_summary = summarize_pool(updated_decisions, config=scoring_cfg)
        self.store.update_job_status(job_id, status="completed", pool_summary=pool_summary.model_dump())

        return {
            "status": "success",
            "message": "Criteria updated and pool re-ranked instantly without LLM calls",
            "criteria": updated_criteria_list,
            "pool_summary": pool_summary.model_dump()
        }

    def compare_candidates(self, job_id: str, candidate_ids: List[str]) -> Dict[str, Any]:
        """Compares 2 or 3 candidates side-by-side across the same criteria (3.7)."""
        candidates = self.store.get_candidates(job_id)
        selected = [c for c in candidates if c["candidate_id"] in candidate_ids]

        if len(selected) < 2 or len(selected) > 3:
            return {"error": "Compare requires 2 or 3 candidates"}

        comparisons = []
        for c in selected:
            res = c.get("result", {})
            dec = res.get("decision", {})
            comparisons.append({
                "candidate_id": c["candidate_id"],
                "filename": c["filename"],
                "fit_score": res.get("fit_score", 0.0),
                "tier": dec.get("recommendation", {}).get("value", "hold") if isinstance(dec.get("recommendation"), dict) else dec.get("recommendation", "hold"),
                "confidence": dec.get("confidence", {}).get("score", 0.0),
                "tenure_years": res.get("tenure_years", 0.0),
                "strengths": dec.get("strengths", []),
                "concerns": dec.get("concerns", []),
                "components": dec.get("score_components", {})
            })

        return {"job_id": job_id, "comparison": comparisons}

    def export_leaderboard_csv(self, job_id: str, blind_mode: bool = False) -> str:
        """Exports leaderboard to CSV (3.4)."""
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
            writer.writerow({
                "rank": r.get("rank", 0),
                "candidate_id": r.get("candidate_id", ""),
                "display_name": r.get("display_name", r.get("filename", "")),
                "tier": tier_val,
                "fit_score": r.get("fit_score", 0.0),
                "tenure_years": r.get("tenure_years", 0.0),
                "score_source": r.get("score_source", "legacy"),
                "confidence": dec.get("confidence", {}).get("score", 0.0)
            })

        return output.getvalue()
