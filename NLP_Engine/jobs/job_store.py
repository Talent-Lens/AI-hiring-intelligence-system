# NLP_Engine/jobs/job_store.py
import sqlite3
import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DB_DIR = REPO_ROOT / "cache"
DB_PATH = DB_DIR / "jobs.db"


class JobStore:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_conn() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    jd_text TEXT NOT NULL,
                    hiring_brief_json TEXT,
                    status TEXT NOT NULL,
                    progress REAL DEFAULT 0.0,
                    total_resumes INTEGER DEFAULT 0,
                    completed_resumes INTEGER DEFAULT 0,
                    failed_resumes INTEGER DEFAULT 0,
                    criteria_json TEXT,
                    blind_mode INTEGER DEFAULT 0,
                    pool_summary_json TEXT,
                    quota_warning TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS job_candidates (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    resume_hash TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    evidence_spans_json TEXT,
                    actions_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(job_id) REFERENCES jobs(id)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rubric_templates (
                    name TEXT PRIMARY KEY,
                    rubric_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    candidate_id TEXT,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS interviews (
                    token TEXT PRIMARY KEY,
                    job_id TEXT,
                    candidate_id TEXT,
                    candidate_name TEXT,
                    candidate_email TEXT,
                    role_title TEXT,
                    jd_text TEXT,
                    questions_json TEXT NOT NULL,
                    deadline_iso TEXT NOT NULL,
                    status TEXT NOT NULL,
                    nlp_snapshot_json TEXT,
                    responses_json TEXT,
                    cv_metrics_json TEXT,
                    final_verdict_json TEXT,
                    recruiter_decision TEXT,
                    recruiter_notes TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    company TEXT,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()
        if not os.getenv("PYTEST_CURRENT_TEST"):
            self.seed_demo_interviews_if_empty()

    def create_job(self, job_id: str, title: str, jd_text: str, hiring_brief: Optional[dict], total_resumes: int, criteria: list, blind_mode: bool = False):
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, title, jd_text, hiring_brief_json, status, progress, total_resumes, criteria_json, blind_mode, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    title,
                    jd_text,
                    json.dumps(hiring_brief) if hiring_brief else None,
                    "queued",
                    0.0,
                    total_resumes,
                    json.dumps(criteria),
                    1 if blind_mode else 0,
                    now,
                    now
                )
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            if d.get("hiring_brief_json"):
                d["hiring_brief"] = json.loads(d["hiring_brief_json"])
            if d.get("criteria_json"):
                d["criteria"] = json.loads(d["criteria_json"])
            if d.get("pool_summary_json"):
                d["pool_summary"] = json.loads(d["pool_summary_json"])
            d["blind_mode"] = bool(d.get("blind_mode", 0))
            return d

    def update_job_status(self, job_id: str, status: str, progress: float = None, completed: int = None, failed: int = None, pool_summary: dict = None, quota_warning: str = None):
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            updates = ["status = ?", "updated_at = ?"]
            params = [status, now]
            if progress is not None:
                updates.append("progress = ?")
                params.append(progress)
            if completed is not None:
                updates.append("completed_resumes = ?")
                params.append(completed)
            if failed is not None:
                updates.append("failed_resumes = ?")
                params.append(failed)
            if pool_summary is not None:
                updates.append("pool_summary_json = ?")
                params.append(json.dumps(pool_summary))
            if quota_warning is not None:
                updates.append("quota_warning = ?")
                params.append(quota_warning)

            params.append(job_id)
            query = f"UPDATE jobs SET {', '.join(updates)} WHERE id = ?"
            conn.execute(query, params)
            conn.commit()

    def update_job_criteria(self, job_id: str, criteria: list):
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE jobs SET criteria_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(criteria), now, job_id)
            )
            conn.commit()

    def add_candidate(self, job_id: str, candidate_id: str, filename: str, resume_hash: str, raw_text: str, status: str = "pending"):
        now = datetime.now().isoformat()
        cid = f"{job_id}_{candidate_id}"
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO job_candidates (id, job_id, candidate_id, filename, resume_hash, raw_text, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, job_id, candidate_id, filename, resume_hash, raw_text, status, now)
            )
            conn.commit()

    def update_candidate_result(self, job_id: str, candidate_id: str, status: str, result: dict, evidence_spans: list = None):
        cid = f"{job_id}_{candidate_id}"
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE job_candidates
                SET status = ?, result_json = ?, evidence_spans_json = ?
                WHERE id = ?
                """,
                (status, json.dumps(result), json.dumps(evidence_spans or []), cid)
            )
            conn.commit()

    def get_candidates(self, job_id: str) -> List[dict]:
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM job_candidates WHERE job_id = ?", (job_id,)).fetchall()
            candidates = []
            for r in rows:
                c = dict(r)
                if c.get("result_json"):
                    c["result"] = json.loads(c["result_json"])
                if c.get("evidence_spans_json"):
                    c["evidence_spans"] = json.loads(c["evidence_spans_json"])
                if c.get("actions_json"):
                    c["actions"] = json.loads(c["actions_json"])
                candidates.append(c)
            return candidates

    def save_action(self, job_id: str, candidate_id: str, action: str, reason_tag: str = "", notes: str = ""):
        cid = f"{job_id}_{candidate_id}"
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            row = conn.execute("SELECT actions_json FROM job_candidates WHERE id = ?", (cid,)).fetchone()
            current_actions = json.loads(row["actions_json"]) if row and row["actions_json"] else []
            action_item = {
                "action": action,
                "reason_tag": reason_tag,
                "notes": notes,
                "timestamp": now
            }
            current_actions.append(action_item)
            conn.execute("UPDATE job_candidates SET actions_json = ? WHERE id = ?", (json.dumps(current_actions), cid))

            # Audit log
            conn.execute(
                "INSERT INTO audit_logs (job_id, candidate_id, timestamp, action, details_json) VALUES (?, ?, ?, ?, ?)",
                (job_id, candidate_id, now, action, json.dumps({"reason_tag": reason_tag, "notes": notes}))
            )
            conn.commit()

    def save_template(self, name: str, rubric: list):
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO rubric_templates (name, rubric_json, updated_at) VALUES (?, ?, ?)",
                (name, json.dumps(rubric), now)
            )
            conn.commit()

    def get_template(self, name: str) -> Optional[list]:
        with self._get_conn() as conn:
            row = conn.execute("SELECT rubric_json FROM rubric_templates WHERE name = ?", (name,)).fetchone()
            return json.loads(row["rubric_json"]) if row else None

    @staticmethod
    def _hydrate_interview_row(row: sqlite3.Row) -> dict:
        d = dict(row)
        for j_col, out_key in [
            ("questions_json", "questions"),
            ("nlp_snapshot_json", "nlp_snapshot"),
            ("responses_json", "responses"),
            ("cv_metrics_json", "cv_metrics"),
            ("final_verdict_json", "final_verdict"),
        ]:
            if d.get(j_col):
                try:
                    d[out_key] = json.loads(d[j_col])
                except Exception:
                    d[out_key] = None
            else:
                d[out_key] = None
        return d

    def create_interview(
        self,
        token: str,
        job_id: Optional[str],
        candidate_id: str,
        candidate_name: str,
        candidate_email: Optional[str],
        role_title: str,
        jd_text: str,
        questions: list,
        deadline_iso: str,
        nlp_snapshot: Optional[dict] = None,
        recruiter_decision: Optional[str] = None,
        recruiter_notes: Optional[str] = None,
    ) -> dict:
        """Creates and persists a unique async AI interview invitation."""
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO interviews (
                    token, job_id, candidate_id, candidate_name, candidate_email,
                    role_title, jd_text, questions_json, deadline_iso, status,
                    nlp_snapshot_json, recruiter_decision, recruiter_notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    job_id,
                    candidate_id,
                    candidate_name,
                    candidate_email,
                    role_title,
                    jd_text,
                    json.dumps(questions),
                    deadline_iso,
                    "invited",
                    json.dumps(nlp_snapshot) if nlp_snapshot else None,
                    recruiter_decision,
                    recruiter_notes,
                    now,
                ),
            )
            conn.commit()
        return self.get_interview_by_token(token)

    def get_interview_by_token(self, token: str) -> Optional[dict]:
        """Fetches an interview record by its unique invitation token."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM interviews WHERE token = ?", (token,)).fetchone()
            return self._hydrate_interview_row(row) if row else None

    def list_interviews_for_job(self, job_id: str) -> List[dict]:
        """Lists all interview invitations/submissions associated with a job_id."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM interviews WHERE job_id = ? ORDER BY created_at DESC",
                (job_id,),
            ).fetchall()
            return [self._hydrate_interview_row(r) for r in rows]

    def list_all_interviews(self, limit: int = 50) -> List[dict]:
        """Lists recent interview invitations and completed submissions across all jobs."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM interviews ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._hydrate_interview_row(r) for r in rows]

    def mark_interview_started(self, token: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE interviews SET status = 'in_progress' WHERE token = ? AND status = 'invited'",
                (token,),
            )
            conn.commit()

    def mark_interview_processing(self, token: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE interviews SET status = 'processing' WHERE token = ?",
                (token,),
            )
            conn.commit()

    def save_interview_submission(
        self,
        token: str,
        responses: list,
        cv_metrics: dict,
        final_verdict: dict,
    ) -> Optional[dict]:
        """Saves candidate responses, CV metrics, and final verdict, marking interview completed."""
        now = datetime.now().isoformat()
        with self._get_conn() as conn:
            conn.execute(
                """
                UPDATE interviews
                SET status = 'completed',
                    responses_json = ?,
                    cv_metrics_json = ?,
                    final_verdict_json = ?,
                    completed_at = ?
                WHERE token = ?
                """,
                (
                    json.dumps(responses),
                    json.dumps(cv_metrics),
                    json.dumps(final_verdict),
                    now,
                    token,
                ),
            )
            conn.commit()
        return self.get_interview_by_token(token)

    def save_recruiter_interview_decision(
        self, token: str, decision: str, notes: str = ""
    ) -> Optional[dict]:
        """Records the recruiter's final Proceed / Hold / Reject decision on a completed interview."""
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE interviews SET recruiter_decision = ?, recruiter_notes = ? WHERE token = ?",
                (decision, notes, token),
            )
            conn.commit()
        return self.get_interview_by_token(token)

    def create_user(
        self, user_id: str, name: str, email: str, company: str, password_hash: str, salt: str
    ) -> dict:
        now = datetime.now().isoformat()
        email_clean = email.strip().lower()
        with self._get_conn() as conn:
            conn.execute(
                """
                INSERT INTO users (id, name, email, company, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, name.strip(), email_clean, (company or "").strip(), password_hash, salt, now),
            )
            conn.commit()
        return self.get_user_by_email(email_clean)

    def get_user_by_email(self, email: str) -> Optional[dict]:
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
            return dict(row) if row else None

    def update_user_password(self, email: str, password_hash: str, salt: str) -> Optional[dict]:
        email_clean = email.strip().lower()
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ?, salt = ? WHERE email = ?",
                (password_hash, salt, email_clean),
            )
            conn.commit()
        return self.get_user_by_email(email_clean)

    def seed_demo_interviews_if_empty(self, force: bool = False) -> int:
        """Seeds curated demo interviews across verdict zones when the interviews table is empty."""
        with self._get_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM interviews").fetchone()[0]
            if total > 0 and not force:
                return 0
            now = datetime.now().isoformat()
            demos = [
                {
                    "token": "demo_aarav_01",
                    "job_id": "demo_sde_pool",
                    "candidate_id": "demo_cand_1",
                    "candidate_name": "Aarav Mehta (Demo)",
                    "candidate_email": "aarav.demo@hirevision.example",
                    "role_title": "Software Development Engineer",
                    "jd_text": "Backend & Distributed Systems Engineer: Python, FastAPI, PostgreSQL, Redis, Docker.",
                    "status": "completed",
                    "responses": [
                        {
                            "question_id": "q1",
                            "target_competency": "Distributed Systems & Caching",
                            "question": "How did you prevent duplicate background job dispatches under high concurrency?",
                            "transcript": "I implemented Redis SET NX EX distributed locks with short TTLs and idempotency keys in PostgreSQL so retries never double-execute side effects.",
                            "wpm": 144,
                            "spoken_answer_score": 92.0,
                            "relevance_percentage": 92.0,
                            "depth_score": 4,
                            "evaluation_feedback": "Strong architectural ownership with concrete concurrency and failure-mode safeguards.",
                        },
                        {
                            "question_id": "q2",
                            "target_competency": "FastAPI & Database Performance",
                            "question": "Describe a bottleneck you profiled in a FastAPI + SQL service.",
                            "transcript": "We replaced N+1 ORM queries with batched joins, added composite partial indexes, and tuned SQLAlchemy connection pooling, dropping p95 latency from 420ms to 38ms.",
                            "wpm": 138,
                            "spoken_answer_score": 90.0,
                            "relevance_percentage": 90.0,
                            "depth_score": 4,
                            "evaluation_feedback": "Clear quantitative impact and production database diagnostics.",
                        },
                    ],
                    "cv_metrics": {
                        "integrity_status": "VERIFIED",
                        "confidence_score": 91.5,
                        "eye_contact_score": 90.0,
                        "head_posture_score": 94.0,
                        "face_presence_pct": 100.0,
                        "proctoring_flags": ["Clean session"],
                        "proctoring_evidence": [],
                        "tab_switches": 0,
                        "camera_drops": 0,
                    },
                    "final_verdict": {
                        "final_hiring_score": 91.3,
                        "verdict": "STRONG HIRE",
                        "recommendation": "Proceed directly to final hiring manager & system design panel.",
                        "pre_interview_nlp_score": 89.0,
                        "score_delta": 2.3,
                        "is_written_mode": False,
                        "integrity_status": "VERIFIED",
                        "integrity_flagged": False,
                        "signal_breakdown": {
                            "resume_nlp_score_pct": 89.0,
                            "spoken_answer_score_pct": 91.0,
                            "visual_confidence_score_pct": 91.5,
                        },
                    },
                    "recruiter_decision": "shortlist",
                    "recruiter_notes": "Top distributed-systems depth; fast-track to final round.",
                },
                {
                    "token": "demo_sneha_02",
                    "job_id": "demo_sde_pool",
                    "candidate_id": "demo_cand_2",
                    "candidate_name": "Sneha Nair (Demo)",
                    "candidate_email": "sneha.demo@hirevision.example",
                    "role_title": "Software Development Engineer",
                    "jd_text": "Backend & Distributed Systems Engineer: Python, FastAPI, PostgreSQL, Redis, Docker.",
                    "status": "completed",
                    "responses": [
                        {
                            "question_id": "q1",
                            "target_competency": "API Reliability & Testing",
                            "question": "How do you validate API schema compatibility across releases?",
                            "transcript": "I enforce Pydantic contract schemas, pytest integration tests on Postgres fixtures, and CI backwards-compatibility checks before merging.",
                            "wpm": 132,
                            "spoken_answer_score": 82.0,
                            "relevance_percentage": 82.0,
                            "depth_score": 3,
                            "evaluation_feedback": "Solid engineering hygiene and practical contract testing workflow.",
                        }
                    ],
                    "cv_metrics": {
                        "integrity_status": "VERIFIED",
                        "confidence_score": 84.0,
                        "eye_contact_score": 85.0,
                        "head_posture_score": 88.0,
                        "face_presence_pct": 96.0,
                        "proctoring_flags": ["Clean session"],
                        "proctoring_evidence": [],
                        "tab_switches": 0,
                        "camera_drops": 0,
                    },
                    "final_verdict": {
                        "final_hiring_score": 79.4,
                        "verdict": "STRONG HIRE",
                        "recommendation": "Strong execution and testing discipline; schedule technical deep-dive.",
                        "pre_interview_nlp_score": 76.0,
                        "score_delta": 3.4,
                        "is_written_mode": False,
                        "integrity_status": "VERIFIED",
                        "integrity_flagged": False,
                        "signal_breakdown": {
                            "resume_nlp_score_pct": 76.0,
                            "spoken_answer_score_pct": 82.0,
                            "visual_confidence_score_pct": 84.0,
                        },
                    },
                    "recruiter_decision": None,
                    "recruiter_notes": "",
                },
                {
                    "token": "demo_rohan_03",
                    "job_id": "demo_sde_pool",
                    "candidate_id": "demo_cand_3",
                    "candidate_name": "Rohan Verma (Demo)",
                    "candidate_email": "rohan.demo@hirevision.example",
                    "role_title": "Software Development Engineer",
                    "jd_text": "Backend & Distributed Systems Engineer: Python, FastAPI, PostgreSQL, Redis, Docker.",
                    "status": "completed",
                    "responses": [
                        {
                            "question_id": "q1",
                            "target_competency": "Docker & Deployment",
                            "question": "How did you containerize and troubleshoot services in production?",
                            "transcript": "Used standard Docker images and checked container logs when endpoints timed out.",
                            "wpm": 115,
                            "spoken_answer_score": 61.0,
                            "relevance_percentage": 61.0,
                            "depth_score": 2,
                            "evaluation_feedback": "Surface-level explanation; needs deeper production debugging specifics.",
                        }
                    ],
                    "cv_metrics": {
                        "integrity_status": "FLAGGED",
                        "confidence_score": 64.0,
                        "eye_contact_score": 58.0,
                        "head_posture_score": 72.0,
                        "face_presence_pct": 79.2,
                        "multi_face_detected": True,
                        "proctoring_flags": ["Multiple faces detected (3/24 frames; possible assistance)", "Tab switch / window blur detected (2x)"],
                        "proctoring_evidence": [
                            {
                                "code": "multi_face_detected",
                                "severity": "critical",
                                "frames_observed": 3,
                                "total_frames": 24,
                                "verified_reason": "2+ distinct non-overlapping faces observed in 3 of 24 frames.",
                            },
                            {
                                "code": "tab_switches",
                                "severity": "critical",
                                "frames_observed": 2,
                                "total_frames": 2,
                                "verified_reason": "Candidate left the interview tab/window 2 time(s) during the active session.",
                            },
                        ],
                        "tab_switches": 2,
                        "camera_drops": 0,
                    },
                    "final_verdict": {
                        "final_hiring_score": 63.6,
                        "verdict": "FLAGGED - HUMAN REVIEW REQUIRED",
                        "recommendation": "INTEGRITY ALERT (Multiple faces detected; Tab switch x2). Verify environment in live panel.",
                        "pre_interview_nlp_score": 66.0,
                        "score_delta": -2.4,
                        "is_written_mode": False,
                        "integrity_status": "FLAGGED",
                        "integrity_flagged": True,
                        "signal_breakdown": {
                            "resume_nlp_score_pct": 66.0,
                            "spoken_answer_score_pct": 61.0,
                            "visual_confidence_score_pct": 64.0,
                        },
                    },
                    "recruiter_decision": "hold",
                    "recruiter_notes": "Hold for manual review due to verified multi-face & tab-switch alerts.",
                },
                {
                    "token": "demo_kavya_04",
                    "job_id": "demo_sde_pool",
                    "candidate_id": "demo_cand_4",
                    "candidate_name": "Kavya Iyer (Demo)",
                    "candidate_email": "kavya.demo@hirevision.example",
                    "role_title": "Software Development Engineer",
                    "jd_text": "Backend & Distributed Systems Engineer: Python, FastAPI, PostgreSQL, Redis, Docker.",
                    "status": "completed",
                    "responses": [
                        {
                            "question_id": "q1",
                            "target_competency": "Backend Fundamentals",
                            "question": "Walk us through a REST service you built from scratch.",
                            "transcript": "I built a basic Flask CRUD app for a coursework assignment storing rows in SQLite.",
                            "wpm": 118,
                            "spoken_answer_score": 52.0,
                            "relevance_percentage": 52.0,
                            "depth_score": 2,
                            "evaluation_feedback": "Foundational academic exposure; lacks production concurrency and cloud depth.",
                        }
                    ],
                    "cv_metrics": {
                        "integrity_status": "VERIFIED",
                        "confidence_score": 82.0,
                        "eye_contact_score": 80.0,
                        "head_posture_score": 86.0,
                        "face_presence_pct": 100.0,
                        "proctoring_flags": ["Clean session"],
                        "proctoring_evidence": [],
                        "tab_switches": 0,
                        "camera_drops": 0,
                    },
                    "final_verdict": {
                        "final_hiring_score": 48.2,
                        "verdict": "WEAK MATCH / REJECT",
                        "recommendation": "Below technical bar for target backend production expectations.",
                        "pre_interview_nlp_score": 41.0,
                        "score_delta": 7.2,
                        "is_written_mode": False,
                        "integrity_status": "VERIFIED",
                        "integrity_flagged": False,
                        "signal_breakdown": {
                            "resume_nlp_score_pct": 41.0,
                            "spoken_answer_score_pct": 52.0,
                            "visual_confidence_score_pct": 82.0,
                        },
                    },
                    "recruiter_decision": None,
                    "recruiter_notes": "",
                },
            ]
            # Clean legacy demo name suffix if already seeded
            conn.execute(
                "UPDATE interviews SET candidate_name = 'Rohan Verma (Demo)' "
                "WHERE token = 'demo_rohan_03' AND candidate_name = 'Rohan Verma (Demo - Flagged)'"
            )
            inserted = 0
            for d in demos:
                existing = conn.execute("SELECT 1 FROM interviews WHERE token = ?", (d["token"],)).fetchone()
                if existing:
                    continue
                qs = [r["question"] for r in d["responses"]]
                conn.execute(
                    """
                    INSERT INTO interviews (
                        token, job_id, candidate_id, candidate_name, candidate_email,
                        role_title, jd_text, questions_json, deadline_iso, status,
                        nlp_snapshot_json, responses_json, cv_metrics_json, final_verdict_json,
                        recruiter_decision, recruiter_notes, created_at, completed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d["token"],
                        d["job_id"],
                        d["candidate_id"],
                        d["candidate_name"],
                        d["candidate_email"],
                        d["role_title"],
                        d["jd_text"],
                        json.dumps(qs),
                        "2026-12-31 23:59",
                        d["status"],
                        json.dumps({"fit_score": d["final_verdict"]["pre_interview_nlp_score"]}),
                        json.dumps(d["responses"]),
                        json.dumps(d["cv_metrics"]),
                        json.dumps(d["final_verdict"]),
                        d["recruiter_decision"],
                        d["recruiter_notes"],
                        now,
                        now,
                    ),
                )
                inserted += 1
            conn.commit()
            return inserted
