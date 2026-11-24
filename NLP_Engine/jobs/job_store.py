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
            conn.commit()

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
