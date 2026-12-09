import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import anyio
from sqlalchemy import create_engine, event, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from NLP_Engine.core.pii_redactor import PIIRedactor
from NLP_Engine.jobs.db_models import (
    AuditLogModel,
    Base,
    InterviewModel,
    JobCandidateModel,
    JobModel,
    RubricTemplateModel,
    UserModel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DB_DIR = REPO_ROOT / "cache"
DB_PATH = DB_DIR / "jobs.db"


def to_sync_database_url(url: str) -> str:
    u = url.strip()
    if u.startswith("postgres://"):
        u = "postgresql+psycopg://" + u[len("postgres://") :]
    elif u.startswith("postgresql://"):
        u = "postgresql+psycopg://" + u[len("postgresql://") :]
    elif u.startswith("postgresql+asyncpg://"):
        u = "postgresql+psycopg://" + u[len("postgresql+asyncpg://") :]
    elif u.startswith("sqlite+aiosqlite://"):
        u = "sqlite://" + u[len("sqlite+aiosqlite://") :]
    return u


def to_async_database_url(url: str) -> str:
    u = url.strip()
    if u.startswith("postgres://"):
        u = "postgresql+asyncpg://" + u[len("postgres://") :]
    elif u.startswith("postgresql://"):
        u = "postgresql+asyncpg://" + u[len("postgresql://") :]
    elif u.startswith("postgresql+psycopg://"):
        u = "postgresql+asyncpg://" + u[len("postgresql+psycopg://") :]
    elif u.startswith("sqlite://") and not u.startswith("sqlite+aiosqlite://"):
        u = "sqlite+aiosqlite://" + u[len("sqlite://") :]

    # asyncpg rejects psycopg-style ?sslmode=require; translate cleanly to ?ssl=require
    if u.startswith("postgresql+asyncpg://") and "sslmode=" in u:
        parsed = urlparse(u)
        qs = [(("ssl" if k == "sslmode" else k), v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)]
        u = urlunparse(parsed._replace(query=urlencode(qs)))
    return u


def _maybe_loads(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


class JobStore:
    """
    SQLAlchemy 2.0 persistence store supporting PostgreSQL (asyncpg + psycopg) in production
    and SQLite for local development / isolated test suites.
    """

    def __init__(self, db_path: Optional[Path] = None, database_url: Optional[str] = None):
        if database_url:
            raw_url = database_url
        elif db_path is not None:
            p = Path(db_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            raw_url = f"sqlite:///{p.as_posix()}"
        else:
            env_url = (os.getenv("DATABASE_URL") or "").strip()
            if env_url:
                raw_url = env_url
            else:
                DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                raw_url = f"sqlite:///{DB_PATH.as_posix()}"

        self.sync_url = to_sync_database_url(raw_url)
        self.async_url = to_async_database_url(raw_url)
        self.is_sqlite = self.sync_url.startswith("sqlite")
        self.db_path = Path(db_path) if db_path is not None else DB_PATH

        sync_kwargs: Dict[str, Any] = {"future": True}
        async_kwargs: Dict[str, Any] = {"future": True}

        if self.is_sqlite:
            sync_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
            sync_kwargs["poolclass"] = NullPool
            async_kwargs["connect_args"] = {"timeout": 30}
            async_kwargs["poolclass"] = NullPool
        else:
            sync_kwargs["pool_pre_ping"] = True
            sync_kwargs["pool_size"] = int(os.getenv("DB_POOL_SIZE", "5"))
            sync_kwargs["max_overflow"] = int(os.getenv("DB_MAX_OVERFLOW", "10"))
            async_kwargs["pool_pre_ping"] = True
            async_kwargs["pool_size"] = int(os.getenv("DB_POOL_SIZE", "10"))
            async_kwargs["max_overflow"] = int(os.getenv("DB_MAX_OVERFLOW", "20"))

        self.engine = create_engine(self.sync_url, **sync_kwargs)
        if self.is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_conn, _conn_record):
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()

        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)
        self._async_engine = None
        self._AsyncSessionLocal = None
        self._async_kwargs = async_kwargs

        self._init_db()

    def get_async_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._AsyncSessionLocal is None:
            self._async_engine = create_async_engine(self.async_url, **self._async_kwargs)
            self._AsyncSessionLocal = async_sessionmaker(
                bind=self._async_engine, expire_on_commit=False, class_=AsyncSession
            )
        return self._AsyncSessionLocal

    def _init_db(self) -> None:
        auto_create = os.getenv("AUTO_CREATE_TABLES", "true").strip().lower() in ("true", "1", "yes")
        if auto_create or self.is_sqlite:
            Base.metadata.create_all(self.engine)

    async def run_async(self, fn, *args, **kwargs):
        """Runs a synchronous DB operation in AnyIO's worker thread so async FastAPI routes never block."""
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))

    def _hydrate_job(self, row: JobModel) -> dict:
        return {
            "id": row.id,
            "owner_user_id": row.owner_user_id,
            "title": row.title,
            "jd_text": row.jd_text,
            "hiring_brief": _maybe_loads(row.hiring_brief_json),
            "status": row.status,
            "progress": row.progress,
            "total_resumes": row.total_resumes,
            "completed_resumes": row.completed_resumes,
            "failed_resumes": row.failed_resumes,
            "criteria": _maybe_loads(row.criteria_json) or [],
            "blind_mode": bool(row.blind_mode),
            "pool_summary": _maybe_loads(row.pool_summary_json) or {},
            "quota_warning": row.quota_warning,
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }

    def _hydrate_candidate(self, row: JobCandidateModel) -> dict:
        return {
            "id": row.id,
            "job_id": row.job_id,
            "candidate_id": row.candidate_id,
            "filename": row.filename,
            "storage_key": row.storage_key,
            "file_path": row.file_path,
            "resume_hash": row.resume_hash,
            "raw_text": row.raw_text,
            "redacted_text": row.redacted_text,
            "status": row.status,
            "result": _maybe_loads(row.result_json),
            "evidence_spans": _maybe_loads(row.evidence_spans_json) or [],
            "actions": _maybe_loads(row.actions_json) or [],
            "error_message": row.error_message,
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }

    @staticmethod
    def _hydrate_interview(row: InterviewModel) -> dict:
        return {
            "token": row.token,
            "owner_user_id": row.owner_user_id,
            "job_id": row.job_id,
            "candidate_id": row.candidate_id,
            "candidate_name": row.candidate_name,
            "candidate_email": row.candidate_email,
            "role_title": row.role_title,
            "jd_text": row.jd_text,
            "questions": _maybe_loads(row.questions_json) or [],
            "deadline_iso": row.deadline_iso,
            "status": row.status,
            "nlp_snapshot": _maybe_loads(row.nlp_snapshot_json),
            "responses": _maybe_loads(row.responses_json),
            "cv_metrics": _maybe_loads(row.cv_metrics_json),
            "final_verdict": _maybe_loads(row.final_verdict_json),
            "recruiter_decision": row.recruiter_decision,
            "recruiter_notes": row.recruiter_notes,
            "recording_keys": _maybe_loads(row.recording_keys_json) or [],
            "created_at": row.created_at,
            "completed_at": row.completed_at,
            "email_status": getattr(row, "email_status", None),
            "email_provider": getattr(row, "email_provider", None),
            "email_error": getattr(row, "email_error", None),
            "email_sent_at": getattr(row, "email_sent_at", None),
        }

    # -------------------------------------------------------------------------
    # Jobs & Candidates
    # -------------------------------------------------------------------------

    def create_job(
        self,
        job_id: str,
        title: str,
        jd_text: str,
        hiring_brief: Optional[dict],
        total_resumes: int,
        criteria: list,
        blind_mode: bool = False,
        owner_user_id: Optional[str] = None,
    ):
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            job = JobModel(
                id=job_id,
                owner_user_id=owner_user_id,
                title=title,
                jd_text=jd_text,
                hiring_brief_json=hiring_brief,
                status="queued",
                progress=0.0,
                total_resumes=total_resumes,
                completed_resumes=0,
                failed_resumes=0,
                criteria_json=criteria,
                blind_mode=bool(blind_mode),
                created_at=now,
                updated_at=now,
            )
            session.add(job)
            session.commit()

    def get_job(self, job_id: str) -> Optional[dict]:
        with self.SessionLocal() as session:
            row = session.get(JobModel, job_id)
            return self._hydrate_job(row) if row else None

    def list_jobs(self, owner_user_id: Optional[str] = None, limit: int = 50) -> List[dict]:
        with self.SessionLocal() as session:
            stmt = select(JobModel).order_by(JobModel.created_at.desc()).limit(int(limit))
            if owner_user_id:
                stmt = stmt.where(JobModel.owner_user_id == owner_user_id)
            rows = session.scalars(stmt).all()
            return [self._hydrate_job(r) for r in rows]

    def list_interrupted_jobs(self) -> List[dict]:
        """Returns jobs left in queued or running status (for worker/startup crash reconciliation)."""
        with self.SessionLocal() as session:
            stmt = select(JobModel).where(JobModel.status.in_(["queued", "running"]))
            rows = session.scalars(stmt).all()
            return [self._hydrate_job(r) for r in rows]

    def update_job_status(
        self,
        job_id: str,
        status: str,
        progress: Optional[float] = None,
        completed: Optional[int] = None,
        failed: Optional[int] = None,
        pool_summary: Optional[dict] = None,
        quota_warning: Optional[str] = None,
    ):
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            job = session.get(JobModel, job_id)
            if not job:
                return
            job.status = status
            job.updated_at = now
            if progress is not None:
                job.progress = progress
            if completed is not None:
                job.completed_resumes = completed
            if failed is not None:
                job.failed_resumes = failed
            if pool_summary is not None:
                job.pool_summary_json = pool_summary
            if quota_warning is not None:
                job.quota_warning = quota_warning
            session.commit()

    def recompute_job_progress(self, job_id: str) -> dict:
        """Atomically recalculates completed/failed counts and progress from job_candidates."""
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            job = session.get(JobModel, job_id)
            if not job:
                return {}
            comp = session.scalar(
                select(func.count()).select_from(JobCandidateModel).where(
                    JobCandidateModel.job_id == job_id,
                    JobCandidateModel.status == "completed",
                )
            ) or 0
            fail = session.scalar(
                select(func.count()).select_from(JobCandidateModel).where(
                    JobCandidateModel.job_id == job_id,
                    JobCandidateModel.status == "failed",
                )
            ) or 0
            total = max(job.total_resumes or 0, comp + fail, 1)
            progress = round((comp + fail) / total, 4)
            job.completed_resumes = comp
            job.failed_resumes = fail
            job.progress = min(1.0, progress)
            if job.status not in ("cancelled", "completed"):
                job.status = "running"
            job.updated_at = now
            session.commit()
            return {
                "job_id": job_id,
                "status": job.status,
                "completed_resumes": comp,
                "failed_resumes": fail,
                "total_resumes": job.total_resumes,
                "progress": job.progress,
            }

    def update_job_criteria(self, job_id: str, criteria: list):
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            job = session.get(JobModel, job_id)
            if job:
                job.criteria_json = criteria
                job.updated_at = now
                session.commit()

    def add_candidate(
        self,
        job_id: str,
        candidate_id: str,
        filename: str,
        resume_hash: str,
        raw_text: str,
        status: str = "pending",
        storage_key: Optional[str] = None,
        file_path: Optional[str] = None,
        blind_mode: bool = False,
    ):
        now = datetime.now().isoformat()
        cid = f"{job_id}_{candidate_id}"
        redacted_txt = ""
        stored_raw = raw_text
        if raw_text:
            try:
                redacted_txt, _ = PIIRedactor.redact(raw_text, filename=filename)
            except Exception:
                redacted_txt = raw_text
        if blind_mode and redacted_txt:
            # Avoid storing raw unredacted PII unnecessarily when blind mode is explicitly enabled
            stored_raw = redacted_txt
            stored_filename = f"{candidate_id}{Path(filename).suffix or '.pdf'}"
        else:
            stored_filename = filename

        with self.SessionLocal() as session:
            existing = session.get(JobCandidateModel, cid)
            if existing:
                existing.filename = stored_filename
                existing.storage_key = storage_key
                existing.file_path = file_path
                existing.resume_hash = resume_hash
                existing.raw_text = stored_raw
                existing.redacted_text = redacted_txt or stored_raw
                existing.status = status
                existing.updated_at = now
            else:
                cand = JobCandidateModel(
                    id=cid,
                    job_id=job_id,
                    candidate_id=candidate_id,
                    filename=stored_filename,
                    storage_key=storage_key,
                    file_path=file_path,
                    resume_hash=resume_hash,
                    raw_text=stored_raw,
                    redacted_text=redacted_txt or stored_raw,
                    status=status,
                    created_at=now,
                    updated_at=now,
                )
                session.add(cand)
            session.commit()

    def claim_pending_candidate(self, job_id: str, candidate_id: str) -> Optional[dict]:
        """
        Atomically claims a 'pending' candidate row by transitioning status='pending' -> 'processing'.
        Returns the candidate dict if claimed by this worker, else None (already completed/failed/claimed).
        """
        cid = f"{job_id}_{candidate_id}"
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            res = session.execute(
                update(JobCandidateModel)
                .where(
                    JobCandidateModel.id == cid,
                    JobCandidateModel.status == "pending",
                )
                .values(status="processing", updated_at=now)
            )
            session.commit()
            if res.rowcount == 0:
                return None
            row = session.get(JobCandidateModel, cid)
            return self._hydrate_candidate(row) if row else None

    def reset_stuck_processing_candidates(self, job_id: str) -> int:
        """Resets interrupted 'processing' rows back to 'pending' on crash recovery (never touches 'completed'/'failed')."""
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            res = session.execute(
                update(JobCandidateModel)
                .where(
                    JobCandidateModel.job_id == job_id,
                    JobCandidateModel.status == "processing",
                )
                .values(status="pending", updated_at=now)
            )
            session.commit()
            return int(res.rowcount or 0)

    def get_pending_candidate_ids(self, job_id: str) -> List[str]:
        with self.SessionLocal() as session:
            stmt = (
                select(JobCandidateModel.candidate_id)
                .where(
                    JobCandidateModel.job_id == job_id,
                    JobCandidateModel.status == "pending",
                )
                .order_by(JobCandidateModel.candidate_id.asc())
            )
            return list(session.scalars(stmt).all())

    def update_candidate_result(
        self,
        job_id: str,
        candidate_id: str,
        status: str,
        result: dict,
        evidence_spans: Optional[list] = None,
        error_message: Optional[str] = None,
    ):
        cid = f"{job_id}_{candidate_id}"
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            cand = session.get(JobCandidateModel, cid)
            if cand:
                cand.status = status
                cand.result_json = result
                cand.evidence_spans_json = evidence_spans or []
                cand.error_message = error_message
                cand.updated_at = now
                session.commit()

    def get_candidates(self, job_id: str) -> List[dict]:
        with self.SessionLocal() as session:
            stmt = (
                select(JobCandidateModel)
                .where(JobCandidateModel.job_id == job_id)
                .order_by(JobCandidateModel.candidate_id.asc())
            )
            rows = session.scalars(stmt).all()
            return [self._hydrate_candidate(r) for r in rows]

    def save_action(
        self,
        job_id: str,
        candidate_id: str,
        action: str,
        reason_tag: str = "",
        notes: str = "",
        actor_user_id: Optional[str] = None,
    ):
        cid = f"{job_id}_{candidate_id}"
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            cand = session.get(JobCandidateModel, cid)
            if cand:
                current_actions = list(_maybe_loads(cand.actions_json) or [])
                current_actions.append(
                    {
                        "action": action,
                        "reason_tag": reason_tag,
                        "notes": notes,
                        "timestamp": now,
                    }
                )
                cand.actions_json = current_actions
                cand.updated_at = now

            session.add(
                AuditLogModel(
                    job_id=job_id,
                    candidate_id=candidate_id,
                    actor_user_id=actor_user_id,
                    timestamp=now,
                    action=action,
                    details_json={"reason_tag": reason_tag, "notes": notes},
                )
            )
            session.commit()

    def save_template(self, name: str, rubric: list):
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            tpl = session.get(RubricTemplateModel, name)
            if tpl:
                tpl.rubric_json = rubric
                tpl.updated_at = now
            else:
                session.add(RubricTemplateModel(name=name, rubric_json=rubric, updated_at=now))
            session.commit()

    def get_template(self, name: str) -> Optional[list]:
        with self.SessionLocal() as session:
            tpl = session.get(RubricTemplateModel, name)
            return _maybe_loads(tpl.rubric_json) if tpl else None

    # -------------------------------------------------------------------------
    # Interviews
    # -------------------------------------------------------------------------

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
        owner_user_id: Optional[str] = None,
    ) -> dict:
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            row = InterviewModel(
                token=token,
                owner_user_id=owner_user_id,
                job_id=job_id,
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                candidate_email=candidate_email,
                role_title=role_title,
                jd_text=jd_text,
                questions_json=questions,
                deadline_iso=deadline_iso,
                status="invited",
                nlp_snapshot_json=nlp_snapshot,
                recruiter_decision=recruiter_decision,
                recruiter_notes=recruiter_notes,
                created_at=now,
            )
            session.add(row)
            session.commit()
        return self.get_interview_by_token(token)

    def get_interview_by_token(self, token: str) -> Optional[dict]:
        with self.SessionLocal() as session:
            row = session.get(InterviewModel, token)
            return self._hydrate_interview(row) if row else None

    def list_interviews_for_job(self, job_id: str, owner_user_id: Optional[str] = None) -> List[dict]:
        with self.SessionLocal() as session:
            stmt = (
                select(InterviewModel)
                .where(InterviewModel.job_id == job_id)
                .order_by(InterviewModel.created_at.desc())
            )
            if owner_user_id:
                stmt = stmt.where(InterviewModel.owner_user_id == owner_user_id)
            rows = session.scalars(stmt).all()
            return [self._hydrate_interview(r) for r in rows]

    def list_all_interviews(self, limit: int = 50, owner_user_id: Optional[str] = None) -> List[dict]:
        with self.SessionLocal() as session:
            stmt = select(InterviewModel).order_by(InterviewModel.created_at.desc()).limit(int(limit))
            if owner_user_id:
                stmt = stmt.where(InterviewModel.owner_user_id == owner_user_id)
            rows = session.scalars(stmt).all()
            return [self._hydrate_interview(r) for r in rows]

    def update_interview_email_status(
        self,
        token: str,
        email_status: str,
        email_provider: Optional[str] = None,
        email_error: Optional[str] = None,
    ) -> None:
        vals: Dict[str, Any] = {
            "email_status": email_status,
            "email_provider": email_provider,
            "email_error": email_error,
        }
        if email_status == "sent":
            vals["email_sent_at"] = datetime.now().isoformat()
        with self.SessionLocal() as session:
            session.execute(
                update(InterviewModel).where(InterviewModel.token == token).values(**vals)
            )
            session.commit()

    def list_unsent_interviews(
        self,
        since_iso: Optional[str] = None,
        limit: int = 200,
    ) -> List[dict]:
        with self.SessionLocal() as session:
            stmt = (
                select(InterviewModel)
                .where(
                    InterviewModel.status == "invited",
                    (InterviewModel.email_status.is_(None)) | (InterviewModel.email_status != "sent"),
                )
                .order_by(InterviewModel.created_at.asc())
                .limit(int(limit))
            )
            if since_iso:
                stmt = stmt.where(InterviewModel.created_at >= since_iso)
            rows = session.scalars(stmt).all()
            return [self._hydrate_interview(r) for r in rows]

    def mark_interview_started(self, token: str) -> None:
        with self.SessionLocal() as session:
            session.execute(
                update(InterviewModel)
                .where(InterviewModel.token == token, InterviewModel.status == "invited")
                .values(status="in_progress")
            )
            session.commit()

    def mark_interview_processing(self, token: str, recording_keys: Optional[list] = None) -> None:
        with self.SessionLocal() as session:
            vals: Dict[str, Any] = {"status": "processing"}
            if recording_keys is not None:
                vals["recording_keys_json"] = recording_keys
            session.execute(
                update(InterviewModel).where(InterviewModel.token == token).values(**vals)
            )
            session.commit()

    def save_interview_submission(
        self,
        token: str,
        responses: list,
        cv_metrics: dict,
        final_verdict: dict,
        recording_keys: Optional[list] = None,
    ) -> Optional[dict]:
        now = datetime.now().isoformat()
        with self.SessionLocal() as session:
            row = session.get(InterviewModel, token)
            if row:
                row.status = "completed"
                row.responses_json = responses
                row.cv_metrics_json = cv_metrics
                row.final_verdict_json = final_verdict
                if recording_keys is not None:
                    row.recording_keys_json = recording_keys
                row.completed_at = now
                session.commit()
        return self.get_interview_by_token(token)

    def save_recruiter_interview_decision(
        self, token: str, decision: str, notes: str = ""
    ) -> Optional[dict]:
        with self.SessionLocal() as session:
            row = session.get(InterviewModel, token)
            if row:
                row.recruiter_decision = decision
                row.recruiter_notes = notes
                session.commit()
        return self.get_interview_by_token(token)

    # -------------------------------------------------------------------------
    # Users & Token Revocation
    # -------------------------------------------------------------------------

    def create_user(
        self, user_id: str, name: str, email: str, company: str, password_hash: str, salt: str
    ) -> dict:
        now = datetime.now().isoformat()
        email_clean = email.strip().lower()
        with self.SessionLocal() as session:
            user = UserModel(
                id=user_id,
                name=name.strip(),
                email=email_clean,
                company=(company or "").strip(),
                password_hash=password_hash,
                salt=salt,
                created_at=now,
            )
            session.add(user)
            session.commit()
        return self.get_user_by_email(email_clean)

    def get_user_by_email(self, email: str) -> Optional[dict]:
        with self.SessionLocal() as session:
            row = session.scalar(
                select(UserModel).where(UserModel.email == email.strip().lower())
            )
            if not row:
                return None
            return {
                "id": row.id,
                "name": row.name,
                "email": row.email,
                "company": row.company,
                "password_hash": row.password_hash,
                "salt": row.salt,
                "created_at": row.created_at,
            }

    def get_user_by_id(self, user_id: str) -> Optional[dict]:
        with self.SessionLocal() as session:
            row = session.get(UserModel, user_id)
            if not row:
                return None
            return {
                "id": row.id,
                "name": row.name,
                "email": row.email,
                "company": row.company,
                "created_at": row.created_at,
            }

    def update_user_password(self, email: str, password_hash: str, salt: str) -> Optional[dict]:
        email_clean = email.strip().lower()
        with self.SessionLocal() as session:
            row = session.scalar(select(UserModel).where(UserModel.email == email_clean))
            if row:
                row.password_hash = password_hash
                row.salt = salt
                session.commit()
        return self.get_user_by_email(email_clean)

    def seed_demo_interviews_if_empty(
        self, force: bool = False, owner_user_id: Optional[str] = None
    ) -> int:
        """Seeds curated demo interviews (only invoked explicitly in development mode)."""
        with self.SessionLocal() as session:
            total = session.scalar(select(func.count()).select_from(InterviewModel)) or 0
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
                        "proctoring_flags": [
                            "Multiple faces detected (3/24 frames; possible assistance)",
                            "Tab switch / window blur detected (2x)",
                        ],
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
            inserted = 0
            for d in demos:
                if session.get(InterviewModel, d["token"]):
                    continue
                qs = [r["question"] for r in d["responses"]]
                session.add(
                    InterviewModel(
                        token=d["token"],
                        owner_user_id=owner_user_id,
                        job_id=d["job_id"],
                        candidate_id=d["candidate_id"],
                        candidate_name=d["candidate_name"],
                        candidate_email=d["candidate_email"],
                        role_title=d["role_title"],
                        jd_text=d["jd_text"],
                        questions_json=qs,
                        deadline_iso="2026-12-31 23:59",
                        status=d["status"],
                        nlp_snapshot_json={"fit_score": d["final_verdict"]["pre_interview_nlp_score"]},
                        responses_json=d["responses"],
                        cv_metrics_json=d["cv_metrics"],
                        final_verdict_json=d["final_verdict"],
                        recruiter_decision=d["recruiter_decision"],
                        recruiter_notes=d["recruiter_notes"],
                        created_at=now,
                        completed_at=now,
                    )
                )
                inserted += 1
            session.commit()
            return inserted
