from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase

JSONB_VARIANT = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class UserModel(Base):
    __tablename__ = "users"

    id = Column(String(64), primary_key=True)
    name = Column(String(255), nullable=False)
    email = Column(String(320), unique=True, nullable=False, index=True)
    company = Column(String(255), nullable=True)
    password_hash = Column(String(255), nullable=False)
    salt = Column(String(64), nullable=False)
    created_at = Column(String(64), nullable=False)


class JobModel(Base):
    __tablename__ = "jobs"

    id = Column(String(128), primary_key=True)
    owner_user_id = Column(String(64), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    title = Column(String(255), nullable=True)
    jd_text = Column(Text, nullable=False)
    hiring_brief_json = Column(JSONB_VARIANT, nullable=True)
    status = Column(String(32), nullable=False, index=True)
    progress = Column(Float, default=0.0, nullable=False)
    total_resumes = Column(Integer, default=0, nullable=False)
    completed_resumes = Column(Integer, default=0, nullable=False)
    failed_resumes = Column(Integer, default=0, nullable=False)
    criteria_json = Column(JSONB_VARIANT, nullable=True)
    blind_mode = Column(Boolean, default=False, nullable=False)
    pool_summary_json = Column(JSONB_VARIANT, nullable=True)
    quota_warning = Column(Text, nullable=True)
    created_at = Column(String(64), nullable=False)
    updated_at = Column(String(64), nullable=False)


class JobCandidateModel(Base):
    __tablename__ = "job_candidates"
    __table_args__ = (
        Index("ix_job_candidates_job_status", "job_id", "status"),
    )

    id = Column(String(256), primary_key=True)
    job_id = Column(String(128), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    candidate_id = Column(String(64), nullable=False)
    filename = Column(String(512), nullable=False)
    storage_key = Column(String(1024), nullable=True)
    file_path = Column(String(1024), nullable=True)
    resume_hash = Column(String(128), nullable=False)
    raw_text = Column(Text, nullable=False)
    redacted_text = Column(Text, nullable=True)
    status = Column(String(32), nullable=False)
    result_json = Column(JSONB_VARIANT, nullable=True)
    evidence_spans_json = Column(JSONB_VARIANT, nullable=True)
    actions_json = Column(JSONB_VARIANT, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(String(64), nullable=False)
    updated_at = Column(String(64), nullable=True)


class RubricTemplateModel(Base):
    __tablename__ = "rubric_templates"

    name = Column(String(255), primary_key=True)
    rubric_json = Column(JSONB_VARIANT, nullable=False)
    updated_at = Column(String(64), nullable=False)


class AuditLogModel(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(128), nullable=False, index=True)
    candidate_id = Column(String(64), nullable=True)
    actor_user_id = Column(String(64), nullable=True)
    timestamp = Column(String(64), nullable=False)
    action = Column(String(64), nullable=False)
    details_json = Column(JSONB_VARIANT, nullable=True)


class InterviewModel(Base):
    __tablename__ = "interviews"

    token = Column(String(128), primary_key=True)
    owner_user_id = Column(String(64), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    job_id = Column(String(128), nullable=True, index=True)
    candidate_id = Column(String(64), nullable=True)
    candidate_name = Column(String(255), nullable=True)
    candidate_email = Column(String(320), nullable=True)
    role_title = Column(String(255), nullable=True)
    jd_text = Column(Text, nullable=True)
    questions_json = Column(JSONB_VARIANT, nullable=False)
    deadline_iso = Column(String(64), nullable=False)
    status = Column(String(32), nullable=False, index=True)
    nlp_snapshot_json = Column(JSONB_VARIANT, nullable=True)
    responses_json = Column(JSONB_VARIANT, nullable=True)
    cv_metrics_json = Column(JSONB_VARIANT, nullable=True)
    final_verdict_json = Column(JSONB_VARIANT, nullable=True)
    recruiter_decision = Column(String(64), nullable=True)
    recruiter_notes = Column(Text, nullable=True)
    recording_keys_json = Column(JSONB_VARIANT, nullable=True)
    created_at = Column(String(64), nullable=False)
    completed_at = Column(String(64), nullable=True)
    email_status = Column(String(32), nullable=True, index=True)
    email_provider = Column(String(64), nullable=True)
    email_error = Column(Text, nullable=True)
    email_sent_at = Column(String(64), nullable=True)


class RevokedTokenModel(Base):
    __tablename__ = "revoked_tokens"

    jti = Column(String(128), primary_key=True)
    expires_at = Column(Integer, nullable=False, index=True)
