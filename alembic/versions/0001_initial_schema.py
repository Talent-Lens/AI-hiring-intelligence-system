"""Initial PostgreSQL/SQLAlchemy schema for HireVision.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-08 10:45:00
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

JSON_VARIANT = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("email", sa.String(320), nullable=False, unique=True),
        sa.Column("company", sa.String(255), nullable=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("salt", sa.String(64), nullable=False),
        sa.Column("created_at", sa.String(64), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "jobs",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("owner_user_id", sa.String(64), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("title", sa.String(255), nullable=True),
        sa.Column("jd_text", sa.Text(), nullable=False),
        sa.Column("hiring_brief_json", JSON_VARIANT, nullable=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("progress", sa.Float(), nullable=False, server_default="0"),
        sa.Column("total_resumes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completed_resumes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_resumes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("criteria_json", JSON_VARIANT, nullable=True),
        sa.Column("blind_mode", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("pool_summary_json", JSON_VARIANT, nullable=True),
        sa.Column("quota_warning", sa.Text(), nullable=True),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
    )
    op.create_index("ix_jobs_owner_user_id", "jobs", ["owner_user_id"])
    op.create_index("ix_jobs_status", "jobs", ["status"])

    op.create_table(
        "job_candidates",
        sa.Column("id", sa.String(256), primary_key=True),
        sa.Column("job_id", sa.String(128), sa.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("candidate_id", sa.String(64), nullable=False),
        sa.Column("filename", sa.String(512), nullable=False),
        sa.Column("storage_key", sa.String(1024), nullable=True),
        sa.Column("file_path", sa.String(1024), nullable=True),
        sa.Column("resume_hash", sa.String(128), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("redacted_text", sa.Text(), nullable=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("result_json", JSON_VARIANT, nullable=True),
        sa.Column("evidence_spans_json", JSON_VARIANT, nullable=True),
        sa.Column("actions_json", JSON_VARIANT, nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=True),
    )
    op.create_index("ix_job_candidates_job_id", "job_candidates", ["job_id"])
    op.create_index("ix_job_candidates_job_status", "job_candidates", ["job_id", "status"])

    op.create_table(
        "rubric_templates",
        sa.Column("name", sa.String(255), primary_key=True),
        sa.Column("rubric_json", JSON_VARIANT, nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
    )

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.String(128), nullable=False),
        sa.Column("candidate_id", sa.String(64), nullable=True),
        sa.Column("actor_user_id", sa.String(64), nullable=True),
        sa.Column("timestamp", sa.String(64), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("details_json", JSON_VARIANT, nullable=True),
    )
    op.create_index("ix_audit_logs_job_id", "audit_logs", ["job_id"])

    op.create_table(
        "interviews",
        sa.Column("token", sa.String(128), primary_key=True),
        sa.Column("owner_user_id", sa.String(64), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("job_id", sa.String(128), nullable=True),
        sa.Column("candidate_id", sa.String(64), nullable=True),
        sa.Column("candidate_name", sa.String(255), nullable=True),
        sa.Column("candidate_email", sa.String(320), nullable=True),
        sa.Column("role_title", sa.String(255), nullable=True),
        sa.Column("jd_text", sa.Text(), nullable=True),
        sa.Column("questions_json", JSON_VARIANT, nullable=False),
        sa.Column("deadline_iso", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("nlp_snapshot_json", JSON_VARIANT, nullable=True),
        sa.Column("responses_json", JSON_VARIANT, nullable=True),
        sa.Column("cv_metrics_json", JSON_VARIANT, nullable=True),
        sa.Column("final_verdict_json", JSON_VARIANT, nullable=True),
        sa.Column("recruiter_decision", sa.String(64), nullable=True),
        sa.Column("recruiter_notes", sa.Text(), nullable=True),
        sa.Column("recording_keys_json", JSON_VARIANT, nullable=True),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("completed_at", sa.String(64), nullable=True),
    )
    op.create_index("ix_interviews_owner_user_id", "interviews", ["owner_user_id"])
    op.create_index("ix_interviews_job_id", "interviews", ["job_id"])
    op.create_index("ix_interviews_status", "interviews", ["status"])

    op.create_table(
        "revoked_tokens",
        sa.Column("jti", sa.String(128), primary_key=True),
        sa.Column("expires_at", sa.Integer(), nullable=False),
    )
    op.create_index("ix_revoked_tokens_expires_at", "revoked_tokens", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_revoked_tokens_expires_at", table_name="revoked_tokens")
    op.drop_table("revoked_tokens")
    op.drop_index("ix_interviews_status", table_name="interviews")
    op.drop_index("ix_interviews_job_id", table_name="interviews")
    op.drop_index("ix_interviews_owner_user_id", table_name="interviews")
    op.drop_table("interviews")
    op.drop_index("ix_audit_logs_job_id", table_name="audit_logs")
    op.drop_table("audit_logs")
    op.drop_table("rubric_templates")
    op.drop_index("ix_job_candidates_job_status", table_name="job_candidates")
    op.drop_index("ix_job_candidates_job_id", table_name="job_candidates")
    op.drop_table("job_candidates")
    op.drop_index("ix_jobs_status", table_name="jobs")
    op.drop_index("ix_jobs_owner_user_id", table_name="jobs")
    op.drop_table("jobs")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
