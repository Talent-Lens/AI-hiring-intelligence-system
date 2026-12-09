"""Add email delivery tracking columns to interviews table.

Revision ID: 0002_interview_email_status
Revises: 0001_initial_schema
Create Date: 2026-12-09 00:00:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = "0002_interview_email_status"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("interviews", sa.Column("email_status", sa.String(32), nullable=True))
    op.add_column("interviews", sa.Column("email_provider", sa.String(64), nullable=True))
    op.add_column("interviews", sa.Column("email_error", sa.Text(), nullable=True))
    op.add_column("interviews", sa.Column("email_sent_at", sa.String(64), nullable=True))
    op.create_index("ix_interviews_email_status", "interviews", ["email_status"])


def downgrade() -> None:
    op.drop_index("ix_interviews_email_status", table_name="interviews")
    op.drop_column("interviews", "email_sent_at")
    op.drop_column("interviews", "email_error")
    op.drop_column("interviews", "email_provider")
    op.drop_column("interviews", "email_status")
