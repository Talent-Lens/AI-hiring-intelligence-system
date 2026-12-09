"""Find and optionally resend interview invite emails that were never delivered.

Dry-run by default: lists interviews with status='invited' whose email_status is
NULL or not 'sent'. Pass --apply to actually send emails and update email_status.

Usage:
    # Preview missed invites (dry-run, safe)
    python scripts/resend_missed_invites.py --since 2026-12-01T00:00:00

    # Resend missed invites once provider is fixed in production
    python scripts/resend_missed_invites.py --since 2026-12-01T00:00:00 --base-url https://prashant-20-talent-lens.hf.space --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Backend.email_sender import (
    build_invite_email_html,
    build_invite_email_text,
    mask_email,
    send_interview_invite_email,
)
from NLP_Engine.jobs.job_store import JobStore


def recover_missed_invites(
    store: JobStore,
    base_url: str,
    since_iso: Optional[str] = None,
    limit: int = 200,
    apply: bool = False,
) -> Dict[str, Any]:
    rows: List[dict] = store.list_unsent_interviews(since_iso=since_iso, limit=limit)
    summary = {
        "total_unsent": len(rows),
        "eligible": 0,
        "skipped_no_email": 0,
        "resent": 0,
        "failed": 0,
        "dry_run": not apply,
    }

    clean_base = (base_url or "").rstrip("/")
    for row in rows:
        token = row["token"]
        to_email = (row.get("candidate_email") or "").strip()
        masked = mask_email(to_email)
        role_title = row.get("role_title") or "Target Role"
        created_at = row.get("created_at") or ""
        prev_status = row.get("email_status") or "unknown"

        if not to_email or "@" not in to_email:
            summary["skipped_no_email"] += 1
            print(f"[SKIP] token={token[:8]} created_at={created_at} role={role_title!r} reason=missing_candidate_email")
            continue

        summary["eligible"] += 1
        if not apply:
            print(
                f"[DRY-RUN] token={token[:8]} to={masked} created_at={created_at} "
                f"role={role_title!r} prev_email_status={prev_status}"
            )
            continue

        invite_url = f"{clean_base}/?interview={token}"
        questions = row.get("questions") or []
        deadline_iso = row.get("deadline_iso") or ""
        candidate_name = row.get("candidate_name") or "Candidate"

        body_text = build_invite_email_text(
            candidate_name=candidate_name,
            role_title=role_title,
            invite_url=invite_url,
            deadline_iso=deadline_iso,
            num_questions=len(questions),
        )
        html_body = build_invite_email_html(
            candidate_name=candidate_name,
            role_title=role_title,
            invite_url=invite_url,
            deadline_iso=deadline_iso,
            num_questions=len(questions),
        )
        res = send_interview_invite_email(
            to_email=to_email,
            subject=f"Interview Invitation: {role_title}",
            body_text=body_text,
            html_body=html_body,
            interview_id=token[:8],
        )
        if res.get("sent"):
            summary["resent"] += 1
            store.update_interview_email_status(
                token=token,
                email_status="sent",
                email_provider=res.get("provider"),
                email_error=None,
            )
            print(f"[RESENT] token={token[:8]} to={masked} provider={res.get('provider')}")
        else:
            summary["failed"] += 1
            store.update_interview_email_status(
                token=token,
                email_status="failed",
                email_provider=res.get("provider"),
                email_error=res.get("error"),
            )
            print(f"[FAILED] token={token[:8]} to={masked} provider={res.get('provider')} error={res.get('error')}")

    return summary


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Find and optionally resend missed interview invite emails.")
    parser.add_argument("--since", default=None, help="Only include interviews created at/after ISO timestamp")
    parser.add_argument("--limit", type=int, default=200, help="Maximum interviews to inspect (default: 200)")
    parser.add_argument(
        "--base-url",
        default=os.getenv("APP_BASE_URL", "https://prashant-20-talent-lens.hf.space"),
        help="Public app base URL for invite links",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite DB path override")
    parser.add_argument("--apply", action="store_true", help="Actually send emails (default is dry-run)")
    args = parser.parse_args()

    store = JobStore(db_path=Path(args.db_path) if args.db_path else None)
    summary = recover_missed_invites(
        store=store,
        base_url=args.base_url,
        since_iso=args.since,
        limit=args.limit,
        apply=args.apply,
    )
    print(f"Summary: {summary}")
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
