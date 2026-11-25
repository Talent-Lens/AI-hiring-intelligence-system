import os
import smtplib
from email.message import EmailMessage
from typing import Dict, Any, Optional
import httpx


def build_invite_email_text(
    candidate_name: str,
    role_title: str,
    invite_url: str,
    deadline_iso: str,
    num_questions: int,
) -> str:
    """Formats a clean, professional interview invitation email body."""
    c_name = candidate_name or "Candidate"
    return (
        f"Hello {c_name},\n\n"
        f"You have been shortlisted for the {role_title} position.\n"
        f"Please complete your {num_questions}-question async AI interview before {deadline_iso}.\n\n"
        f"Interview Link: {invite_url}\n\n"
        f"Instructions:\n"
        f"- Ensure a working camera and microphone in a quiet, well-lit space.\n"
        f"- Answer each question clearly in your own words.\n\n"
        f"Best regards,\n"
        f"HireVision Recruiting Team"
    )


def send_interview_invite_email(
    to_email: Optional[str],
    subject: str,
    body_text: str,
) -> Dict[str, Any]:
    """
    Sends an interview invitation email via Resend API or SMTP if configured in .env.
    Returns {sent: bool, provider: str, error: Optional[str]} without raising on missing config.
    """
    if not to_email or "@" not in to_email:
        return {"sent": False, "provider": "none", "error": "No valid recipient email provided"}

    resend_key = os.getenv("RESEND_API_KEY", "").strip()
    from_addr = os.getenv("EMAIL_FROM", os.getenv("SMTP_USER", "noreply@hirevision.local")).strip()
    if resend_key:
        try:
            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {resend_key}", "Content-Type": "application/json"},
                json={"from": from_addr, "to": [to_email], "subject": subject, "text": body_text},
                timeout=15,
            )
            if resp.status_code in (200, 201):
                return {"sent": True, "provider": "resend", "error": None}
            return {"sent": False, "provider": "resend", "error": f"HTTP {resp.status_code}: {resp.text[:160]}"}
        except Exception as exc:
            return {"sent": False, "provider": "resend", "error": str(exc)}

    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587") or 587)
    if smtp_host and smtp_user and smtp_pass:
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = from_addr
            msg["To"] = to_email
            msg.set_content(body_text)
            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            return {"sent": True, "provider": "smtp", "error": None}
        except Exception as exc:
            return {"sent": False, "provider": "smtp", "error": str(exc)}

    return {
        "sent": False,
        "provider": "none",
        "error": "Email delivery not configured (set RESEND_API_KEY or SMTP_HOST/SMTP_USER/SMTP_PASS in .env)",
    }
