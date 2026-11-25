import os
import smtplib
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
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
        f"Please complete your {num_questions}-question AI video interview before {deadline_iso}.\n\n"
        f"Start your interview here: {invite_url}\n\n"
        f"Preparation checklist:\n"
        f"- Use a quiet, well-lit room with a working webcam and microphone.\n"
        f"- Keep your camera on and stay on the interview tab until submission.\n\n"
        f"Best regards,\n"
        f"HireVision Recruiting Team"
    )


def build_invite_email_html(
    candidate_name: str,
    role_title: str,
    invite_url: str,
    deadline_iso: str,
    num_questions: int,
) -> str:
    """Formats a clean multipart HTML email body to improve deliverability."""
    c_name = candidate_name or "Candidate"
    return f"""<!DOCTYPE html>
<html>
<body style="font-family: Arial, sans-serif; color: #1f2937; line-height: 1.6; max-width: 600px; margin: 0 auto; padding: 20px;">
  <h2 style="color: #111827; margin-bottom: 8px;">Interview Invitation: {role_title}</h2>
  <p>Hello {c_name},</p>
  <p>You have been shortlisted for the <strong>{role_title}</strong> position. Please complete your <strong>{num_questions}-question</strong> AI video interview before <strong>{deadline_iso}</strong>.</p>
  <p style="margin: 24px 0;">
    <a href="{invite_url}" style="background-color: #111827; color: #ffffff; padding: 12px 22px; text-decoration: none; border-radius: 6px; font-weight: bold; display: inline-block;">Start AI Interview</a>
  </p>
  <p style="font-size: 13px; color: #4b5563;">
    <strong>Before you begin:</strong><br>
    - Ensure a working webcam and microphone in a quiet, well-lit space.<br>
    - Your camera will remain active during the session for interview integrity.
  </p>
  <p style="font-size: 12px; color: #6b7280; margin-top: 24px;">
    Direct link: <a href="{invite_url}">{invite_url}</a><br><br>
    Best regards,<br>
    HireVision Recruiting Team
  </p>
</body>
</html>"""


def send_interview_invite_email(
    to_email: Optional[str],
    subject: str,
    body_text: str,
    html_body: Optional[str] = None,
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
            payload = {"from": from_addr, "to": [to_email], "subject": subject, "text": body_text}
            if html_body:
                payload["html"] = html_body
            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {resend_key}", "Content-Type": "application/json"},
                json=payload,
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
            msg["Reply-To"] = smtp_user
            msg["Date"] = formatdate(localtime=True)
            msg["Message-ID"] = make_msgid(domain=smtp_user.split("@")[-1] if "@" in smtp_user else "hirevision.local")
            msg.set_content(body_text)
            if html_body:
                msg.add_alternative(html_body, subtype="html")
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
