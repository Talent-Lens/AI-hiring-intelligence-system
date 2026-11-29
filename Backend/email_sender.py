import os
import smtplib
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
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


def send_transactional_email(
    to_email: Optional[str],
    subject: str,
    body_text: str,
    html_body: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Sends a transactional email via HTTPS API (Resend, Brevo, SendGrid — works in HF Spaces)
    or SMTP/SMTP_SSL fallback. Never raises on missing/blocked config.
    """
    if not to_email or "@" not in to_email:
        return {"sent": False, "provider": "none", "error": "No valid recipient email provided"}

    webhook_url = os.getenv("MAIL_WEBHOOK_URL", "").strip()
    if webhook_url:
        try:
            webhook_secret = os.getenv("MAIL_WEBHOOK_SECRET", "").strip()
            payload: Dict[str, Any] = {
                "secret": webhook_secret,
                "to": to_email,
                "subject": subject,
                "text": body_text,
            }
            if html_body:
                payload["html"] = html_body
            resp = httpx.post(
                webhook_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                follow_redirects=True,
                timeout=20,
            )
            if resp.status_code in (200, 201, 202):
                try:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("ok") is False:
                        return {
                            "sent": False,
                            "provider": "apps_script_webhook",
                            "error": str(data.get("error") or "Webhook rejected email request"),
                        }
                except Exception:
                    pass
                return {"sent": True, "provider": "apps_script_webhook", "error": None}
            return {
                "sent": False,
                "provider": "apps_script_webhook",
                "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
            }
        except Exception as exc:
            return {"sent": False, "provider": "apps_script_webhook", "error": str(exc)}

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

    brevo_key = os.getenv("BREVO_API_KEY", "").strip()
    if brevo_key:
        try:
            parsed_name, parsed_email = parseaddr(from_addr)
            sender_email = parsed_email if "@" in parsed_email else (os.getenv("SMTP_USER", "").strip() or "noreply@hirevision.local")
            sender_name = parsed_name or "HireVision"
            payload: Dict[str, Any] = {
                "sender": {"name": sender_name, "email": sender_email},
                "to": [{"email": to_email}],
                "subject": subject,
                "textContent": body_text,
            }
            if html_body:
                payload["htmlContent"] = html_body
            resp = httpx.post(
                "https://api.brevo.com/v3/smtp/email",
                headers={"api-key": brevo_key, "Content-Type": "application/json", "Accept": "application/json"},
                json=payload,
                timeout=15,
            )
            if resp.status_code in (200, 201, 202):
                return {"sent": True, "provider": "brevo", "error": None}
            return {"sent": False, "provider": "brevo", "error": f"HTTP {resp.status_code}: {resp.text[:160]}"}
        except Exception as exc:
            return {"sent": False, "provider": "brevo", "error": str(exc)}

    sendgrid_key = os.getenv("SENDGRID_API_KEY", "").strip()
    if sendgrid_key:
        try:
            parsed_name, parsed_email = parseaddr(from_addr)
            sg_email = parsed_email if "@" in parsed_email else (os.getenv("SMTP_USER", "").strip() or "noreply@hirevision.local")
            content = [{"type": "text/plain", "value": body_text}]
            if html_body:
                content.append({"type": "text/html", "value": html_body})
            payload = {
                "personalizations": [{"to": [{"email": to_email}]}],
                "from": {"email": sg_email, **({"name": parsed_name} if parsed_name else {})},
                "subject": subject,
                "content": content,
            }
            resp = httpx.post(
                "https://api.sendgrid.com/v3/mail/send",
                headers={"Authorization": f"Bearer {sendgrid_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=15,
            )
            if resp.status_code in (200, 202):
                return {"sent": True, "provider": "sendgrid", "error": None}
            return {"sent": False, "provider": "sendgrid", "error": f"HTTP {resp.status_code}: {resp.text[:160]}"}
        except Exception as exc:
            return {"sent": False, "provider": "sendgrid", "error": str(exc)}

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
            if smtp_port == 465:
                with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as server:
                    server.login(smtp_user, smtp_pass)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                    server.starttls()
                    server.login(smtp_user, smtp_pass)
                    server.send_message(msg)
            return {"sent": True, "provider": "smtp", "error": None}
        except Exception as exc:
            return {"sent": False, "provider": "smtp", "error": f"{exc} (Note: many cloud hosts block SMTP ports; use RESEND_API_KEY or BREVO_API_KEY over HTTPS)"}

    return {
        "sent": False,
        "provider": "none",
        "error": "Email delivery not configured (set RESEND_API_KEY / BREVO_API_KEY in Space Secrets for cloud, or SMTP_* locally)",
    }


def send_interview_invite_email(
    to_email: Optional[str],
    subject: str,
    body_text: str,
    html_body: Optional[str] = None,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper sending interview invitations."""
    return send_transactional_email(to_email=to_email, subject=subject, body_text=body_text, html_body=html_body)
