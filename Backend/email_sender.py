import logging
import os
import smtplib
import time
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr
from typing import Dict, Any, Optional
import httpx

logger = logging.getLogger("hirevision.email")

_TRANSIENT_HTTP_STATUSES = (429, 500, 502, 503, 504)
_TRANSIENT_ERROR_MARKERS = (
    "timed out",
    "timeout",
    "temporarily unavailable",
    "temporary failure",
    "connection reset",
    "connection aborted",
    "429",
    "502",
    "503",
    "504",
)


def mask_email(email: Optional[str]) -> str:
    """Mask an email address for safe operational logging without exposing full PII."""
    raw = (email or "").strip()
    if not raw or "@" not in raw:
        return "<invalid>"
    local, domain = raw.split("@", 1)
    prefix = local[:2] if len(local) > 2 else local[:1]
    return f"{prefix}***@{domain}"


def _is_transient_result(res: Dict[str, Any]) -> bool:
    if res.get("sent"):
        return False
    if res.get("transient") is True:
        return True
    err = str(res.get("error") or "").lower()
    return any(marker in err for marker in _TRANSIENT_ERROR_MARKERS)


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


def _send_via_webhook(
    webhook_url: str,
    to_email: str,
    subject: str,
    body_text: str,
    html_body: Optional[str],
) -> Dict[str, Any]:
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
        if resp.status_code not in (200, 201, 202):
            return {
                "sent": False,
                "provider": "apps_script_webhook",
                "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
            }

        raw_headers = getattr(resp, "headers", None) or {}
        content_type = str(raw_headers.get("content-type", "") or "").lower()
        body_text_resp = (getattr(resp, "text", "") or "").strip()
        print(f"[EmailWebhook] status={resp.status_code} content_type={content_type!r} body={body_text_resp[:200]!r}")

        try:
            data = resp.json()
            if isinstance(data, dict):
                status_val = str(data.get("status", "")).lower()
                if (
                    data.get("ok") is False
                    or data.get("success") is False
                    or data.get("sent") is False
                    or status_val in ("error", "failed", "unauthorized", "forbidden")
                ):
                    return {
                        "sent": False,
                        "provider": "apps_script_webhook",
                        "error": str(data.get("error") or data.get("message") or data.get("status") or "Webhook rejected email request"),
                    }
                if data.get("error"):
                    return {
                        "sent": False,
                        "provider": "apps_script_webhook",
                        "error": str(data.get("error")),
                    }
                return {"sent": True, "provider": "apps_script_webhook", "error": None}
        except Exception:
            pass

        lower_body = body_text_resp.lower()
        if "text/html" in content_type or lower_body.startswith(("<!doctype", "<html")):
            return {
                "sent": False,
                "provider": "apps_script_webhook",
                "error": "Webhook returned HTML instead of JSON (check Apps Script web app permissions/deployment)",
            }
        if lower_body and not any(tok in lower_body for tok in ("ok", "sent", "success")):
            return {
                "sent": False,
                "provider": "apps_script_webhook",
                "error": f"Unexpected webhook response: {body_text_resp[:160]}",
            }
        return {"sent": True, "provider": "apps_script_webhook", "error": None}
    except Exception as exc:
        return {"sent": False, "provider": "apps_script_webhook", "error": str(exc)}


def _send_via_resend(
    resend_key: str,
    from_addr: str,
    to_email: str,
    subject: str,
    body_text: str,
    html_body: Optional[str],
) -> Dict[str, Any]:
    try:
        payload: Dict[str, Any] = {"from": from_addr, "to": [to_email], "subject": subject, "text": body_text}
        if html_body:
            payload["html"] = html_body
        resp = httpx.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {resend_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=15,
        )
        if resp.status_code in (200, 201):
            return {"sent": True, "provider": "resend", "error": None, "status_code": resp.status_code}
        return {
            "sent": False,
            "provider": "resend",
            "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
            "transient": resp.status_code in _TRANSIENT_HTTP_STATUSES,
        }
    except (httpx.TimeoutException, httpx.ConnectError) as exc:
        return {"sent": False, "provider": "resend", "error": str(exc), "transient": True}
    except Exception as exc:
        return {"sent": False, "provider": "resend", "error": str(exc)}


def _send_via_brevo(
    brevo_key: str,
    from_addr: str,
    to_email: str,
    subject: str,
    body_text: str,
    html_body: Optional[str],
) -> Dict[str, Any]:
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
            return {"sent": True, "provider": "brevo", "error": None, "status_code": resp.status_code}
        return {
            "sent": False,
            "provider": "brevo",
            "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
            "transient": resp.status_code in _TRANSIENT_HTTP_STATUSES,
        }
    except (httpx.TimeoutException, httpx.ConnectError) as exc:
        return {"sent": False, "provider": "brevo", "error": str(exc), "transient": True}
    except Exception as exc:
        return {"sent": False, "provider": "brevo", "error": str(exc)}


def _send_via_sendgrid(
    sendgrid_key: str,
    from_addr: str,
    to_email: str,
    subject: str,
    body_text: str,
    html_body: Optional[str],
) -> Dict[str, Any]:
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
            return {"sent": True, "provider": "sendgrid", "error": None, "status_code": resp.status_code}
        return {
            "sent": False,
            "provider": "sendgrid",
            "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
            "transient": resp.status_code in _TRANSIENT_HTTP_STATUSES,
        }
    except (httpx.TimeoutException, httpx.ConnectError) as exc:
        return {"sent": False, "provider": "sendgrid", "error": str(exc), "transient": True}
    except Exception as exc:
        return {"sent": False, "provider": "sendgrid", "error": str(exc)}


def _send_via_smtp(
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_pass: str,
    from_addr: str,
    to_email: str,
    subject: str,
    body_text: str,
    html_body: Optional[str],
) -> Dict[str, Any]:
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
        use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() not in ("false", "0", "no", "off")
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                if use_tls:
                    server.starttls()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        return {"sent": True, "provider": "smtp", "error": None}
    except smtplib.SMTPAuthenticationError as exc:
        return {
            "sent": False,
            "provider": "smtp",
            "error": f"SMTP authentication failed ({exc.smtp_code}): check SMTP_USER / SMTP_PASS app password",
            "transient": False,
        }
    except (TimeoutError, smtplib.SMTPServerDisconnected, smtplib.SMTPConnectError) as exc:
        return {
            "sent": False,
            "provider": "smtp",
            "error": f"{exc} (Note: many cloud hosts block SMTP ports; use RESEND_API_KEY or BREVO_API_KEY over HTTPS)",
            "transient": True,
        }
    except Exception as exc:
        return {
            "sent": False,
            "provider": "smtp",
            "error": f"{exc} (Note: many cloud hosts block SMTP ports; use RESEND_API_KEY or BREVO_API_KEY over HTTPS)",
        }


def send_transactional_email(
    to_email: Optional[str],
    subject: str,
    body_text: str,
    html_body: Optional[str] = None,
    interview_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Sends a transactional email via HTTPS API (Apps Script Webhook, Resend, Brevo, SendGrid)
    with automatic fallback across remaining configured providers and SMTP/SMTP_SSL.
    Retries transient failures with exponential backoff and logs masked outcomes.
    """
    masked_to = mask_email(to_email)
    iv_tag = f" interview_id={interview_id}" if interview_id else ""

    if not to_email or "@" not in to_email:
        logger.warning("Email skipped:%s to=%s reason=invalid_recipient", iv_tag, masked_to)
        return {"sent": False, "provider": "none", "error": "No valid recipient email provided"}

    from_addr = (
        os.getenv("EMAIL_FROM", "").strip()
        or os.getenv("SMTP_USER", "").strip()
        or "noreply@hirevision.local"
    )
    providers_map: Dict[str, Any] = {}

    webhook_url = os.getenv("MAIL_WEBHOOK_URL", "").strip()
    if webhook_url:
        providers_map["webhook"] = lambda: _send_via_webhook(webhook_url, to_email, subject, body_text, html_body)

    resend_key = os.getenv("RESEND_API_KEY", "").strip()
    if resend_key:
        providers_map["resend"] = lambda: _send_via_resend(resend_key, from_addr, to_email, subject, body_text, html_body)

    brevo_key = os.getenv("BREVO_API_KEY", "").strip()
    if brevo_key:
        providers_map["brevo"] = lambda: _send_via_brevo(brevo_key, from_addr, to_email, subject, body_text, html_body)

    sendgrid_key = os.getenv("SENDGRID_API_KEY", "").strip()
    if sendgrid_key:
        providers_map["sendgrid"] = lambda: _send_via_sendgrid(sendgrid_key, from_addr, to_email, subject, body_text, html_body)

    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    try:
        smtp_port = int(os.getenv("SMTP_PORT", "587") or 587)
    except ValueError:
        smtp_port = 587
    if smtp_host and smtp_user and smtp_pass:
        providers_map["smtp"] = lambda: _send_via_smtp(smtp_host, smtp_port, smtp_user, smtp_pass, from_addr, to_email, subject, body_text, html_body)

    raw_order = (os.getenv("EMAIL_PROVIDER") or "auto").strip().lower()
    if not raw_order or raw_order == "auto":
        order = ["webhook", "resend", "brevo", "sendgrid", "smtp"]
    else:
        aliases = {"apps_script_webhook": "webhook"}
        order = [aliases.get(p.strip(), p.strip()) for p in raw_order.split(",") if p.strip()]

    attempts = [
        ("apps_script_webhook" if name == "webhook" else name, providers_map[name])
        for name in order
        if name in providers_map
    ]

    if not attempts:
        err_msg = "Email delivery not configured (set EMAIL_PROVIDER / RESEND_API_KEY / BREVO_API_KEY / SMTP_*)"
        logger.warning("Email skipped:%s to=%s provider=none error=%s", iv_tag, masked_to, err_msg)
        return {
            "sent": False,
            "provider": "none",
            "error": err_msg,
        }

    try:
        max_retries = max(1, min(5, int(os.getenv("EMAIL_MAX_RETRIES", "3") or 3)))
    except ValueError:
        max_retries = 3

    errors = []
    last_provider = attempts[-1][0]
    for provider_name, fn in attempts:
        res: Dict[str, Any] = {"sent": False, "provider": provider_name, "error": "Unknown error"}
        for attempt_idx in range(max_retries):
            res = fn()
            if res.get("sent"):
                logger.info(
                    "Email sent:%s to=%s provider=%s attempt=%d",
                    iv_tag,
                    masked_to,
                    provider_name,
                    attempt_idx + 1,
                )
                return {"sent": True, "provider": res.get("provider", provider_name), "error": None}
            if attempt_idx + 1 < max_retries and _is_transient_result(res):
                delay = 0.5 * (2 ** attempt_idx)
                logger.warning(
                    "Email transient failure:%s to=%s provider=%s attempt=%d/%d retry_in=%.1fs error=%s",
                    iv_tag,
                    masked_to,
                    provider_name,
                    attempt_idx + 1,
                    max_retries,
                    delay,
                    res.get("error"),
                )
                time.sleep(delay)
                continue
            break

        last_provider = provider_name
        errors.append(f"{provider_name}: {res.get('error')}")

    combined_err = "; ".join(errors)
    logger.error(
        "Email delivery failed:%s to=%s provider=%s error=%s",
        iv_tag,
        masked_to,
        last_provider,
        combined_err,
    )
    return {
        "sent": False,
        "provider": last_provider,
        "error": combined_err,
    }


def send_interview_invite_email(
    to_email: Optional[str],
    subject: str,
    body_text: str,
    html_body: Optional[str] = None,
    interview_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Backwards-compatible wrapper sending interview invitations."""
    return send_transactional_email(
        to_email=to_email,
        subject=subject,
        body_text=body_text,
        html_body=html_body,
        interview_id=interview_id,
    )
