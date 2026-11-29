import os
import hmac
import json
import time
import base64
import hashlib
import secrets
from typing import Optional, Dict, Any

_DEFAULT_SECRET = "hirevision_dev_secret_change_in_prod_2026"


def _get_secret() -> bytes:
    return (os.getenv("AUTH_SECRET") or _DEFAULT_SECRET).encode("utf-8")


def hash_password(password: str, salt: Optional[str] = None) -> tuple:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a random 16-byte hex salt."""
    s = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s.encode("utf-8"), 120_000)
    return dk.hex(), s


def verify_password(password: str, expected_hash: str, salt: str) -> bool:
    dk_hex, _ = hash_password(password, salt=salt)
    return hmac.compare_digest(dk_hex, expected_hash)


def create_access_token(user: Dict[str, Any], ttl_seconds: int = 7 * 86400) -> str:
    """Creates a signed HMAC-SHA256 token containing user id, email, name, company, and expiry."""
    payload = {
        "uid": user["id"],
        "email": user["email"],
        "name": user["name"],
        "company": user.get("company", ""),
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_get_secret(), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Verifies token signature and expiry; returns payload dict or None."""
    if not token or "." not in token:
        return None
    try:
        raw, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(_get_secret(), raw.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def create_password_reset_challenge(email: str, code: str, ttl_seconds: int = 900) -> str:
    """Creates a short-lived signed reset challenge bound to email and SHA-256(code)."""
    code_hash = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
    payload = {
        "purpose": "pw_reset",
        "email": email.strip().lower(),
        "code_hash": code_hash,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_get_secret(), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def verify_password_reset_challenge(challenge_token: str, email: str, code: str) -> bool:
    """Verifies signed reset challenge token, expiry, email binding, and 6-digit code."""
    if not challenge_token or "." not in challenge_token or not code:
        return False
    try:
        raw, sig = challenge_token.rsplit(".", 1)
        expected_sig = hmac.new(_get_secret(), raw.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return False
        payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
        if payload.get("purpose") != "pw_reset":
            return False
        if payload.get("email") != email.strip().lower():
            return False
        if int(payload.get("exp", 0)) < int(time.time()):
            return False
        code_hash = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
        return hmac.compare_digest(code_hash, str(payload.get("code_hash") or ""))
    except Exception:
        return False
