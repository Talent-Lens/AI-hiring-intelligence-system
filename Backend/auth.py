import hashlib
import hmac
import os
import secrets
import time
from typing import Any, Dict, List, Optional

import jwt

from Backend.redis_client import BoundedInMemoryTTL, get_sync_redis

_DEV_ONLY_SECRET = "hirevision_dev_only_secret_do_not_use_in_production_2026"
_revoked_jti_fallback = BoundedInMemoryTTL(maxsize=4096)


def is_production_env() -> bool:
    return (os.getenv("ENV") or "development").strip().lower() in ("prod", "production")


def get_allowed_origins() -> List[str]:
    raw = (os.getenv("ALLOWED_ORIGINS") or "").strip()
    if raw:
        origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
        if is_production_env() and ("*" in origins):
            raise RuntimeError("ALLOWED_ORIGINS cannot contain '*' in production mode.")
        return origins
    if is_production_env():
        raise RuntimeError("ALLOWED_ORIGINS must be configured explicitly in production mode.")
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:7860",
        "http://127.0.0.1:7860",
    ]


def get_auth_secret(strict: bool = False) -> str:
    secret = (os.getenv("AUTH_SECRET") or "").strip()
    is_weak = (not secret) or (secret == _DEV_ONLY_SECRET) or ("replace-with" in secret.lower())
    if is_weak:
        if strict or is_production_env():
            raise RuntimeError(
                "AUTH_SECRET must be set to a strong non-default value in production mode."
            )
        return _DEV_ONLY_SECRET
    if len(secret) < 16 and (strict or is_production_env()):
        raise RuntimeError("AUTH_SECRET must be at least 16 characters in production mode.")
    return secret


def validate_production_security() -> None:
    """Fail fast on startup in production if critical security settings are missing."""
    if is_production_env():
        get_auth_secret(strict=True)
        get_allowed_origins()


def hash_password(password: str, salt: Optional[str] = None) -> tuple:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a random 16-byte hex salt."""
    s = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s.encode("utf-8"), 120_000)
    return dk.hex(), s


def verify_password(password: str, expected_hash: str, salt: str) -> bool:
    dk_hex, _ = hash_password(password, salt=salt)
    return hmac.compare_digest(dk_hex, expected_hash)


def _access_ttl_seconds() -> int:
    minutes = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
    return max(60, minutes * 60)


def _refresh_ttl_seconds() -> int:
    days = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))
    return max(300, days * 86400)


def create_access_token(user: Dict[str, Any], ttl_seconds: Optional[int] = None) -> str:
    """Creates a signed PyJWT HS256 access token."""
    now = int(time.time())
    ttl = int(ttl_seconds) if ttl_seconds is not None else _access_ttl_seconds()
    payload = {
        "sub": user["id"],
        "uid": user["id"],
        "email": user["email"],
        "name": user["name"],
        "company": user.get("company", ""),
        "type": "access",
        "jti": secrets.token_hex(16),
        "iat": now,
        "exp": now + ttl,
    }
    return jwt.encode(payload, get_auth_secret(), algorithm="HS256")


def create_refresh_token(user: Dict[str, Any], ttl_seconds: Optional[int] = None) -> str:
    """Creates a signed PyJWT HS256 refresh token."""
    now = int(time.time())
    ttl = int(ttl_seconds) if ttl_seconds is not None else _refresh_ttl_seconds()
    payload = {
        "sub": user["id"],
        "uid": user["id"],
        "email": user["email"],
        "name": user["name"],
        "company": user.get("company", ""),
        "type": "refresh",
        "jti": secrets.token_hex(16),
        "iat": now,
        "exp": now + ttl,
    }
    return jwt.encode(payload, get_auth_secret(), algorithm="HS256")


def is_token_revoked(jti: Optional[str]) -> bool:
    if not jti:
        return False
    client = get_sync_redis()
    if client is not None:
        try:
            if client.get(f"revoked_jti:{jti}") is not None:
                return True
        except Exception:
            pass
    return bool(_revoked_jti_fallback.get(jti))


def revoke_token(token: str) -> bool:
    """Revokes an access or refresh JWT by storing its jti until expiry."""
    if not token:
        return False
    try:
        payload = jwt.decode(
            token,
            get_auth_secret(),
            algorithms=["HS256"],
            options={"verify_exp": False},
        )
    except Exception:
        return False
    jti = payload.get("jti")
    if not jti:
        return False
    exp = int(payload.get("exp") or (time.time() + 3600))
    ttl = max(60, exp - int(time.time()))
    client = get_sync_redis()
    if client is not None:
        try:
            client.set(f"revoked_jti:{jti}", "1", ex=ttl)
        except Exception:
            pass
    _revoked_jti_fallback.set(jti, "1", ttl_seconds=ttl)
    return True


def _decode_jwt(token: str, expected_type: str) -> Optional[Dict[str, Any]]:
    if not token or not isinstance(token, str):
        return None
    try:
        payload = jwt.decode(token.strip(), get_auth_secret(), algorithms=["HS256"])
        if payload.get("type") != expected_type:
            return None
        if is_token_revoked(payload.get("jti")):
            return None
        return payload
    except Exception:
        return None


def verify_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Verifies PyJWT HS256 access token signature, expiry, type, and revocation."""
    return _decode_jwt(token, "access")


def verify_refresh_token(token: str) -> Optional[Dict[str, Any]]:
    """Verifies PyJWT HS256 refresh token signature, expiry, type, and revocation."""
    return _decode_jwt(token, "refresh")


def create_password_reset_challenge(email: str, code: str, ttl_seconds: int = 900) -> str:
    """Creates a short-lived signed JWT reset challenge bound to email and SHA-256(code)."""
    now = int(time.time())
    code_hash = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
    payload = {
        "purpose": "pw_reset",
        "type": "pw_reset",
        "email": email.strip().lower(),
        "code_hash": code_hash,
        "jti": secrets.token_hex(12),
        "iat": now,
        "exp": now + int(ttl_seconds),
    }
    return jwt.encode(payload, get_auth_secret(), algorithm="HS256")


def verify_password_reset_challenge(challenge_token: str, email: str, code: str) -> bool:
    """Verifies signed reset challenge JWT, expiry, email binding, and 6-digit code."""
    if not challenge_token or not code:
        return False
    try:
        payload = jwt.decode(challenge_token.strip(), get_auth_secret(), algorithms=["HS256"])
        if payload.get("purpose") != "pw_reset" or payload.get("type") != "pw_reset":
            return False
        if payload.get("email") != email.strip().lower():
            return False
        code_hash = hashlib.sha256(code.strip().encode("utf-8")).hexdigest()
        return hmac.compare_digest(code_hash, str(payload.get("code_hash") or ""))
    except Exception:
        return False


def generate_interview_token() -> str:
    """Generates a cryptographically strong 256-bit URL-safe candidate interview token."""
    return secrets.token_urlsafe(32)
