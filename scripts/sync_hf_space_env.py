"""Sync local .env settings to Hugging Face Space Secrets & Variables.

Usage:
    # Preview what would be synced (default dry-run, never prints secret values)
    python scripts/sync_hf_space_env.py

    # Push secrets and variables to the Space
    python scripts/sync_hf_space_env.py --apply
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import dotenv_values
from huggingface_hub import HfApi, get_token

ROOT_DIR = Path(__file__).resolve().parent.parent

# Explicit classification between HF Space Secrets (encrypted) and Variables (plain)
SECRET_KEYS = {
    "AUTH_SECRET",
    "DATABASE_URL",
    "REDIS_URL",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "HF_TOKEN",
    "S3_ACCESS_KEY",
    "S3_SECRET_KEY",
    "SMTP_USER",
    "SMTP_PASS",
    "RESEND_API_KEY",
    "BREVO_API_KEY",
    "MAIL_WEBHOOK_URL",
    "MAIL_WEBHOOK_SECRET",
}

VARIABLE_KEYS = {
    "ENV",
    "ACCESS_TOKEN_EXPIRE_MINUTES",
    "REFRESH_TOKEN_EXPIRE_DAYS",
    "ALLOWED_ORIGINS",
    "RUN_MIGRATIONS",
    "EMBEDDED_WORKER",
    "PORT",
    "S3_ENDPOINT_URL",
    "S3_PUBLIC_ENDPOINT_URL",
    "S3_REGION",
    "S3_BUCKET",
    "S3_USE_SSL",
    "REQUIRE_OBJECT_STORAGE",
    "MAX_RESUME_UPLOAD_BYTES",
    "MAX_VIDEO_UPLOAD_BYTES",
    "USE_LLM_LAYER",
    "ENABLE_DECISION_LAYER",
    "LLM_CONCURRENCY",
    "STT_BACKEND",
    "FASTER_WHISPER_MODEL",
    "SMTP_HOST",
    "SMTP_PORT",
    "EMAIL_FROM",
    "EMAIL_PROVIDER",
}

_LOCAL_HOST_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0)(:\d+)?$", re.I)


def parse_hf_remote_url(remote_url: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract (space_repo_id, embedded_token) from a huggingface.co/spaces/... git remote."""
    raw = (remote_url or "").strip()
    if not raw:
        return None, None

    parsed = urlparse(raw)
    token = None
    if parsed.password and parsed.password.startswith("hf_"):
        token = parsed.password
    elif parsed.username and parsed.username.startswith("hf_"):
        token = parsed.username

    repo_id = None
    if "huggingface.co" in (parsed.netloc or "").lower():
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) >= 3 and parts[0] == "spaces":
            owner, space = parts[1], parts[2]
            if space.endswith(".git"):
                space = space[:-4]
            repo_id = f"{owner}/{space}"

    return repo_id, token


def discover_space_and_token(
    explicit_space: Optional[str] = None,
    explicit_token: Optional[str] = None,
    env_values: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve Space repo ID and HF token from CLI args, .env, git remote `hfspace`, or HF cache."""
    remote_repo = None
    remote_token = None
    try:
        out = subprocess.check_output(
            ["git", "remote", "get-url", "hfspace"],
            cwd=str(ROOT_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        remote_repo, remote_token = parse_hf_remote_url(out)
    except Exception:
        pass

    repo_id = (explicit_space or "").strip() or remote_repo
    env_tok = ((env_values or {}).get("HF_TOKEN") or "").strip()
    valid_env_tok = env_tok if (env_tok.startswith("hf_") and len(env_tok) >= 20) else None
    cached_tok = (get_token() or "").strip() or None

    token = (explicit_token or "").strip() or valid_env_tok or remote_token or cached_tok
    return repo_id, token


def is_secret_key(key: str) -> bool:
    if key in SECRET_KEYS:
        return True
    if key in VARIABLE_KEYS:
        return False
    upper = key.upper()
    return any(marker in upper for marker in ("SECRET", "KEY", "PASS", "TOKEN", "URL"))


def build_hf_allowed_origins(
    raw_origins: str,
    space_domains: List[str],
    keep_local_origins: bool = False,
) -> str:
    """Build production ALLOWED_ORIGINS combining live Space domains and any non-local origins."""
    origins: List[str] = []
    for dom in space_domains:
        d = dom.strip()
        if d:
            url = d if d.startswith(("http://", "https://")) else f"https://{d}"
            if url not in origins:
                origins.append(url)

    for item in (raw_origins or "").split(","):
        o = item.strip().rstrip("/")
        if not o or o == "*":
            continue
        if not keep_local_origins and _LOCAL_HOST_RE.match(o):
            continue
        if o not in origins:
            origins.append(o)

    return ",".join(origins)


def prepare_sync_payload(
    env_values: Dict[str, str],
    space_domains: List[str],
    exact_env: bool = False,
    keep_local_origins: bool = False,
) -> Tuple[Dict[str, str], Dict[str, str], List[str]]:
    """
    Partition env values into (secrets, variables, warnings) tailored for Hugging Face Spaces.
    Empty values and clearly invalid HF_TOKEN placeholders are skipped with warnings.
    """
    secrets: Dict[str, str] = {}
    variables: Dict[str, str] = {}
    warnings: List[str] = []

    merged = dict(env_values)
    if not exact_env:
        merged["ENV"] = "production"
        merged["EMBEDDED_WORKER"] = "true"
        merged.setdefault("PORT", "7860")
        merged.setdefault("RUN_MIGRATIONS", "true")
        computed_origins = build_hf_allowed_origins(
            merged.get("ALLOWED_ORIGINS", ""),
            space_domains=space_domains,
            keep_local_origins=keep_local_origins,
        )
        if computed_origins:
            merged["ALLOWED_ORIGINS"] = computed_origins

    for key, raw_val in merged.items():
        val = (raw_val or "").strip()
        if not val:
            continue
        if key == "HF_TOKEN" and (not val.startswith("hf_") or len(val) < 20):
            warnings.append("Skipped HF_TOKEN: value does not look like a full 'hf_...' access token.")
            continue
        if is_secret_key(key):
            secrets[key] = val
        else:
            variables[key] = val

    # Pre-flight safety checks
    db_url = secrets.get("DATABASE_URL", "")
    if not db_url:
        warnings.append("DATABASE_URL is missing; Space will fall back to ephemeral local SQLite.")
    elif re.search(r"@db\.[^.]+\.supabase\.co:", db_url):
        warnings.append(
            "DATABASE_URL points to db.*.supabase.co (IPv6-only); switch to Supabase Session Pooler for HF Spaces."
        )

    redis_url = secrets.get("REDIS_URL", "")
    if not redis_url:
        warnings.append("REDIS_URL is missing; ARQ distributed queue and Redis cache will be disabled.")
    elif not redis_url.startswith(("redis://", "rediss://", "unix://")):
        warnings.append("REDIS_URL does not start with redis:// or rediss:// (check for pasted CLI flags).")

    if not secrets.get("AUTH_SECRET") or len(secrets.get("AUTH_SECRET", "")) < 16:
        warnings.append("AUTH_SECRET is missing or shorter than 16 chars (required in ENV=production).")

    if not all(secrets.get(k) or variables.get(k) for k in ("S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY")):
        warnings.append(
            "S3_* object storage keys are not set; uploads will use ephemeral container storage unless R2/B2/Supabase S3 is added."
        )

    has_https_mail = any(
        secrets.get(k)
        for k in ("RESEND_API_KEY", "BREVO_API_KEY", "SENDGRID_API_KEY", "MAIL_WEBHOOK_URL")
    )
    has_smtp = bool(variables.get("SMTP_HOST") and secrets.get("SMTP_USER") and secrets.get("SMTP_PASS"))
    if not has_https_mail:
        if has_smtp:
            warnings.append(
                "Only SMTP_* email settings are configured; Hugging Face Spaces blocks outbound SMTP ports (587/465). "
                "Add RESEND_API_KEY, BREVO_API_KEY, SENDGRID_API_KEY, or MAIL_WEBHOOK_URL so invite emails deliver in production."
            )
        else:
            warnings.append(
                "No email provider is configured (RESEND_API_KEY / BREVO_API_KEY / SENDGRID_API_KEY / MAIL_WEBHOOK_URL); "
                "interview invite emails will not be sent."
            )

    return secrets, variables, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync .env settings to a Hugging Face Space.")
    parser.add_argument("--env-file", default=str(ROOT_DIR / ".env"), help="Path to .env file")
    parser.add_argument("--space", default=None, help="HF Space repo ID (e.g., owner/space)")
    parser.add_argument("--token", default=None, help="HF write token (hf_...)")
    parser.add_argument("--apply", action="store_true", help="Push changes to HF Space (default is dry-run)")
    parser.add_argument("--exact-env", action="store_true", help="Do not auto-set HF production defaults/origins")
    parser.add_argument("--keep-local-origins", action="store_true", help="Keep localhost entries in ALLOWED_ORIGINS")
    args = parser.parse_args()

    env_path = Path(args.env_file)
    if not env_path.exists():
        print(f"[Error] Env file not found: {env_path}", file=sys.stderr)
        return 1

    raw_map = dotenv_values(env_path)
    env_values = {str(k): ("" if v is None else str(v)) for k, v in raw_map.items() if k}

    space_id, token = discover_space_and_token(
        explicit_space=args.space,
        explicit_token=args.token,
        env_values=env_values,
    )
    if not space_id:
        print("[Error] Could not determine HF Space repo ID. Pass --space owner/name.", file=sys.stderr)
        return 1
    if not token:
        print("[Error] Could not find an HF write token. Pass --token hf_... or login via huggingface-cli.", file=sys.stderr)
        return 1

    api = HfApi(token=token)
    me = api.whoami()
    space_info = api.space_info(space_id)
    domains: List[str] = []
    rt_raw = getattr(getattr(space_info, "runtime", None), "raw", None) or {}
    for d in rt_raw.get("domains", []) or []:
        if isinstance(d, dict) and d.get("domain"):
            domains.append(str(d["domain"]))
    if not domains and "/" in space_id:
        owner, name = space_id.split("/", 1)
        domains.append(f"{owner.lower()}-{name.lower()}.hf.space")

    secrets, variables, warnings = prepare_sync_payload(
        env_values=env_values,
        space_domains=domains,
        exact_env=args.exact_env,
        keep_local_origins=args.keep_local_origins,
    )

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] Target Space: {space_id} (authenticated as {me.get('name')})")
    print(f"\nVariables ({len(variables)}):")
    for k in sorted(variables):
        print(f"  {k} = {variables[k]}")

    print(f"\nSecrets ({len(secrets)}):")
    for k in sorted(secrets):
        print(f"  {k} = <hidden len={len(secrets[k])}>")

    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  - {w}")

    if not args.apply:
        print("\nDry-run only. Re-run with --apply to push these Secrets and Variables to Hugging Face Spaces.")
        return 0

    for k, v in sorted(variables.items()):
        api.add_space_variable(repo_id=space_id, key=k, value=v)
    for k, v in sorted(secrets.items()):
        api.add_space_secret(repo_id=space_id, key=k, value=v)

    print(f"\n[Done] Synced {len(variables)} variables and {len(secrets)} secrets to https://huggingface.co/spaces/{space_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
