"""Deploy the clean workspace snapshot to Hugging Face Spaces without legacy Git LFS history.

Uses `git ls-files -co --exclude-standard` (respecting `.gitignore`) and explicitly strips
`.env`, `.venv/`, caches, and uploads, then stages into a temporary directory and pushes
a clean snapshot commit via `HfApi.upload_folder(..., delete_patterns="*")`.

Usage:
    # Preview file count, size, and exclusions (dry-run by default)
    python scripts/deploy_hf_space.py

    # Push snapshot commit to the Space
    python scripts/deploy_hf_space.py --apply
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.sync_hf_space_env import discover_space_and_token

FORBIDDEN_TOP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "uploads",
    "cache",
    "scratch",
    "samples",
    ".pytest_cache",
    "__pycache__",
}


def is_safe_deploy_path(rel_path: str) -> bool:
    """Defense-in-depth check ensuring secrets, virtualenvs, and runtime artifacts never upload."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm:
        return False
    parts = norm.split("/")
    name = parts[-1]
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return False
    if any(part in FORBIDDEN_TOP_DIRS for part in parts):
        return False
    if name.endswith((".pyc", ".pyo", ".db", ".sqlite", ".sqlite3", ".log")):
        return False
    return True


def collect_deploy_files(root: Path = ROOT_DIR) -> List[Path]:
    """Return sorted relative Paths of non-ignored workspace files safe to deploy."""
    raw = subprocess.check_output(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=str(root),
    )
    seen = set()
    files: List[Path] = []
    for chunk in raw.split(b"\x00"):
        if not chunk:
            continue
        rel = chunk.decode("utf-8", errors="replace").replace("\\", "/")
        if rel in seen or not is_safe_deploy_path(rel):
            continue
        full = (root / rel).resolve()
        try:
            full.relative_to(root.resolve())
        except ValueError:
            continue
        if full.is_file():
            seen.add(rel)
            files.append(Path(rel))
    files.sort()
    return files


def stage_deploy_folder(files: List[Path], src_root: Path, dest_root: Path) -> int:
    """Copy `files` from `src_root` into `dest_root` preserving relative paths. Returns total bytes."""
    total_bytes = 0
    for rel in files:
        src = src_root / rel
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total_bytes += src.stat().st_size
    return total_bytes


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy workspace snapshot to Hugging Face Space.")
    parser.add_argument("--space", default=None, help="HF Space repo ID (e.g., owner/space)")
    parser.add_argument("--token", default=None, help="HF write token (hf_...)")
    parser.add_argument("--message", default="Deploy HireVision Phase 1-7 update", help="Commit message")
    parser.add_argument("--apply", action="store_true", help="Upload files to HF Space (default is dry-run)")
    args = parser.parse_args(argv)

    files = collect_deploy_files(ROOT_DIR)
    total_kb = sum((ROOT_DIR / f).stat().st_size for f in files) / 1024.0

    space_id, token = discover_space_and_token(explicit_space=args.space, explicit_token=args.token)
    if not space_id:
        print("[Error] Could not determine HF Space repo ID. Pass --space owner/name.", file=sys.stderr)
        return 1
    if not token:
        print("[Error] Could not find HF write token. Pass --token hf_... or login via huggingface-cli.", file=sys.stderr)
        return 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] Target Space: {space_id}")
    print(f"[{mode}] Files ready: {len(files)} ({total_kb:.1f} KB)")

    if not args.apply:
        print("Dry-run only. Re-run with --apply to deploy snapshot to Hugging Face Spaces.")
        return 0

    api = HfApi(token=token)
    with tempfile.TemporaryDirectory(prefix="hf_deploy_") as tmpdir:
        stage_dir = Path(tmpdir)
        stage_deploy_folder(files, ROOT_DIR, stage_dir)
        commit = api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(stage_dir),
            commit_message=args.message,
            delete_patterns="*",
        )
    print(f"[Done] Deployed to https://huggingface.co/spaces/{space_id} (commit: {getattr(commit, 'oid', commit)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
