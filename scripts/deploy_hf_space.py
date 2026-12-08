"""Deploy the clean workspace snapshot to Hugging Face Spaces without legacy Git LFS history.

Uses `git ls-files -co --exclude-standard` (respecting `.gitignore`) and explicitly strips
`.env`, `.venv/`, caches, and uploads, compares Git blob SHA-1s against the remote Space
tree, and commits only added/changed/deleted files in resilient small batches.

Usage:
    # Preview file count, size, and exclusions (dry-run by default)
    python scripts/deploy_hf_space.py

    # Push snapshot delta commit(s) to the Space
    python scripts/deploy_hf_space.py --apply
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.hf_api import RepoFile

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
    """Copy `files` into `dest_root`, ensuring `.sh` scripts keep LF endings. Returns bytes."""
    total_bytes = 0
    for rel in files:
        src = src_root / rel
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".sh":
            data = src.read_bytes().replace(b"\r\n", b"\n")
            dst.write_bytes(data)
            total_bytes += len(data)
        else:
            shutil.copy2(src, dst)
            total_bytes += src.stat().st_size
    return total_bytes


def git_blob_shas(data: bytes) -> Tuple[str, str]:
    """Return (raw_sha1, lf_normalized_sha1) matching Git's `blob <len>\\0<bytes>` digest."""
    raw_sha = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    lf_data = data.replace(b"\r\n", b"\n")
    if lf_data is data or len(lf_data) == len(data):
        return raw_sha, raw_sha
    lf_sha = hashlib.sha1(f"blob {len(lf_data)}\0".encode("ascii") + lf_data).hexdigest()
    return raw_sha, lf_sha


def compute_delta_operations(
    files: List[Path],
    stage_root: Path,
    remote_blobs: Dict[str, str],
) -> List[Any]:
    """Compute minimal HF Hub CommitOperationAdd/Delete list against remote blob hashes."""
    operations: List[Any] = []
    local_paths = set()
    for rel in files:
        rel_posix = rel.as_posix()
        local_paths.add(rel_posix)
        full = stage_root / rel
        raw_sha, lf_sha = git_blob_shas(full.read_bytes())
        remote_sha = remote_blobs.get(rel_posix)
        if remote_sha not in (raw_sha, lf_sha):
            operations.append(
                CommitOperationAdd(path_in_repo=rel_posix, path_or_fileobj=str(full))
            )

    for remote_path in sorted(remote_blobs):
        if remote_path not in local_paths:
            operations.append(CommitOperationDelete(path_in_repo=remote_path))

    return operations


def chunk_operations(
    operations: List[Any],
    max_ops: int = 25,
    max_bytes: int = 800 * 1024,
) -> List[List[Any]]:
    """Split commit operations into small batches resilient on constrained uplinks."""
    if not operations:
        return []
    batches: List[List[Any]] = []
    current: List[Any] = []
    current_bytes = 0

    for op in operations:
        op_size = 0
        src = getattr(op, "path_or_fileobj", None)
        if isinstance(src, str) and os.path.isfile(src):
            op_size = os.path.getsize(src)
        if current and (len(current) >= max_ops or (current_bytes + op_size > max_bytes)):
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(op)
        current_bytes += op_size

    if current:
        batches.append(current)
    return batches


def commit_with_retries(
    api: HfApi,
    space_id: str,
    operations: List[Any],
    commit_message: str,
    retries: int = 3,
) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            return api.create_commit(
                repo_id=space_id,
                repo_type="space",
                operations=operations,
                commit_message=commit_message,
            )
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise last_exc  # type: ignore[misc]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deploy workspace snapshot to Hugging Face Space.")
    parser.add_argument("--space", default=None, help="HF Space repo ID (e.g., owner/space)")
    parser.add_argument("--token", default=None, help="HF write token (hf_...)")
    parser.add_argument("--message", default="Deploy HireVision Phase 1-7 update", help="Commit message")
    parser.add_argument("--apply", action="store_true", help="Upload changes to HF Space (default is dry-run)")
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
    remote_blobs: Dict[str, str] = {}
    for item in api.list_repo_tree(repo_id=space_id, repo_type="space", recursive=True):
        if isinstance(item, RepoFile) and getattr(item, "blob_id", None):
            remote_blobs[item.path] = item.blob_id

    with tempfile.TemporaryDirectory(prefix="hf_deploy_") as tmpdir:
        stage_dir = Path(tmpdir)
        stage_deploy_folder(files, ROOT_DIR, stage_dir)
        ops = compute_delta_operations(files, stage_dir, remote_blobs)
        if not ops:
            print("[Done] Remote Space is already up to date with local clean files.")
            return 0

        adds = sum(1 for o in ops if isinstance(o, CommitOperationAdd))
        dels = sum(1 for o in ops if isinstance(o, CommitOperationDelete))
        print(f"[APPLY] Delta operations: {adds} add/update, {dels} delete")

        batches = chunk_operations(ops)
        last_commit = None
        for idx, batch in enumerate(batches, 1):
            msg = args.message if len(batches) == 1 else f"{args.message} (part {idx}/{len(batches)})"
            last_commit = commit_with_retries(api, space_id, batch, msg)
            print(f"[APPLY] Committed batch {idx}/{len(batches)} -> {getattr(last_commit, 'oid', last_commit)}")

    print(f"[Done] Deployed to https://huggingface.co/spaces/{space_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
