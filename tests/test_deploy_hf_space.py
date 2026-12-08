from pathlib import Path
from unittest.mock import MagicMock, patch

from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from huggingface_hub.hf_api import RepoFile

from scripts.deploy_hf_space import (
    chunk_operations,
    compute_delta_operations,
    git_blob_shas,
    is_safe_deploy_path,
    main,
    stage_deploy_folder,
)


def test_is_safe_deploy_path_blocks_secrets_and_venvs():
    assert is_safe_deploy_path(".env") is False
    assert is_safe_deploy_path(".env.production.local") is False
    assert is_safe_deploy_path(".env.example") is True
    assert is_safe_deploy_path(".venv/lib/site-packages/a.py") is False
    assert is_safe_deploy_path("uploads/Prashant Resume.pdf") is False
    assert is_safe_deploy_path("cache/jobs.db") is False
    assert is_safe_deploy_path("Backend/main.py") is True
    assert is_safe_deploy_path("Dockerfile") is True


def test_stage_normalizes_shell_scripts_to_lf(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "Backend").mkdir(parents=True)
    (src / "Backend" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (src / "entrypoint.sh").write_bytes(b"#!/usr/bin/env sh\r\necho hi\r\n")

    copied = stage_deploy_folder([Path("Backend/main.py"), Path("entrypoint.sh")], src, dst)
    assert copied > 0
    assert (dst / "Backend" / "main.py").is_file()
    assert b"\r\n" not in (dst / "entrypoint.sh").read_bytes()


def test_delta_operations_and_batching(tmp_path):
    (tmp_path / "README.md").write_bytes(b"new readme\r\n")
    (tmp_path / "unchanged.txt").write_bytes(b"same\n")
    _, same_lf = git_blob_shas(b"same\n")

    ops = compute_delta_operations(
        [Path("README.md"), Path("unchanged.txt")],
        tmp_path,
        remote_blobs={"README.md": "0" * 40, "unchanged.txt": same_lf, "old_dead.py": "1" * 40},
    )
    adds = [o for o in ops if isinstance(o, CommitOperationAdd)]
    dels = [o for o in ops if isinstance(o, CommitOperationDelete)]
    assert [a.path_in_repo for a in adds] == ["README.md"]
    assert [d.path_in_repo for d in dels] == ["old_dead.py"]

    batches = chunk_operations(ops, max_ops=1)
    assert len(batches) == 2


def test_deploy_cli_dry_run_and_apply_delta_commit(tmp_path):
    (tmp_path / "Dockerfile").write_text("FROM python:3.11-slim\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("ENV=development\n", encoding="utf-8")
    _, env_sha = git_blob_shas(b"ENV=development\n")

    mock_api = MagicMock()
    mock_api.list_repo_tree.return_value = [
        RepoFile(path=".env.example", size=16, oid=env_sha),
        RepoFile(path="nlp_main.py", size=100, oid="f" * 40),
    ]
    mock_commit = MagicMock()
    mock_commit.oid = "abc1234"
    mock_api.create_commit.return_value = mock_commit

    with patch("scripts.deploy_hf_space.HfApi", return_value=mock_api), patch(
        "scripts.deploy_hf_space.collect_deploy_files",
        return_value=[Path(".env.example"), Path("Dockerfile")],
    ), patch("scripts.deploy_hf_space.ROOT_DIR", tmp_path):
        assert main(["--space", "alice/talent", "--token", "hf_" + "a" * 34]) == 0
        mock_api.create_commit.assert_not_called()

        assert main(["--space", "alice/talent", "--token", "hf_" + "a" * 34, "--apply"]) == 0
        mock_api.create_commit.assert_called_once()
        kwargs = mock_api.create_commit.call_args.kwargs
        assert kwargs["repo_id"] == "alice/talent"
        assert kwargs["repo_type"] == "space"
        paths = [
            getattr(op, "path_in_repo", None) for op in kwargs["operations"]
        ]
        assert paths == ["Dockerfile", "nlp_main.py"]
