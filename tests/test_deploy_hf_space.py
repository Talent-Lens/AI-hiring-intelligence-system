from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.deploy_hf_space import is_safe_deploy_path, main, stage_deploy_folder


def test_is_safe_deploy_path_blocks_secrets_and_venvs():
    assert is_safe_deploy_path(".env") is False
    assert is_safe_deploy_path(".env.production.local") is False
    assert is_safe_deploy_path(".env.example") is True
    assert is_safe_deploy_path(".venv/lib/site-packages/a.py") is False
    assert is_safe_deploy_path("uploads/Prashant Resume.pdf") is False
    assert is_safe_deploy_path("cache/jobs.db") is False
    assert is_safe_deploy_path("Backend/main.py") is True
    assert is_safe_deploy_path("Dockerfile") is True


def test_stage_and_apply_calls_upload_folder_without_git_lfs(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "Backend").mkdir(parents=True)
    (src / "Backend" / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (src / "Dockerfile").write_text("FROM python:3.11-slim\n", encoding="utf-8")

    copied = stage_deploy_folder([Path("Backend/main.py"), Path("Dockerfile")], src, dst)
    assert copied > 0
    assert (dst / "Backend" / "main.py").is_file()
    assert (dst / "Dockerfile").is_file()


def test_deploy_cli_dry_run_and_apply_with_mock_api():
    mock_api = MagicMock()
    mock_commit = MagicMock()
    mock_commit.oid = "abc1234"
    mock_api.upload_folder.return_value = mock_commit

    with patch("scripts.deploy_hf_space.HfApi", return_value=mock_api), patch(
        "scripts.deploy_hf_space.collect_deploy_files", return_value=[Path("Dockerfile"), Path(".env.example")]
    ), patch("scripts.deploy_hf_space.ROOT_DIR", Path(".")):
        assert main(["--space", "alice/talent", "--token", "hf_" + "a" * 34]) == 0
        mock_api.upload_folder.assert_not_called()

        with patch("scripts.deploy_hf_space.stage_deploy_folder", return_value=1024):
            assert main(["--space", "alice/talent", "--token", "hf_" + "a" * 34, "--apply"]) == 0
        mock_api.upload_folder.assert_called_once()
        kwargs = mock_api.upload_folder.call_args.kwargs
        assert kwargs["repo_id"] == "alice/talent"
        assert kwargs["repo_type"] == "space"
        assert kwargs["delete_patterns"] == "*"
