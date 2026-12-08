from unittest.mock import MagicMock, patch

from scripts.sync_hf_space_env import (
    build_hf_allowed_origins,
    is_secret_key,
    main,
    parse_hf_remote_url,
    prepare_sync_payload,
)


def test_parse_hf_remote_url_extracts_repo_and_token():
    repo_id, tok = parse_hf_remote_url(
        "https://alice:hf_1234567890abcdefghij@huggingface.co/spaces/alice/my-space.git"
    )
    assert repo_id == "alice/my-space"
    assert tok == "hf_1234567890abcdefghij"

    repo2, tok2 = parse_hf_remote_url("https://huggingface.co/spaces/bob/hirevision")
    assert repo2 == "bob/hirevision"
    assert tok2 is None


def test_build_hf_allowed_origins_replaces_localhost_with_space_domain():
    res = build_hf_allowed_origins(
        "http://localhost:7860, http://127.0.0.1:7860, *, https://app.example.com/",
        space_domains=["alice-my-space.hf.space"],
    )
    assert res == "https://alice-my-space.hf.space,https://app.example.com"


def test_prepare_sync_payload_splits_secrets_variables_and_warns():
    env = {
        "ENV": "development",
        "EMBEDDED_WORKER": "false",
        "ALLOWED_ORIGINS": "http://localhost:7860",
        "AUTH_SECRET": "a" * 32,
        "DATABASE_URL": "postgresql://postgres.ref:pw@aws-0-ap-northeast-1.pooler.supabase.com:5432/postgres",
        "REDIS_URL": "rediss://default:pw@example.upstash.io:6379",
        "GEMINI_API_KEY": "secret-gemini",
        "S3_ENDPOINT_URL": "https://ref.storage.supabase.co/storage/v1/s3",
        "S3_BUCKET": "hirevision-uploads",
        "S3_ACCESS_KEY": "acc123",
        "S3_SECRET_KEY": "sec456",
        "HF_TOKEN": "short_bad",
    }
    secrets, variables, warnings = prepare_sync_payload(env, space_domains=["alice-my-space.hf.space"])

    assert variables["ENV"] == "production"
    assert variables["EMBEDDED_WORKER"] == "true"
    assert variables["ALLOWED_ORIGINS"] == "https://alice-my-space.hf.space"
    assert variables["S3_ENDPOINT_URL"] == "https://ref.storage.supabase.co/storage/v1/s3"
    assert variables["S3_BUCKET"] == "hirevision-uploads"

    assert set(secrets.keys()) == {
        "AUTH_SECRET",
        "DATABASE_URL",
        "REDIS_URL",
        "GEMINI_API_KEY",
        "S3_ACCESS_KEY",
        "S3_SECRET_KEY",
    }
    assert "HF_TOKEN" not in secrets
    assert any("HF_TOKEN" in w for w in warnings)
    assert is_secret_key("CUSTOM_API_TOKEN") is True
    assert is_secret_key("FASTER_WHISPER_MODEL") is False


def test_cli_dry_run_and_apply_with_mock_hf_api(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "AUTH_SECRET=super-secret-value-at-least-32-chars\n"
        "DATABASE_URL=postgresql://u:p@aws-0-us-east-1.pooler.supabase.com:5432/postgres\n"
        "REDIS_URL=rediss://default:tok@upstash.io:6379\n"
        "USE_LLM_LAYER=true\n",
        encoding="utf-8",
    )

    mock_api = MagicMock()
    mock_api.whoami.return_value = {"name": "alice"}
    mock_space = MagicMock()
    mock_space.runtime.raw = {"domains": [{"domain": "alice-talent.hf.space"}]}
    mock_api.space_info.return_value = mock_space

    with patch("scripts.sync_hf_space_env.HfApi", return_value=mock_api):
        monkeypatch.setattr(
            "sys.argv",
            [
                "sync_hf_space_env.py",
                "--env-file",
                str(env_file),
                "--space",
                "alice/talent",
                "--token",
                "hf_" + "x" * 34,
            ],
        )
        assert main() == 0
        mock_api.add_space_secret.assert_not_called()
        mock_api.add_space_variable.assert_not_called()
        out_dry = capsys.readouterr().out
        assert "super-secret-value" not in out_dry
        assert "<hidden len=" in out_dry

        monkeypatch.setattr(
            "sys.argv",
            [
                "sync_hf_space_env.py",
                "--env-file",
                str(env_file),
                "--space",
                "alice/talent",
                "--token",
                "hf_" + "x" * 34,
                "--apply",
            ],
        )
        assert main() == 0
        mock_api.add_space_variable.assert_any_call(
            repo_id="alice/talent", key="ALLOWED_ORIGINS", value="https://alice-talent.hf.space"
        )
        mock_api.add_space_secret.assert_any_call(
            repo_id="alice/talent",
            key="AUTH_SECRET",
            value="super-secret-value-at-least-32-chars",
        )
