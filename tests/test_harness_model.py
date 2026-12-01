import os
import textwrap

import pytest

from stock_desk.harness.model import resolve_model


def _write_hermes(home, *, key_cmd: str) -> None:
    folder = home / ".hermes"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(
        textwrap.dedent(
            f"""
            model:
              default: test/hermes-model
            providers:
              opencode-console:
                api: https://hermes.example/v1
                key_cmd: {key_cmd}
                extra_headers:
                  x-opencode-plugin: test-plugin
                session_affinity_header: x-opencode-session
            """
        ).strip(),
        encoding="utf-8",
    )


def _clear_model_env(monkeypatch) -> None:
    for key in ("STOCK_DESK_MODEL", "OPENAI_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)


def _token_script(tmp_path, payload: str) -> str:
    script = tmp_path / "key.sh"
    script.write_text(f"#!/bin/sh\ncat <<'EOF'\n{payload}\nEOF\n", encoding="utf-8")
    os.chmod(script, 0o755)
    return f"/bin/sh {script}"


def test_stray_openai_env_falls_back_to_hermes_provider(tmp_path, monkeypatch):
    _write_hermes(tmp_path, key_cmd=_token_script(tmp_path, '{"access_token":"hermes-token"}'))
    monkeypatch.setenv("HOME", str(tmp_path))
    _clear_model_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "stray-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.example/v1")

    model = resolve_model()

    assert model.model_name == "test/hermes-model"
    assert model.openai_api_base == "https://hermes.example/v1"
    assert model.openai_api_key.get_secret_value() == "hermes-token"
    assert model.default_headers["x-opencode-plugin"] == "test-plugin"
    assert model.default_headers["x-opencode-session"]


def test_explicit_env_model_uses_env_endpoint_without_provider_headers(tmp_path, monkeypatch):
    _write_hermes(tmp_path, key_cmd=_token_script(tmp_path, '{"access_token":"hermes-token"}'))
    monkeypatch.setenv("HOME", str(tmp_path))
    _clear_model_env(monkeypatch)
    monkeypatch.setenv("STOCK_DESK_MODEL", "env-model")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")

    model = resolve_model()

    assert model.model_name == "env-model"
    assert model.openai_api_base == "https://env.example/v1"
    assert model.openai_api_key.get_secret_value() == "env-key"
    assert model.default_headers == {}


def test_explicit_env_model_without_key_uses_hermes_credentials(tmp_path, monkeypatch):
    _write_hermes(tmp_path, key_cmd=_token_script(tmp_path, '{"access_token":"hermes-token"}'))
    monkeypatch.setenv("HOME", str(tmp_path))
    _clear_model_env(monkeypatch)
    monkeypatch.setenv("STOCK_DESK_MODEL", "test/hermes-model")

    model = resolve_model()

    assert model.model_name == "test/hermes-model"
    assert model.openai_api_base == "https://hermes.example/v1"
    assert model.openai_api_key.get_secret_value() == "hermes-token"


def test_invalid_key_cmd_is_reported(tmp_path, monkeypatch):
    _write_hermes(tmp_path, key_cmd=_token_script(tmp_path, "not-json"))
    monkeypatch.setenv("HOME", str(tmp_path))
    _clear_model_env(monkeypatch)

    with pytest.raises(ValueError, match="key_cmd"):
        resolve_model()


def test_missing_configuration_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _clear_model_env(monkeypatch)

    with pytest.raises(ValueError, match="configure"):
        resolve_model()


def test_complete_env_endpoint_does_not_require_hermes_config(tmp_path, monkeypatch):
    folder = tmp_path / ".hermes"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text("model: [broken", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    _clear_model_env(monkeypatch)
    monkeypatch.setenv("STOCK_DESK_MODEL", "env-model")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")

    model = resolve_model()

    assert model.model_name == "env-model"
    assert model.openai_api_base == "https://env.example/v1"
