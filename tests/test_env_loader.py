"""Tests for repository-root .env loading and test isolation."""

from __future__ import annotations

import os
from pathlib import Path

from stock_desk import cli
from stock_desk.env import NO_DOTENV_ENV, DotEnvLoader, load_dotenv


def test_load_dotenv_sets_missing_without_overriding(tmp_path: Path):
    env_file = tmp_path / ".env"
    lines = [
        "# comment line",
        "TUSHARE_TOKEN=from_dotenv_token",
        'DEEPSEEK_API_KEY="quoted_value"',
        "export BOCHA_API_KEY='single_quoted'",
        "INLINE_VAR=abc # trailing comment",
        "EMPTY_OVERWRITE=filled_from_dotenv",
        "INVALID LINE WITHOUT EQUALS",
    ]
    env_file.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    target = {
        "TUSHARE_TOKEN": "explicit_parent_token",
        "EMPTY_OVERWRITE": "",
    }

    loaded = load_dotenv(env_file, environ=target)

    assert target["TUSHARE_TOKEN"] == "explicit_parent_token"
    assert target["DEEPSEEK_API_KEY"] == "quoted_value"
    assert target["BOCHA_API_KEY"] == "single_quoted"
    assert target["INLINE_VAR"] == "abc"
    assert target["EMPTY_OVERWRITE"] == "filled_from_dotenv"
    assert set(loaded) == {
        "DEEPSEEK_API_KEY",
        "BOCHA_API_KEY",
        "INLINE_VAR",
        "EMPTY_OVERWRITE",
    }


def test_load_dotenv_missing_file_is_silent(tmp_path: Path):
    target: dict[str, str] = {}
    loaded = load_dotenv(tmp_path / "does_not_exist.env", environ=target)
    assert loaded == ()
    assert target == {}


def test_load_dotenv_respects_disable_switch(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("TUSHARE_TOKEN=secret_should_not_load" + chr(10), encoding="utf-8")
    target = {NO_DOTENV_ENV: "1"}

    loaded = load_dotenv(env_file, environ=target)

    assert loaded == ()
    assert "TUSHARE_TOKEN" not in target


def test_pytest_suite_disables_default_dotenv_by_default():
    assert DotEnvLoader.is_disabled(os.environ) is True


def test_cli_main_calls_load_dotenv(monkeypatch, capsys):
    called: list[bool] = []
    monkeypatch.setattr("stock_desk.env.load_dotenv", lambda: called.append(True) or ())

    rc = cli.main(["investors"])

    assert rc == 0
    assert called == [True]
    out = capsys.readouterr().out
    assert "buffett" in out
