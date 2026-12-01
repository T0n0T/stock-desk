"""Resolve the chat model at the host boundary."""

import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import yaml
from langchain_openai import ChatOpenAI


def _hermes_provider() -> tuple[dict, str | None]:
    """Read the Hermes provider block and default model, if configured."""
    config_path = Path.home() / ".hermes/config.yaml"
    if not config_path.exists():
        return {}, None
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    provider = (config.get("providers") or {}).get("opencode-console", {})
    model_config = config.get("model") or {}
    default = model_config.get("default") if isinstance(model_config, dict) else model_config
    return provider, default


def resolve_model(model=None):
    if model is not None:
        return model
    name = os.environ.get("STOCK_DESK_MODEL") or os.environ.get("OPENAI_MODEL")
    base_url = os.environ.get("OPENAI_BASE_URL")
    token = os.environ.get("OPENAI_API_KEY")
    headers = {}
    provider, default_name = (
        _hermes_provider() if not name or not token or not base_url else ({}, None)
    )
    if not name:
        # A generic OPENAI_* pair without an explicit model name does not
        # describe a complete endpoint. Some tools export such a pair for
        # unrelated services, so prefer the configured Hermes provider
        # wholesale instead of mixing its model name with foreign credentials.
        name = default_name
        base_url = None
        token = None
    if provider and (not token or not base_url):
        provider_base = provider.get("api")
        base_url = base_url or provider_base
        if not token:
            token = provider.get("api_key")
            if not token and (command := provider.get("key_cmd")) and name and base_url:
                try:
                    result = subprocess.run(
                        command, shell=True, capture_output=True, text=True, timeout=30, check=True
                    )
                    token = json.loads(result.stdout)["access_token"]
                except (subprocess.SubprocessError, KeyError, ValueError):
                    raise ValueError("Hermes key_cmd did not return a valid access token") from None
        if provider_base and base_url == provider_base:
            headers = dict(provider.get("extra_headers") or {})
            headers[provider.get("session_affinity_header", "x-opencode-session")] = str(uuid4())
    if not name or not token:
        raise ValueError("configure STOCK_DESK_MODEL and OPENAI_API_KEY or a Hermes provider")
    timeout_s = float(os.environ.get("STOCK_DESK_LLM_TIMEOUT", "180"))
    return ChatOpenAI(
        model=name, base_url=base_url, api_key=token, default_headers=headers, timeout=timeout_s
    )
