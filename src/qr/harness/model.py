"""Resolve the chat model at the host boundary."""

import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import yaml
from langchain_openai import ChatOpenAI


def resolve_model(model=None):
    if model is not None:
        return model
    config_path = Path.home() / ".hermes/config.yaml"
    name = os.environ.get("QR_MODEL") or os.environ.get("OPENAI_MODEL")
    base_url = os.environ.get("OPENAI_BASE_URL")
    token = os.environ.get("OPENAI_API_KEY")
    headers = {}
    if not token and config_path.exists():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        provider = (config.get("providers") or {}).get("opencode-console", {})
        model_config = config.get("model") or {}
        name = name or (
            model_config.get("default") if isinstance(model_config, dict) else model_config
        )
        base_url = base_url or provider.get("api")
        token = provider.get("api_key")
        headers = dict(provider.get("extra_headers") or {})
        if (command := provider.get("key_cmd")) and not token and name and base_url:
            try:
                result = subprocess.run(
                    command, shell=True, capture_output=True, text=True, timeout=30, check=True
                )
                token = json.loads(result.stdout)["access_token"]
            except (subprocess.SubprocessError, KeyError, ValueError):
                raise ValueError("Hermes key_cmd did not return a valid access token") from None
        if provider:
            headers[provider.get("session_affinity_header", "x-opencode-session")] = str(uuid4())
    if not name or not token:
        raise ValueError("configure QR_MODEL and OPENAI_API_KEY or a Hermes provider")
    return ChatOpenAI(
        model=name, base_url=base_url, api_key=token, default_headers=headers, timeout=90
    )
