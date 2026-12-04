"""Lightweight repository-root ``.env`` loader.

Loads missing environment variables from ``<repo_root>/.env`` without
overwriting values already provided by the parent process. Designed so
unit tests remain isolated unless they explicitly opt in with a path.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

#: Environment variable that disables automatic ``.env`` loading when set to a truthy value.
NO_DOTENV_ENV = "STOCK_DESK_NO_DOTENV"
_TRUTHY = {"1", "true", "yes", "on"}


class DotEnvLoader:
    """Parse and apply ``KEY=VALUE`` entries from a ``.env`` file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else self.default_path()

    @staticmethod
    def default_path() -> Path:
        # src/stock_desk/env.py -> repo root
        return Path(__file__).resolve().parents[2] / ".env"

    @staticmethod
    def is_disabled(environ: Mapping[str, str] | None = None) -> bool:
        env = os.environ if environ is None else environ
        raw = env.get(NO_DOTENV_ENV, "").strip().lower()
        return raw in _TRUTHY

    @staticmethod
    def parse_line(line: str) -> tuple[str, str] | None:
        text = line.strip()
        if not text or text.startswith("#"):
            return None
        if text.startswith("export "):
            text = text[len("export ") :].strip()
        if "=" not in text:
            return None
        key, raw_value = text.split("=", 1)
        key = key.strip()
        if not key or any(ch.isspace() for ch in key):
            return None
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            quote = value[0]
            value = value[1:-1]
            if quote == '"':
                bs = chr(92)
                value = value.replace(bs + '"', '"').replace(bs + "n", chr(10))
        else:
            # Strip trailing inline comments introduced by whitespace + '#'
            for idx, ch in enumerate(value):
                if ch == "#" and idx > 0 and value[idx - 1].isspace():
                    value = value[:idx].rstrip()
                    break
        return key, value

    def load(
        self,
        *,
        environ: dict[str, str] | None = None,
        override: bool = False,
    ) -> tuple[str, ...]:
        """Load entries from ``self.path`` into ``environ`` (defaults to ``os.environ``).

        Returns the tuple of loaded key names (never values). Silently returns ``()``
        if disabled or if the file does not exist.
        """
        target = os.environ if environ is None else environ
        if self.is_disabled(target):
            return ()
        if not self.path.is_file():
            return ()

        loaded: list[str] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            parsed = self.parse_line(line)
            if parsed is None:
                continue
            key, value = parsed
            if not override and key in target and target[key] != "":
                continue
            target[key] = value
            loaded.append(key)
        return tuple(loaded)


def load_dotenv(
    path: Path | None = None,
    *,
    environ: dict[str, str] | None = None,
    override: bool = False,
) -> tuple[str, ...]:
    """Convenience wrapper around :class:`DotEnvLoader`."""
    return DotEnvLoader(path=path).load(environ=environ, override=override)
