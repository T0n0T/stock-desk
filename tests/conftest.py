"""Shared pytest configuration.

Isolates the test suite from the developer's local repository ``.env`` so
tests never accidentally pick up live credentials and hit external APIs.
"""

from __future__ import annotations

import os

from stock_desk.env import NO_DOTENV_ENV

# Disable automatic .env loading during pytest unless explicitly overridden by a test.
os.environ.setdefault(NO_DOTENV_ENV, "1")
