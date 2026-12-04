"""契约与插槽的回归测试。任何一条挂掉都说明结构性破坏。"""

from __future__ import annotations

import argparse
import datetime as dt

import pytest
from pydantic import ValidationError

from stock_desk.contracts import (
    DEFAULT_MAX_MODEL_CALLS,
    Budget,
    Candidate,
    DbEvidence,
    Decision,
    MarketContext,
    Security,
    Stance,
)
from stock_desk.router.commands import register_commands


def _cand(extra: dict | None = None) -> Candidate:
    ev = [
        DbEvidence(table="t", field="close_qfq", value=10.0, trade_date=dt.date(2026, 11, 27)),
    ]
    for k, v in (extra or {}).items():
        ev.append(DbEvidence(table="t", field=k, value=v, trade_date=dt.date(2026, 11, 27)))
    return Candidate(
        security=Security(ts_code="000001.SZ", name="测试", industry="测试行业"),
        score=0.1,
        context=MarketContext(
            trade_date=dt.date(2026, 11, 27), universe_size=5000, db_evidence=tuple(ev)
        ),
    )


def test_empty_thesis_rejected():
    with pytest.raises(ValidationError):
        Decision(
            agent="x",
            ts_code="1",
            trade_date=dt.date.today(),
            stance=Stance.PASS,
            conviction=0,
            thesis="   ",
            llm_called=True,
        )


def test_budget_exhausted_forces_degraded():
    assert Budget(max_llm_calls=0).exhausted


def test_default_model_call_budget_is_shared():
    assert Budget().max_llm_calls == DEFAULT_MAX_MODEL_CALLS == 200

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    register_commands(commands)

    args = parser.parse_args(["run-harness", "--date", "2026-11-27"])
    assert args.max_model_calls is None
    assert args.parallel_investors is True
    assert args.max_parallel_investors == 3
    assert args.delta_cache is True

    sequential = parser.parse_args(
        [
            "run-harness",
            "--date",
            "2026-11-27",
            "--no-parallel-investors",
            "--max-parallel-investors",
            "2",
            "--disable-delta-cache",
        ]
    )
    assert sequential.parallel_investors is False
    assert sequential.max_parallel_investors == 2
    assert sequential.delta_cache is False

    overridden = parser.parse_args(
        ["run-harness", "--date", "2026-11-27", "--max-model-calls", "320"]
    )
    assert overridden.max_model_calls == 320
