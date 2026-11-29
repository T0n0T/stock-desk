"""契约与插槽的回归测试。任何一条挂掉都说明结构性破坏。"""

from __future__ import annotations

import datetime as dt

import pytest
from pydantic import ValidationError

from qr.contracts import (
    Budget,
    Candidate,
    DbEvidence,
    Decision,
    MarketContext,
    Security,
    Stance,
)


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
