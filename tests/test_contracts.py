"""契约与插槽的回归测试。任何一条挂掉都说明结构性破坏。"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.agents.base import WorkerError, all_investors, get_investor, list_investors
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


def test_two_investors_registered():
    names = list_investors()
    assert "buffett" in names
    assert "weak_to_strong" in names


def test_duplicate_register_rejected():
    from qr.agents.base import register

    class FakeDup:
        name = "weak_to_strong"

    with pytest.raises(WorkerError):
        register(FakeDup)  # type: ignore[arg-type]


def test_empty_thesis_rejected():
    with pytest.raises(Exception):
        Decision(agent="x", ts_code="1", trade_date=dt.date.today(),
                 stance=Stance.PASS, conviction=0, thesis="   ", llm_called=True)


def test_budget_exhausted_forces_degraded():
    b = Budget(max_llm_calls=0)
    assert b.exhausted
    w = get_investor("buffett", budget=b)
    d = w.judge(_cand())
    assert d.llm_called is False
    assert d.degraded_reason is not None
    assert d.conviction == 0


def test_buffett_never_invents_kb_claims():
    """没有数据依据的观点一律不许出现（用户硬要求）。"""
    w = get_investor("buffett")
    d = w.judge(_cand({"gain_20d": 0.9}))
    assert d.kb_claims == (), "无数据支撑的知识断言不应自动生成"


def test_buffett_caps_conviction_without_fundamentals():
    from qr.agents.buffett import BuffettInvestor

    w = get_investor("buffett")
    d = w.judge(_cand({"gain_20d": 0.05}))
    assert d.conviction <= BuffettInvestor.CAP_WITHOUT_FUNDAMENTALS


def test_weak_to_strong_passes_without_broken_sequence():
    """没有 T+0/T+1 证据必须 pass，绝不能臆测断板。"""
    w = get_investor("weak_to_strong")
    d = w.judge(_cand({"dist_ma5_pct": 0.01}))
    assert d.stance is Stance.PASS
    assert d.conviction == 0


def test_weak_to_strong_penalty_scales_with_depth():
    """跌破 5 日线越深，扣分越多（用户硬要求）。"""
    w = get_investor("weak_to_strong")
    shallow = w.judge(_cand({"limit_up_t0": True, "broken_t1": True,
                             "dist_ma5_pct": -0.01}))
    deep = w.judge(_cand({"limit_up_t0": True, "broken_t1": True,
                          "dist_ma5_pct": -0.10}))
    assert deep.conviction < shallow.conviction
    assert shallow.conviction - deep.conviction >= 15


def test_all_investors_have_pool_declared():
    for w in all_investors():
        assert w.pool, f"{w.name} 未声明 pool"
