"""情绪周期测试：判据可复现 + 硬闸门生效。

情绪周期是弱转强的第一层，判错会连带后面全错，所以从数据到闸门都要锁住。
"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.agents.base import get_investor
from qr.contracts import Candidate, DbEvidence, MarketContext, Security
from qr.data import stock_cache as sc
from qr.factors import sentiment_cycle as cyc


@pytest.fixture(scope="module")
def con():
    with sc.connect() as c:
        yield c


def test_board_height_parsing():
    """tag 字段的连板高度必须正确解析。"""
    assert cyc._board_height("首板") == 1
    assert cyc._board_height("2天2板") == 2
    assert cyc._board_height("5天5板") == 5
    assert cyc._board_height("4天2板") == 2   # 取板数不是天数
    assert cyc._board_height(None) == 1
    assert cyc._board_height("") == 1


def test_assess_returns_valid_phase(con):
    day = sc.latest_trade_date(con)
    c = cyc.assess(con, day)
    assert c is not None
    assert c.phase in ("launch", "diffuse", "climax", "ebb")
    assert c.limit_up_count >= 0
    assert c.max_board >= 0


def test_ebb_not_tradable(con):
    """退潮期必须禁止交易——这是硬闸门的数据侧。"""
    days = cyc.trading_days(con, sc.latest_trade_date(con), 40)
    ebb = [d for d in days if (c := cyc.assess(con, d)) and c.phase == "ebb"]
    for d in ebb:
        assert cyc.assess(con, d).can_trade is False


def test_evidence_fields_present(con):
    """证据必须包含闸门依赖的字段，否则闸门永远拿不到 mkt_phase。"""
    c = cyc.assess(con, sc.latest_trade_date(con))
    fields = {f for f, _, _ in c.as_evidence()}
    assert "mkt_phase" in fields
    assert "mkt_limit_up_count" in fields
    assert "mkt_limit_up_ma5" in fields


def _cand_with_phase(phase: str) -> Candidate:
    ctx = MarketContext(
        trade_date=dt.date(2026, 11, 27),
        universe_size=5000,
        db_evidence=(
            DbEvidence(table="stock_limit_list_ths", field="mkt_phase",
                       value=phase, trade_date=dt.date(2026, 11, 27),
                       note="情绪周期阶段"),
            DbEvidence(table="stock_limit_list_ths", field="mkt_limit_up_count",
                       value=30, trade_date=dt.date(2026, 11, 27), note="涨停家数"),
            DbEvidence(table="stock_limit_list_ths", field="mkt_limit_up_ma5",
                       value=60.0, trade_date=dt.date(2026, 11, 27), note="5日均值"),
        ),
        filter_hits=(),
    )
    return Candidate(security=Security(ts_code="000001.SZ", name="测试"),
                     score=1.0, context=ctx)


def test_ebb_gate_blocks_before_llm():
    """退潮期必须在进 LLM 之前就被拦下。"""
    w = get_investor("weak_to_strong", llm=None)
    d = w.judge(_cand_with_phase("ebb"))
    assert d.stance.value == "pass"
    assert d.conviction == 0
    assert d.llm_called is False, "退潮期不该调用 LLM"
    assert "退潮" in d.thesis


def test_non_ebb_passes_gate():
    """非退潮期不拦，交给后续流程。"""
    w = get_investor("weak_to_strong", llm=None)
    d = w.judge(_cand_with_phase("launch"))
    # 会继续走时间轴闸门（缺 T+0/T+1 证据 → pass），但不是被周期拦的
    assert "退潮" not in d.thesis


def test_missing_phase_does_not_block():
    """周期数据缺失时不该静默拦掉所有标的。"""
    ctx = MarketContext(
        trade_date=dt.date(2026, 11, 27), universe_size=5000,
        db_evidence=(), filter_hits=(),
    )
    cand = Candidate(security=Security(ts_code="000001.SZ", name="测试"),
                     score=1.0, context=ctx)
    w = get_investor("weak_to_strong", llm=None)
    d = w.judge(cand)
    assert "退潮" not in d.thesis
