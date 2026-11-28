"""回测层测试：组合记账正确性 + 未来函数防线。

回测最容易骗人，因此这里锁的是**账本**和**时序**，不是收益高低。
收益好不好是研究结论，记账对不对是工程正确性，两者不能混。
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from qr.backtest import portfolio as pf


def _days(n: int, start: dt.date = dt.date(2026, 1, 5)) -> list[dt.date]:
    """生成 n 个连续工作日作为交易日。"""
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def _panel(codes: list[str], days: list[dt.date], price: float = 10.0,
           step: float = 0.0) -> pl.DataFrame:
    rows = []
    for d_i, d in enumerate(days):
        p = price + step * d_i
        for c in codes:
            rows.append({
                "ts_code": c, "trade_date": d,
                "open": p, "high": p * 1.01, "low": p * 0.99,
                "close": p, "vol": 1e6, "ma5": p, "prev_close": p,
            })
    return pl.DataFrame(rows, schema={
        "ts_code": pl.Utf8, "trade_date": pl.Date,
        "open": pl.Float64, "high": pl.Float64, "low": pl.Float64,
        "close": pl.Float64, "vol": pl.Float64,
        "ma5": pl.Float64, "prev_close": pl.Float64,
    }, orient="row")


def _cand(day: dt.date, code: str, dist: float = 0.0) -> dict:
    return {"obs_day": day, "ts_code": code, "name": code, "industry": "T",
            "close": 10.0, "ma5": 10.0, "dist_ma5_pct": dist}


def _sigs(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={
        "obs_day": pl.Date, "ts_code": pl.Utf8, "name": pl.Utf8,
        "industry": pl.Utf8, "close": pl.Float64, "ma5": pl.Float64,
        "dist_ma5_pct": pl.Float64,
    }, orient="row")


# ───────────── 未来函数 ─────────────


def test_signal_day_does_not_buy_same_day():
    """信号日 T 收盘出信号，**必须 T+1 开盘才成交**。

    若 T 日就买入，等于用当天收盘价的信息在当天成交，是未来函数。
    """
    days = _days(6)
    sig = _sigs([_cand(days[0], "AAA")])
    px = _panel(["AAA"], days)
    r = pf.run_portfolio(sig, px, days, initial_cash=100_000,
                         max_positions=1, max_hold_days=2)
    assert r.trades, "应当有交易"
    assert r.trades[0].entry_day == days[1], (
        f"不应该在信号日买入，实际 {r.trades[0].entry_day}")
    assert r.trades[0].entry_price == 10.0, "应以 T+1 开盘价成交"


def test_entry_price_is_open_not_close():
    """成交价必须是开盘价。若某日 open != close，这条能抓出来。

    注意价格涨幅要控制在涨停线以内（主板 ~10%），否则会被判定为无法买入。
    """
    days = _days(6)
    rows = []
    for i, d in enumerate(days):
        rows.append({"ts_code": "AAA", "trade_date": d,
                     "open": 10.0 + 0.05 * i, "high": 12.0, "low": 9.0,
                     "close": 10.5 + 0.05 * i, "vol": 1e6, "ma5": 10.0 + 0.05 * i,
                     "prev_close": 10.0 + 0.05 * i})
    px = pl.DataFrame(rows, schema={
        "ts_code": pl.Utf8, "trade_date": pl.Date, "open": pl.Float64,
        "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
        "vol": pl.Float64, "ma5": pl.Float64, "prev_close": pl.Float64,
    }, orient="row")
    sig = _sigs([_cand(days[0], "AAA")])
    r = pf.run_portfolio(sig, px, days, initial_cash=100_000,
                         max_positions=1, max_hold_days=2)
    assert r.trades, "应当成交并平仓（trades 只记已平仓）"
    assert abs(r.trades[0].entry_price - 10.05) < 1e-9, (
        f"应以 T+1 开盘价 10.05 成交，实际 {r.trades[0].entry_price}")


# ───────────── 账本 ─────────────


def test_cash_never_negative():
    days = _days(8)
    codes = [f"S{i}" for i in range(10)]
    sig = _sigs([_cand(d, c) for d in days[:2] for c in codes])
    px = _panel(codes, days)
    r = pf.run_portfolio(sig, px, days, initial_cash=100_000,
                         max_positions=3, max_hold_days=2)
    for _, v in r.equity:
        assert v > 0, "净值不应 <= 0"


def test_max_positions_respected():
    days = _days(8)
    codes = [f"S{i}" for i in range(10)]
    sig = _sigs([_cand(days[0], c) for c in codes])
    px = _panel(codes, days)
    r = pf.run_portfolio(sig, px, days, initial_cash=1_000_000,
                         max_positions=3, max_hold_days=10)
    # 同时开仓不超过 3 只
    assert len(r.trades) <= 3
    assert r.skipped_no_cash >= 0


def test_equity_starts_near_initial():
    """第一天只持仓不交易，净值应等于本金（忽略细微费用）。"""
    days = _days(5)
    sig = _sigs([_cand(days[0], "AAA")])
    px = _panel(["AAA"], days)
    r = pf.run_portfolio(sig, px, days, initial_cash=500_000,
                         max_positions=1, max_hold_days=2)
    assert abs(r.equity[0][1] - 500_000) < 1.0


def test_hold_days_count_trading_days_not_calendar():
    """持有天数按交易日算。自然日会把周末算进去，导致提前到期。

    max_hold_days=2 表示持有 2 个交易日后卖出：
    第 1 天入场，第 2 天收盘判定到期，第 3 天开盘卖出 → hold_days 应为 3。
    """
    days = _days(10)  # 跨两个周末
    sig = _sigs([_cand(days[0], "AAA")])
    px = _panel(["AAA"], days)
    r = pf.run_portfolio(sig, px, days, initial_cash=100_000,
                         max_positions=1, max_hold_days=2,
                         stop_ma5_buffer=-99.0)
    assert r.trades
    t = r.trades[0]
    # 若按自然日计算，跨周末会被提前触发，hold_days 会小于 3
    assert t.hold_days == 3, f"应持有 3 个交易日（含入场日），实际 {t.hold_days}"
    assert t.exit_reason.startswith("持有"), "应由时间止损退出"


def test_limit_up_open_not_bought():
    """涨停开盘买不进。"""
    days = _days(6)
    rows = []
    for i, d in enumerate(days):
        if i == 1:  # 信号次日涨停开盘
            rows.append({"ts_code": "AAA", "trade_date": d,
                         "open": 11.0, "high": 11.0, "low": 11.0,
                         "close": 11.0, "vol": 1e6, "ma5": 10.0, "prev_close": 10.0})
        else:
            rows.append({"ts_code": "AAA", "trade_date": d,
                         "open": 10.0, "high": 10.1, "low": 9.9,
                         "close": 10.0, "vol": 1e6, "ma5": 10.0, "prev_close": 10.0})
    px = pl.DataFrame(rows, schema={
        "ts_code": pl.Utf8, "trade_date": pl.Date, "open": pl.Float64,
        "high": pl.Float64, "low": pl.Float64, "close": pl.Float64,
        "vol": pl.Float64, "ma5": pl.Float64, "prev_close": pl.Float64,
    }, orient="row")
    sig = _sigs([_cand(days[0], "AAA")])
    r = pf.run_portfolio(sig, px, days, initial_cash=100_000,
                         max_positions=1, max_hold_days=2)
    assert r.skipped_limit_up >= 1, "涨停开盘应被跳过"
    assert not r.trades or r.trades[0].entry_day != days[1]


def test_metrics_sane():
    days = _days(20)
    codes = ["AAA"]
    sig = _sigs([_cand(d, "AAA") for d in days[:1]])
    px = _panel(codes, days, price=10.0, step=0.1)
    r = pf.run_portfolio(sig, px, days, initial_cash=100_000,
                         max_positions=1, max_hold_days=5)
    s = r.summary()
    assert s["max_drawdown_pct"] <= 0, "回撤应为负或零"
    assert s["trades_closed"] >= 1
