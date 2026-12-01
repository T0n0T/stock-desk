"""数据层测试：真实库只读查询，外加关键防未来函数断言。"""

from __future__ import annotations

import datetime as dt

import pytest

from stock_desk.research import stock_cache as sc


@pytest.fixture(scope="module")
def con():
    with sc.connect() as c:
        yield c


def test_db_readable(con):
    n = con.execute("SELECT count(*) FROM stock_stk_factor_pro").fetchone()[0]
    assert n > 1_000_000


def test_latest_trade_date_has_data(con):
    """最容易踩的坑：日历表排到未来，必须取"有行情"的日期。"""
    day = sc.latest_trade_date(con)
    assert sc.data_is_ready(con, day), f"{day} 无行情，说明取了日历而非实际数据"


def test_as_of_weekend_falls_back(con):
    """周末查 as_of 必须退回上一个有数据的交易日。"""
    day = sc.latest_trade_date(con, dt.date(2026, 11, 28))  # 周六
    assert day <= dt.date(2026, 11, 28)
    assert sc.data_is_ready(con, day)


def test_prev_trade_date_strictly_before(con):
    last = sc.latest_trade_date(con)
    p1 = sc.prev_trade_date(con, last, 1)
    p2 = sc.prev_trade_date(con, last, 2)
    assert p1 < last and p2 < p1


def test_universe_has_industry(con):
    u = sc.tradable_universe(con, sc.latest_trade_date(con))
    assert u.height > 3000
    assert u["industry"].n_unique() > 20


def test_momentum_screen_respects_threshold(con):
    day = sc.latest_trade_date(con)
    r = sc.momentum_screen(con, day, lookback=20, min_gain=0.15, top_n=20)
    if r.height:
        assert (r["gain"] > 0.15).all(), "筛出的标的必须全部满足阈值"


def test_ohlcv_panel_guard(con):
    """超过 300 只必须拒绝（akquant 逐 bar 遍历会跑不完）。"""
    with pytest.raises(sc.DataLayerError):
        sc.ohlcv_panel(
            con, [f"{i:06d}.SZ" for i in range(301)], dt.date(2026, 1, 1), dt.date(2026, 11, 27)
        )


def test_backtest_uses_real_capital_not_fixed_lots(con):
    """回归测试：仓位必须按资金比例建立，不能硬编码 100 股。

    历史 bug：早期 quantity=100，10 只票只动用本金 1.8%，总收益被摊成 0.61%，
    回撤率分母也被压小，指标全部失真。
    """
    from stock_desk.backtest import engine

    day = sc.latest_trade_date(con)
    r = sc.momentum_screen(con, day, lookback=20, min_gain=0.15, top_n=10)
    syms = r["ts_code"].to_list()
    res = engine.run_buy_and_hold(syms, day - dt.timedelta(days=365), day)

    assert res.capital_utilization_pct > 70, (
        f"资金使用率仅 {res.capital_utilization_pct:.1f}%，说明又在按固定股数下单"
    )
    manual = (res.final_value / res.initial_value - 1) * 100
    assert abs(manual - res.total_return_pct) < 0.5, (
        f"总收益与期末/期初市值不一致：报告 {res.total_return_pct}，手算 {manual}"
    )
