"""Deterministic unit tests for Buffett, Yangjia, and Zuoshou candidate pools."""

from __future__ import annotations

import datetime as dt

import duckdb
import pytest

from stock_desk.investor.models import (
    AccountContext,
    ActionIntent,
    EvidenceFact,
    InvestorScope,
    PolicyContext,
)
from stock_desk.policy.rules import evaluate_action, get_policy
from stock_desk.research import fundamentals, pools

DAY = dt.date(2026, 11, 27)


def _create_market_db() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE stock_basic (
            ts_code VARCHAR,
            name VARCHAR,
            industry VARCHAR,
            list_status VARCHAR,
            list_date DATE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            ts_code VARCHAR,
            trade_date DATE,
            open_qfq DOUBLE,
            close_qfq DOUBLE,
            pct_chg DOUBLE,
            vol DOUBLE,
            amount DOUBLE,
            turnover_rate DOUBLE,
            volume_ratio DOUBLE,
            pe_ttm DOUBLE,
            pb DOUBLE,
            dv_ttm DOUBLE,
            total_mv DOUBLE,
            total_share DOUBLE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE stock_limit_list_ths (
            ts_code VARCHAR,
            trade_date DATE,
            limit_type VARCHAR,
            tag VARCHAR,
            lu_desc VARCHAR,
            open_num INTEGER
        )
        """
    )
    return con


def _seed_quality_db(con: duckdb.DuckDBPyConnection) -> None:
    con.executemany(
        "INSERT INTO stock_basic VALUES (?, ?, ?, ?, ?)",
        [
            ("600519.SH", "贵州茅台", "白酒", "L", dt.date(2001, 8, 27)),
            ("000001.SZ", "稀释股", "家电", "L", dt.date(2010, 1, 1)),
            ("000002.SZ", "ST风险股", "地产", "L", dt.date(2000, 1, 1)),
            ("830001.BJ", "北交所股", "软件", "L", dt.date(2015, 1, 1)),
            ("600000.SH", "高估值股", "银行", "L", dt.date(2000, 1, 1)),
            ("600036.SH", "优质豁免股", "消费", "L", dt.date(2020, 1, 1)),
        ],
    )
    # 5+ calendar years of PE history (2022..2026)
    hist_dates = [
        dt.date(2022, 6, 1),
        dt.date(2023, 6, 1),
        dt.date(2024, 6, 1),
        dt.date(2025, 6, 1),
        DAY,
    ]
    rows = []
    for d in hist_dates:
        is_today = d == DAY
        # 600519.SH: PE drops from 35 -> 20 (low quantile ~20%), share stable
        rows.append(
            (
                "600519.SH",
                d,
                1490.0,
                1500.0,
                1.2,
                10000.0,
                500000.0,
                0.5,
                1.0,
                20.0 if is_today else 35.0,
                7.0,
                3.2,
                2_000_000.0,
                125_000.0,
            )
        )
        # 000001.SZ: PE low, but 5y share expansion = +40% (> 20%) -> excluded in Stage 1
        rows.append(
            (
                "000001.SZ",
                d,
                11.9,
                12.0,
                0.5,
                10000.0,
                300000.0,
                1.0,
                1.0,
                10.0 if is_today else 25.0,
                1.2,
                2.5,
                800_000.0,
                140_000.0 if is_today else 100_000.0,
            )
        )
        # 000002.SZ: ST -> excluded
        rows.append(
            (
                "000002.SZ",
                d,
                7.9,
                8.0,
                0.1,
                10000.0,
                300000.0,
                1.0,
                1.0,
                8.0 if is_today else 20.0,
                1.0,
                2.0,
                800_000.0,
                100_000.0,
            )
        )
        # 830001.BJ: BJ -> excluded
        rows.append(
            (
                "830001.BJ",
                d,
                14.9,
                15.0,
                0.2,
                10000.0,
                300000.0,
                1.0,
                1.0,
                12.0 if is_today else 25.0,
                1.5,
                2.0,
                800_000.0,
                100_000.0,
            )
        )
        # 600000.SH: PE at 5y high AND PB=2.5 (high) AND dv=1.0 -> excluded from all channels
        rows.append(
            (
                "600000.SH",
                d,
                9.9,
                10.0,
                0.5,
                10000.0,
                300000.0,
                1.0,
                1.0,
                30.0 if is_today else 10.0,
                2.5 if is_today else 1.0,
                1.0,
                900_000.0,
                100_000.0,
            )
        )
        # 600036.SH: PE low, share stable, will pass Stage 1 and test Stage 2 filter/exemption
        rows.append(
            (
                "600036.SH",
                d,
                34.7,
                35.0,
                0.8,
                10000.0,
                400000.0,
                0.8,
                1.1,
                15.0 if is_today else 30.0,
                2.2,
                4.1,
                1_200_000.0,
                105_000.0 if is_today else 100_000.0,
            )
        )
    con.executemany(
        "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )


def test_pool_registry_replaces_legacy_pools():
    assert set(pools.POOLS.keys()) == {
        "quality_screen",
        "yangjia_emotion_pool",
        "zuoshou_rebound_pool",
    }
    assert "broken_limit_up" not in pools.POOLS
    assert "momentum" not in pools.POOLS
    assert "yangjia_daily_screen" not in pools.POOLS


def test_quality_screen_stage1_and_stage2_filters_and_exemptions():
    con = _create_market_db()
    _seed_quality_db(con)

    def fake_fetcher(ts_code: str, day: dt.date) -> fundamentals.Fundamentals:
        if ts_code == "600519.SH":
            return fundamentals.Fundamentals(
                ts_code=ts_code,
                as_of=day,
                annual=[
                    {
                        "end_date": f"{y}1231",
                        "roe": 28.0,
                        "grossprofit_margin": 91.0,
                        "netprofit_margin": 51.0,
                    }
                    for y in range(2025, 2020, -1)
                ],
                annual_cashflow=[{"end_date": "20251231", "n_cashflow_act": 8e10}],
                fcf=7e10,
                fcf_5y_sum=3e11,
                ocf_to_ni_5y=1.1,
                interest_coverage=50.0,
            )
        # 600036.SH: listed < 10y, ROE=5% (<8%) but gross_margin=40% (>30%) and 2y OCF > 0 -> Exemption A
        return fundamentals.Fundamentals(
            ts_code=ts_code,
            as_of=day,
            annual=[
                {
                    "end_date": f"{y}1231",
                    "roe": 5.0,
                    "grossprofit_margin": 40.0,
                    "netprofit_margin": 10.0,
                }
                for y in range(2025, 2020, -1)
            ],
            annual_cashflow=[
                {"end_date": "20251231", "n_cashflow_act": 5e9},
                {"end_date": "20241231", "n_cashflow_act": 4e9},
            ],
            fcf=3e9,
            fcf_5y_sum=1e10,
            ocf_to_ni_5y=0.95,
            interest_coverage=8.0,
        )

    df = pools.quality_screen_pool(con, DAY, top_n=10, fundamentals_fetcher=fake_fetcher)
    codes = df["ts_code"].to_list()
    assert codes == ["600519.SH", "600036.SH"]
    by_code = {r["ts_code"]: r for r in df.iter_rows(named=True)}
    assert by_code["600519.SH"]["quality_screen_status"] == "pass"
    assert by_code["600036.SH"]["quality_screen_status"] == "exempt"
    assert "exemption_a" in by_code["600036.SH"]["quality_screen_note"]


def test_quality_screen_excludes_stage2_failures_and_marks_unverified_when_no_tushare(monkeypatch):
    con = _create_market_db()
    _seed_quality_db(con)

    def failing_fetcher(ts_code: str, day: dt.date) -> fundamentals.Fundamentals:
        if ts_code == "600519.SH":
            # Negative 5y FCF -> must be excluded
            return fundamentals.Fundamentals(
                ts_code=ts_code,
                as_of=day,
                annual=[
                    {
                        "end_date": "20251231",
                        "roe": 25.0,
                        "grossprofit_margin": 80.0,
                        "netprofit_margin": 40.0,
                    }
                ],
                fcf_5y_sum=-1e8,
                ocf_to_ni_5y=1.0,
                interest_coverage=10.0,
            )
        return fundamentals.Fundamentals(
            ts_code=ts_code,
            as_of=day,
            annual=[
                {
                    "end_date": "20251231",
                    "roe": 22.0,
                    "grossprofit_margin": 12.0,
                    "netprofit_margin": 3.0,
                }
            ],
            fcf_5y_sum=1e9,
            ocf_to_ni_5y=1.2,  # ROE>20 & OCF/NI>1.0 -> Exemption C exempts gross_margin & net_margin
            interest_coverage=5.0,
        )

    df = pools.quality_screen_pool(con, DAY, top_n=10, fundamentals_fetcher=failing_fetcher)
    assert df["ts_code"].to_list() == ["600036.SH"]
    assert df["quality_screen_status"][0] == "exempt"

    # Without TUSHARE_TOKEN, Stage 1 results are preserved with explicit unverified_tushare status
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    df_unverified = pools.quality_screen_pool(con, DAY, top_n=10)
    assert set(df_unverified["ts_code"].to_list()) == {"600519.SH", "600036.SH"}
    assert all(s == "unverified_tushare" for s in df_unverified["quality_screen_status"].to_list())


def _seed_emotion_and_rebound_db(con: duckdb.DuckDBPyConnection, *, ebb: bool = False) -> None:
    d4 = DAY - dt.timedelta(days=4)
    d3 = DAY - dt.timedelta(days=3)
    d2 = DAY - dt.timedelta(days=2)
    d1 = DAY - dt.timedelta(days=1)
    con.executemany(
        "INSERT INTO stock_basic VALUES (?, ?, ?, ?, ?)",
        [
            ("600410.SH", "华胜天成", "软件服务", "L", dt.date(2004, 1, 1)),
            ("002242.SZ", "九阳股份", "家用电器", "L", dt.date(2008, 1, 1)),
            ("000010.SZ", "缩量一字板", "软件服务", "L", dt.date(2000, 1, 1)),
            ("600999.SH", "ST算力", "软件服务", "L", dt.date(2000, 1, 1)),
            ("600100.SH", "杂毛股", "煤炭开采", "L", dt.date(2000, 1, 1)),
        ],
    )
    # 600410.SH: d4/d3 涨停 -> d2 断板阴线 (open=17.58, close=16.70) -> d1 震荡 -> DAY 收阳反包 (open=17.20, close=17.92, +4.37%)
    # 002242.SZ: d2 涨停 -> d1 分歧承接 (open=32.5, close=31.0, -3.0%) -> DAY 换手涨停 (+10.0%)
    # 000010.SZ: DAY 纯一字无换手板 (turnover_rate=1.0, open_num=0) -> 被养家过滤
    bars = [
        (
            "600410.SH",
            d4,
            14.0,
            15.4,
            10.0,
            50000.0,
            600_000.0,
            10.0,
            1.5,
            30.0,
            2.5,
            0.5,
            1_500_000.0,
            100_000.0,
        ),
        (
            "600410.SH",
            d3,
            15.6,
            16.94,
            10.0,
            60000.0,
            800_000.0,
            12.0,
            1.6,
            33.0,
            2.7,
            0.5,
            1_650_000.0,
            100_000.0,
        ),
        (
            "600410.SH",
            d2,
            17.58,
            16.70,
            -1.42,
            90000.0,
            1_200_000.0,
            18.0,
            1.8,
            32.0,
            2.6,
            0.5,
            1_620_000.0,
            100_000.0,
        ),
        (
            "600410.SH",
            d1,
            16.80,
            17.17,
            2.81,
            70000.0,
            900_000.0,
            14.0,
            1.4,
            33.0,
            2.7,
            0.5,
            1_680_000.0,
            100_000.0,
        ),
        (
            "600410.SH",
            DAY,
            17.20,
            17.92,
            4.37,
            85000.0,
            1_400_000.0,
            15.0,
            1.7,
            34.0,
            2.8,
            0.5,
            1_750_000.0,
            100_000.0,
        ),
        (
            "002242.SZ",
            d4,
            27.0,
            27.5,
            1.8,
            20000.0,
            300_000.0,
            4.0,
            1.0,
            25.0,
            3.0,
            1.0,
            2_000_000.0,
            100_000.0,
        ),
        (
            "002242.SZ",
            d3,
            27.6,
            28.6,
            4.0,
            25000.0,
            350_000.0,
            5.0,
            1.1,
            26.0,
            3.1,
            1.0,
            2_100_000.0,
            100_000.0,
        ),
        (
            "002242.SZ",
            d2,
            29.0,
            31.46,
            10.0,
            40000.0,
            600_000.0,
            8.0,
            1.5,
            28.0,
            3.3,
            1.0,
            2_300_000.0,
            100_000.0,
        ),
        (
            "002242.SZ",
            d1,
            32.5,
            31.0,
            -1.46,
            60000.0,
            800_000.0,
            12.0,
            1.6,
            27.5,
            3.2,
            1.0,
            2_260_000.0,
            100_000.0,
        ),
        (
            "002242.SZ",
            DAY,
            31.8,
            34.1,
            10.0,
            75000.0,
            1_100_000.0,
            14.0,
            1.8,
            30.0,
            3.5,
            1.0,
            2_500_000.0,
            100_000.0,
        ),
        (
            "000010.SZ",
            DAY,
            11.0,
            11.0,
            10.0,
            5000.0,
            300_000.0,
            1.0,
            0.5,
            20.0,
            2.0,
            0.5,
            1_000_000.0,
            100_000.0,
        ),
        (
            "600999.SH",
            DAY,
            5.0,
            5.5,
            10.0,
            50000.0,
            400_000.0,
            10.0,
            1.5,
            15.0,
            1.5,
            0.0,
            500_000.0,
            100_000.0,
        ),
        (
            "600100.SH",
            DAY,
            15.0,
            14.7,
            -2.0,
            50000.0,
            500_000.0,
            2.0,
            0.9,
            8.0,
            1.0,
            5.0,
            1_000_000.0,
            100_000.0,
        ),
    ]
    con.executemany(
        "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        bars,
    )
    # 构造近 5 日主线题材（算力租赁）与情绪周期
    if ebb:
        for offset in range(1, 6):
            d = DAY - dt.timedelta(days=offset)
            for i in range(60):
                con.execute(
                    "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', ?, '算力租赁', 1)",
                    [f"00{i:04d}.SZ", d, "6天6板" if i == 0 else "首板"],
                )
        for i in range(5):
            con.execute(
                "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', '首板', '算力租赁', 1)",
                [f"00{i:04d}.SZ", DAY],
            )
    else:
        for d in (d4, d3, d2, d1):
            for i in range(35):
                con.execute(
                    "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', ?, '算力租赁', 1)",
                    [f"00{i:04d}.SZ", d, "3天3板" if i == 0 else "首板"],
                )
        for i in range(42):
            con.execute(
                "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', ?, '算力租赁', 1)",
                [f"00{i:04d}.SZ", DAY, "4天4板" if i == 0 else "首板"],
            )
        # 目标标的涨停记录
        con.executemany(
            "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', ?, ?, ?)",
            [
                ("600410.SH", d4, "2天2板", "算力租赁+华为昇腾", 1),
                ("600410.SH", d3, "3天3板", "算力租赁+华为昇腾", 2),
                ("002242.SZ", d2, "2天2板", "算力租赁", 1),
                ("002242.SZ", DAY, "4天3板", "算力租赁", 2),
                ("000010.SZ", DAY, "2天2板", "算力租赁", 0),
                ("600999.SH", DAY, "2天2板", "算力租赁", 1),
            ],
        )


def test_yangjia_emotion_pool_captures_mainline_leader_and_filters_yiziban_and_st():
    con = _create_market_db()
    _seed_emotion_and_rebound_db(con, ebb=False)

    df = pools.yangjia_emotion_pool(con, DAY, top_n=10)
    codes = df["ts_code"].to_list()
    assert "002242.SZ" in codes
    assert "600410.SH" in codes
    # 纯一字缩量板与 ST 必须剔除
    assert "000010.SZ" not in codes
    assert "600999.SH" not in codes
    by_code = {r["ts_code"]: r for r in df.iter_rows(named=True)}
    assert by_code["002242.SZ"]["leader_role"] == "mainline_leader"
    assert by_code["002242.SZ"]["theme_is_mainline"] is True
    assert by_code["600410.SH"]["leader_role"] == "mainline_capacity"


def test_yangjia_emotion_pool_returns_empty_on_ebb():
    con = _create_market_db()
    _seed_emotion_and_rebound_db(con, ebb=True)

    df = pools.yangjia_emotion_pool(con, DAY, top_n=10)
    assert df.height == 0


def test_zuoshou_rebound_pool_captures_multiday_engulfing_rebound():
    con = _create_market_db()
    _seed_emotion_and_rebound_db(con, ebb=False)

    df = pools.zuoshou_rebound_pool(con, DAY, top_n=10)
    by_code = {r["ts_code"]: r for r in df.iter_rows(named=True)}
    assert "600410.SH" in by_code
    assert by_code["600410.SH"]["rebound_confirmed"] is True
    assert by_code["600410.SH"]["break_open"] == pytest.approx(17.58)
    assert by_code["600410.SH"]["close"] == pytest.approx(17.92)
    assert by_code["600410.SH"]["rebound_over_break_pct"] > 0
    assert "002242.SZ" in by_code
    assert by_code["002242.SZ"]["break_open"] == pytest.approx(32.5)

    # 退潮期返回空池
    con_ebb = _create_market_db()
    _seed_emotion_and_rebound_db(con_ebb, ebb=True)
    assert pools.zuoshou_rebound_pool(con_ebb, DAY, top_n=10).height == 0


def test_live_pools_filter_inactive_listings_and_historical_pools_ignore_current_list_status_change(
    monkeypatch,
):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    con_q = _create_market_db()
    _seed_quality_db(con_q)
    before_q_pit = pools.quality_screen_pool(con_q, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert "600519.SH" in before_q_pit
    con_q.execute("UPDATE stock_basic SET list_status = 'D' WHERE ts_code = '600519.SH'")
    assert "600519.SH" not in pools.quality_screen_pool(con_q, DAY, top_n=10)["ts_code"].to_list()
    assert (
        pools.quality_screen_pool(con_q, DAY, top_n=10, point_in_time=True)["ts_code"].to_list()
        == before_q_pit
    )

    con_e = _create_market_db()
    _seed_emotion_and_rebound_db(con_e, ebb=False)
    before_y_pit = pools.yangjia_emotion_pool(con_e, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    before_z_pit = pools.zuoshou_rebound_pool(con_e, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert "600410.SH" in before_y_pit and "002242.SZ" in before_y_pit
    assert "600410.SH" in before_z_pit and "002242.SZ" in before_z_pit
    con_e.execute(
        "UPDATE stock_basic SET list_status = 'D' WHERE ts_code IN ('600410.SH', '002242.SZ')"
    )
    live_y = pools.yangjia_emotion_pool(con_e, DAY, top_n=10)["ts_code"].to_list()
    live_z = pools.zuoshou_rebound_pool(con_e, DAY, top_n=10)["ts_code"].to_list()
    assert "600410.SH" not in live_y and "002242.SZ" not in live_y
    assert "600410.SH" not in live_z and "002242.SZ" not in live_z
    assert (
        pools.yangjia_emotion_pool(con_e, DAY, top_n=10, point_in_time=True)["ts_code"].to_list()
        == before_y_pit
    )
    assert (
        pools.zuoshou_rebound_pool(con_e, DAY, top_n=10, point_in_time=True)["ts_code"].to_list()
        == before_z_pit
    )


def test_table_columns_propagates_unexpected_duckdb_errors():
    class _BrokenCon:
        def execute(self, *_args, **_kwargs):
            raise duckdb.IOException("simulated metadata I/O failure")

    with pytest.raises(duckdb.IOException, match="simulated metadata I/O failure"):
        pools._table_columns(_BrokenCon(), "stock_basic")


def test_point_in_time_pools_use_dated_metadata_and_ignore_later_stock_basic_changes(monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    future_day = DAY + dt.timedelta(days=10)

    con_q = _create_market_db()
    _seed_quality_db(con_q)
    con_q.execute(
        "CREATE TABLE stock_namechange (ts_code VARCHAR, name VARCHAR, start_date DATE, end_date DATE)"
    )
    con_q.execute(
        "CREATE TABLE index_sw_member (ts_code VARCHAR, l1_name VARCHAR, l2_name VARCHAR, l3_name VARCHAR, in_date DATE, out_date DATE)"
    )
    con_q.executemany(
        "INSERT INTO stock_namechange VALUES (?, ?, ?, ?)",
        [
            ("600519.SH", "贵州茅台", dt.date(2001, 8, 27), future_day),
            ("600519.SH", "*ST茅台", future_day, None),
            ("000002.SZ", "ST风险股", dt.date(2020, 1, 1), None),
        ],
    )
    con_q.executemany(
        "INSERT INTO index_sw_member VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("600519.SH", "食品饮料", "白酒", "白酒", dt.date(2001, 8, 27), future_day),
            ("600519.SH", "煤炭", "煤炭开采", "煤炭开采", future_day, None),
        ],
    )
    before_q = pools.quality_screen_pool(con_q, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert "600519.SH" in before_q
    assert "000002.SZ" not in before_q
    con_q.execute(
        "UPDATE stock_basic SET name = '*ST茅台', industry = '煤炭开采', list_status = 'D' "
        "WHERE ts_code = '600519.SH'"
    )
    after_q = pools.quality_screen_pool(con_q, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert after_q == before_q

    con_e = _create_market_db()
    _seed_emotion_and_rebound_db(con_e, ebb=False)
    con_e.execute(
        "CREATE TABLE stock_namechange (ts_code VARCHAR, name VARCHAR, start_date DATE, end_date DATE)"
    )
    con_e.executemany(
        "INSERT INTO stock_namechange VALUES (?, ?, ?, ?)",
        [
            ("600410.SH", "华胜天成", dt.date(2004, 1, 1), future_day),
            ("600410.SH", "*ST华胜", future_day, None),
            ("002242.SZ", "九阳股份", dt.date(2008, 1, 1), future_day),
            ("002242.SZ", "*ST九阳", future_day, None),
            ("600999.SH", "ST算力", dt.date(2020, 1, 1), None),
        ],
    )
    before_y = pools.yangjia_emotion_pool(con_e, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    before_z = pools.zuoshou_rebound_pool(con_e, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert "600410.SH" in before_y and "002242.SZ" in before_y
    assert "600999.SH" not in before_y
    assert "600410.SH" in before_z and "002242.SZ" in before_z
    con_e.execute(
        "UPDATE stock_basic SET name = '*ST变更', industry = '煤炭开采', list_status = 'D' "
        "WHERE ts_code IN ('600410.SH', '002242.SZ')"
    )
    assert (
        pools.yangjia_emotion_pool(con_e, DAY, top_n=10, point_in_time=True)["ts_code"].to_list()
        == before_y
    )
    assert (
        pools.zuoshou_rebound_pool(con_e, DAY, top_n=10, point_in_time=True)["ts_code"].to_list()
        == before_z
    )


def test_live_pools_ignore_stale_limit_list_names_and_historical_uses_same_day_only(monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    con = _create_market_db()
    _seed_quality_db(con)
    con.execute("ALTER TABLE stock_limit_list_ths ADD COLUMN name VARCHAR")
    # Mark 600519.SH as currently *ST in stock_basic, with a month-old former name in limit list.
    con.execute("UPDATE stock_basic SET name = '*ST茅台' WHERE ts_code = '600519.SH'")
    con.execute(
        "INSERT INTO stock_limit_list_ths (trade_date, ts_code, name, limit_type, tag, lu_desc, open_num) "
        "VALUES (?, '600519.SH', '贵州茅台', '涨停池', '首板', '旧名', 0)",
        [DAY - dt.timedelta(days=30)],
    )
    # Live screening must keep stock_basic authoritative and exclude current *ST stock.
    live_codes = pools.quality_screen_pool(con, DAY, top_n=10)["ts_code"].to_list()
    assert "600519.SH" not in live_codes

    # Historical mode ignores month-old limit-list names, but honors same-day *ST limit-list names.
    con.execute(
        "INSERT INTO stock_limit_list_ths (trade_date, ts_code, name, limit_type, tag, lu_desc, open_num) "
        "VALUES (?, '600036.SH', '*ST招行', '涨停池', '首板', '旧ST', 0)",
        [DAY - dt.timedelta(days=30)],
    )
    pit_before = pools.quality_screen_pool(con, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert "600036.SH" in pit_before

    con.execute(
        "INSERT INTO stock_limit_list_ths (trade_date, ts_code, name, limit_type, tag, lu_desc, open_num) "
        "VALUES (?, '600036.SH', '*ST招行', '涨停池', '首板', '当日ST', 0)",
        [DAY],
    )
    pit_after = pools.quality_screen_pool(con, DAY, top_n=10, point_in_time=True)[
        "ts_code"
    ].to_list()
    assert "600036.SH" not in pit_after


def test_point_in_time_quality_screen_skips_live_tushare_fundamentals(monkeypatch):
    con = _create_market_db()
    _seed_quality_db(con)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("live Tushare fundamentals must not be called in point_in_time mode")

    monkeypatch.setattr(fundamentals, "_pro", _forbid)
    monkeypatch.setattr(fundamentals, "fetch", _forbid)

    df = pools.quality_screen_pool(con, DAY, top_n=10, point_in_time=True)
    assert df.height > 0
    assert set(df["quality_screen_status"].to_list()) == {"duckdb_only_point_in_time"}


def test_q_infers_schema_across_all_rows():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE sparse (id INTEGER, note VARCHAR)")
    rows = [(i, None if i < 120 else f"val-{i}") for i in range(130)]
    con.executemany("INSERT INTO sparse VALUES (?, ?)", rows)
    df = pools._q(con, "SELECT id, note FROM sparse ORDER BY id")
    assert df.height == 130
    assert df["note"][120] == "val-120"


def test_yangjia_and_zuoshou_policies_enforce_gates():
    yj_scope = InvestorScope(investor="yangjia", account_id="yangjia-paper", strategy_version="1")
    yj_policy = get_policy(yj_scope)

    def _yj_ctx(phase: str = "diffuse", mainline: bool = True, board_h: int = 3) -> PolicyContext:
        facts = (
            EvidenceFact(
                field="mkt_phase", value=phase, source_ref="s:1", trade_date=DAY, available_on=DAY
            ),
            EvidenceFact(
                field="theme_is_mainline",
                value=mainline,
                source_ref="s:2",
                trade_date=DAY,
                available_on=DAY,
            ),
            EvidenceFact(
                field="board_height",
                value=board_h,
                source_ref="s:3",
                trade_date=DAY,
                available_on=DAY,
            ),
            EvidenceFact(
                field="dist_ma5_pct", value=0.01, source_ref="s:4", trade_date=DAY, available_on=DAY
            ),
            EvidenceFact(
                field="stance", value="bullish", source_ref="d:1", trade_date=DAY, available_on=DAY
            ),
            EvidenceFact(
                field="conviction", value=72, source_ref="d:1", trade_date=DAY, available_on=DAY
            ),
        )
        return PolicyContext(
            scope=yj_scope,
            as_of=DAY,
            facts=facts,
            account=AccountContext(
                as_of=DAY,
                cash=100_000.0,
                cash_known=True,
                has_position=False,
                position_known=True,
                source_refs=("ledger:1",),
            ),
            plan_observation=("分歧换手承接良好",),
            plan_invalidation=("有效跌破5日线或转退潮",),
        )

    yj_intent = ActionIntent(
        action_id="act-yj",
        scope=yj_scope,
        ts_code="002242.SZ",
        as_of=DAY,
        action="buy",
        reason="主线分歧龙头承接",
        quantity=100,
        limit_price=34.0,
        source_refs=("s:1", "plan:1"),
    )

    ok_check = evaluate_action(yj_intent, _yj_ctx(phase="diffuse"), yj_policy)
    assert ok_check.status == "review_required"
    assert all(r.status == "pass" for r in ok_check.results if r.hard)

    # climax 禁止追高开仓
    climax_check = evaluate_action(yj_intent, _yj_ctx(phase="climax"), yj_policy)
    assert climax_check.status == "blocked"
    climax_rule = next(r for r in climax_check.results if r.rule_id == "yangjia.climax_veto")
    assert climax_rule.status == "fail"

    # 非主线且非连板龙头被拒绝
    cold_check = evaluate_action(
        yj_intent, _yj_ctx(phase="diffuse", mainline=False, board_h=1), yj_policy
    )
    assert cold_check.status == "blocked"
    mainline_rule = next(r for r in cold_check.results if r.rule_id == "yangjia.mainline_or_leader")
    assert mainline_rule.status == "fail"

    # 作手新一：反包确认通过，未反包被拒绝
    zs_scope = InvestorScope(investor="zuoshou", account_id="zuoshou-paper", strategy_version="1")
    zs_policy = get_policy(zs_scope)
    zs_intent = ActionIntent(
        action_id="act-zs",
        scope=zs_scope,
        ts_code="600410.SH",
        as_of=DAY,
        action="buy",
        reason="多日弱转强反包确认",
        quantity=100,
        limit_price=18.0,
        source_refs=("s:1", "plan:1"),
    )
    zs_ctx = PolicyContext(
        scope=zs_scope,
        as_of=DAY,
        facts=(
            EvidenceFact(
                field="mkt_phase",
                value="diffuse",
                source_ref="s:1",
                trade_date=DAY,
                available_on=DAY,
            ),
            EvidenceFact(
                field="theme_is_mainline",
                value=True,
                source_ref="s:2",
                trade_date=DAY,
                available_on=DAY,
            ),
            EvidenceFact(
                field="recent_lu_count",
                value=2,
                source_ref="s:3",
                trade_date=DAY,
                available_on=DAY,
            ),
            EvidenceFact(
                field="rebound_confirmed",
                value=True,
                source_ref="s:4",
                trade_date=DAY,
                available_on=DAY,
            ),
            EvidenceFact(
                field="dist_ma5_pct", value=0.02, source_ref="s:5", trade_date=DAY, available_on=DAY
            ),
            EvidenceFact(
                field="stance", value="bullish", source_ref="d:1", trade_date=DAY, available_on=DAY
            ),
            EvidenceFact(
                field="conviction", value=75, source_ref="d:1", trade_date=DAY, available_on=DAY
            ),
        ),
        account=AccountContext(
            as_of=DAY,
            cash=100_000.0,
            cash_known=True,
            has_position=False,
            position_known=True,
            source_refs=("ledger:1",),
        ),
        plan_observation=("次日站稳break_open上方",),
        plan_invalidation=("收盘跌回break_open下方",),
    )
    zs_ok = evaluate_action(zs_intent, zs_ctx, zs_policy)
    assert zs_ok.status == "review_required"
    assert all(r.status == "pass" for r in zs_ok.results if r.hard)


def test_facts_from_evidence_deduplicates_duplicate_field_names():
    from stock_desk.contracts import DbEvidence
    from stock_desk.policy.evidence import facts_from_evidence

    evidence = (
        DbEvidence(
            table="stock_stk_factor_pro",
            field="pe_quantile_5y",
            value=0.2,
            trade_date=DAY,
        ),
        DbEvidence(
            table="stock_stk_factor_pro",
            field="pe_history_years",
            value=6.0,
            trade_date=DAY,
        ),
        DbEvidence(
            table="tushare.daily_basic",
            field="pe_quantile_5y",
            value=0.2,
            trade_date=DAY,
        ),
        DbEvidence(
            table="tushare.daily_basic",
            field="pe_history_years",
            value=5.0,
            trade_date=DAY,
        ),
    )
    facts = facts_from_evidence(evidence, trusted_feed=True)
    scope = InvestorScope(investor="buffett", account_id="buffett-paper", strategy_version="1")
    ctx = PolicyContext(scope=scope, as_of=DAY, facts=facts)
    by_field = {f.field: f for f in ctx.facts}
    assert set(by_field) == {"pe_quantile_5y", "pe_history_years"}
    # Later Tushare evidence supersedes earlier DuckDB Stage 1 field
    assert by_field["pe_history_years"].source_ref == "tushare.daily_basic:pe_history_years"
    assert by_field["pe_history_years"].value == 5.0
