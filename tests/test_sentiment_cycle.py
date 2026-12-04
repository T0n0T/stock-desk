"""情绪周期测试：判据可复现 + 全市场涨跌广度 + 硬闸门生效。

情绪周期是弱转强的第一层，判错会连带后面全错，所以从数据到闸门都要锁住。
"""

from __future__ import annotations

import datetime as dt

import duckdb
import pytest

from stock_desk.contracts import Candidate, DbEvidence, MarketContext, Security
from stock_desk.research import sentiment_cycle as cyc
from stock_desk.research import stock_cache as sc


@pytest.fixture(scope="module")
def con():
    with sc.connect() as c:
        yield c


def _build_synthetic_db(
    days_spec: list[tuple[dt.date, int, int, int, int, int]],
) -> duckdb.DuckDBPyConnection:
    """构造仅含 stock_limit_list_ths 与 stock_stk_factor_pro 的内存 DuckDB。

    days_spec 每项为: (trade_date, limit_up_count, max_board, up_count, down_count, limit_down_count)
    """
    mem = duckdb.connect(":memory:")
    mem.execute(
        """
        CREATE TABLE stock_limit_list_ths (
            trade_date DATE,
            ts_code VARCHAR,
            limit_type VARCHAR,
            tag VARCHAR
        )
        """
    )
    mem.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            trade_date DATE,
            ts_code VARCHAR,
            pct_chg DOUBLE
        )
        """
    )
    lu_rows: list[tuple[dt.date, str, str, str]] = []
    pro_rows: list[tuple[dt.date, str, float]] = []
    for day, lu_cnt, max_b, up_cnt, down_cnt, ld_cnt in days_spec:
        for i in range(lu_cnt):
            tag = f"{max_b}天{max_b}板" if (i == 0 and max_b > 1) else "首板"
            lu_rows.append((day, f"{i:06d}.SZ", "涨停池", tag))
        # 按比例缩小到 100 只以内即可精确反映 up_ratio 与 ld_cnt（若需精确绝对值则按真实数量写）
        idx = 0
        for _ in range(up_cnt):
            pro_rows.append((day, f"U{idx:05d}.SZ", 2.0))
            idx += 1
        normal_down = max(0, down_cnt - ld_cnt)
        for _ in range(normal_down):
            pro_rows.append((day, f"D{idx:05d}.SZ", -2.0))
            idx += 1
        for _ in range(ld_cnt):
            pro_rows.append((day, f"L{idx:05d}.SZ", -10.0))
            idx += 1
    if lu_rows:
        mem.executemany("INSERT INTO stock_limit_list_ths VALUES (?, ?, ?, ?)", lu_rows)
    if pro_rows:
        mem.executemany("INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)", pro_rows)
    return mem


def test_board_height_parsing():
    """tag 字段的连板高度必须正确解析。"""
    assert cyc._board_height("首板") == 1
    assert cyc._board_height("2天2板") == 2
    assert cyc._board_height("5天5板") == 5
    assert cyc._board_height("4天2板") == 2  # 取板数不是天数
    assert cyc._board_height(None) == 1
    assert cyc._board_height("") == 1


def test_assess_returns_valid_phase(con):
    day = sc.latest_trade_date(con)
    c = cyc.assess(con, day)
    assert c is not None
    assert c.phase in ("launch", "diffuse", "climax", "ebb")
    assert c.limit_up_count >= 0
    assert c.max_board >= 0
    assert c.up_count is not None and c.up_count >= 0
    assert c.down_count is not None and c.down_count >= 0
    assert c.up_ratio is not None and 0.0 <= c.up_ratio <= 1.0
    assert c.limit_down_count is not None and c.limit_down_count >= 0


def test_ebb_not_tradable(con):
    """退潮期必须禁止交易——这是硬闸门的数据侧。"""
    days = cyc.trading_days(con, sc.latest_trade_date(con), 40)
    ebb = [d for d in days if (c := cyc.assess(con, d)) and c.phase == "ebb"]
    assert ebb, "近 40 个交易日应包含退潮样本"
    for d in ebb:
        assert cyc.assess(con, d).can_trade is False


def test_evidence_fields_present(con):
    """证据必须包含旧闸门字段以及新增的全市场广度字段。"""
    c = cyc.assess(con, sc.latest_trade_date(con))
    fields = {f for f, _, _ in c.as_evidence()}
    assert "mkt_phase" in fields
    assert "mkt_limit_up_count" in fields
    assert "mkt_limit_up_ma5" in fields
    assert "mkt_up_count" in fields
    assert "mkt_down_count" in fields
    assert "mkt_up_ratio" in fields
    assert "mkt_limit_down_count" in fields
    assert "mkt_median_pct_chg" in fields


def test_synthetic_broad_selloff_is_ebb():
    """普跌 4000+ 下跌 / 跌停潮必须判为 ebb，不能落入 diffuse 或 launch。"""
    base = dt.date(2026, 11, 16)
    days_spec = [
        (base + dt.timedelta(days=0), 60, 5, 250, 250, 5),
        (base + dt.timedelta(days=1), 62, 5, 240, 260, 6),
        (base + dt.timedelta(days=2), 58, 5, 260, 240, 4),
        (base + dt.timedelta(days=3), 65, 6, 220, 280, 8),
        (base + dt.timedelta(days=4), 60, 6, 230, 270, 7),
        # 当日涨停 57 与 ma5=61 接近、高度 6 板未腰斩，但全市场 10% 上涨 + 跌停潮
        (base + dt.timedelta(days=5), 57, 6, 55, 445, 95),
    ]
    with _build_synthetic_db(days_spec) as mem:
        c = cyc.assess(mem, base + dt.timedelta(days=5))
        assert c is not None
        assert c.phase == "ebb"
        assert c.can_trade is False
        assert c.up_ratio is not None and c.up_ratio < 0.15


def test_synthetic_ice_rebound_first_day_is_launch():
    """前 5 日连续冰点后首日强修复（150 涨停、83% 上涨）应判为 launch 而非 climax。"""
    base = dt.date(2026, 11, 16)
    days_spec = [
        (base + dt.timedelta(days=0), 33, 4, 100, 400, 40),
        (base + dt.timedelta(days=1), 36, 4, 120, 380, 35),
        (base + dt.timedelta(days=2), 42, 5, 115, 385, 20),
        (base + dt.timedelta(days=3), 26, 3, 60, 440, 50),
        (base + dt.timedelta(days=4), 30, 4, 30, 470, 85),
        # 冰点首日强修复
        (base + dt.timedelta(days=5), 150, 6, 420, 80, 2),
    ]
    with _build_synthetic_db(days_spec) as mem:
        c = cyc.assess(mem, base + dt.timedelta(days=5))
        assert c is not None
        assert c.prev_cold is True
        assert c.phase == "launch"
        assert c.can_trade is True


def test_synthetic_extreme_and_sustained_climax():
    """极端全市场百股爆发或非冰点连续升温放量一致应判为 climax。"""
    base = dt.date(2026, 11, 16)
    # 场景 A：非冰点基数上放量一致加速
    days_spec_a = [
        (base + dt.timedelta(days=0), 60, 4, 280, 220, 3),
        (base + dt.timedelta(days=1), 65, 5, 300, 200, 2),
        (base + dt.timedelta(days=2), 70, 5, 310, 190, 2),
        (base + dt.timedelta(days=3), 72, 6, 320, 180, 1),
        (base + dt.timedelta(days=4), 78, 6, 340, 160, 1),
        (base + dt.timedelta(days=5), 120, 7, 420, 80, 1),
    ]
    with _build_synthetic_db(days_spec_a) as mem:
        c = cyc.assess(mem, base + dt.timedelta(days=5))
        assert c is not None
        assert c.prev_cold is False
        assert c.phase == "climax"

    # 场景 B：即使前序偏冷，单日 260 涨停 + 95% 普涨的极端一致性也判 climax
    days_spec_b = [
        (base + dt.timedelta(days=0), 40, 4, 150, 350, 15),
        (base + dt.timedelta(days=1), 45, 4, 160, 340, 12),
        (base + dt.timedelta(days=2), 50, 5, 170, 330, 10),
        (base + dt.timedelta(days=3), 55, 5, 160, 340, 10),
        (base + dt.timedelta(days=4), 60, 6, 160, 340, 8),
        (base + dt.timedelta(days=5), 260, 7, 475, 25, 0),
    ]
    with _build_synthetic_db(days_spec_b) as mem:
        c = cyc.assess(mem, base + dt.timedelta(days=5))
        assert c is not None
        assert c.phase == "climax"


def test_synthetic_mild_rotation_is_diffuse():
    """涨停家数温和、涨跌广度偏中性（约 40%~55%）、未见退潮或高潮，应判为 diffuse。"""
    base = dt.date(2026, 11, 16)
    days_spec = [
        (base + dt.timedelta(days=0), 65, 6, 260, 240, 5),
        (base + dt.timedelta(days=1), 62, 6, 250, 250, 6),
        (base + dt.timedelta(days=2), 68, 6, 270, 230, 4),
        (base + dt.timedelta(days=3), 64, 5, 240, 260, 7),
        (base + dt.timedelta(days=4), 66, 5, 230, 270, 6),
        # 当日涨停 64、高度未打开、上涨 42%
        (base + dt.timedelta(days=5), 64, 5, 210, 290, 5),
    ]
    with _build_synthetic_db(days_spec) as mem:
        c = cyc.assess(mem, base + dt.timedelta(days=5))
        assert c is not None
        assert c.phase == "diffuse"
        assert c.can_trade is True


def test_synthetic_weak_breadth_not_misclassified_as_launch():
    """上涨占比偏低（约 32%）即使涨停略高于均线且高度上升，也不应误判为 launch。"""
    base = dt.date(2026, 11, 16)
    days_spec = [
        (base + dt.timedelta(days=0), 58, 3, 220, 280, 8),
        (base + dt.timedelta(days=1), 60, 4, 210, 290, 9),
        (base + dt.timedelta(days=2), 64, 5, 230, 270, 7),
        (base + dt.timedelta(days=3), 62, 6, 200, 300, 10),
        (base + dt.timedelta(days=4), 60, 6, 210, 290, 8),
        # 涨停 68 > ma5=60.8 且高度 7 > 3，但上涨仅 32%
        (base + dt.timedelta(days=5), 68, 7, 160, 340, 10),
    ]
    with _build_synthetic_db(days_spec) as mem:
        c = cyc.assess(mem, base + dt.timedelta(days=5))
        assert c is not None
        assert c.phase == "diffuse"


def test_replay_window_key_dates(con):
    """锁定 2026-11-23 ~ 2026-12-02 关键实盘样本的真实情绪阶段。"""
    expected = {
        dt.date(2026, 11, 20): "ebb",
        dt.date(2026, 11, 23): "launch",
        dt.date(2026, 11, 25): "ebb",
        dt.date(2026, 11, 26): "diffuse",
        dt.date(2026, 11, 27): "climax",
        dt.date(2026, 11, 30): "climax",
        dt.date(2026, 12, 1): "ebb",
        dt.date(2026, 12, 2): "launch",
    }
    for day, want in expected.items():
        c = cyc.assess(con, day)
        assert c is not None, f"{day} 缺失情绪数据"
        assert c.phase == want, f"{day}: expected {want}, got {c.phase} ({c.breadth_note})"


def _cand_with_phase(phase: str) -> Candidate:
    ctx = MarketContext(
        trade_date=dt.date(2026, 11, 27),
        universe_size=5000,
        db_evidence=(
            DbEvidence(
                table="stock_limit_list_ths",
                field="mkt_phase",
                value=phase,
                trade_date=dt.date(2026, 11, 27),
                note="情绪周期阶段",
            ),
            DbEvidence(
                table="stock_limit_list_ths",
                field="mkt_limit_up_count",
                value=30,
                trade_date=dt.date(2026, 11, 27),
                note="涨停家数",
            ),
            DbEvidence(
                table="stock_limit_list_ths",
                field="mkt_limit_up_ma5",
                value=60.0,
                trade_date=dt.date(2026, 11, 27),
                note="5日均值",
            ),
        ),
        filter_hits=(),
    )
    return Candidate(security=Security(ts_code="000001.SZ", name="测试"), score=1.0, context=ctx)
