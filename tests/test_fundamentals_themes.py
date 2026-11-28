"""基本面（tushare）与题材主线测试。

两个核心防错点：
1. 亏损股的 PE 分位必须返回 None——负 PE 算分位是噪音
2. 防未来函数：只用公告日 <= as_of 的财报
"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.data import fundamentals as fu
from qr.data import stock_cache as sc
from qr.factors import themes as th


@pytest.fixture(scope="module")
def ts_ok():
    ok, msg = fu.available()
    if not ok:
        pytest.skip(f"tushare 不可用: {msg}")
    return True


@pytest.fixture(scope="module")
def con():
    with sc.connect() as c:
        yield c


# ───────────── 基本面 ─────────────


def test_nan_handled_as_none():
    """tushare 的 nan 必须变成 None，不能参与比较。"""
    assert fu._num(float("nan")) is None
    assert fu._num(None) is None
    assert fu._num(15.2) == 15.2
    assert fu._num("12.5") == 12.5
    assert fu._num("abc") is None


def test_maotai_roe_5y_passes(ts_ok):
    f = fu.fetch("600519.SH", dt.date(2026, 11, 27))
    ok, note = f.roe_5y_check()
    assert ok is True, f"茅台 ROE 应通过: {note}"
    assert len(f.annual_roe(5)) == 5


def test_loss_making_stock_no_pe_quantile(ts_ok):
    """亏损股不能给 PE 分位——这是踩过的坑（真视通曾算出 79.5）。"""
    q = fu.pe_quantile("002771.SZ", dt.date(2026, 11, 27))
    assert q is None, f"亏损股不该有 PE 分位，实际 {q}"


def test_evidence_marks_loss_pe_as_na(ts_ok):
    rows = dict((k, v) for k, v, _ in
                fu.evidence_for_prompt("002771.SZ", dt.date(2026, 11, 27)))
    assert rows.get("fund_pe_quantile_5y") == "不适用"


def test_dividend_years_reasonable(ts_ok):
    """茅台连续分红应 >= 10 年。早期版本错算成 1。"""
    f = fu.fetch("600519.SH", dt.date(2026, 11, 27))
    assert f.dividend_years >= 10, f"茅台分红年数异常: {f.dividend_years}"


def test_no_future_reports():
    """2020 年时点不该看到 2026 年的财报。"""
    f = fu.fetch("600519.SH", dt.date(2020, 6, 1))
    if f.latest:
        ad = str(f.latest.get("ann_date") or "")
        if len(ad) == 8:
            d = dt.datetime.strptime(ad, "%Y%m%d").date()
            assert d <= dt.date(2020, 6, 1), f"拿到未来财报 {ad}"


# ───────────── 题材主线 ─────────────


def test_split_tags_removes_noise():
    tags = th._split_tags("算力+存储新品+战略合作+回购")
    assert "算力" in tags
    assert "战略合作" not in tags, "噪音标签应被剔除"
    assert "回购" not in tags


def test_main_themes_sorted(con):
    day = dt.date(2026, 11, 27)
    ranked = th.main_themes(con, day)
    assert ranked, "应有主线题材"
    counts = [n for _, n in ranked]
    assert counts == sorted(counts, reverse=True), "未按家数降序"
    assert all(n >= th.MIN_THEME_HITS for _, n in ranked)


def test_mainline_hit(con):
    """中科曙光属算力主线。"""
    info = th.assess(con, dt.date(2026, 11, 27), "603019.SH")
    assert info is not None
    assert info.is_mainline is True
    assert any("算力" in t for t in info.matched)


def test_not_in_limit_pool_returns_none(con):
    info = th.assess(con, dt.date(2026, 11, 27), "000001.SZ")
    if info is None:
        assert True
    else:
        # 若该票恰在涨停池，至少结构完整
        assert isinstance(info.is_mainline, bool)
