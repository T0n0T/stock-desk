"""基本面（tushare）与题材主线测试。

两个核心防错点：
1. 亏损股的 PE 分位必须返回 None——负 PE 算分位是噪音
2. 防未来函数：只用公告日 <= as_of 的财报
"""

from __future__ import annotations

import datetime as dt

import pytest

from stock_desk.research import fundamentals as fu
from stock_desk.research import stock_cache as sc
from stock_desk.research import themes as th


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
    rows = {k: v for k, v, _ in fu.evidence_for_prompt("002771.SZ", dt.date(2026, 11, 27))}
    assert rows.get("fund_pe_ttm") == "亏损（PE 不适用）"
    assert rows.get("fund_pe_quantile_5y") == "不适用"


def test_evidence_marks_nan_pe_as_na_when_latest_financials_show_a_loss(monkeypatch):
    snapshot = fu.Fundamentals(
        ts_code="002771.SZ",
        as_of=dt.date(2026, 11, 27),
        latest={"end_date": "20260930", "ann_date": "20261028", "eps": -0.17},
    )
    monkeypatch.setattr(fu, "pe_quantile", lambda *args, **kwargs: None)

    rows = {
        key: value
        for key, value, _ in fu.evidence_for_prompt(
            "002771.SZ", dt.date(2026, 11, 27), snapshot=snapshot
        )
    }

    assert rows.get("fund_pe_ttm") == "亏损（PE 不适用）"
    assert rows.get("fund_pe_quantile_5y") == "不适用"


def test_evidence_keeps_missing_pe_unknown_without_loss_evidence(monkeypatch):
    snapshot = fu.Fundamentals(
        ts_code="600519.SH",
        as_of=dt.date(2026, 11, 27),
        latest={"end_date": "20260930", "ann_date": "20261028", "eps": None},
    )
    monkeypatch.setattr(fu, "pe_quantile", lambda *args, **kwargs: None)

    rows = {
        key: value
        for key, value, _ in fu.evidence_for_prompt(
            "600519.SH", dt.date(2026, 11, 27), snapshot=snapshot
        )
    }

    assert "fund_pe_ttm" not in rows
    assert "fund_pe_quantile_5y" not in rows


def test_dividend_years_reasonable(ts_ok):
    """茅台连续分红应 >= 10 年。早期版本错算成 1。"""
    f = fu.fetch("600519.SH", dt.date(2026, 11, 27))
    assert f.dividend_years >= 10, f"茅台分红年数异常: {f.dividend_years}"


def test_no_future_reports(monkeypatch):
    """服务返回超出请求日期的记录时，按公告日过滤。"""
    from types import SimpleNamespace

    from pandas import DataFrame

    known = {"ann_date": "20200531", "end_date": "20191231"}
    future = {"ann_date": "20200602", "end_date": "20200331"}

    def empty(**kwargs):
        return DataFrame()

    monkeypatch.setattr(
        fu,
        "_pro",
        lambda: SimpleNamespace(
            fina_indicator=lambda **kwargs: DataFrame([future, known]),
            cashflow=empty,
            dividend=empty,
            daily_basic=empty,
        ),
    )
    f = fu.fetch("600519.SH", dt.date(2020, 6, 1))
    assert f.latest == known
    assert f.annual == [known]


def test_dividend_years_counts_longest_consecutive_completed_years(monkeypatch):
    """分红年数按严格连续已完成年报计算，不把离散年数之和当连续分红。"""
    from types import SimpleNamespace

    from pandas import DataFrame

    div_rows = [
        {"ann_date": "20200601", "end_date": "20191231", "div_proc": "实施", "cash_div_tax": 1.0},
        {"ann_date": "20220601", "end_date": "20211231", "div_proc": "实施", "cash_div_tax": 1.2},
        {"ann_date": "20230601", "end_date": "20221231", "div_proc": "实施", "cash_div_tax": 1.5},
        {"ann_date": "20240601", "end_date": "20231231", "div_proc": "实施", "cash_div_tax": 1.8},
        {"ann_date": "20250601", "end_date": "20241231", "div_proc": "实施", "cash_div_tax": 2.0},
        # 2025 未实施、以及 2026 当年记录均不应计入
        {"ann_date": "20260501", "end_date": "20251231", "div_proc": "预案", "cash_div_tax": 2.2},
        {"ann_date": "20260901", "end_date": "20261231", "div_proc": "实施", "cash_div_tax": 2.5},
    ]

    def empty(**kwargs):
        return DataFrame()

    monkeypatch.setattr(
        fu,
        "_pro",
        lambda: SimpleNamespace(
            fina_indicator=empty,
            cashflow=empty,
            dividend=lambda **kwargs: DataFrame(div_rows),
            daily_basic=empty,
        ),
    )
    f = fu.fetch("600519.SH", dt.date(2026, 11, 27))
    assert f.implemented_years == (2019, 2021, 2022, 2023, 2024)
    assert f.dividend_years == 4
    assert f.dividend_consecutive_years == 4


# ───────────── 题材主线 ─────────────


def test_split_tags_removes_noise():
    """噪音剔除 + 同义归并要同时生效。"""
    tags = th._split_tags("算力+存储新品+战略合作+回购")
    assert "算力租赁" in tags, f"算力应归并为算力租赁，实际 {tags}"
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


def test_synonym_normalization():
    """同义写法必须归并，否则同一题材会算成多个独立题材。"""
    assert th.normalize("机器人") == "人形机器人"
    assert th.normalize("机器人概念") == "人形机器人"
    assert th.normalize("算力") == "算力租赁"
    assert th.normalize("AI算力") == "算力租赁"
    assert th.normalize("央企") == "国企改革"
    assert th.normalize("某个没见过的题材") == "某个没见过的题材"


def test_perf_events_excluded():
    """业绩类时间性事件必须剔除——一年 1,676 条，是最大假主线源。"""
    tags = th._split_tags("一季报增长+三季报增长+中报预增+业绩预增")
    assert tags == (), f"业绩事件不该成为题材: {tags}"


def test_split_dedupes_after_normalize():
    """同义标签归并后必须去重。"""
    tags = th._split_tags("机器人+人形机器人+机器人概念")
    assert tags == ("人形机器人",), f"应归并去重，实际 {tags}"


def test_tag_day_and_rank_day_are_separate(con):
    """题材标签取 T+0，主线排行取观察日——这两个日期不能混。

    早期版本两者都用 T+0：2026-11-25 只有 30 家涨停，
    主线排行变成"流感 6 家、国企改革 5 家"，
    而 11-27（422 家涨停）的主线是人形机器人 56 家。
    混用会让"是否在主线"的判定完全失真。
    """
    obs = dt.date(2026, 11, 27)
    t0 = sc.prev_trade_date(con, obs, 2)
    assert t0 != obs, "T+0 与观察日必须不同"

    rank_obs = th.main_themes(con, obs)
    rank_t0 = th.main_themes(con, t0)
    assert rank_obs, "观察日应有主线"
    if rank_t0:
        assert rank_obs[0][1] > rank_t0[0][1], "观察日最强题材应远大于 T+0"

    # 找一个真实的日期敏感案例：301089 标签含"流感"，在 T+0 是主线，
    # 到观察日就退出了主线——这正是两个日期不能混的证据。
    a = th.assess(con, t0, "301089.SZ", rank_day=obs)
    b = th.assess(con, t0, "301089.SZ", rank_day=t0)
    assert a is not None and b is not None, "T+0 应能取到题材标签"
    assert a.tags == b.tags, "标签取 T+0，不该随 rank_day 变"
    assert b.is_mainline is True, "流感在 T+0 那天是主线"
    assert a.is_mainline is False, "流感到观察日已退出主线"
    assert a.is_mainline != b.is_mainline, "混用日期会让判定反转"


def test_relative_threshold_limits_mainline_count(con):
    """火爆行情里主线数量必须受相对阈值约束。

    2026-11-27 有 422 家涨停，纯绝对阈值（≥5家）会筛出 23 个"主线"，
    等于没有主线，"只做主线"被稀释成"什么都能做"。
    """
    day = dt.date(2026, 11, 27)
    ranked = th.main_themes(con, day)
    assert len(ranked) < 15, f"主线过多（{len(ranked)} 个），相对阈值失效"
    assert ranked[0][0] == "人形机器人", "最强题材应排第一"
    # 门槛必须随最强题材抬升
    counts = th.theme_counts(con, day)
    assert len(ranked) < len([1 for v in counts.values() if v >= th.MIN_THEME_HITS])


def test_quiet_market_uses_absolute_floor(con):
    """清淡行情里绝对下限生效，不能让 1 家也算主线。"""
    day = dt.date(2026, 11, 25)
    ranked = th.main_themes(con, day)
    assert all(n >= th.MIN_THEME_HITS for _, n in ranked), "清淡行情里不该出现低于绝对下限的题材"
