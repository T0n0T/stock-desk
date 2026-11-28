"""舆情层与反思层测试。

舆情依赖 tushare token 与权限；不可用时跳过。
重点锁两个坑：
1. tushare 日期必须 YYYYMMDD，带横线会静默忽略区间
2. 反思层要把"低信心的错"判为 unlucky，不能当失误
"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.agents.memory import MemoryEntry
from qr.agents import reflect as rf
from qr.data import sentiment as sent


@pytest.fixture(scope="module")
def tushare_ok():
    ok, msg = sent.available()
    if not ok:
        pytest.skip(f"tushare 不可用: {msg}")
    return True


# ───────────── 舆情 ─────────────


def test_date_format_is_yyyymmdd():
    """tushare 日期不带横线。带横线不会报错，而是静默忽略区间——极难发现。"""
    assert sent._d(dt.date(2026, 11, 25)) == "20261125"
    assert "-" not in sent._d(dt.date(2026, 1, 5))


def test_collect_returns_weighted_items(tushare_ok):
    b = sent.collect("600519.SH", dt.date(2026, 11, 27), lookback_days=30)
    assert not b.failed_sources, f"取数失败: {b.failed_sources}"
    if b.items:
        # 一手(1) 应排在二手(2) 前
        weights = [it.weight for it in b.items]
        assert weights == sorted(weights), "未按可信度排序"


def test_collect_respects_as_of(tushare_ok):
    """防未来函数：不许出现 as_of 之后的记录。"""
    as_of = dt.date(2026, 11, 27)
    b = sent.collect("600519.SH", as_of, lookback_days=30)
    for it in b.items:
        assert it.day <= as_of, f"出现未来记录 {it.day} > {as_of}"


def test_format_distinguishes_empty_and_failed():
    empty = sent.SentimentBundle()
    assert sent.format_for_prompt(empty) == "", "完全无数据时不该造噪音"
    failed = sent.SentimentBundle(failed_sources=["anns_d"])
    out = sent.format_for_prompt(failed)
    assert "取数失败" in out, "失败必须显式写出来"


# ───────────── 反思 ─────────────


def test_low_conviction_wrong_is_unlucky():
    """低信心判断错不算失误——否则会把随机性当能力问题。"""
    verdict, lesson = rf._judge("bullish", 40, -0.10)
    assert verdict == "unlucky"
    assert lesson and "信心仅" in lesson


def test_high_conviction_wrong_is_wrong():
    verdict, _ = rf._judge("bullish", 85, -0.10)
    assert verdict == "wrong"


def test_correct_direction_is_correct():
    assert rf._judge("bullish", 80, 0.12)[0] == "correct"
    assert rf._judge("bearish", 80, -0.12)[0] == "correct"


def test_small_move_not_counted_as_correct():
    """方向对但幅度极小，不算判断成功。"""
    assert rf._judge("bullish", 80, 0.005)[0] == "unlucky"


def test_neutral_with_big_move_is_wrong():
    """看清不是免责——大幅波动说明有信号被忽略。"""
    assert rf._judge("neutral", 50, 0.15)[0] == "wrong"


def test_insufficient_when_no_data():
    assert rf._judge("bullish", 80, None)[0] == "insufficient"


def test_summary_hit_rate_excludes_luck():
    class _R:
        def __init__(self, v):
            self.verdict = v

    rs = [_R("correct"), _R("wrong"), _R("unlucky"), _R("insufficient")]
    s = rf.summary(rs)  # type: ignore[arg-type]
    assert s["hit_rate_excl_luck"] == 0.5, "命中率只算 correct/wrong"
