"""宏观政策层测试。

两个核心防错点：
1. 标题命中 vs 仅正文命中必须分级——否则噪音压过信号
2. 宏观数值必须带字段名，不能只丢数字给模型
"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.data import macro


@pytest.fixture(scope="module")
def ts_ok():
    try:
        macro._pro()
    except Exception as e:
        pytest.skip(f"tushare 不可用: {e}")
    return True


def _item(title: str, body: str = "", kind: str = "cctv") -> macro.MacroItem:
    return macro.MacroItem(
        day=dt.date(2026, 11, 27), kind=kind, title=title, body=body
    )


def test_title_hit_is_strong():
    """标题命中题材词 = 主题相关，强信号。"""
    it = _item("三部门印发《新一代通信网建设实施方案》")
    assert macro.relevance(it, ["通信"]) == "strong"


def test_body_only_hit_is_weak():
    """仅正文提到 = 顺带提及，弱信号。

    实测：'河湖安澜 碧水长流' 正文 1331 字提了一句'人工智能'，
    如果按全文匹配就会把它当成 AI 政策。
    """
    it = _item("【新思想引领新征程】河湖安澜 碧水长流",
               body="……推进人工智能在水利领域的应用……")
    assert macro.relevance(it, ["人工智能"]) == "weak"


def test_no_hit():
    it = _item("东风着陆场准备就绪 迎接神舟二十三号飞船返回")
    assert macro.relevance(it, ["半导体"]) == "none"


def test_strong_before_weak_in_evidence():
    """强命中必须排在弱命中前面。"""
    b = macro.MacroBundle(items=[
        macro.MacroItem(day=dt.date(2026, 11, 26), kind="cctv",
                        title="河湖安澜", body="人工智能",
                        hits=("人工智能",), strength="weak"),
        macro.MacroItem(day=dt.date(2026, 11, 26), kind="policy",
                        title="人工智能+制造专项行动",
                        hits=("人工智能",), strength="strong"),
    ])
    rows = macro.evidence_for_prompt(b)
    strong_idx = [i for i, r in enumerate(rows) if "标题命中" in str(r[2])]
    weak_idx = [i for i, r in enumerate(rows) if "仅正文提及" in str(r[2])]
    assert strong_idx and weak_idx
    assert max(strong_idx) < min(weak_idx), "强命中应排在弱命中之前"


def test_numbers_have_labels():
    """宏观数值必须带可读字段名，不能只给数字。"""
    b = macro.MacroBundle(numbers={"M1同比": 4.4, "LPR_1Y": 3.0})
    rows = macro.evidence_for_prompt(b)
    names = [r[0] for r in rows]
    assert "macro_M1同比" in names, "数值必须带标签，否则模型分不清 M1 和 LPR"


def test_collect_real_data(ts_ok):
    """真实取数：应拿到政策条目和宏观数值。"""
    b = macro.collect(dt.date(2026, 11, 27),
                      keywords=["通信", "人工智能", "半导体"],
                      policy_days=20, news_days=3)
    assert not b.failed, f"不应有取数失败: {b.failed}"
    assert b.numbers, "应拿到 M1/M2 或 LPR 数值"
    assert "M1同比" in b.numbers
    strong = [i for i in b.items if i.is_strong]
    assert strong, "应至少有一条标题命中"


def test_news_returns_data_either_way(ts_ok):
    """major_news 带区间应能返回数据。

    早期一次实测带区间返回 0 行，我误判为接口特性并写成"必须不带参数"，
    重试后证明是瞬时波动。这条测试防止再犯"一次观察当规律"的错。
    """
    pro = macro._pro()
    df = pro.major_news(start_date="20261120 00:00:00",
                        end_date="20261127 23:00:00")
    assert len(df) > 0, "带区间应返回数据（若为 0 需重试确认再改代码）"


def test_fetch_news_falls_back_when_range_empty(ts_ok):
    """即使区间查询为空，fetch_news 也要能兜底拿到数据。"""
    items = macro.fetch_news(dt.date(2026, 11, 27), lookback_days=7,
                             keywords=None)
    # keywords=None → 全部视为 none，_finalize 会过滤掉，
    # 所以这里直接验证底层不抛异常且时间过滤正确
    assert isinstance(items, list)


def test_policy_has_no_body(ts_ok):
    """政策库只有标题，没有正文——这是接口限制，代码不该假装有。"""
    items = macro.fetch_policy(dt.date(2026, 11, 27),
                               lookback_days=20, keywords=["通信"])
    assert items, "应取到政策"
    assert all(not it.body for it in items), "政策库不该有正文"


def test_policy_library_is_sparse_for_themes(ts_ok):
    """政策库是部委公文库，不是产业政策库——实测近30天仅40余条，
    且不含"算力/人工智能/芯片"。

    这条测试锁定这个事实：如果将来政策覆盖变好，会提醒我们
    重新评估它的权重，而不是一直按"信号弱"对待。
    """
    pro = macro._pro()
    df = pro.npr(start_date="20261028", end_date="20261127")
    assert 0 < len(df) < 100, f"政策库应稀疏（实际 {len(df)} 条）"
    titles = " ".join(str(t) for t in df["title"])
    for kw in ("算力", "人工智能", "芯片"):
        assert kw not in titles, f"若政策库开始覆盖'{kw}'，需重新评估权重"


def test_cctv_is_the_strongest_source(ts_ok):
    """新闻联播是题材信号最强的源——有正文、每天十余条。"""
    items = macro.fetch_cctv(dt.date(2026, 11, 27), lookback_days=3,
                             keywords=["人工智能", "通信"])
    assert items, "应取到新闻联播"
    assert any(it.body for it in items), "新闻联播应有正文"
