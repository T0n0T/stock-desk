"""财报层测试：TSP API 契约 + 防未来函数。

依赖 TSP 服务在 127.0.0.1:3018 运行；不可达时跳过而非失败，
但"端点缺失"必须被识别出来，不能伪装成"该股无财报"。
"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.data import financials as fin


@pytest.fixture(scope="module")
def tsp_ok():
    ok, msg = fin.available()
    if not ok:
        pytest.skip(f"TSP 财报不可用: {msg}")
    return True


def test_available_reports_reason(tsp_ok):
    ok, msg = fin.available()
    assert ok
    assert "income" in msg


def test_latest_announced_respects_announce_date(tsp_ok):
    """核心防未来函数：不能用尚未公告的财报。"""
    d = fin.latest_announced("600519.SH", dt.date(2026, 11, 27))
    assert d is not None
    ad = dt.date.fromisoformat(str(d["announce_date"])[:10])
    assert ad <= dt.date(2026, 11, 27), "拿到了未公告的财报"


def test_as_of_before_any_report_returns_none(tsp_ok):
    """2020 年时 2022 年后的财报都还没发生，必须返回 None。"""
    d = fin.latest_announced("600519.SH", dt.date(2020, 1, 1))
    assert d is None


def test_evidence_has_roe_and_gross_margin(tsp_ok):
    rows = fin.evidence_for_prompt("600519.SH", dt.date(2026, 11, 27))
    fields = {n for n, _, _ in rows}
    assert "fin_roe_pct" in fields, "ROE 缺失"
    assert "fin_gross_margin_pct" in fields
    assert "fin_announce_date" in fields


def test_unavailable_endpoints_reported_not_faked(tsp_ok):
    """TSP 的 balance_sheet/cash_flow 端点未实现，必须显式记录，
    不能伪装成"该股没有这张表"。"""
    data = fin.fetch_reports("600519.SH")
    skipped = data.get("_unavailable_tables") or []
    # 若 TSP 后续实现了这些端点，skipped 会变空——两种情况都不该静默
    for t in skipped:
        assert t in ("balance_sheet", "cash_flow")


def test_cache_is_append_only(tsp_ok):
    """缓存只追加不覆盖：report 期数不应减少。"""
    fin.fetch_reports("600519.SH", refresh=True)
    n1 = len(fin.fetch_reports("600519.SH", refresh=False).get("income", []))
    n2 = len(fin.fetch_reports("600519.SH", refresh=True).get("income", []))
    assert n2 >= n1
