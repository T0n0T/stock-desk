"""WS1–WS5 证据链增强确定性测试。

覆盖范围：
- WS1：基础投影补全（quote OHLCV/市值/换手、fundamentals FCF 年报/5Y/TTM 分离与 total_mv_wan、
  zuoshou 三态分歧断板日判定、InvestorTools.watch(source_refs)、router_summary 预算口径一致）；
- WS2：Tushare 短线微观结构（limit_list_d / hm_detail / top_list / top_inst）时点边界与逐源诊断；
- WS3：PDF 公告/研报安全解析（域名白名单、私网 IP SSRF 拦截、非 PDF 魔数、pdfinfo/pdftotext 正常解析与缓存、
  published_at > as_of 拒绝）；
- WS4：SourceObservation 逐源观测透传（sentiment / microstructure / PDF / web_search -> AnalysisBrief ->
  EvidencePackage -> compact_report）；
- WS5：DeepSeek Search/Fetch 与 Bocha 兼容适配器（128 字符上限与 before:<as_of+1d> 构造、本地二次硬过滤
  published_at <= as_of 丢弃无日期/未来条目、预算与去重缓存、角色工具隔离仅限 researcher）。
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from stock_desk.contracts import AnalysisBrief, DbEvidence, EvidenceTier, SourceObservation
from stock_desk.investor.models import InvestorScope
from stock_desk.research import documents, fundamentals, microstructure, pools
from stock_desk.research.web_search import (
    BochaSearchProvider,
    DeepSeekSearchProvider,
    WebSearchService,
    build_deepseek_query,
    parse_published_date,
)
from stock_desk.tools.investor_tools import investor_tools
from stock_desk.tools.research_tools import ResearchData, research_tools
from stock_desk.tools.router_tools import _brief, router_tools

DAY = dt.date(2026, 11, 27)


# ─────────────────────────── WS1 ───────────────────────────


def test_ws1_classify_break_day_three_states():
    assert pools.classify_break_day(10.0, 9.5, -2.0) == "negative_body"
    assert pools.classify_break_day(9.5, 9.8, -3.5) == "down_close_fake_yang"
    assert pools.classify_break_day(10.0, 10.5, 2.0) == "none"
    assert pools.classify_break_day(None, 10.0, -1.0) == "none"


def test_ws1_compute_fcf_ttm_and_annual_separation():
    rows = [
        {
            "end_date": "20240930",
            "ann_date": "20241028",
            "n_cashflow_act": 80.0,
            "c_pay_acq_const_fiolta": 20.0,
        },
        {
            "end_date": "20241231",
            "ann_date": "20250420",
            "n_cashflow_act": 120.0,
            "c_pay_acq_const_fiolta": 30.0,
        },
        {
            "end_date": "20250930",
            "ann_date": "20251029",
            "n_cashflow_act": 100.0,
            "c_pay_acq_const_fiolta": 25.0,
        },
    ]
    # TTM = 2025Q3(75) + 2024FY(90) - 2024Q3(60) = 105
    assert fundamentals._compute_fcf_ttm(rows) == pytest.approx(105.0)

    # 缺少上年同期累计时保守返回 None
    incomplete = [r for r in rows if r["end_date"] != "20240930"]
    assert fundamentals._compute_fcf_ttm(incomplete) is None

    # 最新一期本身是年报时直接等于年报 FCF
    annual_only = [rows[1]]
    assert fundamentals._compute_fcf_ttm(annual_only) == pytest.approx(90.0)


def test_ws1_fundamentals_projects_total_mv_and_fcf_variants(monkeypatch):
    snap = fundamentals.Fundamentals(
        ts_code="600519.SH",
        as_of=DAY,
        latest={"end_date": "20260930", "ann_date": "20261028"},
        fcf=500e8,
        fcf_annual_latest=500e8,
        fcf_5y_sum=2100e8,
        fcf_ttm=540e8,
        fcf_yield_pct=2.5,
        fcf_ttm_yield_pct=2.7,
        total_mv_wan=200_000_000.0,
        pe_ttm=20.0,
    )
    monkeypatch.setattr(fundamentals, "fetch", lambda code, day: snap)
    monkeypatch.setattr(fundamentals, "pe_quantile", lambda code, day: 25.0)
    monkeypatch.setattr(fundamentals, "pe_history", lambda code, day: (25.0, 5))

    facts = {f.field: f.value for f in ResearchData(DAY).financials("600519.SH")}
    assert facts["total_mv_wan"] == 200_000_000.0
    assert facts["fcf_annual_latest"] == 500e8
    assert facts["fcf_5y_sum"] == 2100e8
    assert facts["fcf_ttm"] == 540e8
    assert facts["fcf_ttm_yield_pct"] == 2.7
    assert facts["fund_total_mv_wan"] == 200_000_000.0
    assert facts["fund_fcf_ttm_yi"] == 540.0


def test_ws1_investor_watch_accepts_source_refs(tmp_path):
    from stock_desk.investor.models import PolicyContext
    from stock_desk.roles.loader import load_roles
    from stock_desk.store.repository import InvestorRepository
    from stock_desk.store.sqlite import StateStore
    from stock_desk.tools.investor_tools import InvestorTools

    store = StateStore(tmp_path / "state.sqlite3", temporary_replay=True)
    repo = InvestorRepository(store)
    defn = load_roles()["buffett"].definition()
    scope = InvestorScope(
        investor=defn.investor,
        account_id=defn.account_id,
        strategy_version=defn.strategy_version,
    )
    ctx = PolicyContext(scope=scope, as_of=DAY)
    pkg = repo.import_evidence(
        ctx,
        "600519.SH",
        source_refs=("run:demo",),
        idempotency_key="pkg-1",
        available_on=DAY,
    )
    tools = InvestorTools(defn, DAY, store)
    ev = tools.watch(
        "600519.SH",
        True,
        reason="跟踪自由现金流",
        source_refs=(f"evidence:{pkg.package_id}",),
        idempotency_key="watch-1",
    )
    assert ev.source_refs == (f"evidence:{pkg.package_id}",)


# ─────────────────────────── WS2 ───────────────────────────


class _FakeMicroPro:
    def limit_list_d(self, **kwargs):
        return pd.DataFrame(
            [
                {
                    "trade_date": "20261127",
                    "ts_code": "000001.SZ",
                    "limit": "U",
                    "fd_amount": 1.2e8,
                    "open_times": 1,
                    "first_time": "093512",
                    "last_time": "101200",
                    "up_stat": "3/3",
                    "limit_times": 3,
                },
                # 未来日期必须被剔除
                {
                    "trade_date": "20261130",
                    "ts_code": "000001.SZ",
                    "limit": "U",
                    "fd_amount": 9.9e8,
                    "open_times": 0,
                },
            ]
        )

    def hm_detail(self, **kwargs):
        return pd.DataFrame(
            [
                {
                    "trade_date": "20261127",
                    "ts_code": "000001.SZ",
                    "hm_name": "作手新一",
                    "buy_amount": 8.0e7,
                    "sell_amount": 1.0e7,
                    "net_amount": 7.0e7,
                }
            ]
        )

    def top_list(self, **kwargs):
        return pd.DataFrame([])  # 成功但当日未上榜 -> success_empty

    def top_inst(self, **kwargs):
        raise RuntimeError("抱歉，您没有接口访问权限")


def test_ws2_microstructure_filters_future_and_records_observations():
    bundle = microstructure.collect("000001.SZ", DAY, pro=_FakeMicroPro())

    assert len(bundle.limit_events) == 1
    assert bundle.limit_events[0].trade_date == DAY
    assert bundle.limit_events[0].fd_amount == pytest.approx(1.2e8)
    assert len(bundle.hot_money) == 1
    assert bundle.hot_money[0].hm_name == "作手新一"

    obs_by_src = {o.source: o for o in bundle.observations}
    assert obs_by_src["tushare.limit_list_d"].status == "success_nonempty"
    assert obs_by_src["tushare.limit_list_d"].raw_count == 2
    assert obs_by_src["tushare.limit_list_d"].item_count == 1
    assert obs_by_src["tushare.hm_detail"].status == "success_nonempty"
    assert obs_by_src["tushare.top_list"].status == "success_empty"
    assert obs_by_src["tushare.top_inst"].status == "permission_denied"
    assert "tushare.top_inst" in bundle.failed_sources

    ev_by_field = {e.field: e for e in bundle.to_evidence()}
    assert ev_by_field["fd_amount"].value == pytest.approx(1.2e8)
    assert ev_by_field["fd_amount"].source_tier == EvidenceTier.PRIMARY
    assert ev_by_field["hm_names"].value == "作手新一"


# ─────────────────────────── WS3 ───────────────────────────


def test_ws3_pdf_parser_blocks_unlisted_domain_and_future_date(tmp_path):
    parser = documents.DocumentParser(cache_dir=tmp_path, resolve_dns=False)

    blocked = parser.parse_pdf("https://evil.example.com/a.pdf", as_of=DAY)
    assert blocked.observation is not None
    assert blocked.observation.status == "permission_denied"

    future = parser.parse_pdf(
        "https://static.cninfo.com.cn/finalpage/2026-12-01/future.pdf",
        as_of=DAY,
        published_at=dt.date(2026, 12, 1),
    )
    assert future.observation is not None
    assert future.observation.status == "date_filtered_empty"
    assert future.to_evidence() == ()


def test_ws3_pdf_parser_blocks_non_pdf_magic_and_parses_real_pdf(tmp_path, monkeypatch):
    bad_parser = documents.DocumentParser(
        cache_dir=tmp_path,
        resolve_dns=False,
        http_get=lambda url: b"<html>not a pdf</html>",
    )
    bad = bad_parser.parse_pdf("https://static.cninfo.com.cn/bad.pdf", as_of=DAY)
    assert bad.observation is not None
    assert bad.observation.status == "parse_failed"

    # 模拟合法 PDF 字节 + stub pdfinfo / pdftotext，验证哈希缓存与分段读取
    calls = {"download": 0, "pdftotext": 0}

    def fake_get(url: str) -> bytes:
        calls["download"] += 1
        return b"%PDF-1.4" + b"\x0a%fake-pdf-body-for-unit-test\x0a"

    def fake_pdfinfo(path: Path, *, timeout: float) -> int:
        return 3

    def fake_pdftotext(path: Path, *, max_pages: int, timeout: float) -> str:
        calls["pdftotext"] += 1
        sep = chr(10)
        return (f"2026年第三季度报告{sep}营业收入同比增长25%。{sep}") * 40

    monkeypatch.setattr(documents, "_run_pdfinfo", fake_pdfinfo)
    monkeypatch.setattr(documents, "_run_pdftotext", fake_pdftotext)

    parser = documents.DocumentParser(
        cache_dir=tmp_path,
        resolve_dns=False,
        chunk_chars=200,
        http_get=fake_get,
    )
    url = "https://static.cninfo.com.cn/finalpage/2026-10-29/demo.pdf"
    parsed = parser.parse_pdf(
        url,
        as_of=DAY,
        title="三季报公告",
        published_at=dt.date(2026, 10, 29),
        tier=EvidenceTier.PRIMARY,
    )
    assert parsed.observation is not None
    assert parsed.observation.status == "success_nonempty"
    assert parsed.page_count == 3
    assert len(parsed.chunks) >= 2
    chunk0 = parser.read_chunk(parsed, 0)
    assert "营业收入同比增长25%" in chunk0["text"]

    evs = parsed.to_evidence(ts_code="600519.SH")
    assert len(evs) == 1
    assert evs[0].source_tier == EvidenceTier.PRIMARY
    assert evs[0].published_at == dt.date(2026, 10, 29)
    assert parsed.doc_id in evs[0].source_refs

    # 新实例命中磁盘 txt 缓存，不再重复调用 pdftotext
    parser2 = documents.DocumentParser(
        cache_dir=tmp_path,
        resolve_dns=False,
        chunk_chars=200,
        http_get=fake_get,
    )
    parsed2 = parser2.parse_pdf(
        url, as_of=DAY, title="三季报公告", published_at=dt.date(2026, 10, 29)
    )
    assert parsed2.doc_id == parsed.doc_id
    assert calls["pdftotext"] == 1


def test_ws3_pdf_parser_blocks_ssrf_private_ip(monkeypatch, tmp_path):
    monkeypatch.setattr(
        documents.socket,
        "getaddrinfo",
        lambda host, port: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )
    parser = documents.DocumentParser(cache_dir=tmp_path, resolve_dns=True)
    res = parser.parse_pdf("https://static.cninfo.com.cn/a.pdf", as_of=DAY)
    assert res.observation is not None
    assert res.observation.status == "permission_denied"
    assert "non-public IP" in (res.error or "")


def test_ws3_pdf_cache_keeps_per_call_evidence_metadata(tmp_path, monkeypatch):
    calls = {"download": 0, "pdftotext": 0}

    def fake_get(url: str) -> bytes:
        calls["download"] += 1
        return b"%PDF-1.4\nmetadata-cache-test"

    def fake_pdfinfo(path: Path, *, timeout: float) -> int:
        return 1

    def fake_pdftotext(path: Path, *, max_pages: int, timeout: float) -> str:
        calls["pdftotext"] += 1
        return "同一 PDF 正文内容"

    monkeypatch.setattr(documents, "_run_pdfinfo", fake_pdfinfo)
    monkeypatch.setattr(documents, "_run_pdftotext", fake_pdftotext)
    parser = documents.DocumentParser(
        cache_dir=tmp_path,
        resolve_dns=False,
        http_get=fake_get,
    )
    url = "https://static.cninfo.com.cn/shared.pdf"

    announcement = parser.parse_pdf(
        url,
        as_of=DAY,
        title="公司公告",
        tier=EvidenceTier.PRIMARY,
    )
    report_date = dt.date(2026, 11, 20)
    research_report = parser.parse_pdf(
        url,
        as_of=DAY,
        title="卖方研报",
        published_at=report_date,
        tier=EvidenceTier.SECONDARY,
    )

    assert announcement.title == "公司公告"
    assert research_report.title == "卖方研报"
    assert research_report.tier == EvidenceTier.SECONDARY
    assert research_report.published_at == report_date
    evidence = research_report.to_evidence()[0]
    assert evidence.trade_date == report_date
    assert evidence.source_tier == EvidenceTier.SECONDARY
    assert calls == {"download": 1, "pdftotext": 1}


# ─────────────────────────── WS4 & WS5 ───────────────────────────


def test_ws5_deepseek_query_enforces_128_char_limit_and_before_as_of():
    long_q = "贵州茅台 自由现金流 经销商打款 渠道库存 茅台酒批价 " * 10
    built = build_deepseek_query(
        long_q,
        DAY,
        after=dt.date(2026, 10, 1),
        sites=("cninfo.com.cn", "sse.com.cn"),
    )
    assert len(built) <= 128
    assert "before:2026-11-28" in built
    assert "after:2026-10-01" in built
    assert "site:cninfo.com.cn" in built


def test_ws5_parse_published_date_variants():
    assert parse_published_date("2026-11-27T08:30:00Z") == DAY
    assert parse_published_date("2026-11-27") == DAY
    assert parse_published_date("20261127") == DAY
    assert parse_published_date("2026年11月27日") == DAY
    assert parse_published_date("invalid") is None


def test_ws5_deepseek_primary_and_bocha_fallback_with_local_as_of_filter():
    ds_calls: list[dict] = []

    def fake_ds_post(url: str, headers: dict, payload: dict) -> dict:
        ds_calls.append({"url": url, "payload": payload})
        if url.endswith("/fetch"):
            return {
                "title": "深挖公告",
                "content": "公司三季度在手订单饱满。",
                "date": "2026-11-20",
            }
        return {
            "results": [
                {
                    "title": "有效历史新闻",
                    "url": "https://finance.sina.com.cn/valid",
                    "summary": "历史有效摘要",
                    "date": "2026-11-26",
                    "authority": 4,
                    "rerank_score": 0.91,
                },
                {
                    "title": "未来新闻（必须过滤）",
                    "url": "https://finance.sina.com.cn/future",
                    "summary": "未来泄露",
                    "date": "2026-11-28",
                },
                {
                    "title": "无日期新闻（必须过滤）",
                    "url": "https://finance.sina.com.cn/nodate",
                    "summary": "无日期",
                },
            ]
        }

    def fake_bocha_post(url: str, headers: dict, payload: dict) -> dict:
        return {
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "博查历史新闻",
                            "url": "https://eastmoney.com/b1",
                            "summary": "博查摘要",
                            "siteName": "东方财富",
                            "datePublished": "2026-11-25T10:00:00+08:00",
                        },
                        {
                            "name": "博查未来新闻",
                            "url": "https://eastmoney.com/b2",
                            "summary": "未来",
                            "datePublished": "2026-12-01T10:00:00+08:00",
                        },
                    ]
                }
            }
        }

    ds = DeepSeekSearchProvider(api_key="test-ds-key", http_post=fake_ds_post)
    bocha = BochaSearchProvider(api_key="test-bocha-key", http_post=fake_bocha_post)
    service = WebSearchService(primary=ds, fallback=bocha, max_search_calls=2, max_fetch_calls=1)

    # 1. 默认走 DeepSeek 主后端，并过滤掉未来和无日期条目
    res1 = service.search("华胜天成 算力订单", DAY, count=5)
    assert res1.provider == "deepseek"
    assert len(res1.hits) == 1
    assert res1.hits[0].title == "有效历史新闻"
    assert res1.dropped_future_or_undated == 2
    assert res1.observation is not None
    assert res1.observation.status == "success_nonempty"

    # 2. 相同查询命中内存缓存，不消耗额外预算
    res1_cached = service.search("华胜天成 算力订单", DAY, count=5)
    assert res1_cached is res1
    assert service.used_search_calls == 1

    # 3. 显式切换 Bocha 兼容后端
    res2 = service.search("华胜天成 算力订单", DAY, count=5, provider="bocha")
    assert res2.provider == "bocha"
    assert len(res2.hits) == 1
    assert res2.hits[0].title == "博查历史新闻"
    assert res2.dropped_future_or_undated == 1

    # 4. 超出预算返回 permission_denied
    res3 = service.search("另一条新查询", DAY, count=5)
    assert res3.observation is not None
    assert res3.observation.status == "permission_denied"
    assert "预算已耗尽" in (res3.observation.detail or "")

    # 5. DeepSeek Fetch 正常抓取并遵守 as_of
    fetched = service.fetch("https://finance.sina.com.cn/valid", DAY)
    assert fetched.observation is not None
    assert fetched.observation.status == "success_nonempty"
    assert len(fetched.to_evidence(ts_code="600410.SH")) == 1
    assert fetched.to_evidence(ts_code="600410.SH")[0].source_tier == EvidenceTier.TERTIARY


def test_ws5_fetch_cache_key_includes_caller_published_date():
    class FetchProvider:
        name = "deepseek"

        def __init__(self):
            self.calls = 0

        def is_configured(self):
            return True

        def fetch(self, url):
            self.calls += 1
            return "页面标题", "网页正文", None

    provider = FetchProvider()
    service = WebSearchService(primary=provider, max_fetch_calls=2)
    url = "https://example.com/article"
    first_date = dt.date(2026, 11, 25)
    second_date = dt.date(2026, 11, 26)

    first = service.fetch(url, DAY, published_at=first_date)
    second = service.fetch(url, DAY, published_at=second_date)

    assert first.published_at == first_date
    assert second.published_at == second_date
    assert second.to_evidence()[0].trade_date == second_date
    assert provider.calls == 2


def test_ws4_and_ws5_tool_isolation_and_observation_propagation(tmp_path):
    from stock_desk.roles.loader import load_roles
    from stock_desk.store.sqlite import StateStore
    from stock_desk.tools.investor_tools import InvestorTools

    # 网络搜索、微观结构与 PDF 解析工具仅出现在 researcher 工具面，绝不暴露给 investor 或 router
    researcher_only = {
        "stock_microstructure",
        "parse_announcement_pdf",
        "read_document",
        "web_search",
        "web_fetch",
    }
    res_names = {
        fn.__name__
        for fn in research_tools(ResearchData(DAY), {"quality_screen"}, lambda *a, **k: None, {})
    }
    store = StateStore(tmp_path / "iso.sqlite3")
    defn = load_roles()["buffett"].definition()
    bound = InvestorTools(defn, DAY, store)
    inv_names = {fn.__name__ for fn in investor_tools(bound, dict, lambda d: d)}
    rtr_names = {fn.__name__ for fn in router_tools(lambda: None)}

    assert researcher_only.issubset(res_names)
    assert researcher_only.isdisjoint(inv_names)
    assert researcher_only.isdisjoint(rtr_names)

    # 验证 AnalysisBrief 的 source_observations 投影到 router compact_report
    brief = AnalysisBrief(
        agent="researcher",
        ts_code="600519.SH",
        trade_date=DAY,
        summary="测试摘要",
        db_evidence=(
            DbEvidence(
                table="tushare.limit_list_d",
                field="fd_amount",
                value=1.2e8,
                trade_date=DAY,
                source_tier=EvidenceTier.PRIMARY,
            ),
        ),
        source_observations=(
            SourceObservation(
                source="tushare.anns_d",
                status="success_empty",
                item_count=0,
                raw_count=0,
                as_of=DAY,
            ),
            SourceObservation(
                source="web_search.deepseek",
                status="success_nonempty",
                item_count=2,
                raw_count=3,
                as_of=DAY,
            ),
        ),
        llm_called=True,
    )
    compact = _brief(brief)
    assert len(compact["source_observations"]) == 2
    assert compact["source_observations"][0]["status"] == "success_empty"
    assert compact["source_observations"][1]["source"] == "web_search.deepseek"
