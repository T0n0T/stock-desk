import datetime as dt
import math

from stock_desk.research import fundamentals
from stock_desk.tools.research_tools import ResearchData

DAY = dt.date(2026, 11, 27)
CODE = "301391.SZ"


def _snapshot() -> fundamentals.Fundamentals:
    return fundamentals.Fundamentals(
        ts_code=CODE,
        as_of=DAY,
        latest={"end_date": "20260930", "ann_date": "20261029"},
        pe_ttm=884.0,
        pb=3.0,
        dv_ttm=0.14,
    )


def _facts(monkeypatch, years: int) -> dict:
    monkeypatch.setattr(fundamentals, "fetch", lambda code, day: _snapshot())
    monkeypatch.setattr(fundamentals, "pe_quantile", lambda code, day: 92.3)
    monkeypatch.setattr(fundamentals, "pe_history", lambda code, day: (92.3, years))
    return {fact.field: fact.value for fact in ResearchData(DAY).financials(CODE)}


def test_short_pe_history_is_not_marked_consistent(monkeypatch):
    facts = _facts(monkeypatch, years=0)

    assert facts["pe_quantile_5y"] == 92.3
    assert facts["pe_history_years"] == 0
    assert facts["pe_basis_consistent"] == "false"


def test_full_pe_history_is_marked_consistent(monkeypatch):
    facts = _facts(monkeypatch, years=5)

    assert facts["pe_history_years"] == 5
    assert facts["pe_basis_consistent"] == "true"


def test_nonfinite_financial_value_is_omitted(monkeypatch):
    snapshot = _snapshot()
    snapshot.latest = {
        "end_date": "20260930",
        "ann_date": "20261029",
        "roe": float("nan"),
        "netprofit_margin": float("inf"),
    }
    monkeypatch.setattr(fundamentals, "fetch", lambda code, day: snapshot)
    monkeypatch.setattr(fundamentals, "pe_quantile", lambda code, day: None)
    monkeypatch.setattr(fundamentals, "pe_history", lambda code, day: None)

    facts = {fact.field: fact.value for fact in ResearchData(DAY).financials(CODE)}

    assert "fund_roe_pct" not in facts
    assert "fund_netprofit_margin_pct" not in facts
    assert all(not isinstance(value, float) or math.isfinite(value) for value in facts.values())


class _CountingData:
    as_of = DAY

    def __init__(self):
        self.calls = []

    def environment(self):
        self.calls.append("environment")
        return {}

    def candidates(self, pool):
        self.calls.append(("pool", pool))
        return {}

    def quote(self, code):
        self.calls.append(("quote", code))
        return ()

    def financials(self, code):
        self.calls.append(("financials", code))
        return ()

    def sentiment(self, code):
        self.calls.append(("sentiment", code))
        return {}, (), ()

    def microstructure(self, code, *, lookback_days=5):
        self.calls.append(("microstructure", code, lookback_days))
        return {}, (), ()

    def macro(self):
        self.calls.append("macro")
        return {}


def test_read_only_tools_return_cached_results_without_refetching():
    from stock_desk.tools.research_tools import research_tools

    data = _CountingData()
    tools = {
        fn.__name__: fn
        for fn in research_tools(data, {"quality_screen"}, lambda *args, **kwargs: None, {})
    }

    tools["market_environment"]()
    tools["market_environment"]()
    tools["candidate_pool"]("quality_screen")
    tools["candidate_pool"]("quality_screen")
    tools["stock_quote"](CODE)
    tools["stock_quote"](CODE)
    tools["stock_fundamentals"](CODE)
    tools["stock_fundamentals"](CODE)
    tools["stock_sentiment"](CODE)
    tools["stock_sentiment"](CODE)
    tools["stock_microstructure"](CODE)
    tools["stock_microstructure"](CODE)
    tools["macro_news"]()
    tools["macro_news"]()

    assert data.calls == [
        "environment",
        ("pool", "quality_screen"),
        ("quote", CODE),
        ("financials", CODE),
        ("sentiment", CODE),
        ("microstructure", CODE, 5),
        "macro",
    ]


def test_quality_screen_candidates_include_market_temperature_evidence(monkeypatch):
    import contextlib

    import polars as pl

    from stock_desk.research import pools, sentiment_cycle, stock_cache

    fake_cycle = sentiment_cycle.MarketCycle(
        trade_date=DAY,
        limit_up_count=87,
        max_board=6,
        limit_up_ma5=169.2,
        above_ma5=False,
        board_chg=0,
        phase="launch",
        breadth_note="退潮次日全市场强修复，情绪重新启动",
        up_count=3802,
        down_count=1598,
        up_ratio=0.6821,
        limit_down_count=1,
        median_pct_chg=0.90,
        prev_cold=False,
    )
    fake_df = pl.DataFrame(
        [
            {
                "ts_code": CODE,
                "name": "贵州茅台",
                "close": 1481.78,
                "pe_ttm": 20.5,
                "valuation_score": 88.0,
            }
        ]
    )

    @contextlib.contextmanager
    def _fake_connect():
        yield object()

    monkeypatch.setattr(stock_cache, "connect", _fake_connect)
    monkeypatch.setattr(stock_cache, "data_is_ready", lambda con, day: True)
    monkeypatch.setattr(sentiment_cycle, "assess", lambda con, day: fake_cycle)
    monkeypatch.setattr(pools, "pool_for", lambda pool, con, day, top_n=10: fake_df)

    cands = ResearchData(DAY, top_n=1).candidates("quality_screen")
    assert CODE in cands
    _, facts, _ = cands[CODE]
    fields = {f.field: f.value for f in facts}
    assert fields["mkt_phase"] == "launch"
    assert fields["mkt_up_ratio"] == 0.6821
    assert fields["mkt_limit_up_count"] == 87
    assert fields["mkt_limit_down_count"] == 1
    assert fields["mkt_median_pct_chg"] == 0.90
