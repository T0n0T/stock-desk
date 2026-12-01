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
