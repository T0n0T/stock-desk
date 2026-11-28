"""LLM 层与人格层的契约测试。

不打真实网络——用假客户端验证结构和降级行为。
真调用在 scripts/try_llm.py 里手工跑。
"""

from __future__ import annotations

import datetime as dt

import pytest

from qr.agents.base import get_investor
from qr.agents.memory import MemoryEntry, format_memory, recall, remember
from qr.contracts import Budget, Candidate, DbEvidence, MarketContext, Security, Stance


def _cand(extra: dict | None = None) -> Candidate:
    ev = [DbEvidence(table="t", field="close_qfq", value=10.0,
                     trade_date=dt.date(2026, 11, 27))]
    for k, v in (extra or {}).items():
        ev.append(DbEvidence(table="t", field=k, value=v, trade_date=dt.date(2026, 11, 27)))
    return Candidate(
        security=Security(ts_code="000001.SZ", name="测试", industry="测试行业"),
        score=0.1,
        context=MarketContext(trade_date=dt.date(2026, 11, 27), universe_size=5000,
                              db_evidence=tuple(ev)),
    )


class FakeLlm:
    """假客户端：按预设返回，或按需抛错。"""

    def __init__(self, payload: dict | None = None, error: Exception | None = None):
        self.payload = payload
        self.error = error
        self.calls = 0

    def complete_json(self, *, model, system, user, schema, **kw):
        self.calls += 1
        if self.error:
            raise self.error
        import json

        return schema.model_validate(json.loads(json.dumps(self.payload)))


def test_system_prompt_contains_soul_and_skill():
    w = get_investor("buffett")
    sp = w.build_system_prompt()
    assert "我是谁" in sp or "找生意的人" in sp, "soul 未注入"
    assert "分析流程" in sp, "skill 未注入"
    assert "不许编造" in sp, "硬约束缺失"


def test_llm_path_marks_llm_called():
    payload = {"stance": "neutral", "conviction": 90,
               "thesis": "证据只有收盘价 10.0，无法判断生意", "risks": [],
               "kb_claims": []}
    w = get_investor("buffett", llm=FakeLlm(payload))
    d = w.judge(_cand({"gain_20d": 0.6}))
    assert d.llm_called is True
    assert d.stance is Stance.NEUTRAL


def test_llm_conviction_capped_when_no_financials(monkeypatch):
    """财报取不到时，模型给 90 分也必须压到纪律上限。

    现在财报走 TSP API，正常情况有数据；这里模拟"取不到"，
    验证封顶逻辑仍然生效（不许在没证据时过度自信）。
    """
    from qr.agents.buffett import BuffettInvestor
    from qr.data import fundamentals as fu_mod

    monkeypatch.setattr(fu_mod, "evidence_for_prompt", lambda *a, **k: [])
    payload = {"stance": "bullish", "conviction": 90,
               "thesis": "涨得好", "risks": [], "kb_claims": []}
    w = get_investor("buffett", llm=FakeLlm(payload))
    d = w.judge(_cand({"gain_20d": 0.1}))
    assert d.conviction <= BuffettInvestor.CAP_WITHOUT_FUNDAMENTALS


def test_llm_failure_falls_back_and_marks_degraded():
    """LLM 挂了必须退规则层，且写明原因——不许静默假装成功。"""
    w = get_investor("buffett", llm=FakeLlm(error=RuntimeError("网络断了")))
    d = w.judge(_cand({"gain_20d": 0.6}))
    assert d.llm_called is False
    assert d.degraded_reason and "LLM 失败" in d.degraded_reason


def test_budget_exhausted_skips_llm():
    fake = FakeLlm({"stance": "neutral", "conviction": 50, "thesis": "x"})
    w = get_investor("buffett", llm=fake)
    w.budget = Budget(max_llm_calls=0)
    d = w.judge(_cand({"gain_20d": 0.1}))
    assert fake.calls == 0, "预算耗尽时不该调用 LLM"
    assert d.degraded_reason is not None


def test_memory_append_and_recall(tmp_path, monkeypatch):
    import qr.agents.memory as mem_mod

    monkeypatch.setattr(mem_mod, "MEMORY_DIR", tmp_path)
    e1 = MemoryEntry(investor="t", ts_code="000001.SZ", trade_date=dt.date(2026, 1, 1),
                     stance="bullish", conviction=70, thesis="第一条")
    e2 = MemoryEntry(investor="t", ts_code="000001.SZ", trade_date=dt.date(2026, 1, 2),
                     stance="bearish", conviction=30, thesis="第二条")
    mem_mod.remember(e1)
    mem_mod.remember(e2)
    got = mem_mod.recall("t", "000001.SZ")
    assert len(got) == 2
    assert got[0].thesis == "第一条"


def test_memory_respects_before_for_backtest(tmp_path, monkeypatch):
    """回测防未来函数：只看得到早于当日的历史。"""
    import qr.agents.memory as mem_mod

    monkeypatch.setattr(mem_mod, "MEMORY_DIR", tmp_path)
    for i, day in enumerate([dt.date(2026, 1, 1), dt.date(2026, 1, 2), dt.date(2026, 1, 3)]):
        mem_mod.remember(MemoryEntry(investor="t", ts_code="000001.SZ", trade_date=day,
                                     stance="neutral", conviction=50, thesis=f"第{i}条"))
    got = mem_mod.recall("t", "000001.SZ", before=dt.date(2026, 1, 3))
    assert len(got) == 2, "不该看到当天的记忆"
    assert all(e.trade_date < dt.date(2026, 1, 3) for e in got)


def test_format_memory_empty_returns_blank():
    assert format_memory([]) == ""
