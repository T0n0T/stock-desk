"""Tests for Phase 1 (cross-day memory, plan lifecycle, follow-up routing) and Phase 2 (overnight + premarket)."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from test_harness_deepagents import DAY, OTHER_CODE, ScriptedModel

from stock_desk.broker.models import OrderStatus
from stock_desk.broker.service import PaperBroker
from stock_desk.broker.store import BrokerStore
from stock_desk.contracts import DbEvidence, JobStatus, SourceObservation
from stock_desk.harness.runner import run_harness
from stock_desk.investor.models import InvestorScope, PolicyContext
from stock_desk.ledger.models import CashFlow
from stock_desk.ledger.service import PaperLedger
from stock_desk.policy.evidence import facts_from_evidence
from stock_desk.research.overnight import (
    ASIAN_INDEXES_ENABLED_FROM,
    DEFAULT_GLOBAL_INDICES,
    GlobalIndexQuote,
    OvernightBrief,
    OvernightCollector,
    resolve_proxy,
)
from stock_desk.research.web_search import SearchHit, WebSearchBundle, WebSearchService
from stock_desk.roles.loader import load_roles
from stock_desk.store.repository import InvestorRepository
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools

NEXT_DAY = DAY + dt.timedelta(days=1)
CODE_A = OTHER_CODE  # 300750.SZ
CODE_B = "600519.SH"
INVESTOR = "yangjia"
SCOPE = InvestorScope(investor=INVESTOR, account_id="yangjia-paper", strategy_version="1")


def _yangjia_def():
    return load_roles()[INVESTOR].definition()


def _clock(day: dt.date, hour: int = 16):
    return lambda: dt.datetime.combine(day, dt.time(hour, 0), tzinfo=dt.UTC)


def _seed_plan(
    store: StateStore,
    *,
    day: dt.date,
    code: str = CODE_A,
    run_id: str = "run-seed",
    plan_key: str = "plan-1",
):
    repo = InvestorRepository(store)
    evidence = (
        DbEvidence(table="stock_stk_factor_pro", field="mkt_phase", value="launch", trade_date=day),
        DbEvidence(
            table="stock_stk_factor_pro", field="theme_is_mainline", value=True, trade_date=day
        ),
        DbEvidence(table="stock_stk_factor_pro", field="board_height", value=3, trade_date=day),
        DbEvidence(table="stock_stk_factor_pro", field="dist_ma5_pct", value=0.01, trade_date=day),
    )
    ctx = PolicyContext(
        scope=SCOPE,
        as_of=day,
        facts=facts_from_evidence(evidence, trusted_feed=True),
    )
    with store.transaction():
        repo.import_evidence(
            ctx,
            code,
            source_refs=(f"run:{run_id}",),
            idempotency_key=f"ev:{run_id}:{code}",
            available_on=day,
            clock=_clock(day),
        )
    tools = InvestorTools(_yangjia_def(), day, store, clock=_clock(day))
    plan_event = tools.save_plan(
        code,
        run_ref=f"run:{run_id}",
        observation_conditions=["次日放量承接不破5日线"],
        invalidation_conditions=["跌破5日线或情绪转退潮"],
        idempotency_key=plan_key,
    )
    return plan_event


# ---------------------------------------------------------------------------
# Phase 1: Plan lifecycle & ToolState memory projection
# ---------------------------------------------------------------------------


def test_plan_lifecycle_projection_and_point_in_time(tmp_path):
    db = tmp_path / "state.sqlite3"
    with StateStore(db, temporary_replay=True) as store:
        plan = _seed_plan(store, day=DAY, code=CODE_A)

        # On DAY, plan is active in ToolState
        day_tools = InvestorTools(_yangjia_def(), DAY, store, clock=_clock(DAY))
        state_day = day_tools.state()
        assert len(state_day.active_plans) == 1
        assert state_day.active_plans[0].plan_event_id == plan.event_id
        assert state_day.active_plans[0].status == "active"

        # On NEXT_DAY, mark deferred -> still in active_plans with updated status
        next_tools = InvestorTools(_yangjia_def(), NEXT_DAY, store, clock=_clock(NEXT_DAY))
        next_tools.update_plan_status(
            CODE_A,
            plan.event_id,
            "deferred",
            reason="外盘波动，延后观察",
            idempotency_key="upd-defer",
            next_review_date=NEXT_DAY + dt.timedelta(days=1),
        )
        state_next = next_tools.state()
        assert len(state_next.active_plans) == 1
        assert state_next.active_plans[0].status == "deferred"
        assert state_next.active_plans[0].status_reason == "外盘波动，延后观察"

        # Point-in-time check: DAY view still sees original 'active' status
        assert day_tools.state().active_plans[0].status == "active"

        # Mark invalidated -> removed from active_plans on NEXT_DAY, still append-only in history
        next_tools.update_plan_status(
            CODE_A,
            plan.event_id,
            "invalidated",
            reason="收盘有效跌破5日线",
            idempotency_key="upd-inv",
        )
        assert next_tools.state().active_plans == ()
        kinds = [e.kind for e in next_tools.history(CODE_A).events]
        assert kinds == ["plan", "plan_status", "plan_status"]


def test_update_plan_status_rejects_past_review_date_and_unknown_plan(tmp_path):
    db = tmp_path / "state.sqlite3"
    with StateStore(db, temporary_replay=True) as store:
        plan = _seed_plan(store, day=DAY, code=CODE_A)
        next_tools = InvestorTools(_yangjia_def(), NEXT_DAY, store, clock=_clock(NEXT_DAY))

        with pytest.raises(ValueError, match="past"):
            next_tools.update_plan_status(
                CODE_A,
                plan.event_id,
                "deferred",
                reason="bad date",
                idempotency_key="bad-date",
                next_review_date=DAY,
            )

        with pytest.raises(ValueError, match="not uniquely visible"):
            next_tools.update_plan_status(
                CODE_A,
                "event-nonexistent",
                "invalidated",
                reason="missing",
                idempotency_key="bad-ref",
            )


# ---------------------------------------------------------------------------
# Phase 1: Cross-day follow-up universe routing in harness daily mode
# ---------------------------------------------------------------------------


class _EmptyPoolFollowUpResearch:
    """Day T+1 has empty new pool, but CODE_A is a follow-up target from Day T."""

    def __init__(self, day: dt.date):
        self.as_of = day
        self.quoted: list[str] = []

    def candidates(self, pool: str):
        assert pool == "yangjia_emotion_pool"
        return {}

    def quote(self, ts_code: str):
        self.quoted.append(ts_code)
        return (
            DbEvidence(table="stock_daily", field="close", value=18.5, trade_date=self.as_of),
            DbEvidence(
                table="stock_stk_factor_pro",
                field="dist_ma5_pct",
                value=-0.04,
                trade_date=self.as_of,
            ),
            DbEvidence(
                table="stock_stk_factor_pro", field="mkt_phase", value="ebb", trade_date=self.as_of
            ),
        )


class _FollowUpScriptedModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, stock_desk_tools=(), **kwargs):
        system = messages[0].text
        previous = [m for m in messages if isinstance(m, ToolMessage)]
        last = previous[-1] if previous else None

        def call(name, **args):
            return {"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"}

        calls = []
        if "阶段 invest。" in system:
            if not last:
                calls = [call("task", subagent_type=INVESTOR, description="复核存量预案并决策")]
        elif "candidate_pool" in stock_desk_tools:
            if not last:
                calls = [call("candidate_pool", pool="yangjia_emotion_pool")]
            elif last.name == "candidate_pool":
                calls = [call("follow_up_targets")]
            elif last.name == "follow_up_targets":
                calls = [call("stock_quote", ts_code=CODE_A)]
            elif last.name == "stock_quote":
                calls = [call("save_analysis", ts_code=CODE_A, summary="存量预案跟踪：跌破5日线")]
        elif "assigned_research" in stock_desk_tools:
            if not last:
                calls = [call("state")]
            elif last.name == "state":
                state_data = json.loads(last.text)
                plan_id = state_data["active_plans"][0]["plan_event_id"]
                calls = [
                    call(
                        "update_plan_status",
                        ts_code=CODE_A,
                        plan_event_id=plan_id,
                        status="invalidated",
                        reason="跌破5日线且情绪退潮",
                        idempotency_key="close-plan-t1",
                    )
                ]
            elif last.name == "update_plan_status":
                calls = [call("assigned_research")]
            elif last.name == "assigned_research":
                calls = [
                    call(
                        "record_decision",
                        ts_code=CODE_A,
                        stance="bearish",
                        conviction=30,
                        thesis="跌破5日线触发预案失效",
                    )
                ]
        else:
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                stock_desk_tools=stock_desk_tools,
                **kwargs,
            )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="ok", tool_calls=calls))]
        )


def test_daily_follow_up_wakes_investor_and_closes_prior_plan_when_pool_is_empty(tmp_path):
    db = tmp_path / "state.sqlite3"
    with StateStore(db, temporary_replay=True) as store:
        _seed_plan(store, day=DAY, code=CODE_A)

    research = _EmptyPoolFollowUpResearch(NEXT_DAY)
    report = run_harness(
        NEXT_DAY,
        investors=(INVESTOR,),
        mode="daily",
        state_db=db,
        model=_FollowUpScriptedModel(),
        research_data=research,
        temporary_replay=True,
        clock=_clock(NEXT_DAY),
    )

    assert report.source_run.status == JobStatus.DONE
    assert research.quoted == [CODE_A]
    assert len(report.source_run.briefs) == 1
    assert report.source_run.briefs[0].ts_code == CODE_A
    assert len(report.source_run.decisions) == 1
    assert report.source_run.decisions[0].ts_code == CODE_A

    with StateStore(db, read_only=True) as store:
        state_after = InvestorTools(_yangjia_def(), NEXT_DAY, store, clock=_clock(NEXT_DAY)).state()
        assert state_after.active_plans == ()
        assert len(state_after.recent_decisions) == 1
        assert state_after.recent_decisions[0].ts_code == CODE_A


class _FollowUpWithFactorEvidenceResearch(_EmptyPoolFollowUpResearch):
    """Provides follow_up_evidence for non-pool follow-up targets without embedding them in quote."""

    def __init__(self, day: dt.date):
        super().__init__(day)
        self.follow_up_calls: list[tuple[str, str]] = []

    def quote(self, ts_code: str):
        self.quoted.append(ts_code)
        return (
            DbEvidence(
                table="stock_stk_factor_pro", field="close_qfq", value=19.53, trade_date=self.as_of
            ),
            DbEvidence(
                table="stock_stk_factor_pro", field="pct_chg", value=13.22, trade_date=self.as_of
            ),
            DbEvidence(
                table="stock_stk_factor_pro",
                field="turnover_rate",
                value=32.94,
                trade_date=self.as_of,
            ),
        )

    def follow_up_evidence(self, pool: str, ts_code: str):
        self.follow_up_calls.append((pool, ts_code))
        return (
            DbEvidence(
                table="stock_limit_list_ths",
                field="mkt_phase",
                value="climax",
                trade_date=self.as_of,
            ),
            DbEvidence(
                table="stock_limit_list_ths",
                field="mkt_limit_up_count",
                value=228,
                trade_date=self.as_of,
            ),
            DbEvidence(
                table="stock_limit_list_ths", field="mkt_max_board", value=8, trade_date=self.as_of
            ),
            DbEvidence(
                table="stock_stk_factor_pro",
                field="dist_ma5_pct",
                value=0.1393,
                trade_date=self.as_of,
            ),
            DbEvidence(
                table="stock_stk_factor_pro",
                field="theme_is_mainline",
                value=True,
                trade_date=self.as_of,
            ),
            DbEvidence(
                table="stock_stk_factor_pro", field="board_height", value=3, trade_date=self.as_of
            ),
            DbEvidence(
                table="stock_stk_factor_pro",
                field="recent_lu_count",
                value=3,
                trade_date=self.as_of,
            ),
        )


class _FactorSheetCheckModel(_FollowUpScriptedModel):
    captured_factor_sheet: dict | None = None

    def _generate(self, messages, stop=None, run_manager=None, stock_desk_tools=(), **kwargs):
        previous = [m for m in messages if isinstance(m, ToolMessage)]
        last = previous[-1] if previous else None

        def call(name, **args):
            return {"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"}

        if "assigned_research" in stock_desk_tools:
            if last and last.name == "assigned_research":
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="ok",
                                tool_calls=[call("read_factor_sheet", ts_code=CODE_A)],
                            )
                        )
                    ]
                )
            if last and last.name == "read_factor_sheet":
                self.captured_factor_sheet = json.loads(last.text)
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="ok",
                                tool_calls=[
                                    call(
                                        "record_decision",
                                        ts_code=CODE_A,
                                        stance="neutral",
                                        conviction=45,
                                        thesis="高潮期观察，不追高",
                                    )
                                ],
                            )
                        )
                    ]
                )
            if last and last.name == "record_decision":
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content="ok", tool_calls=[]))]
                )
        return super()._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            stock_desk_tools=stock_desk_tools,
            **kwargs,
        )


def test_follow_up_target_populates_factor_sheet_without_pool_hit(tmp_path):
    db = tmp_path / "state.sqlite3"
    with StateStore(db, temporary_replay=True) as store:
        _seed_plan(store, day=DAY, code=CODE_A)

    research = _FollowUpWithFactorEvidenceResearch(NEXT_DAY)
    model = _FactorSheetCheckModel()
    report = run_harness(
        NEXT_DAY,
        investors=(INVESTOR,),
        mode="daily",
        state_db=db,
        model=model,
        research_data=research,
        temporary_replay=True,
        clock=_clock(NEXT_DAY),
    )

    assert report.source_run.status == JobStatus.DONE
    assert research.follow_up_calls == [("yangjia_emotion_pool", CODE_A)]
    assert model.captured_factor_sheet is not None
    by_id = {row["factor_id"]: row for row in model.captured_factor_sheet["factors"]}
    assert by_id["mkt_phase"]["status"] == "ok"
    assert by_id["mkt_phase"]["label"] == "climax"
    assert by_id["mkt_limit_up_count"]["value"] == 228.0
    assert by_id["mkt_max_board"]["value"] == 8.0
    assert by_id["dist_ma5_pct"]["status"] == "ok"
    assert by_id["dist_ma5_pct"]["value"] == pytest.approx(0.1393)
    assert by_id["theme_is_mainline"]["label"] == "true"
    assert by_id["board_height"]["value"] == 3.0
    assert by_id["recent_lu_count"]["value"] == 3.0


def test_evaluate_follow_up_metrics_in_memory_duckdb_no_lookahead():
    import duckdb

    from stock_desk.research.pools import evaluate_follow_up_metrics

    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE stock_stk_factor_pro (
            ts_code VARCHAR,
            trade_date DATE,
            open_qfq DOUBLE,
            close_qfq DOUBLE,
            pct_chg DOUBLE,
            vol DOUBLE,
            amount DOUBLE,
            turnover_rate DOUBLE,
            volume_ratio DOUBLE
        );
        CREATE TABLE stock_limit_list_ths (
            trade_date DATE,
            ts_code VARCHAR,
            limit_type VARCHAR,
            tag VARCHAR,
            lu_desc VARCHAR
        );
        """
    )
    days = [
        dt.date(2026, 11, 24),
        dt.date(2026, 11, 25),
        dt.date(2026, 11, 26),
        dt.date(2026, 11, 27),
        dt.date(2026, 11, 30),
        dt.date(2026, 12, 1),  # future day — must never leak
    ]
    bars = [
        # (date, open, close, pct_chg, amount, turnover, vol_ratio)
        (days[0], 10.0, 11.0, 10.0, 500_000.0, 12.0, 1.5),
        (days[1], 11.0, 12.1, 10.0, 600_000.0, 14.0, 1.6),
        (days[2], 12.5, 11.8, -2.48, 700_000.0, 18.0, 1.8),  # break day: open=12.5
        (days[3], 11.7, 12.0, 1.69, 550_000.0, 15.0, 1.3),
        (days[4], 12.1, 12.8, 6.67, 800_000.0, 20.0, 1.9),  # rebound >= 12.5
        (days[5], 12.8, 14.0, 9.38, 900_000.0, 22.0, 2.0),  # future
    ]
    for d, o, c, pct, amt, turn, vr in bars:
        con.execute(
            "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ["000001.SZ", d, o, c, pct, 1000.0, amt, turn, vr],
        )
    # Mainline theme 'AI应用' across 6 limit-up entries on days[0..1], including 000001.SZ
    for idx in range(5):
        con.execute(
            "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', '首板', 'AI应用')",
            [days[0], f"00010{idx}.SZ"],
        )
    con.execute(
        "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', '首板', 'AI应用')",
        [days[0], "000001.SZ"],
    )
    con.execute(
        "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', '2天2板', 'AI应用')",
        [days[1], "000001.SZ"],
    )
    # Future limit-up on Dec 1 — must be ignored when as_of=2026-11-30
    con.execute(
        "INSERT INTO stock_limit_list_ths VALUES (?, ?, '涨停池', '5天5板', '未来题材')",
        [days[5], "000001.SZ"],
    )

    zs = evaluate_follow_up_metrics(con, days[4], "000001.SZ", pool="zuoshou_rebound_pool")
    assert zs["theme_is_mainline"] is True
    assert zs["recent_lu_count"] == 2
    assert zs["board_height"] == 2
    assert zs["break_date"] == days[2].isoformat()
    assert zs["break_open"] == 12.5
    assert zs["rebound_confirmed"] is True
    assert zs["rebound_over_break_pct"] == pytest.approx(2.4)
    assert zs["dist_ma5_pct"] is not None
    assert "未来题材" not in str(zs.get("theme_matched", ""))

    yj = evaluate_follow_up_metrics(con, days[4], "000001.SZ", pool="yangjia_emotion_pool")
    assert yj["theme_is_mainline"] is True
    assert yj["board_height"] == 2
    assert yj["recent_lu_count"] == 2
    assert yj["dist_ma5_pct"] is not None
    con.close()


# ---------------------------------------------------------------------------
# Phase 2: OvernightCollector (Yahoo Finance + cls.cn anti-lookahead)
# ---------------------------------------------------------------------------


def test_resolve_proxy_env_precedence(monkeypatch):
    monkeypatch.delenv("STOCK_DESK_HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("STOCK_DESK_DISABLE_DEFAULT_PROXY", raising=False)

    assert resolve_proxy() == "http://192.168.2.8:7890"
    assert resolve_proxy("") is None
    assert resolve_proxy("http://127.0.0.1:8080") == "http://127.0.0.1:8080"

    monkeypatch.setenv("STOCK_DESK_DISABLE_DEFAULT_PROXY", "1")
    assert resolve_proxy() is None

    monkeypatch.setenv("STOCK_DESK_HTTP_PROXY", "http://10.0.0.1:7890")
    assert resolve_proxy() == "http://10.0.0.1:7890"


def test_deferred_asian_indices_start_on_next_monday():
    symbols = {symbol for symbol, _ in DEFAULT_GLOBAL_INDICES}
    assert {"XIN9.FGI", "FXI"} <= symbols

    collector = OvernightCollector(indices=DEFAULT_GLOBAL_INDICES)
    before_activation = collector._enabled_indices(
        ASIAN_INDEXES_ENABLED_FROM - dt.timedelta(days=1)
    )
    after_activation = collector._enabled_indices(ASIAN_INDEXES_ENABLED_FROM)

    assert {symbol for symbol, _ in before_activation}.isdisjoint({"XIN9.FGI", "FXI"})
    assert {"XIN9.FGI", "FXI"} <= {symbol for symbol, _ in after_activation}


def test_deferred_asian_indices_are_not_requested_before_activation():
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        symbol = request.url.path.rsplit("/", 1)[-1]
        requested.append(symbol)
        return httpx.Response(
            200,
            json={
                "chart": {
                    "result": [
                        {
                            "meta": {"exchangeTimezoneName": "America/New_York"},
                            "timestamp": [
                                int(dt.datetime(2026, 12, 3, 14, 30, tzinfo=dt.UTC).timestamp())
                            ],
                            "indicators": {"quote": [{"close": [100.0]}]},
                        }
                    ]
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    collector = OvernightCollector(http_client=client)
    collector.fetch_global_indices(dt.date(2026, 12, 4))

    assert "XIN9.FGI" not in requested
    assert "FXI" not in requested


def test_asian_indices_are_requested_on_activation_date():
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(
            200,
            json={
                "chart": {
                    "result": [
                        {
                            "meta": {"exchangeTimezoneName": "America/New_York"},
                            "timestamp": [
                                int(dt.datetime(2026, 12, 3, 14, 30, tzinfo=dt.UTC).timestamp()),
                                int(dt.datetime(2026, 12, 4, 14, 30, tzinfo=dt.UTC).timestamp()),
                            ],
                            "indicators": {"quote": [{"close": [100.0, 101.0]}]},
                        }
                    ]
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    collector = OvernightCollector(http_client=client)
    collector.fetch_global_indices(ASIAN_INDEXES_ENABLED_FROM)

    assert "XIN9.FGI" in requested
    assert "FXI" in requested


def test_overnight_collector_filters_future_yahoo_bars_and_cls_news():
    as_of = dt.date(2026, 11, 27)
    # Build timestamps: 11-25, 11-26 (valid prior US close), and 11-27 (must be filtered as future!)
    ts_25 = int(dt.datetime(2026, 11, 25, 14, 30, tzinfo=dt.UTC).timestamp())
    ts_26 = int(dt.datetime(2026, 11, 26, 14, 30, tzinfo=dt.UTC).timestamp())
    ts_27 = int(dt.datetime(2026, 11, 27, 14, 30, tzinfo=dt.UTC).timestamp())

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "chart": {
                    "result": [
                        {
                            "meta": {"exchangeTimezoneName": "America/New_York"},
                            "timestamp": [ts_25, ts_26, ts_27],
                            "indicators": {
                                "quote": [
                                    {
                                        "close": [100.0, 97.0, 105.0],
                                        "high": [101.0, 99.0, 106.0],
                                        "low": [99.0, 96.0, 104.0],
                                    }
                                ]
                            },
                        }
                    ]
                }
            },
        )

    class _FakeSearchService(WebSearchService):
        def search(self, query, as_of, *, count=6, after=None, sites=(), provider="auto"):
            assert sites == ("cls.cn",)
            return WebSearchBundle(
                query=query,
                effective_query=query,
                as_of=as_of,
                provider="deepseek",
                hits=[
                    SearchHit(
                        title="美股科技股大跌，中概承压",
                        url="https://www.cls.cn/detail/1",
                        snippet="纳指隔夜收跌3%",
                        site_name="财联社",
                        published_at=dt.date(2026, 11, 27),
                        provider="deepseek",
                    ),
                    SearchHit(
                        title="未来文章不应保留",
                        url="https://www.cls.cn/detail/2",
                        snippet="future",
                        site_name="财联社",
                        published_at=dt.date(2026, 11, 28),
                        provider="deepseek",
                    ),
                    SearchHit(
                        title="过期旧闻不应保留",
                        url="https://www.cls.cn/detail/3",
                        snippet="stale",
                        site_name="财联社",
                        published_at=dt.date(2026, 11, 20),
                        provider="deepseek",
                    ),
                ],
                raw_count=3,
                observation=SourceObservation(
                    source="web_search.deepseek",
                    status="success_nonempty",
                    item_count=1,
                    raw_count=3,
                    as_of=as_of,
                ),
            )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    collector = OvernightCollector(
        indices=(("^IXIC", "纳斯达克综合"),),
        http_client=client,
        search_service=_FakeSearchService(),
    )
    brief = collector.collect(as_of)

    assert len(brief.global_indices) == 1
    q = brief.global_indices[0]
    assert q.trade_date == dt.date(2026, 11, 26)
    assert q.close == 97.0
    assert q.pct_chg == pytest.approx(-3.0)
    assert len(brief.cls_news) == 1
    assert brief.cls_news[0].url == "https://www.cls.cn/detail/1"
    # Observation recorded that the 11-27 bar was filtered out
    yahoo_obs = next(o for o in brief.observations if o.source == "yahoo.^IXIC")
    assert yahoo_obs.detail == "dropped_future=1"
    assert yahoo_obs.raw_count == 3


# ---------------------------------------------------------------------------
# Phase 2: --mode premarket auto-cancels working buy orders on deferred/invalidated
# ---------------------------------------------------------------------------


class _PremarketScriptedModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, stock_desk_tools=(), **kwargs):
        system = messages[0].text
        previous = [m for m in messages if isinstance(m, ToolMessage)]
        last = previous[-1] if previous else None

        def call(name, **args):
            return {"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"}

        calls = []
        if "阶段 premarket。" in system:
            if not last:
                calls = [
                    call("task", subagent_type=INVESTOR, description="盘前复核未结案预案与挂单")
                ]
        elif "overnight_brief" in stock_desk_tools:
            if not last:
                calls = [call("state")]
            elif last.name == "state":
                calls = [call("overnight_brief")]
            elif last.name == "overnight_brief":
                state_data = json.loads(previous[0].text)
                plan_id = state_data["active_plans"][0]["plan_event_id"]
                calls = [
                    call(
                        "update_plan_status",
                        ts_code=CODE_A,
                        plan_event_id=plan_id,
                        status="invalidated",
                        reason="隔夜纳指大跌3%，开盘情绪预期转冷，取消低吸计划",
                        idempotency_key="premarket-invalidate-1",
                    )
                ]
        else:
            return super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                stock_desk_tools=stock_desk_tools,
                **kwargs,
            )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="ok", tool_calls=calls))]
        )


def test_premarket_mode_auto_cancels_working_buy_order_on_invalidated_plan(tmp_path):
    state_db = tmp_path / "state.sqlite3"
    broker_db = tmp_path / "broker.sqlite3"

    # Seed Day T: cash deposit, evidence, plan, passing buy audit, and working GTC broker order
    with StateStore(state_db, temporary_replay=True) as store, BrokerStore(broker_db) as bstore:
        ledger = PaperLedger(store)
        with store.transaction():
            ledger.cash(SCOPE, CashFlow(trade_date=DAY, amount="100000"), key="seed")
        plan = _seed_plan(store, day=DAY, code=CODE_A, run_id="run-t")
        # Also import a decision package (required by yangjia buy policy)
        from stock_desk.contracts import Decision, Stance
        from stock_desk.policy.evidence import context_from_decision

        dec = Decision(
            agent=INVESTOR,
            ts_code=CODE_A,
            trade_date=DAY,
            stance=Stance.BULLISH,
            conviction=75,
            thesis="主线启动龙头",
            llm_called=True,
        )
        dec_ref = f"decision:run-t:{INVESTOR}:{CODE_A}"
        with store.transaction():
            InvestorRepository(store).import_evidence(
                context_from_decision(dec, SCOPE),
                CODE_A,
                source_refs=(dec_ref,),
                idempotency_key=dec_ref,
                available_on=DAY,
                clock=_clock(DAY),
            )
        tools = InvestorTools(_yangjia_def(), DAY, store, clock=_clock(DAY), broker_store=bstore)
        audit = tools.record_action(
            CODE_A,
            "buy",
            "主线启动试错",
            source_refs=("run:run-t", dec_ref, f"plan:{plan.event_id}"),
            quantity=100,
            limit_price=Decimal(10),
            idempotency_key="buy-t",
        )
        assert audit.check.status in {"pass", "review_required"}
        broker = PaperBroker(bstore, ledger)
        order = broker.submit_from_audit(
            audit,
            submitted_on=DAY,
            tif="gtc",
            review_note="test premarket seed" if audit.check.status == "review_required" else None,
        )
        assert order.status == OrderStatus.WORKING

    # Run Day T+1 premarket with synthetic negative overnight brief
    brief = OvernightBrief(
        as_of=NEXT_DAY,
        global_indices=(
            GlobalIndexQuote(
                symbol="^IXIC",
                name="纳斯达克综合",
                trade_date=DAY,
                close=23000.0,
                prev_close=23711.0,
                pct_chg=-3.0,
            ),
        ),
        cls_news=(
            SearchHit(
                title="纳指隔夜大跌3%",
                url="https://www.cls.cn/detail/999",
                snippet="科技股普遍回调",
                published_at=NEXT_DAY,
                provider="deepseek",
            ),
        ),
    )

    report = run_harness(
        NEXT_DAY,
        investors=(INVESTOR,),
        mode="premarket",
        state_db=state_db,
        broker_db=broker_db,
        model=_PremarketScriptedModel(),
        temporary_replay=True,
        clock=_clock(NEXT_DAY, hour=9),
        overnight_brief=brief,
    )
    assert report.source_run.status == JobStatus.DONE

    # Verify host auto-cancelled the working buy order and closed the plan
    with StateStore(state_db, read_only=True) as store, BrokerStore(broker_db) as bstore:
        state_after = InvestorTools(
            _yangjia_def(), NEXT_DAY, store, clock=_clock(NEXT_DAY, hour=9), broker_store=bstore
        ).state()
        assert state_after.active_plans == ()
        assert state_after.broker is not None
        assert state_after.broker.working_orders == ()
        assert state_after.broker.reserved_cash == Decimal(0)
        orders = bstore.orders(NEXT_DAY, scope=SCOPE)
        assert len(orders) == 1
        assert orders[0].status == OrderStatus.CANCELLED
        assert "premarket plan invalidated" in (orders[0].reason or "")
