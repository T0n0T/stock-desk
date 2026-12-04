import datetime as dt
from threading import Barrier, Lock
from time import sleep
from types import SimpleNamespace

import pytest

from stock_desk.contracts import DbEvidence
from stock_desk.harness.delta import PriorReview

DAY = dt.date(2026, 11, 27)


def _ev(field, value, day=DAY):
    return DbEvidence(table="fixture", field=field, value=value, trade_date=day)


def test_delta_evaluator_classifies_new_and_quiet_repeat():
    from stock_desk.harness.delta import DeltaEvaluator

    evaluator = DeltaEvaluator(stale_after=14)
    current = (_ev("close", 100.0), _ev("pe_ttm", 10.0), _ev("pb", 1.0))
    new = evaluator.evaluate("000001.SZ", DAY, current, prior=None)
    assert new.review_mode == "full"
    assert new.reasons == ("new",)

    prior_evidence = tuple(
        fact.model_copy(update={"trade_date": DAY - dt.timedelta(days=1)}) for fact in current
    )
    prior = PriorReview(
        as_of=DAY - dt.timedelta(days=1),
        event_id="event-prior",
        stance="neutral",
        conviction=30,
        thesis="prior judgment",
        evidence=prior_evidence,
    )
    quiet = evaluator.evaluate("000001.SZ", DAY, current, prior=prior)
    assert quiet.review_mode == "carry_forward"
    assert quiet.reasons == ()


def test_delta_evaluator_detects_slow_and_fast_changes():
    from stock_desk.harness.delta import DeltaEvaluator

    evaluator = DeltaEvaluator()
    current = (_ev("close", 104.0), _ev("pe_ttm", 10.6), _ev("pb", 1.0), _ev("roe", 20.0))
    prior_day = DAY - dt.timedelta(days=1)
    prior_evidence = tuple(
        fact.model_copy(update={"trade_date": prior_day})
        for fact in (
            _ev("close", 100.0),
            _ev("pe_ttm", 10.0),
            _ev("pb", 1.0),
            _ev("mkt_phase", "launch"),
        )
    )
    prior = PriorReview(
        as_of=prior_day,
        event_id="event-prior",
        stance="neutral",
        conviction=30,
        thesis="prior judgment",
        evidence=prior_evidence,
    )
    result = evaluator.evaluate("000001.SZ", DAY, current, prior=prior)
    assert result.review_mode == "incremental"
    assert "slow_fingerprint_changed" in result.reasons
    assert "price_move_exceeded" in result.reasons
    assert "valuation_move_exceeded" in result.reasons


def test_delta_fingerprint_covers_financial_aggregates_without_daily_date_noise():
    from stock_desk.harness.delta import DeltaEvaluator

    day_before = DAY - dt.timedelta(days=1)
    fields = ("roe_10y_avg", "gross_margin_avg", "net_margin_avg", "fcf_5y_sum")
    for field in fields:
        previous = _ev(field, 12.0, day_before)
        unchanged = _ev(field, 12.0, DAY)
        changed = _ev(field, 13.0, DAY)

        assert DeltaEvaluator.fingerprint((previous,)) == DeltaEvaluator.fingerprint((unchanged,))
        assert DeltaEvaluator.fingerprint((previous,)) != DeltaEvaluator.fingerprint((changed,))


def test_fund_prefixed_valuation_moves_are_fast_deltas():
    from stock_desk.harness.delta import DeltaEvaluator

    prior_day = DAY - dt.timedelta(days=1)
    prior_evidence = tuple(
        _ev(field, value, prior_day)
        for field, value in (
            ("roe_10y_avg", 18),
            ("fund_pe_ttm", 10),
            ("fund_pb", 1.0),
            ("fund_dv_ttm_pct", 3.0),
            ("fund_fcf_yield_pct", 4.0),
        )
    )
    prior = PriorReview(
        as_of=prior_day,
        event_id="event-prior",
        stance="neutral",
        conviction=30,
        thesis="prior",
        evidence=prior_evidence,
    )
    current = (
        _ev("roe_10y_avg", 18),
        _ev("fund_pe_ttm", 11),
        _ev("fund_pb", 1.0),
        _ev("fund_dv_ttm_pct", 3.0),
        _ev("fund_fcf_yield_pct", 4.0),
    )

    result = DeltaEvaluator().evaluate("000001.SZ", DAY, current, prior=prior)

    assert result.review_mode == "incremental"
    assert "valuation_move_exceeded" in result.reasons
    assert "slow_fingerprint_changed" not in result.reasons


def test_existing_announcements_do_not_trigger_new_announcement_review():
    from stock_desk.harness.delta import DeltaEvaluator

    prior_day = DAY - dt.timedelta(days=1)
    prior_evidence = (
        _ev("roe", 18, prior_day),
        _ev("sentiment_item_0", "previous announcement", prior_day),
    )
    prior = PriorReview(
        as_of=prior_day,
        event_id="event-prior",
        stance="neutral",
        conviction=30,
        thesis="prior",
        evidence=prior_evidence,
    )

    result = DeltaEvaluator().evaluate(
        "000001.SZ", DAY, (_ev("roe", 18), prior_evidence[1]), prior=prior
    )

    assert result.review_mode == "carry_forward"
    missing = DeltaEvaluator().evaluate("000001.SZ", DAY, (_ev("roe", 18),), prior=prior)
    assert missing.reasons == ("slow_fingerprint_changed",)


def test_delta_evaluator_full_gates_and_point_in_time_fingerprint():
    from stock_desk.harness.delta import DeltaEvaluator

    evaluator = DeltaEvaluator(stale_after=14)
    base = (_ev("roe", 18), _ev("close", 100), _ev("pe_ttm", 10))
    prior_day = DAY - dt.timedelta(days=2)
    prior = PriorReview(
        as_of=DAY - dt.timedelta(days=2),
        event_id="event-neutral",
        stance="neutral",
        conviction=30,
        thesis="quiet",
        evidence=tuple(fact.model_copy(update={"trade_date": prior_day}) for fact in base),
    )
    assert evaluator.evaluate("000001.SZ", DAY, base, prior=None).reasons == ("new",)
    assert evaluator.evaluate("000001.SZ", DAY, base, prior=prior, exposed=True).reasons == (
        "has_exposure",
    )
    bullish = prior.__class__(**(prior.__dict__ | {"stance": "bullish"}))
    assert evaluator.evaluate("000001.SZ", DAY, base, prior=bullish).reasons == ("prior_bullish",)
    assert evaluator.evaluate(
        "000001.SZ", DAY, base, prior=prior, prior_actionable=True
    ).reasons == ("prior_actionable",)
    assert evaluator.evaluate(
        "000001.SZ",
        DAY,
        base,
        prior=prior,
        latest_review=prior.__class__(**(prior.__dict__ | {"as_of": DAY - dt.timedelta(days=15)})),
    ).reasons == ("stale",)

    future_roe = _ev("roe", 99, DAY + dt.timedelta(days=1))
    future_roe = future_roe.model_copy(update={"published_at": DAY + dt.timedelta(days=1)})
    clean = evaluator.evaluate("000001.SZ", DAY, base, prior=None)
    with_future = evaluator.evaluate("000001.SZ", DAY, (*base, future_roe), prior=None)
    assert with_future.slow_fingerprint == clean.slow_fingerprint

    fast_only = evaluator.evaluate(
        "000001.SZ",
        DAY,
        (_ev("roe", 18), _ev("close", 104), _ev("pe_ttm", 10)),
        prior=prior,
    )
    assert "slow_fingerprint_changed" not in fast_only.reasons
    assert "price_move_exceeded" in fast_only.reasons


def test_delta_evaluator_announcements_phase_and_pool_are_slow_deltas():
    from stock_desk.harness.delta import DeltaEvaluator

    evaluator = DeltaEvaluator()
    prior_day = DAY - dt.timedelta(days=1)
    old_evidence = tuple(
        fact.model_copy(update={"trade_date": prior_day})
        for fact in (_ev("roe", 18), _ev("close", 100), _ev("mkt_phase", "launch"))
    )
    old = PriorReview(
        as_of=prior_day,
        event_id="event-prior",
        stance="bearish",
        conviction=35,
        thesis="prior",
        evidence=old_evidence,
        pool_member=False,
    )
    new_announcement = _ev("sentiment_item_0", "new announcement").model_copy(
        update={"trade_date": DAY}
    )
    current = (
        _ev("roe", 18),
        _ev("close", 100),
        _ev("mkt_phase", "ebb").model_copy(update={"trade_date": DAY}),
        new_announcement,
    )
    result = evaluator.evaluate("000001.SZ", DAY, current, prior=old, pool_member=True)
    assert result.review_mode == "incremental"
    assert "new_announcements" in result.reasons
    assert "market_phase_changed" in result.reasons
    assert "slow_fingerprint_changed" in result.reasons


def test_named_investor_children_overlap_and_errors_follow_definition_order():
    from stock_desk.harness.runner import _Run

    rendezvous = Barrier(3, timeout=3)

    def invoke(name):
        rendezvous.wait()
        if name != "yangjia":
            raise RuntimeError(name)

    run = object.__new__(_Run)
    run.errors = []
    run.max_workers = 3
    children = [
        {"name": name, "runnable": SimpleNamespace(invoke=lambda *a, n=name, **k: invoke(n))}
        for name in ("zuoshou", "yangjia", "buffett")
    ]
    run._run_children_parallel("invest", children)
    assert run.errors == [
        "invest/zuoshou: RuntimeError: zuoshou",
        "invest/buffett: RuntimeError: buffett",
    ]


def test_named_investor_children_run_concurrently_and_capture_unexpected_errors():
    from stock_desk.harness.runner import _Run

    guard = Lock()
    active = 0
    maximum_active = 0

    def invoke():
        nonlocal active, maximum_active
        with guard:
            active += 1
            maximum_active = max(maximum_active, active)
        sleep(0.08)
        with guard:
            active -= 1
        raise KeyError("isolated")

    run = object.__new__(_Run)
    run.errors = []
    run.max_workers = 3
    children = [
        {"name": name, "runnable": SimpleNamespace(invoke=lambda *a, **k: invoke())}
        for name in ("buffett", "yangjia", "zuoshou")
    ]
    run._run_children_parallel("premarket", children)

    assert maximum_active == 3
    assert run.errors == [
        f"premarket/{name}: KeyError: 'isolated'" for name in ("buffett", "yangjia", "zuoshou")
    ]


def test_parallel_children_share_budget_and_persist_in_definition_order(tmp_path):
    import datetime as dt

    from stock_desk.contracts import AnalysisBrief, FilterHit
    from stock_desk.harness.runner import _Run
    from stock_desk.roles.loader import load_roles
    from stock_desk.store.sqlite import StateStore

    roles = load_roles()
    selected = ["zuoshou", "buffett", "yangjia"]
    definitions = [roles[name].definition() for name in selected]
    day = dt.date.today()
    clock = lambda: dt.datetime.combine(day, dt.time(18), tzinfo=dt.UTC)
    with StateStore(tmp_path / "threaded.sqlite", threaded=True) as store:
        run = _Run(None, roles, definitions, store, None, day, clock, 20, False)
        brief = AnalysisBrief(
            agent="researcher",
            ts_code="600519.SH",
            trade_date=day,
            summary="shared",
            llm_called=True,
        )
        matching = {
            roles[name].pool: ("600519.SH", (), (FilterHit(condition="fixture", passed=True),))
            for name in selected
        }
        run._save_analysis(brief, matching, ())
        rendezvous = Barrier(3, timeout=3)
        active_lock = Lock()
        active = 0
        max_active = 0

        class FakeGraph:
            def __init__(self, name):
                self.name = name

            def invoke(self, *_args, **_kwargs):
                nonlocal active, max_active
                run.budget.consume()
                rendezvous.wait()
                with active_lock:
                    active += 1
                    max_active = max(max_active, active)
                sleep(0.06)
                with active_lock:
                    active -= 1
                bound = run.investors[self.name]
                with run.budget.tool_lock:
                    run._save_decision(bound, "600519.SH", "neutral", 35, self.name, [], [])

        children = [{"name": name, "runnable": FakeGraph(name)} for name in selected]
        run._run_children_parallel("invest", children)

        assert max_active == 3
        assert run.budget.used == 3
        assert tuple(decision.agent for decision in run.report().source_run.decisions) == tuple(
            selected
        )
        assert not run.errors


def test_batch_actions_validate_each_item_and_recompute_trade_rules(tmp_path):
    from test_investor_tools import CODE, toolkit

    from stock_desk.store.sqlite import StateStore
    from stock_desk.tools.investor_tools import investor_tools

    with StateStore(tmp_path / "state.sqlite") as store:
        bound = toolkit(store)
        note = bound.append_note(CODE, "source", idempotency_key="note")
        tools = {fn.__name__: fn for fn in investor_tools(bound, None, None)}
        args = {"ts_code": CODE, "reason": "review", "source_refs": [f"event:{note.event_id}"]}
        outcomes = tools["batch_record_actions"](
            [
                {**args, "action": "observe", "idempotency_key": "observed"},
                {**args, "action": "buy", "idempotency_key": "trade"},
                {**args, "action": "bad", "idempotency_key": "invalid"},
            ]
        )
        assert outcomes["summary"] == {"succeeded": 2, "failed": 1}
        observed, trade = bound.history(CODE).actions
        assert observed.check.status == "pass"
        assert trade.check.status == "blocked"
        assert any(rule.rule_id == "buffett.ability_circle" for rule in trade.check.results)


def test_batch_decisions_validate_items_and_reuse_single_decision_logic(tmp_path):
    from test_investor_tools import CODE, toolkit

    from stock_desk.store.sqlite import StateStore
    from stock_desk.tools.investor_tools import investor_tools

    with StateStore(tmp_path / "state.sqlite") as store:
        bound = toolkit(store)
        tools = {
            fn.__name__: fn
            for fn in investor_tools(
                bound,
                None,
                lambda *_a, **_kw: {"saved": True},
            )
        }
        result = tools["batch_record_decisions"](
            [
                {"ts_code": CODE, "stance": "neutral", "conviction": 35, "thesis": "steady"},
                {"ts_code": CODE, "stance": "bullish", "conviction": 101, "thesis": "invalid"},
            ]
        )
        assert result["summary"] == {"succeeded": 1, "failed": 1}
        assert result["results"][0]["result"] == {"saved": True}


def test_batch_decisions_isolate_runtime_failure_per_item():
    from stock_desk.tools.investor_tools import InvestorTools, _DecisionItem

    calls = []

    def record(**item):
        calls.append(item["ts_code"])
        if item["ts_code"] == "000001.SZ":
            raise RuntimeError("storage unavailable")
        return {"saved": True}

    results = InvestorTools.record_batch(
        [
            {"ts_code": "000001.SZ", "stance": "neutral", "conviction": 20, "thesis": "first"},
            {"ts_code": "000002.SZ", "stance": "neutral", "conviction": 20, "thesis": "second"},
        ],
        _DecisionItem,
        record,
    )

    assert calls == ["000001.SZ", "000002.SZ"]
    assert results["summary"] == {"succeeded": 1, "failed": 1}
    assert results["results"][0]["error"] == "storage unavailable"
    assert results["results"][1]["result"] == {"saved": True}


def test_batch_save_analysis_composes_existing_save_tool():
    from stock_desk.tools.research_tools import research_tools

    saved = []
    data = SimpleNamespace(
        as_of=DAY,
        candidates=lambda _pool: {},
    )
    tools = {
        fn.__name__: fn
        for fn in research_tools(
            data,
            {"quality_screen"},
            lambda brief, matching, extra: (
                saved.append((brief, matching, extra)) or {"saved": True}
            ),
            {},
            follow_up={"000001.SZ": {"reasons": ["active_plan"]}},
        )
    }

    tools["candidate_pool"]("quality_screen")
    result = tools["batch_save_analysis"](
        [
            {"ts_code": "000001.SZ", "summary": 123},
            {"ts_code": "000001.SZ", "summary": "follow-up"},
            {"ts_code": "000001.SZ", "summary": ""},
        ]
    )

    assert result["summary"] == {"succeeded": 1, "failed": 2}
    assert saved[0][0].summary == "follow-up"


def test_carry_forward_is_host_gated_and_records_provenance(tmp_path):
    import datetime as dt

    from stock_desk.contracts import AnalysisBrief, DbEvidence
    from stock_desk.harness.runner import _Run
    from stock_desk.roles.loader import load_roles
    from stock_desk.store.sqlite import StateStore

    next_day = DAY + dt.timedelta(days=1)
    roles = load_roles()
    definition = roles["buffett"].definition()
    db = tmp_path / "state.sqlite"
    with StateStore(db, temporary_replay=True) as store:
        prior_run = _Run(
            None,
            roles,
            [definition],
            store,
            None,
            DAY,
            lambda: dt.datetime.combine(DAY, dt.time(18), tzinfo=dt.UTC),
            10,
            False,
        )
        evidence = (DbEvidence(table="quotes", field="close", value=10.0, trade_date=DAY),)
        prior_run._save_analysis(
            AnalysisBrief(
                agent="researcher",
                ts_code="600519.SH",
                trade_date=DAY,
                summary="source",
                db_evidence=evidence,
                llm_called=True,
            ),
            {"quality_screen": ("600519.SH", evidence, ())},
            (),
        )
        bound = prior_run.investors["buffett"]
        prior_result = prior_run._save_decision(bound, "600519.SH", "neutral", 35, "prior", [], [])

        current_run = _Run(
            None,
            roles,
            [definition],
            store,
            None,
            next_day,
            lambda: dt.datetime.combine(next_day, dt.time(18), tzinfo=dt.UTC),
            10,
            False,
        )
        today_evidence = tuple(
            fact.model_copy(update={"trade_date": next_day}) for fact in evidence
        )
        current_run._save_analysis(
            AnalysisBrief(
                agent="researcher",
                ts_code="600519.SH",
                trade_date=next_day,
                summary="today",
                db_evidence=today_evidence,
                llm_called=True,
            ),
            {"quality_screen": ("600519.SH", today_evidence, ())},
            (),
        )
        current_run.investors["buffett"].state = lambda: SimpleNamespace(
            account=SimpleNamespace(positions=()),
            active_plans=(),
            broker=None,
        )
        assigned = current_run._research_for(bound.scope)["600519.SH"]
        assert assigned["delta"]["review_mode"] == "carry_forward"

        original = current_run.assigned[bound.scope]["600519.SH"]
        changed_brief = original[0].model_copy(
            update={"db_evidence": (original[0].db_evidence[0].model_copy(update={"value": 10.5}),)}
        )
        current_run.assigned[bound.scope]["600519.SH"] = (
            changed_brief,
            original[1],
            original[2],
        )
        with pytest.raises(ValueError, match="not eligible"):
            current_run._carry_forward_decision(
                current_run.investors["buffett"], "600519.SH", prior_result["event_id"]
            )
        current_run.assigned[bound.scope]["600519.SH"] = original

        carried = current_run._carry_forward_decision(
            current_run.investors["buffett"], "600519.SH", prior_result["event_id"]
        )
        events = current_run.investors["buffett"].history("600519.SH").events
        carry_event = next(event for event in events if event.event_id == carried["event_id"])
        assert f"event:{prior_result['event_id']}" in carry_event.source_refs
        action = next(a for a in current_run.investors["buffett"].history("600519.SH").actions)
        assert action.action.action == "observe"
        assert action.check.status == "pass"

        with pytest.raises(ValueError, match="prior decision"):
            current_run._carry_forward_decision(
                current_run.investors["buffett"], "600519.SH", "event-wrong"
            )

        current_run.delta_cache = False
        assert current_run._research_for(bound.scope)["600519.SH"]["delta"]["reasons"] == [
            "delta_disabled",
        ]
        with pytest.raises(ValueError, match="disabled"):
            current_run._carry_forward_decision(
                current_run.investors["buffett"], "600519.SH", prior_result["event_id"]
            )


def test_delta_uses_same_scope_visible_reviews_and_tracks_last_full_review(tmp_path):
    from stock_desk.contracts import AnalysisBrief, FilterHit
    from stock_desk.harness.runner import _Run
    from stock_desk.roles.loader import load_roles
    from stock_desk.store.sqlite import StateStore

    roles = load_roles()
    definition = roles["buffett"].definition()
    code = "600519.SH"
    old_day = DAY - dt.timedelta(days=15)
    recent_day = DAY - dt.timedelta(days=1)
    with StateStore(tmp_path / "state.sqlite", temporary_replay=True) as store:

        def run_for(day, close, *, pooled=True, investor=definition):
            run = _Run(
                None,
                roles,
                [investor],
                store,
                None,
                day,
                lambda: dt.datetime.combine(day, dt.time(18), tzinfo=dt.UTC),
                10,
                False,
            )
            evidence = (_ev("close", close, day),)
            brief = AnalysisBrief(
                agent="researcher",
                ts_code=code,
                trade_date=day,
                summary="review",
                db_evidence=evidence,
                llm_called=True,
            )
            hits = (FilterHit(condition="sample", passed=True),) if pooled else ()
            run._save_analysis(brief, {"quality_screen": (code, evidence, hits)}, ())
            return run, run.investors["buffett"]

        full, bound = run_for(old_day, 100)
        full._save_decision(bound, code, "neutral", 35, "first", [], [])

        recent, bound = run_for(recent_day, 104, pooled=False)
        delta = recent._research_for(bound.scope)[code]["delta"]
        assert delta["review_mode"] == "incremental"
        assert "slow_fingerprint_changed" in delta["reasons"]
        incremental = recent._save_decision(bound, code, "neutral", 35, "updated", [], [])

        other_account = definition.model_copy(update={"account_id": "other-paper"})
        other, bound = run_for(recent_day, 110, investor=other_account)
        other._save_decision(bound, code, "bullish", 90, "other account", [], [])

        future, bound = run_for(DAY + dt.timedelta(days=1), 110)
        future._save_decision(bound, code, "bullish", 90, "future", [], [])

        today, bound = run_for(DAY, 104, pooled=False)
        delta = today._research_for(bound.scope)[code]["delta"]
        assert delta["review_mode"] == "full"
        assert delta["reasons"] == ["stale"]
        assert delta["prior_review"]["event_id"] == incremental["event_id"]
