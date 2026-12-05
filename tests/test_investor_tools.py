"""Scoped tools: real temporary SQLite, trusted host inputs, no live history."""

import datetime as dt
import sqlite3

import pytest

from stock_desk.router.models import InvestorDefinition, PerformanceSnapshot
from stock_desk.store.sqlite import StateStore

DAY = dt.date(2026, 11, 27)
NOW = dt.datetime(2026, 11, 27, 16, tzinfo=dt.UTC)
CODE = "600519.SH"


def definition(**changes):
    return InvestorDefinition.model_validate(
        {
            "investor": "buffett",
            "display_name": "巴菲特",
            "strategy_version": "1",
            "account_id": "paper",
        }
        | changes
    )


def snapshot():
    return PerformanceSnapshot(
        investor="buffett",
        strategy_version="1",
        account_id="paper",
        trade_date=DAY,
        unit_nav=1.2,
        cash=500.0,
        equity=1000.0,
        source_ref="ledger:actual",
    )


def toolkit(store, day=DAY, **kwargs):
    from stock_desk.tools.investor_tools import InvestorTools

    return InvestorTools(definition(), day, store, clock=lambda: NOW, **kwargs)


def context(scope, day=DAY, **changes):
    from stock_desk.investor.models import EvidenceFact, PolicyContext

    return PolicyContext(
        scope=scope,
        as_of=day,
        facts=(
            EvidenceFact(
                field="mkt_phase",
                value="ebb",
                source_ref="db:cycle",
                trade_date=day,
                available_on=day,
                source_hash="abc",
            ),
        ),
        **changes,
    )


def imported_run(repo, scope, day=DAY):
    from stock_desk.contracts import Decision, JobKind, RunReport

    report = RunReport(
        run_id=f"r-{day}",
        trade_date=day,
        kind=JobKind.DAILY_SIGNAL,
        started_at=f"{day}T15:00:00",
        decisions=(
            Decision(
                agent=scope.investor,
                ts_code=CODE,
                trade_date=day,
                stance="neutral",
                conviction=20,
                thesis="original",
                llm_called=False,
            ),
        ),
    )
    return repo.import_run(report, scope, CODE, clock=lambda: NOW)


def test_missing_read_only_store_reports_tools_unavailable_without_file(tmp_path):
    path = tmp_path / "missing" / "state.sqlite"
    with StateStore(path, read_only=True) as store:
        state = toolkit(store).state()
        assert state.tools_available is False
        assert state.latest_snapshot is None
        assert state.account.position_known is False
        assert state.account.cash_known is False
        assert state.status.state == "insufficient_data"
    assert not path.exists()
    assert not path.parent.exists()


def test_events_are_append_only_idempotent_and_scope_date_filtered(tmp_path):
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        first = tools.append_note(CODE, "original", idempotency_key="n1")
        assert tools.append_note(CODE, "original", idempotency_key="n1") == first
        with pytest.raises(ValueError, match="conflict"):
            tools.append_note(CODE, "changed", idempotency_key="n1")
        assert tools.history().events == (first,)
        assert first.available_on == DAY and first.recorded_at == NOW
        assert InvestorRepository(store).events(tools.scope, DAY - dt.timedelta(days=1)) == []
        for changes in (
            {"account_id": "other"},
            {"strategy_version": "2"},
            {"investor": "yangjia"},
        ):
            other = tools.scope.model_copy(update=changes)
            assert InvestorRepository(store).events(other, DAY) == []
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.con.execute("UPDATE research_events SET payload='{}'")


def test_watch_list_thesis_and_replacement_keep_old_history(tmp_path):
    from stock_desk.investor.models import ThesisReview

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        note = tools.append_note(CODE, "hypothesis", idempotency_key="h1")
        tools.watch(CODE, True, reason="track", idempotency_key="w1")
        assert tools.state().watchlist == (CODE,)
        tools.watch(CODE, False, reason="leave", idempotency_key="w2")
        assert tools.state().watchlist == ()
        review = ThesisReview(
            hypothesis_ref=f"event:{note.event_id}",
            status="weakened",
            evidence_refs=(f"event:{note.event_id}",),
            invalidation_conditions=("lost moat",),
            next_review_date=DAY + dt.timedelta(days=5),
        )
        tools.review_thesis(CODE, review, idempotency_key="t1")
        assert tools.history().events[-1].kind == "thesis_review"
        tomorrow = DAY + dt.timedelta(days=1)
        later = type(tools)(definition(), tomorrow, store, clock=lambda: NOW + dt.timedelta(days=1))
        replacement = later.append_note(
            CODE, "revised", supersedes_id=note.event_id, idempotency_key="h2"
        )
        assert note in tools.history(current=True).events
        assert note not in later.history(current=True).events
        assert replacement in later.history(current=True).events
        assert note in later.history().events


def test_preview_and_backdated_writes_never_mutate_live_history(tmp_path):
    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store, DAY - dt.timedelta(days=1))
        before = store.con.total_changes
        preview = tools.append_note(CODE, "old", idempotency_key="n", dry_run=True)
        assert preview.available_on == DAY
        assert store.con.total_changes == before
        with pytest.raises(ValueError, match="historical|backdat|replay"):
            tools.append_note(CODE, "old", idempotency_key="n")
        assert tools.history().events == ()
    with StateStore(tmp_path / "replay.sqlite", temporary_replay=True) as store:
        assert toolkit(store, DAY - dt.timedelta(days=1)).append_note(
            CODE, "replay", idempotency_key="n"
        ).business_date == DAY - dt.timedelta(days=1)


def test_host_evidence_is_immutable_idempotent_and_checks_recompute(tmp_path):
    from stock_desk.investor.models import AccountContext
    from stock_desk.policy.rules import evaluate_action, get_policy
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        repo = InvestorRepository(store)
        package = repo.import_evidence(
            context(tools.scope),
            CODE,
            source_refs=("host:cycle",),
            idempotency_key="e1",
            clock=lambda: NOW,
        )
        assert (
            repo.import_evidence(
                context(tools.scope),
                CODE,
                source_refs=("host:cycle",),
                idempotency_key="e1",
                clock=lambda: NOW,
            )
            == package
        )
        run_package = imported_run(repo, tools.scope)
        plan = tools.save_plan(
            CODE,
            run_ref=run_package.source_refs[0],
            observation_conditions=("price stable",),
            invalidation_conditions=("logic fails",),
            idempotency_key="p1",
        )
        args = {
            "source_refs": (f"evidence:{package.package_id}", f"plan:{plan.event_id}"),
            "quantity": 1.0,
            "limit_price": 2.0,
            "idempotency_key": "a1",
        }
        check = tools.check_action(CODE, "buy", "proposal", **args)
        assert check.status == "needs_evidence"
        audit = tools.record_action(CODE, "buy", "proposal", **args)
        assert audit.check == check
        resolved = repo.resolve_context(
            tools.scope, CODE, DAY, audit.action.source_refs, definition=definition()
        )
        assert audit.check == evaluate_action(audit.action, resolved, get_policy(tools.scope))
        assert tools.record_action(CODE, "buy", "proposal", **args) == audit
        with pytest.raises(ValueError, match="conflict"):
            tools.record_action(CODE, "buy", "changed", **args)
        assert tools.history().actions == (audit,)
        assert resolved.account == AccountContext(paused=False)
        assert not hasattr(tools, "import_evidence")
        with pytest.raises(TypeError):
            tools.record_action(CODE, "buy", "x", verdict="pass", idempotency_key="fake")


def test_actual_snapshot_cash_never_invents_holdings(tmp_path):
    with StateStore(tmp_path / "state.sqlite") as store:
        store.import_snapshots([snapshot()])
        state = toolkit(store).state()
        assert state.latest_snapshot == snapshot()
        assert state.account.cash == 500.0
        assert state.account.nav_known is True
        assert state.account.position_known is False
        assert state.account.source_refs == ("ledger:actual",)


def test_invalid_refs_future_availability_and_plan_contract(tmp_path):
    from stock_desk.store.repository import InvestorRepository
    from stock_desk.tools.investor_tools import InvestorTools

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        other = InvestorTools(definition(account_id="other"), DAY, store, clock=lambda: NOW)
        note = other.append_note(CODE, "foreign", idempotency_key="n")
        with pytest.raises(ValueError, match="scope|visible|reference"):
            tools.append_note(
                CODE, "bad", source_refs=(f"event:{note.event_id}",), idempotency_key="bad"
            )
        repo = InvestorRepository(store)
        future = repo.import_evidence(
            context(tools.scope),
            CODE,
            source_refs=("host:future",),
            idempotency_key="f",
            available_on=DAY + dt.timedelta(days=1),
            clock=lambda: NOW,
        )
        with pytest.raises(ValueError, match="visible|future|available"):
            tools.check_action(
                CODE,
                "observe",
                "future",
                source_refs=(f"evidence:{future.package_id}",),
                idempotency_key="a",
            )
        with pytest.raises(ValueError):
            tools.save_plan(
                CODE,
                run_ref="run:missing",
                observation_conditions=("a",),
                invalidation_conditions=("b",),
                idempotency_key="p",
            )
        run_package = imported_run(repo, tools.scope)
        with pytest.raises(ValueError):
            tools.save_plan(
                CODE,
                run_ref=run_package.source_refs[0],
                observation_conditions=(),
                invalidation_conditions=("b",),
                idempotency_key="p",
            )
        with pytest.raises(TypeError):
            tools.append_note(CODE, "bad", available_on=DAY, idempotency_key="bad")


def test_cancel_revision_only_own_unimplemented_unwithdrawn_action(tmp_path):
    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        old = tools.record_action(CODE, "observe", "first", idempotency_key="a")
        revised = tools.record_action(
            CODE,
            "observe",
            "revised",
            idempotency_key="b",
            supersedes_action_id=old.action.action_id,
        )
        assert revised.supersedes_action_id == old.action.action_id
        with pytest.raises(ValueError, match="supersed|active|withdraw"):
            tools.record_action(
                CODE,
                "cancel",
                "stale",
                idempotency_key="c",
                supersedes_action_id=old.action.action_id,
            )
        cancelled = tools.record_action(
            CODE,
            "cancel",
            "withdraw",
            idempotency_key="d",
            supersedes_action_id=revised.action.action_id,
        )
        assert cancelled.action.action == "cancel"
        assert len(tools.history().actions) == 3


def test_premarket_actions_allow_observe_hold_and_cancel(tmp_path):
    from stock_desk.tools.investor_tools import investor_tools

    with StateStore(tmp_path / "state.sqlite") as store:
        bound = toolkit(store)
        actions = {
            tool.__name__: tool for tool in investor_tools(bound, None, None, premarket_brief=dict)
        }

        observed = actions["record_action"](
            CODE, "observe", "开盘前继续观察", idempotency_key="premarket-observe"
        )
        held = actions["record_action"](
            CODE, "hold", "维持现有判断", idempotency_key="premarket-hold"
        )
        cancelled = actions["record_action"](
            CODE,
            "cancel",
            "撤销旧意图",
            idempotency_key="premarket-cancel",
            supersedes_action_id=observed.action.action_id,
        )

        assert held.action.action == "hold"
        assert cancelled.action.action == "cancel"


@pytest.mark.parametrize("action", ("buy", "exit"))
def test_premarket_rejects_trade_order_actions(tmp_path, action):
    from stock_desk.tools.investor_tools import investor_tools

    with StateStore(tmp_path / "state.sqlite") as store:
        bound = toolkit(store)
        actions = {
            tool.__name__: tool for tool in investor_tools(bound, None, None, premarket_brief=dict)
        }

        with pytest.raises(ValueError, match="premarket.*observe.*hold.*cancel"):
            actions["record_action"](
                CODE, action, "开盘前发出委托", idempotency_key=f"premarket-{action}"
            )

        result = actions["batch_record_actions"](
            [
                {
                    "ts_code": CODE,
                    "action": action,
                    "reason": "开盘前发出委托",
                    "idempotency_key": f"premarket-batch-{action}",
                }
            ]
        )
        assert result["summary"] == {"succeeded": 0, "failed": 1}
        assert "premarket" in result["results"][0]["error"]


def review_request():
    from stock_desk.router.models import OptimizationRequest, PerformanceWindow

    return OptimizationRequest(
        request_id="own-review",
        investor="buffett",
        account_id="paper",
        strategy_version="1",
        created_on=DAY,
        source_run_id="r",
        questions=("why?",),
        window=PerformanceWindow(
            start_date=DAY - dt.timedelta(days=1),
            end_date=DAY,
            intervals=1,
            total_return=-0.1,
            source_refs=("nav:1", "nav:2"),
        ),
    )


def test_own_review_answer_preview_idempotency_scope_and_cooldown_inputs(tmp_path):
    from stock_desk.tools.investor_tools import InvestorTools

    with StateStore(tmp_path / "state.sqlite") as store:
        store.create_request(review_request())
        tools = toolkit(store)
        args = {
            "analysis": "insufficient evidence",
            "changes": ("collect sources",),
            "validation_plan": "check source dates",
        }
        assert len(tools.state().pending_requests) == 1
        preview = tools.respond_review("own-review", **args, dry_run=True)
        assert len(tools.state().pending_requests) == 1
        foreign = InvestorTools(definition(account_id="other"), DAY, store, clock=lambda: NOW)
        with pytest.raises(ValueError, match="scope"):
            foreign.respond_review("own-review", **args)
        assert tools.respond_review("own-review", **args) == preview
        assert tools.respond_review("own-review", **args) == preview
        assert tools.state().pending_requests == ()
        with pytest.raises(ValueError, match="conflict"):
            tools.respond_review("own-review", **(args | {"analysis": "changed"}))
        assert store.requests(definition(), DAY)[0].proposal == preview


def test_repository_event_conflict_rolls_back_entire_outer_transaction(tmp_path):
    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        first = tools.append_note(CODE, "original", idempotency_key="original")
        with pytest.raises(ValueError, match="conflict"), store.transaction():
            tools.append_note(CODE, "must roll back", idempotency_key="new")
            tools.append_note(CODE, "conflict", idempotency_key="original")
        assert tools.history().events == (first,)


def test_all_write_previews_share_validation_and_leave_no_rows(tmp_path):
    from stock_desk.investor.models import ThesisReview
    from stock_desk.store.repository import InvestorRepository

    path = tmp_path / "state.sqlite"
    with StateStore(path) as store:
        tools = toolkit(store)
        note = tools.append_note(CODE, "hypothesis", idempotency_key="n")
        run = imported_run(InvestorRepository(store), tools.scope)
    before = path.read_bytes()
    with StateStore(path, read_only=True) as store:
        tools = toolkit(store)
        tools.watch(CODE, True, reason="preview", idempotency_key="w", dry_run=True)
        tools.review_thesis(
            CODE,
            ThesisReview(
                hypothesis_ref=f"event:{note.event_id}",
                status="supported",
                evidence_refs=(f"event:{note.event_id}",),
                invalidation_conditions=("fails",),
            ),
            idempotency_key="t",
            dry_run=True,
        )
        tools.save_plan(
            CODE,
            run_ref=run.source_refs[0],
            observation_conditions=("holds",),
            invalidation_conditions=("fails",),
            idempotency_key="p",
            dry_run=True,
        )
        check = tools.check_action(CODE, "observe", "preview", idempotency_key="a")
        audit = tools.record_action(CODE, "observe", "preview", idempotency_key="a", dry_run=True)
        assert audit.check == check
        assert len(tools.history().events) == 1
        assert tools.history().actions == ()
    assert path.read_bytes() == before


def test_future_business_facts_cannot_be_read_as_current_evidence(tmp_path):
    from stock_desk.investor.models import EvidenceFact, PolicyContext
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        package = InvestorRepository(store).import_evidence(
            PolicyContext(
                scope=tools.scope,
                as_of=DAY,
                facts=(
                    EvidenceFact(
                        field="close",
                        value=123.0,
                        source_ref="db:future",
                        trade_date=DAY + dt.timedelta(days=1),
                    ),
                ),
            ),
            CODE,
            source_refs=("host:future",),
            idempotency_key="f",
            clock=lambda: NOW,
        )
        with pytest.raises(ValueError, match="visible|future|available"):
            tools.check_action(
                CODE,
                "observe",
                "future",
                source_refs=(f"evidence:{package.package_id}",),
                idempotency_key="a",
            )


def test_typed_investor_assessments_are_visible_judgments_and_reject_raw_facts(tmp_path):
    from pydantic import ValidationError

    from stock_desk.store.repository import InvestorAssessment, InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        note = tools.append_note(
            CODE, "understand business; counterexample is regulation", idempotency_key="note"
        )
        assessment = InvestorAssessment(
            ability_circle_understood=True, ability_circle_explanation="studied business"
        )
        event = tools.save_assessment(
            CODE, assessment, source_refs=(f"event:{note.event_id}",), idempotency_key="assessment"
        )
        refs = (f"event:{event.event_id}",)
        audit = tools.record_action(CODE, "buy", "judgment", source_refs=refs, idempotency_key="a")
        context = InvestorRepository(store).resolve_context(
            tools.scope, CODE, DAY, audit.action.source_refs, definition=definition()
        )
        assert context.facts == ()
        assert {fact.field for fact in context.assessments} == {
            "ability_circle_understood",
            "ability_circle_explanation",
        }
        assert (
            next(r for r in audit.check.results if r.rule_id == "buffett.ability_circle").status
            == "pass"
        )
        assert context.assessments[0].source_ref == f"event:{event.event_id}"
        with pytest.raises(ValidationError):
            InvestorAssessment(operating_cash_flow=100000.0)


def test_conflicting_account_sources_reject_and_unknown_never_erases_snapshot_cash(tmp_path):
    from stock_desk.investor.models import AccountContext
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        repo = InvestorRepository(store)
        store.import_snapshots([snapshot()])
        unknown = repo.import_evidence(
            context(tools.scope),
            CODE,
            source_refs=("host:unknown",),
            idempotency_key="unknown",
            clock=lambda: NOW,
        )
        resolved = repo.resolve_context(
            tools.scope, CODE, DAY, (f"evidence:{unknown.package_id}",), definition=definition()
        )
        assert resolved.account.cash == snapshot().cash
        refs = []
        for key, cash in (("c1", 100.0), ("c2", 200.0)):
            package = repo.import_evidence(
                context(
                    tools.scope,
                    account=AccountContext(
                        as_of=DAY, source_refs=(f"ledger:{key}",), cash_known=True, cash=cash
                    ),
                ),
                CODE,
                source_refs=(f"host:{key}",),
                idempotency_key=key,
                clock=lambda: NOW,
            )
            refs.append(f"evidence:{package.package_id}")
        with pytest.raises(ValueError, match="conflicting account"):
            tools.record_action(CODE, "buy", "conflict", source_refs=refs, idempotency_key="bad")
        assert tools.history().actions == ()


def test_account_conflicts_keep_original_dates_across_all_reference_permutations(tmp_path):
    from itertools import permutations

    from stock_desk.investor.models import AccountContext
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        repo = InvestorRepository(store)
        refs = []
        for key, account in (
            (
                "held",
                AccountContext(
                    as_of=DAY, source_refs=("ledger:held",), position_known=True, has_position=True
                ),
            ),
            (
                "old-cash",
                AccountContext(
                    as_of=DAY - dt.timedelta(days=1),
                    source_refs=("ledger:old-cash",),
                    cash_known=True,
                    cash=100.0,
                ),
            ),
            (
                "empty",
                AccountContext(
                    as_of=DAY,
                    source_refs=("ledger:empty",),
                    position_known=True,
                    has_position=False,
                ),
            ),
        ):
            package = repo.import_evidence(
                context(tools.scope, account=account),
                CODE,
                source_refs=(f"host:{key}",),
                idempotency_key=key,
                clock=lambda: NOW,
            )
            refs.append(f"evidence:{package.package_id}")
        for index, ordered in enumerate(permutations(refs)):
            with pytest.raises(ValueError, match="conflicting account"):
                tools.record_action(
                    CODE, "buy", "conflict", source_refs=ordered, idempotency_key=f"attempt-{index}"
                )
        assert tools.history().actions == ()


def test_account_uses_freshest_date_and_merges_only_same_date_complementary_fields(tmp_path):
    from itertools import permutations

    from stock_desk.investor.models import AccountContext
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        repo = InvestorRepository(store)
        refs = []
        for key, account in (
            (
                "held",
                AccountContext(
                    as_of=DAY, source_refs=("ledger:held",), position_known=True, has_position=True
                ),
            ),
            (
                "old-cash",
                AccountContext(
                    as_of=DAY - dt.timedelta(days=1),
                    source_refs=("ledger:old-cash",),
                    cash_known=True,
                    cash=100.0,
                ),
            ),
        ):
            package = repo.import_evidence(
                context(tools.scope, account=account),
                CODE,
                source_refs=(f"host:{key}",),
                idempotency_key=key,
                clock=lambda: NOW,
            )
            refs.append(f"evidence:{package.package_id}")
        for ordered in permutations(refs):
            resolved = repo.resolve_context(
                tools.scope, CODE, DAY, ordered, definition=definition()
            )
            assert resolved.account.as_of == DAY
            assert resolved.account.position_known and resolved.account.has_position
            assert not resolved.account.cash_known
            assert resolved.account.cash is None
            assert resolved.account.source_refs == ("ledger:held",)
        store.import_snapshots([snapshot()])
        for ordered in permutations(refs):
            resolved = repo.resolve_context(
                tools.scope, CODE, DAY, ordered, definition=definition()
            )
            assert resolved.account.as_of == DAY
            assert resolved.account.cash == snapshot().cash
            assert resolved.account.position_known and resolved.account.has_position
            assert resolved.account.source_refs == ("ledger:actual", "ledger:held")


def test_audit_archives_exact_context_before_host_state_changes_and_retries_reuse_it(tmp_path):
    from stock_desk.policy.rules import evaluate_action, get_policy
    from stock_desk.store.repository import InvestorRepository
    from stock_desk.tools.investor_tools import InvestorTools

    with StateStore(tmp_path / "state.sqlite") as store:
        tools = toolkit(store)
        repo = InvestorRepository(store)
        audit = tools.record_action(CODE, "buy", "original", idempotency_key="a")
        archived = repo.audit_context(tools.scope, audit.action.action_id, DAY)
        assert not archived.account.cash_known
        assert archived.account.paused is False
        original_packages = store.con.execute("SELECT COUNT(*) FROM evidence_packages").fetchone()[
            0
        ]
        assert original_packages == 1
        store.import_snapshots([snapshot()])
        paused = InvestorTools(definition(paused=True), DAY, store, clock=lambda: NOW)
        current = repo.resolve_context(tools.scope, CODE, DAY, (), definition=paused.definition)
        assert current.account.paused and current.account.cash_known
        assert evaluate_action(audit.action, current, get_policy(tools.scope)) != audit.check
        assert repo.audit_context(tools.scope, audit.action.action_id, DAY) == archived
        assert evaluate_action(audit.action, archived, get_policy(tools.scope)) == audit.check
        assert paused.record_action(CODE, "buy", "original", idempotency_key="a") == audit
        assert (
            store.con.execute("SELECT COUNT(*) FROM evidence_packages").fetchone()[0]
            == original_packages
        )
        assert repo.packages(tools.scope, DAY) == []
        with pytest.raises(ValueError, match="visible|scope"):
            repo.audit_context(
                tools.scope.model_copy(update={"account_id": "other"}), audit.action.action_id, DAY
            )
        with pytest.raises(ValueError, match="visible|archived|input"):
            tools.check_action(
                CODE,
                "buy",
                "do not reuse archive as facts",
                source_refs=(f"action-input:{audit.action.action_id}",),
                idempotency_key="reuse",
            )


def test_audit_and_archived_context_roll_back_together(tmp_path, monkeypatch):
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite") as store:
        insert = InvestorRepository._insert

        def fail_audit(self, table, record, key, request):
            if table == "action_audits":
                raise ValueError("simulated audit failure")
            return insert(self, table, record, key, request)

        monkeypatch.setattr(InvestorRepository, "_insert", fail_audit)
        with pytest.raises(ValueError, match="simulated"):
            toolkit(store).record_action(CODE, "observe", "rollback", idempotency_key="a")
        assert store.con.execute("SELECT COUNT(*) FROM evidence_packages").fetchone() == (0,)
        assert store.con.execute("SELECT COUNT(*) FROM action_audits").fetchone() == (0,)


def test_bare_reference_is_rejected_with_prefix_hint(tmp_path):
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite3") as store:
        tools = toolkit(store)
        with pytest.raises(ValueError, match="prefix"):
            InvestorRepository(store).reference("event-abc", tools.scope, CODE, DAY)


def test_resolve_context_deduplicates_identical_assessment_facts(tmp_path):
    from stock_desk.investor.models import PolicyContext
    from stock_desk.store.repository import InvestorAssessment, InvestorRepository

    with StateStore(tmp_path / "state.sqlite3") as store:
        tools = toolkit(store)
        repo = InvestorRepository(store)
        imported_run(repo, tools.scope)
        run_ref = f"run:r-{DAY}"
        assessment = InvestorAssessment(
            ability_circle_understood=True,
            ability_circle_explanation="生意模式能说清",
        )
        event = tools.save_assessment(
            CODE,
            assessment,
            source_refs=(run_ref,),
            idempotency_key="assessment",
        )
        package = repo.import_evidence(
            PolicyContext(
                scope=tools.scope,
                as_of=DAY,
                assessments=assessment.facts(event),
            ),
            CODE,
            source_refs=(run_ref,),
            idempotency_key="assessment-package",
            clock=lambda: NOW,
        )

        resolved = repo.resolve_context(
            tools.scope,
            CODE,
            DAY,
            (f"evidence:{package.package_id}", f"event:{event.event_id}"),
            definition=tools.definition,
        )

    assert {fact.field for fact in resolved.assessments} == {
        "ability_circle_understood",
        "ability_circle_explanation",
    }


def test_assessment_facts_use_latest_value_per_field(tmp_path):
    from stock_desk.store.repository import InvestorAssessment, InvestorRepository

    with StateStore(tmp_path / "state.sqlite3") as store:
        tools = toolkit(store)
        imported_run(InvestorRepository(store), tools.scope)
        run_ref = f"run:r-{DAY}"
        for key, understood in (("first", True), ("latest", False)):
            tools.save_assessment(
                CODE,
                InvestorAssessment(
                    ability_circle_understood=understood,
                    ability_circle_explanation=key,
                ),
                source_refs=(run_ref,),
                idempotency_key=key,
            )

        facts = {fact.field: fact.value for fact in tools.assessment_facts(CODE)}

    assert facts["ability_circle_understood"] is False
    assert facts["ability_circle_explanation"] == "latest"


def test_stop_price_validation_and_tool_roundtrip(tmp_path):
    from stock_desk.store.repository import InvestorRepository

    with StateStore(tmp_path / "state.sqlite3") as store:
        tools = toolkit(store)
        imported_run(InvestorRepository(store), tools.scope)
        run_ref = f"run:r-{DAY}"

        with pytest.raises(ValueError, match="reduce or exit"):
            tools.check_action(
                CODE,
                "buy",
                "invalid stop on buy",
                source_refs=(run_ref,),
                quantity=100,
                stop_price=10.0,
                idempotency_key="bad-buy-stop",
            )
        with pytest.raises(ValueError, match="cannot exceed stop_price"):
            tools.check_action(
                CODE,
                "exit",
                "limit above stop",
                source_refs=(run_ref,),
                quantity=100,
                limit_price=10.5,
                stop_price=10.1,
                idempotency_key="bad-stop-limit",
            )

        recorded = tools.record_action(
            CODE,
            "exit",
            "protective stop at break_open",
            source_refs=(run_ref,),
            quantity=100,
            limit_price=None,
            stop_price=10.10,
            idempotency_key="valid-stop-exit",
        )
        assert recorded.action.stop_price == 10.10
        assert recorded.action.limit_price is None
        reloaded = tools.history(CODE).actions[-1]
        assert reloaded.action.stop_price == 10.10
