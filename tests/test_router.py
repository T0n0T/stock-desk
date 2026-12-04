"""Router 领域行为：真实 SQLite 与类型化输入，不依赖行情/LLM 服务。"""

import datetime as dt
import json

import pytest
from pydantic import ValidationError

from stock_desk.contracts import DbEvidence, Decision, JobKind, JobStatus, RunReport
from stock_desk.router.display import JsonDisplaySkill, MarkdownDisplaySkill
from stock_desk.router.health import evaluate_health
from stock_desk.router.models import (
    DailyPlan,
    InvestorDefinition,
    OptimizationProposal,
    PerformanceSnapshot,
    ReviewPolicy,
)
from stock_desk.router.summary import build_report
from stock_desk.store.sqlite import StateStore

DAY = dt.date(2026, 11, 27)


def definition(**kwargs):
    return InvestorDefinition(
        investor="buffett",
        display_name="巴菲特",
        strategy_version="1",
        account_id="buffett-paper",
        **kwargs,
    )


def snapshot(day=DAY, nav=1.0, **kwargs):
    return PerformanceSnapshot(
        investor="buffett",
        strategy_version="1",
        account_id="buffett-paper",
        trade_date=day,
        unit_nav=nav,
        cash=1000,
        equity=10000,
        source_ref=f"ledger:{day}",
        **kwargs,
    )


def run(day=DAY):
    return RunReport(
        run_id=f"test-{day}",
        trade_date=day,
        kind=JobKind.DAILY_SIGNAL,
        started_at=f"{day}T16:00:00",
        status=JobStatus.DONE,
    )


def losing_snapshots(end=DAY):
    return [snapshot(end - dt.timedelta(days=20 - i), 1 - i * 0.005) for i in range(21)]


def test_snapshot_rejects_unknown_version_nonfinite_and_blank_source():
    data = snapshot().model_dump()
    for update in (
        {"schema_version": 2},
        {"unit_nav": float("nan")},
        {"equity": float("inf")},
        {"source_ref": " "},
        {"unit_nav": -1},
    ):
        with pytest.raises(ValidationError):
            PerformanceSnapshot.model_validate(data | update)


def test_snapshot_import_is_atomic_idempotent_and_conflict_rejected(tmp_path):
    path = tmp_path / "state.sqlite3"
    with StateStore(path) as store:
        assert store.import_snapshots([snapshot()]) == 1
        assert store.import_snapshots([snapshot()]) == 0
        with pytest.raises(ValueError, match="conflict"):
            store.import_snapshots([snapshot(DAY - dt.timedelta(days=1)), snapshot(nav=2)])
        assert len(store.snapshots(definition(), DAY)) == 1
    with StateStore(path) as store:
        assert store.snapshots(definition(), DAY)[0].unit_nav == 1


def test_snapshots_isolate_account_strategy_source_and_future(tmp_path):
    base = snapshot().model_dump()
    foreign = [
        PerformanceSnapshot.model_validate(base | change)
        for change in (
            {"account_id": "other"},
            {"strategy_version": "2"},
            {"source": "backtest"},
            {"trade_date": DAY + dt.timedelta(days=1)},
            {"investor": "other"},
        )
    ]
    with StateStore(tmp_path / "s.db") as store:
        store.import_snapshots([snapshot(), *foreign])
        assert store.snapshots(definition(), DAY) == [snapshot()]


def test_strict_rules_investor_has_explicit_version():
    d = InvestorDefinition(
        investor="stock_select",
        display_name="量化投资人",
        mode="strict_rules",
        strategy_version="rules-1",
        account_id="quant",
    )
    assert d.mode == "strict_rules"
    with pytest.raises(ValidationError):
        InvestorDefinition.model_validate(d.model_dump() | {"strategy_version": " "})


def test_read_only_missing_database_does_not_create_file(tmp_path):
    path = tmp_path / "new" / "s.db"
    with StateStore(path, read_only=True) as store:
        assert store.snapshots(definition(), DAY) == []
        with pytest.raises(ValueError, match="read.only"):
            store.import_snapshots([snapshot()])
    assert not path.exists()


def test_default_review_policy_matches_two_week_window_and_cooldown():
    policy = ReviewPolicy()

    assert policy.window_size == 10
    assert policy.max_window_days == 30
    assert policy.cooldown_days == 14


def test_health_requires_11_paper_snapshots_and_ignores_backtest_and_future():
    d = definition()
    paper = losing_snapshots()
    extra = [snapshot(nav=2, source="backtest"), snapshot(DAY + dt.timedelta(days=1), 0.1)]
    assert evaluate_health(d, paper[-10:], DAY).state == "insufficient_data"
    health = evaluate_health(d, paper[-11:] + extra, DAY)
    assert health.state == "needs_review"
    assert health.window is not None
    assert health.window.intervals == 10
    assert health.window.total_return < 0


def test_health_reports_insufficient_for_stale_or_zero_window():
    d = definition()
    stale = [snapshot(DAY - dt.timedelta(days=100 - i), 1.0) for i in range(21)]
    assert evaluate_health(d, stale, DAY).state == "insufficient_data"
    zero = [snapshot(DAY - dt.timedelta(days=20 - i), 1.0) for i in range(20)]
    assert evaluate_health(d, zero, DAY).state == "insufficient_data"


def test_summary_creates_one_request_and_reuses_it(tmp_path):
    d = definition()
    path = tmp_path / "router.db"
    with StateStore(path) as store:
        store.import_snapshots(losing_snapshots())
        first = build_report(run(), [d], store)
        second = build_report(run(), [d], store)
        assert first.investors[0].status.state == "needs_review"
        assert len(first.investors[0].requests) == 1
        assert (
            second.investors[0].requests[0].request_id == first.investors[0].requests[0].request_id
        )


def test_summary_preview_does_not_persist_request(tmp_path):
    d = definition()
    with StateStore(tmp_path / "router.db") as store:
        store.import_snapshots(losing_snapshots())
        report = build_report(run(), [d], store, persist=False)
        assert len(report.investors[0].requests) == 1
        assert store.requests(d, DAY) == []


def test_answered_request_is_visible_only_after_answer_date(tmp_path):
    d = definition()
    with StateStore(tmp_path / "router.db") as store:
        store.import_snapshots(losing_snapshots())
        report = build_report(run(), [d], store)
        req = report.investors[0].requests[0]
        proposal = OptimizationProposal(
            request_id=req.request_id,
            investor=d.investor,
            strategy_version=d.strategy_version,
            account_id=d.account_id,
            submitted_on=DAY + dt.timedelta(days=2),
            analysis="样本下降来自持有期与筛选不匹配。",
            changes=("先回测持有期",),
            validation_plan="使用同策略版本的滚动窗口复测。",
        )
        store.answer(proposal)
        assert store.requests(d, DAY)[0].proposal is None
        assert store.requests(d, DAY + dt.timedelta(days=2))[0].proposal == proposal


def test_display_skills_render_the_same_typed_report(tmp_path):
    d = definition()
    with StateStore(tmp_path / "router.db") as store:
        report = build_report(run(), [d], store, persist=False)
    json_text = JsonDisplaySkill().render(report)
    md_text = MarkdownDisplaySkill().render(report)
    assert '"source_run"' in json_text
    assert "巴菲特" in md_text
    assert "样本不足" in md_text


def test_health_requires_snapshot_on_report_date_and_nonzero_start():
    previous = DAY - dt.timedelta(days=1)
    assert (
        evaluate_health(definition(), losing_snapshots(previous), DAY).state == "insufficient_data"
    )
    rows = losing_snapshots()
    start_index = -(ReviewPolicy().window_size + 1)
    rows[start_index] = snapshot(rows[start_index].trade_date, 0)
    assert evaluate_health(definition(), rows, DAY).state == "insufficient_data"


def test_health_threshold_pause_and_duplicate_dates():
    policy = ReviewPolicy(window_size=2, max_window_days=5, return_threshold=-0.02)
    d = definition(review_policy=policy)
    rows = [snapshot(DAY - dt.timedelta(days=i), 1.0) for i in (2, 1, 0)]
    assert evaluate_health(d, rows, DAY).state == "healthy"
    paused = definition(paused=True)
    assert evaluate_health(paused, [], DAY).state == "paused"
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_health(d, rows + [rows[-1]], DAY)
    rows[0] = snapshot(DAY - dt.timedelta(days=10), 1)
    assert evaluate_health(d, rows, DAY).state == "insufficient_data"


def test_cooldown_open_requests_and_version_change_are_independent(tmp_path):
    d = definition(review_policy=ReviewPolicy(window_size=2))
    with StateStore(tmp_path / "state.db") as store:
        store.import_snapshots(
            [snapshot(DAY - dt.timedelta(days=i), 1 + i * 0.01) for i in range(3)]
        )
        first = build_report(run(), [d], store).investors[0].requests[0]
        next_day = DAY + dt.timedelta(days=1)
        store.import_snapshots([snapshot(next_day, 0.9)])
        assert build_report(run(next_day), [d], store).investors[0].requests == (first,)
        proposal = OptimizationProposal(
            request_id=first.request_id,
            investor=d.investor,
            strategy_version="1",
            account_id=d.account_id,
            submitted_on=next_day,
            analysis="检查持有期",
            changes=("验证过滤条件",),
            validation_plan="按日期做留出验证",
        )
        store.answer(proposal)
        report = build_report(run(next_day), [d], store)
        assert len(report.investors[0].requests) == 1
        assert report.investors[0].requests[0].proposal == proposal
        # 同一数据库中的未来回答不能改变过去的重放。
        assert build_report(run(), [d], store).investors[0].requests[0].proposal is None
        version2 = InvestorDefinition.model_validate(d.model_dump() | {"strategy_version": "2"})
        assert build_report(run(next_day), [version2], store).investors[0].requests == ()
        # 冷却期届满后，新的低收益窗口可以再次提问。
        before_expiry = next_day + dt.timedelta(days=13)
        store.import_snapshots(
            [snapshot(before_expiry - dt.timedelta(days=i), 0.8 + i * 0.01) for i in (2, 1, 0)]
        )
        assert len(build_report(run(before_expiry), [d], store).investors[0].requests) == 1
        cooldown_expiry = next_day + dt.timedelta(days=14)
        store.import_snapshots([snapshot(cooldown_expiry, 0.79)])
        assert len(build_report(run(cooldown_expiry), [d], store).investors[0].requests) == 2


def test_wrong_proposal_identity_or_date_is_rejected(tmp_path):
    d = definition()
    with StateStore(tmp_path / "state.db") as store:
        store.import_snapshots(losing_snapshots())
        req = build_report(run(), [d], store).investors[0].requests[0]
        data = {
            "request_id": req.request_id,
            "investor": d.investor,
            "strategy_version": "1",
            "account_id": d.account_id,
            "submitted_on": DAY,
            "analysis": "归因",
            "changes": ("候选",),
            "validation_plan": "验证",
        }
        for change in (
            {"investor": "other"},
            {"strategy_version": "2"},
            {"submitted_on": DAY - dt.timedelta(days=1)},
        ):
            with pytest.raises(ValueError):
                store.answer(OptimizationProposal(**(data | change)))


def test_plan_must_match_investor_version_date_and_run(tmp_path):
    data = {
        "investor": "buffett",
        "strategy_version": "1",
        "trade_date": DAY,
        "run_id": run().run_id,
        "ts_code": "600519.SH",
        "observation_conditions": ("ROE验证",),
        "invalidation_conditions": ("证据过期",),
    }
    with StateStore(tmp_path / "s.db") as store:
        good = DailyPlan(**data)
        assert build_report(run(), [definition()], store, plans=(good,)).investors[0].plans == (
            good,
        )
        for change in (
            {"investor": "other"},
            {"strategy_version": "2"},
            {"trade_date": DAY + dt.timedelta(days=1)},
            {"run_id": "wrong"},
        ):
            with pytest.raises(ValueError, match="plan"):
                build_report(run(), [definition()], store, plans=(DailyPlan(**(data | change)),))


def test_cli_offline_report_import_prompt_and_answer(tmp_path, capsys):
    import json

    from stock_desk.cli import main

    run_path = tmp_path / "run.json"
    run_path.write_text(run().model_dump_json(), encoding="utf-8")
    snapshots_path = tmp_path / "nav.json"
    snapshots_path.write_text(json.dumps([s.model_dump(mode="json") for s in losing_snapshots()]))
    state_path = tmp_path / "s.db"
    assert main(["performance-import", str(snapshots_path), "--state-db", str(state_path)]) == 0
    output_dir = tmp_path / "reports"
    assert (
        main(
            [
                "router-report",
                "--run",
                str(run_path),
                "--state-db",
                str(state_path),
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    files = list(output_dir.glob("*.json"))
    assert len(files) == 1
    content = json.loads(files[0].read_text())
    assert len(content["investors"]) == 3
    req = content["investors"][0]["requests"][0]
    assert main(["review-prompt", req["request_id"], "--state-db", str(state_path)]) == 0
    assert req["request_id"] in capsys.readouterr().out
    proposal = OptimizationProposal(
        request_id=req["request_id"],
        investor="buffett",
        strategy_version="1",
        account_id="buffett-paper",
        submitted_on=DAY,
        analysis="原因",
        changes=("改进候选",),
        validation_plan="验证方案",
    )
    answer = tmp_path / "answer.json"
    answer.write_text(proposal.model_dump_json())
    assert main(["review-answer", str(answer), "--state-db", str(state_path)]) == 0
    with StateStore(state_path) as store:
        assert store.requests(definition(), DAY)[0].proposal == proposal


def test_cli_preview_writes_neither_state_nor_output(tmp_path):
    from stock_desk.cli import main

    path = tmp_path / "run.json"
    path.write_text(run().model_dump_json())
    db = tmp_path / "none" / "s.db"
    output = tmp_path / "output"
    assert (
        main(
            [
                "router-report",
                "--run",
                str(path),
                "--state-db",
                str(db),
                "--output-dir",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not db.exists()
    assert not output.exists()


def test_unknown_run_version_and_future_evidence_are_rejected(tmp_path):
    from stock_desk.contracts import DbEvidence, Decision, Stance

    decision = Decision(
        agent="buffett",
        ts_code="600519.SH",
        trade_date=DAY,
        stance=Stance.NEUTRAL,
        conviction=20,
        thesis="观察证据",
        llm_called=False,
        db_evidence=(
            DbEvidence(table="t", field="x", value=1, trade_date=DAY + dt.timedelta(days=1)),
        ),
    )
    with StateStore(tmp_path / "s.db") as store:
        for source in (
            run().model_copy(update={"schema_version": 2}),
            run().model_copy(update={"decisions": (decision,)}),
        ):
            with pytest.raises(ValueError):
                build_report(source, [definition()], store)


def test_display_preserves_brief_evidence_and_degradation(tmp_path):
    from stock_desk.contracts import AnalysisBrief, DbEvidence, KbClaim

    source = run().model_copy(
        update={
            "briefs": (
                AnalysisBrief(
                    agent="research",
                    ts_code="600519.SH",
                    trade_date=DAY,
                    summary="财报核查",
                    llm_called=False,
                    degraded_reason="数据源超时",
                    db_evidence=(
                        DbEvidence(table="financial", field="roe", value=20, trade_date=DAY),
                    ),
                    kb_claims=(KbClaim(claim="经验假设", confidence="low", basis="待验证"),),
                ),
            )
        }
    )
    with StateStore(tmp_path / "s.db") as store:
        report = build_report(source, [definition()], store, persist=False)
    rendered = MarkdownDisplaySkill().render(report)
    for content in ("financial.roe", "经验假设", "数据源超时", "未调用"):
        assert content in rendered


def test_models_reject_inconsistent_window_request_and_status():
    from stock_desk.router.models import InvestorStatus, OptimizationRequest, PerformanceWindow

    with pytest.raises(ValidationError):
        PerformanceWindow(
            start_date=DAY, end_date=DAY, intervals=20, total_return=-0.1, source_refs=("a", "b")
        )
    window = PerformanceWindow(
        start_date=DAY - dt.timedelta(days=1),
        end_date=DAY,
        intervals=1,
        total_return=-0.1,
        source_refs=("a", "b"),
    )
    with pytest.raises(ValidationError):
        InvestorStatus(
            state="needs_review",
            as_of=DAY - dt.timedelta(days=1),
            window=window,
            reason="wrong date",
        )
    with pytest.raises(ValidationError):
        OptimizationRequest(
            request_id="x",
            investor="buffett",
            account_id="paper",
            strategy_version="1",
            created_on=DAY - dt.timedelta(days=1),
            source_run_id="r",
            window=window,
            questions=("why",),
        )


def test_zero_cooldown_does_not_reopen_answered_request_on_same_day(tmp_path):
    d = definition(review_policy=ReviewPolicy(cooldown_days=0))
    with StateStore(tmp_path / "s.db") as store:
        store.import_snapshots(losing_snapshots())
        req = build_report(run(), [d], store).investors[0].requests[0]
        proposal = OptimizationProposal(
            request_id=req.request_id,
            investor=d.investor,
            strategy_version="1",
            account_id=d.account_id,
            submitted_on=DAY,
            analysis="归因",
            changes=("候选",),
            validation_plan="验证",
        )
        store.answer(proposal)
        for persist in (True, False):
            requests = build_report(run(), [d], store, persist=persist).investors[0].requests
            assert len(requests) == 1
            assert requests[0].proposal == proposal


def test_unknown_database_schema_is_rejected_without_modifying_it(tmp_path):
    import sqlite3

    path = tmp_path / "future.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE metadata (version INTEGER NOT NULL)")
        con.execute("INSERT INTO metadata VALUES (99)")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unsupported"):
        StateStore(path)
    assert path.read_bytes() == before


def test_backdated_new_request_requires_preview_and_leaves_no_duplicate_pending(tmp_path):
    d = definition()
    tomorrow = DAY + dt.timedelta(days=1)
    with StateStore(tmp_path / "s.db") as store:
        store.import_snapshots([*losing_snapshots(), snapshot(tomorrow, 0.8)])
        future = build_report(run(tomorrow), [d], store).investors[0].requests[0]
        with pytest.raises(ValueError, match="dry-run"):
            build_report(run(), [d], store)
        preview = build_report(run(), [d], store, persist=False)
        assert preview.investors[0].requests[0].created_on == DAY
        assert len(store.requests(d, tomorrow)) == 1
        assert store.requests(d, tomorrow)[0] == future


def test_request_id_encoding_keeps_colon_containing_identities_isolated(tmp_path):
    d1 = InvestorDefinition(
        investor="alpha:paper", display_name="A", strategy_version="1", account_id="main"
    )
    d2 = InvestorDefinition(
        investor="alpha", display_name="B", strategy_version="1", account_id="paper:main"
    )
    rows = []
    for d in (d1, d2):
        rows.extend(
            PerformanceSnapshot(
                investor=d.investor,
                strategy_version=d.strategy_version,
                account_id=d.account_id,
                trade_date=DAY - dt.timedelta(days=20 - i),
                unit_nav=1 - i * 0.005,
                cash=1000,
                equity=10000,
                source_ref=f"{d.investor}:{i}",
            )
            for i in range(21)
        )
    with StateStore(tmp_path / "s.db") as store:
        store.import_snapshots(rows)
        report = build_report(run(), [d1, d2], store)
        first, second = (item.requests[0] for item in report.investors)
        assert first.request_id != second.request_id
        assert (first.investor, first.account_id) == (d1.investor, d1.account_id)
        assert (second.investor, second.account_id) == (d2.investor, d2.account_id)


def test_request_conflict_is_rejected_and_identical_request_is_idempotent(tmp_path):
    with StateStore(tmp_path / "s.db") as store:
        store.import_snapshots(losing_snapshots())
        req = build_report(run(), [definition()], store).investors[0].requests[0]
        assert store.create_request(req) == req
        with pytest.raises(ValueError, match="conflict"):
            store.create_request(req.model_copy(update={"investor": "other"}))


def test_concurrent_snapshot_import_is_idempotent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "s.db"
    with StateStore(path):
        pass

    def import_one(_):
        with StateStore(path) as store:
            return store.import_snapshots([snapshot()])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(import_one, range(4)))
    assert sorted(results) == [0, 0, 0, 1]
    with StateStore(path) as store:
        assert store.snapshots(definition(), DAY) == [snapshot()]


def test_compact_report_omits_full_evidence_and_stays_model_sized(tmp_path):
    from stock_desk.tools.router_tools import compact_report

    evidence = tuple(
        DbEvidence(table="quotes", field=f"f{index}", value=index, trade_date=DAY)
        for index in range(80)
    )
    decision = Decision(
        agent="buffett",
        ts_code="600000.SH",
        trade_date=DAY,
        stance="bearish",
        conviction=50,
        thesis="估值与盈利不匹配。" * 400,
        risks=("证据样本长度不足。" * 100,),
        db_evidence=evidence,
        llm_called=True,
    )
    source = run().model_copy(update={"decisions": (decision,)})
    with StateStore(tmp_path / "state.sqlite3") as store:
        report = build_report(source, [definition()], store, persist=False)
    compact = compact_report(report)
    rendered = json.dumps(compact, ensure_ascii=False)

    assert compact["investors"][0]["decisions"][0]["stance"] == "bearish"
    assert compact["investors"][0]["decisions"][0]["evidence"] == 80
    assert "估值与盈利不匹配。" * 100 not in rendered
    assert len(rendered) < 20_000


def test_compact_report_bounds_multi_day_action_and_plan_history(tmp_path):
    from stock_desk.contracts import AnalysisBrief
    from stock_desk.investor.models import InvestorScope
    from stock_desk.router.models import RouterReport
    from stock_desk.tools.router_tools import compact_report

    definitions = [
        definition().model_copy(
            update={"investor": name, "display_name": name, "account_id": f"{name}-paper"}
        )
        for name in ("buffett", "yangjia", "zuoshou")
    ]
    briefs = tuple(
        AnalysisBrief(
            agent="researcher",
            ts_code=f"{index:06d}.SH",
            trade_date=DAY,
            summary="当日研究结论。" * 120,
            key_points=("关键观察。" * 40,) * 8,
            llm_called=True,
        )
        for index in range(14)
    )
    source = run().model_copy(update={"briefs": briefs})
    with StateStore(tmp_path / "state.sqlite3") as store:
        base = build_report(source, definitions, store, persist=False)

    investors = []
    for report_item in base.investors:
        scope = InvestorScope(
            investor=report_item.definition.investor,
            account_id=report_item.definition.account_id,
            strategy_version=report_item.definition.strategy_version,
        )
        actions = [
            _compact_test_audit(scope, DAY - dt.timedelta(days=index + 1), f"history-{index}")
            for index in range(120)
        ]
        if scope.investor == "buffett":
            actions.extend(
                _compact_test_audit(
                    scope,
                    DAY,
                    action,
                    action=action,
                    ts_code=f"60000{index}.SH",
                )
                for index, action in enumerate(("observe", "hold", "buy", "exit"))
            )
        plans = tuple(
            DailyPlan(
                investor=scope.investor,
                strategy_version=scope.strategy_version,
                trade_date=DAY - dt.timedelta(days=index),
                run_id=f"run-{index}",
                ts_code=f"{index:06d}.SH",
                observation_conditions=("条件描述。" * 40,) * 5,
                invalidation_conditions=("失效条件。" * 40,) * 5,
            )
            for index in range(20)
        )
        investors.append(report_item.model_copy(update={"actions": tuple(actions), "plans": plans}))

    report = RouterReport.model_validate(
        base.model_copy(update={"investors": tuple(investors)}).model_dump(mode="python")
    )
    compact = compact_report(report)
    rendered = json.dumps(compact, ensure_ascii=False)

    assert len(rendered) < 25_000
    buffett = next(item for item in compact["investors"] if item["investor"] == "buffett")
    current_actions = [
        action for action in buffett["actions"] if action["as_of"] == DAY.isoformat()
    ]
    assert {action["action"] for action in current_actions} >= {"buy", "exit", "hold"}
    trade_actions = {action["action"]: action for action in current_actions}
    assert trade_actions["buy"]["quantity"] == 100
    assert trade_actions["buy"]["limit_price"] == 10.25
    assert trade_actions["exit"]["quantity"] == 100
    assert buffett["actions_total"] == 124
    assert buffett["omitted_actions"] > 0
    assert buffett["plans_total"] == 20
    assert len(buffett["plans"]) <= 8


def _compact_test_audit(scope, as_of, suffix, *, action="observe", ts_code="600000.SH"):
    from stock_desk.investor.models import ActionAudit, ActionCheck, ActionIntent

    action_id = f"action-{scope.investor}-{suffix}"
    intent = ActionIntent(
        action_id=action_id,
        scope=scope,
        ts_code=ts_code,
        as_of=as_of,
        action=action,
        reason="保持审计记录简洁",
        quantity=100 if action in {"buy", "exit"} else None,
        limit_price=10.25 if action in {"buy", "exit"} else None,
    )
    return ActionAudit(
        action=intent,
        check=ActionCheck(
            action_id=action_id,
            strategy_version=scope.strategy_version,
            checker_revision="test",
            input_hash=f"input-{suffix}",
            rules_hash=f"rules-{suffix}",
            checked_at=as_of,
            status="pass",
        ),
        recorded_at=dt.datetime.combine(as_of, dt.time(16), tzinfo=dt.UTC),
    )
