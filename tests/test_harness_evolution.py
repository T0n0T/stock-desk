"""Deterministic integration tests for evolution reports and investor advisories."""

from __future__ import annotations

import datetime as dt
import json
from contextlib import contextmanager
from pathlib import Path
from shlex import split
from types import SimpleNamespace
from uuid import uuid4

import duckdb
import polars as pl
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from stock_desk.cli import main as cli_main
from stock_desk.contracts import AnalysisBrief, Budget, JobKind, JobStatus, RunReport
from stock_desk.evolution.models import (
    AttemptStats,
    CounterfactualDiff,
    EvolutionAdvisory,
    EvolutionExperiment,
    EvolutionHypothesis,
    FactorExplanation,
    ProbationObservation,
    ProbationRecord,
    ProbationSettlement,
    ProbationStatusEvent,
)
from stock_desk.evolution.store import EvolutionStore
from stock_desk.factors.evaluator import FactorEvalReport, HorizonMetrics
from stock_desk.factors.models import StrategyFactorBinding
from stock_desk.harness import runner
from stock_desk.investor.models import InvestorScope
from stock_desk.research import stock_cache
from stock_desk.roles.loader import load_roles
from stock_desk.router.display import JsonDisplaySkill, MarkdownDisplaySkill
from stock_desk.router.models import (
    OptimizationProposal,
    OptimizationRequest,
    PerformanceSnapshot,
    PerformanceWindow,
    RouterReport,
)
from stock_desk.router.summary import build_report, builtin_definitions
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools, investor_tools
from stock_desk.tools.router_tools import (
    COMPACT_COUNTERFACTUAL_DAYS,
    COMPACT_DIFFS_PER_DAY,
    COMPACT_FACTOR_VALUES_LIMIT,
    COMPACT_PROBATION_LIMIT,
    compact_report,
)

DAY = dt.date(2026, 12, 1)
START = dt.date(2026, 11, 20)
FUTURE = DAY + dt.timedelta(days=1)
CODE = "000001.SZ"
HEADING = "## 因子进化与考察期进展"
CANDIDATE = "rsi_6"


def _scope(investor="buffett", *, account=None, version="1"):
    return InvestorScope(
        investor=investor,
        account_id=account or f"{investor}-paper",
        strategy_version=version,
    )


def _run():
    return RunReport(
        run_id="run-evo-report",
        trade_date=DAY,
        kind=JobKind.DAILY_SIGNAL,
        started_at="2026-12-01T15:00:00+08:00",
        finished_at="2026-12-01T15:05:00+08:00",
        status=JobStatus.DONE,
        budget=Budget(max_llm_calls=50, used_llm_calls=5),
    )


def _candidate(
    store,
    key,
    *,
    scope=None,
    status="observing",
    created_on=START,
    evaluated_on=None,
    verdict="pass",
    stage="holdout",
    target_days=10,
    holdout_passed=1,
):
    scope = scope or _scope()
    request_id = f"req-{key}"
    hypothesis = store.save_hypothesis(
        EvolutionHypothesis(
            hypothesis_id=f"hyp-{key}",
            request_id=request_id,
            scope=scope,
            created_on=START,
            kind="factor_screen",
            summary=f"hypothesis {key}",
            rationale="test",
            source_window=PerformanceWindow(
                start_date=dt.date(2026, 11, 2),
                end_date=dt.date(2026, 11, 19),
                intervals=1,
                total_return=-0.04,
                source_refs=("nav:1", "nav:2"),
            ),
            candidate_factors=(
                StrategyFactorBinding(
                    factor_id=CANDIDATE,
                    factor_version="1",
                    role="reference",
                    interpretation="短线超买提示",
                ),
            ),
        )
    )
    experiment = store.save_experiment(
        EvolutionExperiment(
            experiment_id=f"exp-{key}",
            hypothesis_id=hypothesis.hypothesis_id,
            request_id=request_id,
            scope=scope,
            evaluated_on=evaluated_on or START,
            train_start=dt.date(2026, 8, 1),
            train_end=dt.date(2026, 10, 1),
            oos_start=dt.date(2026, 10, 2),
            oos_end=dt.date(2026, 11, 19),
            stage=stage,
            verdict=verdict,
            summary="candidate evaluation",
            factor_reports=(
                FactorEvalReport(
                    factor_id=CANDIDATE,
                    factor_version="1",
                    start_date=dt.date(2026, 8, 1),
                    end_date=dt.date(2026, 11, 19),
                    universe_size=12,
                    horizons=(
                        HorizonMetrics(
                            horizon_days=5,
                            sample_dates=15,
                            sample_rows=180,
                            coverage_ratio=1.0,
                            out_of_sample_ic=0.12,
                            icir=0.8,
                        ),
                    ),
                ),
            ),
        )
    )
    advisory = store.save_advisory(
        EvolutionAdvisory(
            advisory_id=f"adv-{key}",
            request_id=request_id,
            hypothesis_id=hypothesis.hypothesis_id,
            experiment_id=experiment.experiment_id,
            scope=scope,
            created_on=created_on,
            factor_explanations=(
                FactorExplanation(
                    factor_id=CANDIDATE,
                    economic_rationale="价格快速上涨后可能回落",
                    suitable_regime="震荡市",
                    invalidation_conditions=("持续单边趋势",),
                ),
            ),
            style_fit_note="价投短期逆风提醒",
            attempt_stats=AttemptStats(
                total_experiments=3, val_passed=1, holdout_passed=holdout_passed
            ),
            recommended_action="observe" if verdict == "pass" else "reject",
            summary=f"advisory {key}",
        )
    )
    if status is None:
        return None
    started_on = max(created_on, evaluated_on or created_on)
    probation = store.save_probation(
        ProbationRecord(
            probation_id=f"prob-{key}",
            experiment_id=experiment.experiment_id,
            hypothesis_id=hypothesis.hypothesis_id,
            advisory_id=advisory.advisory_id,
            request_id=request_id,
            scope=scope,
            started_on=started_on,
            target_trading_days=target_days,
        )
    )
    _transition(store, probation, "observing", started_on)
    if status != "observing":
        _transition(store, probation, status, max(started_on, DAY))
    return probation


def _transition(store, probation, status, day):
    store.save_probation_event(
        ProbationStatusEvent(
            event_id=f"{probation.probation_id}-{status}",
            probation_id=probation.probation_id,
            event_date=day,
            status=status,
            reason=f"probation {status}",
        )
    )


def _observe(store, probation, day, effect, nav, *, code=CODE, settle_on=None):
    store.save_probation_observation(
        ProbationObservation(
            observation_id=f"{probation.probation_id}-{day}",
            probation_id=probation.probation_id,
            trade_date=day,
            baseline_nav=nav,
            evaluated_codes=(code,),
            counterfactual_diffs=(
                CounterfactualDiff(
                    ts_code=code,
                    baseline_action="buy",
                    candidate_effect=effect,
                    reason="probation filter",
                    factor_values={CANDIDATE: 75.0},
                ),
            ),
        )
    )
    if settle_on:
        store.save_probation_settlement(
            ProbationSettlement(
                probation_id=probation.probation_id,
                source_trade_date=day,
                ts_code=code,
                horizon_days=5,
                settled_on=settle_on,
                realized_return_delta=0.02,
                note="settled return difference",
            )
        )


def _seed_pending_request(state_db, *, investor="buffett", request_id="req-harness"):
    definition = load_roles()[investor].definition()
    created_on = DAY - dt.timedelta(days=3)
    request = OptimizationRequest(
        request_id=request_id,
        investor=investor,
        strategy_version=definition.strategy_version,
        account_id=definition.account_id,
        created_on=created_on,
        source_run_id="run-review-source",
        window=PerformanceWindow(
            start_date=DAY - dt.timedelta(days=20),
            end_date=DAY - dt.timedelta(days=5),
            intervals=2,
            total_return=-0.08,
            source_refs=("nav:1", "nav:2", "nav:3"),
        ),
        questions=("请说明候选改动和验证方法。",),
    )
    with StateStore(state_db) as store:
        store.create_request(request)
    return definition, request


def _seed_answered_request(
    state_db,
    *,
    investor="buffett",
    request_id="req-harness",
    submitted_on: dt.date | None = None,
):
    definition, request = _seed_pending_request(state_db, investor=investor, request_id=request_id)
    proposal = OptimizationProposal(
        request_id=request_id,
        investor=investor,
        strategy_version=definition.strategy_version,
        account_id=definition.account_id,
        submitted_on=submitted_on or (DAY - dt.timedelta(days=1)),
        analysis="检查当前策略假设。",
        changes=("评估候选技术因子",),
        validation_plan="按时间顺序划分训练、验证和锁定样本。",
    )
    with StateStore(state_db) as store:
        store.answer(proposal)
    return definition, request


def _install_market_cache(monkeypatch, tmp_path, *, trading_days):
    cache_path = tmp_path / "market.duckdb"
    connection = duckdb.connect(str(cache_path))
    connection.execute(
        "CREATE TABLE stock_stk_factor_pro (trade_date DATE, ts_code VARCHAR, close_qfq DOUBLE)"
    )
    days = []
    current = DAY
    while len(days) < trading_days:
        if current.weekday() < 5:
            days.append(current)
        current -= dt.timedelta(days=1)
    days.reverse()
    connection.executemany(
        "INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)",
        [(day, CODE, 10.0 + index / 100) for index, day in enumerate(days)],
    )
    connection.close()

    @contextmanager
    def connect(*_args, **_kwargs):
        con = duckdb.connect(str(cache_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(stock_cache, "connect", connect)
    return cache_path


def _stub_harness_graphs(
    monkeypatch,
    *,
    answer_pending: bool = False,
    record_evolve_reject: bool = False,
    complete_research: bool = False,
    evolve_handler=None,
):
    compiled = []

    class _StubGraph:
        def __init__(self, role_name, tools, instruction, subagents):
            self.role_name = role_name
            self.tools = {tool.__name__: tool for tool in tools}
            self.instruction = instruction
            self.subagents = subagents

        def invoke(self, _payload, **_kwargs):
            if (
                complete_research
                and self.role_name == "router"
                and "阶段 research" in self.instruction
            ):
                for child in self.subagents:
                    child["runnable"].invoke({})
            elif complete_research and "candidate_pool" in self.tools:
                for pool in ("quality_screen", "yangjia_emotion_pool", "zuoshou_rebound_pool"):
                    if pool in self.instruction:
                        self.tools["candidate_pool"](pool)
            elif (
                answer_pending and self.role_name == "router" and "阶段 review" in self.instruction
            ):
                for child in self.subagents:
                    child["runnable"].invoke({})
            elif answer_pending and "respond_review" in self.tools:
                state = self.tools["state"]()
                for req in state.pending_requests:
                    self.tools["respond_review"](
                        req.request_id,
                        "检查当前策略假设。",
                        ["评估候选技术因子"],
                        "按时间顺序划分训练、验证和锁定样本。",
                    )
            elif (
                (record_evolve_reject or evolve_handler is not None)
                and self.role_name == "router"
                and "阶段 evolve" in self.instruction
            ):
                for child in self.subagents:
                    child["runnable"].invoke({})
            elif evolve_handler is not None and "review_context" in self.tools:
                evolve_handler(self.tools)
            elif record_evolve_reject and "record_no_viable_candidate" in self.tools:
                self.tools["record_no_viable_candidate"](
                    style_fit_note="stub no viable candidate",
                    summary="stub terminal advisory",
                )
            return {"messages": [SimpleNamespace(text="stub summary")]}

    def compile(role, _model, tools, _budget, *, instruction="", subagents=()):
        compiled.append(
            {
                "role": role.name,
                "tools": tuple(tool.__name__ for tool in tools),
                "instruction": instruction,
                "subagents": tuple(subagents),
            }
        )
        return _StubGraph(role.name, tools, instruction, subagents)

    monkeypatch.setattr(runner, "compile_role", compile)
    return compiled


def _seed_request_experiment(store, request, definition):
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    hypothesis = store.save_hypothesis(
        EvolutionHypothesis(
            hypothesis_id=f"hyp-{request.request_id}",
            request_id=request.request_id,
            scope=scope,
            created_on=DAY,
            kind="factor_screen",
            summary="existing attempt",
            rationale="persisted attempt prevents duplicate wake-up",
            source_window=request.window,
        )
    )
    store.save_experiment(
        EvolutionExperiment(
            experiment_id=f"exp-{request.request_id}",
            hypothesis_id=hypothesis.hypothesis_id,
            request_id=request.request_id,
            scope=scope,
            evaluated_on=DAY,
            train_start=DAY - dt.timedelta(days=10),
            train_end=DAY - dt.timedelta(days=7),
            oos_start=DAY - dt.timedelta(days=6),
            oos_end=DAY - dt.timedelta(days=1),
            stage="explore",
            verdict="fail",
            summary="existing explore experiment",
        )
    )


def test_router_tiers_probations_and_filters_future_data(tmp_path):
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db) as evo:
        watching = _candidate(evo, "watch", target_days=20)
        ready = _candidate(evo, "ready", scope=_scope("yangjia"), status="ready_for_decision")
        flagged = _candidate(evo, "flagged", status="flagged_degraded")
        _candidate(evo, "closed", status="closed")
        _candidate(evo, "future", created_on=FUTURE)
        _candidate(evo, "other-account", scope=_scope(account="buffett-other"))
        _candidate(evo, "future-holdout", evaluated_on=FUTURE, status="ready_for_decision")
        _transition(evo, watching, "ready_for_decision", FUTURE)
        for probation in (watching, ready):
            _observe(evo, probation, START, "would_block", 1.0, settle_on=DAY)
            _observe(
                evo, probation, DAY, "would_highlight", 1.05, settle_on=DAY + dt.timedelta(days=7)
            )
            _observe(evo, probation, FUTURE, "would_block", 3.0, code="600000.SH")
        _observe(evo, flagged, DAY, "aligned", None)

    with (
        StateStore(tmp_path / "state.sqlite3") as state,
        EvolutionStore(evolution_db, read_only=True) as evo,
    ):
        report = build_report(
            _run(), builtin_definitions(), state, persist=False, evolution_store=evo
        )

    assert report.evolution_summary is not None
    compact = compact_report(report)["evolution"]
    digest = {a["request_id"]: a for a in compact["recent_advisories"]}
    assert "req-future" not in digest
    assert "req-other-account" not in digest
    assert not digest["req-future-holdout"]["holdout_metrics"]
    assert digest["req-watch"]["investor"] == "buffett"
    assert digest["req-watch"]["attempt_stats"]["val_passed"] == 1
    assert digest["req-watch"]["factor_explanations"][0]["economic_rationale"]
    assert digest["req-watch"]["holdout_metrics"][0]["horizons"][0]["out_of_sample_ic"] == 0.12
    assert digest["req-watch"]["recommended_action"] == "observe"

    items = {item["probation_id"]: item for item in compact["probations"]}
    assert set(items) == {"prob-watch", "prob-ready", "prob-flagged"}
    watch = items["prob-watch"]
    assert watch["status"] == "observing"
    assert watch["progress"] == "2/20"
    assert (watch["would_block"], watch["would_highlight"]) == (1, 1)
    assert watch["settled_return_delta"] == pytest.approx(0.02)
    assert not {"counterfactual_details", "decide_command", "baseline_nav_change"} & watch.keys()

    compare = items["prob-ready"]
    assert compare["status"] == "ready_for_decision"
    assert compare["baseline_nav_change"] == pytest.approx(0.05)
    assert compare["style_fit_note"] == "价投短期逆风提醒"
    assert "stock-desk evolution decide exp-ready" in compare["decide_command"]
    assert "'--action'" not in compare["decide_command"]
    assert "--action '<approve|reject|defer>'" in compare["decide_command"]
    assert "--reviewer '<reviewer>'" in compare["decide_command"]
    assert "--rationale '<rationale>'" in compare["decide_command"]
    command = split(compare["decide_command"])
    assert command[command.index("--evolution-db") + 1] == str(evolution_db)
    assert command[command.index("--action") + 1] == "<approve|reject|defer>"
    assert command[command.index("--reviewer") + 1] == "<reviewer>"
    assert command[command.index("--rationale") + 1] == "<rationale>"
    daily = compare["counterfactual_details"]
    assert [item["trade_date"] for item in daily] == [str(START), str(DAY)]
    assert daily[0]["counterfactual_diffs"][0]["settled_on"] == str(DAY)
    assert daily[1]["counterfactual_diffs"][0]["settled_on"] is None
    assert daily[1]["counterfactual_diffs"][0]["realized_return_delta"] is None
    assert items["prob-flagged"]["status"] == "flagged_degraded"
    assert items["prob-flagged"]["baseline_nav_change"] is None
    assert items["prob-flagged"]["settled_return_delta"] is None
    assert "exp-flagged" in items["prob-flagged"]["decide_command"]

    markdown = MarkdownDisplaySkill().render(report)
    for term in (HEADING, "2/20", "ready_for_decision", "flagged_degraded", "+5.00%", CODE):
        assert term in markdown
    assert "600000.SH" not in markdown
    payload = JsonDisplaySkill().render(report)
    assert RouterReport.model_validate_json(payload) == report
    assert "600000.SH" not in payload


def test_router_omits_markdown_without_evolution_records(tmp_path):
    with (
        StateStore(tmp_path / "state.sqlite3") as state,
        EvolutionStore(tmp_path / "empty.sqlite3", read_only=True) as evo,
    ):
        legacy = build_report(_run(), builtin_definitions(), state, persist=False)
        empty = build_report(
            _run(), builtin_definitions(), state, persist=False, evolution_store=evo
        )

    assert legacy.evolution_summary is None
    assert "evolution_summary" not in json.loads(JsonDisplaySkill().render(legacy))
    assert "evolution" not in compact_report(legacy)
    assert compact_report(empty)["evolution"] == {"recent_advisories": [], "probations": []}
    assert HEADING not in MarkdownDisplaySkill().render(legacy)
    assert HEADING not in MarkdownDisplaySkill().render(empty)


def test_investor_state_projects_up_to_three_own_active_holdout_advisories(tmp_path):
    definition = next(d for d in builtin_definitions() if d.investor == "buffett")
    with (
        EvolutionStore(tmp_path / "evolution.sqlite3") as evo,
        StateStore(tmp_path / "state.sqlite3") as state,
    ):
        for index in range(4):
            _candidate(
                evo,
                f"active-{index}",
                created_on=START + dt.timedelta(days=index),
                status="ready_for_decision" if index == 2 else "observing",
            )
        _candidate(evo, "future", created_on=FUTURE)
        _candidate(evo, "unattached", created_on=DAY, status=None)
        _candidate(evo, "flagged", created_on=DAY, status="flagged_degraded")
        _candidate(evo, "closed", created_on=DAY, status="closed")
        _candidate(evo, "failed", created_on=DAY, verdict="fail", holdout_passed=0)
        _candidate(evo, "no-holdout-pass", created_on=DAY, holdout_passed=0)
        _candidate(evo, "explore-only", created_on=DAY, stage="explore")
        _candidate(evo, "future-eval", created_on=DAY, evaluated_on=FUTURE)
        _candidate(evo, "other-version", scope=_scope(version="2"), created_on=DAY)
        _candidate(evo, "other-account", scope=_scope(account="another-paper"), created_on=DAY)
        _candidate(evo, "other-investor", scope=_scope("yangjia"), created_on=DAY)
        bound = InvestorTools(definition, DAY, state, evolution_store=evo)
        projected = bound.state()
        history = InvestorTools(definition, START, state, evolution_store=evo).state()
        empty = InvestorTools(
            definition, START - dt.timedelta(days=1), state, evolution_store=evo
        ).state()
        legacy = InvestorTools(definition, DAY, state).state()

    assert [a["advisory_id"] for a in projected.evolution_advisories] == [
        "adv-active-3",
        "adv-active-2",
        "adv-active-1",
    ]
    assert projected.evolution_advisories[1]["probation_status"] == "ready_for_decision"
    assert [a["advisory_id"] for a in history.evolution_advisories] == ["adv-active-0"]
    assert "evolution_advisories" in projected.model_dump(mode="json")
    assert empty.evolution_advisories == legacy.evolution_advisories == ()
    assert "evolution_advisories" not in empty.model_dump()
    assert "evolution_advisories" not in legacy.model_dump()


def test_advisories_are_independent_of_investor_factor_sheet_and_action_check(tmp_path):
    roles = load_roles()
    role = roles["buffett"]
    definition = role.definition()

    def clock():
        return dt.datetime(2026, 12, 1, 16, tzinfo=dt.UTC)

    with (
        EvolutionStore(tmp_path / "evolution.sqlite3") as evo,
        StateStore(tmp_path / "state.sqlite3") as state,
    ):
        _candidate(evo, "candidate")
        run = runner._Run(None, roles, [definition], state, None, DAY, clock, 10, False)
        brief = AnalysisBrief(
            agent="researcher", ts_code=CODE, trade_date=DAY, summary="财务稳健", llm_called=True
        )
        run._save_analysis(brief, {role.pool: (CODE, (), ())}, ())
        baseline = InvestorTools(definition, DAY, state, clock=clock)
        with_evolution = InvestorTools(definition, DAY, state, clock=clock, evolution_store=evo)
        tools = [
            {
                tool.__name__: tool
                for tool in investor_tools(bound, None, None, factor_sheet=run._factor_sheet_for)
            }
            for bound in (baseline, with_evolution)
        ]
        regular, advisory = tools
        assert advisory["state"]().evolution_advisories[0]["advisory_id"] == "adv-candidate"
        assert advisory.keys() == regular.keys()
        sheet = advisory["read_factor_sheet"](CODE)
        assert sheet == regular["read_factor_sheet"](CODE)
        assert sheet["factors"]
        assert CANDIDATE not in {factor["factor_id"] for factor in sheet["factors"]}
        args = (CODE, "observe", "review evidence")
        assert advisory["check_action"](*args, idempotency_key="observe") == regular[
            "check_action"
        ](*args, idempotency_key="observe")


def test_evolution_list_formats_attempts_and_probation_status(tmp_path, capsys):
    path = tmp_path / "evolution.sqlite3"
    with EvolutionStore(path) as evo:
        observing = _candidate(evo, "watch", target_days=20)
        _observe(evo, observing, DAY, "would_block", 1.0)
        _candidate(evo, "flagged", status="flagged_degraded")
        _candidate(evo, "ready", status="ready_for_decision")
        _candidate(evo, "closed", status="closed")

    assert cli_main(["evolution", "--evolution-db", str(path), "list"]) == 0
    output = capsys.readouterr().out
    assert "attempts=1/3" in output
    for experiment, status in (
        ("exp-watch", "observing 1/20"),
        ("exp-flagged", "flagged_degraded"),
        ("exp-ready", "ready_for_decision"),
        ("exp-closed", "closed"),
    ):
        line = next(line for line in output.splitlines() if experiment in line)
        assert status in line


def test_evolution_decide_command_can_target_a_custom_store(tmp_path, capsys):
    path = tmp_path / "evolution state.sqlite3"
    with EvolutionStore(path) as evo:
        candidate = _candidate(evo, "candidate", status="ready_for_decision")

    assert (
        cli_main(
            [
                "evolution",
                "decide",
                candidate.experiment_id,
                "--evolution-db",
                str(path),
                "--action",
                "reject",
                "--reviewer",
                "operator",
                "--rationale",
                "test review",
                "--date",
                str(DAY),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["experiment_id"] == candidate.experiment_id
    with EvolutionStore(path, read_only=True) as evo:
        assert evo.latest_probation_status(candidate.probation_id, as_of=DAY) == "closed"


@pytest.mark.parametrize("with_evolution_db", [True, False])
def test_run_harness_cli_parses_optional_evolution_db(tmp_path, monkeypatch, with_evolution_db):
    def capture(date, **options):
        assert date == DAY
        received.update(options)
        return RouterReport(source_run=_run(), investors=())

    received = {}
    monkeypatch.setattr(runner, "run_harness", capture)
    path = tmp_path / "evolution.sqlite3"
    argv = [
        "run-harness",
        "--date",
        str(DAY),
        "--state-db",
        str(tmp_path / "state.db"),
        "--dry-run",
    ]
    if with_evolution_db:
        argv += ["--evolution-db", str(path)]
    assert cli_main(argv) == 0
    if with_evolution_db:
        assert isinstance(received["evolution_db"], Path)
        assert received["evolution_db"] == path
    else:
        assert received.get("evolution_db") is None
    assert not path.exists()


def test_run_harness_cli_real_runner_with_evolution_db_dry_run(tmp_path, monkeypatch, capsys):
    class _StubGraph:
        def invoke(self, _payload, **_kwargs):
            return {"messages": [SimpleNamespace(text="evolution router summary")]}

    monkeypatch.setattr(runner, "resolve_model", lambda _model=None: object())
    monkeypatch.setattr(runner, "compile_role", lambda *_args, **_kwargs: _StubGraph())
    monkeypatch.setattr(
        runner,
        "ResearchData",
        lambda as_of, _top_n=10: SimpleNamespace(as_of=as_of),
    )
    state = tmp_path / "state.sqlite3"
    evolution = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution) as evo:
        _candidate(evo, "ready", status="ready_for_decision")
    before_mtime = evolution.stat().st_mtime_ns

    rc = cli_main(
        [
            "run-harness",
            "--date",
            str(DAY),
            "--mode",
            "review",
            "--investor",
            "buffett",
            "--state-db",
            str(state),
            "--evolution-db",
            str(evolution),
            "--dry-run",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["evolution_summary"]["probations"][0]["probation_id"] == "prob-ready"
    assert not state.exists()
    assert evolution.stat().st_mtime_ns == before_mtime


def test_compact_report_bounds_large_evolution_histories(tmp_path):
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db) as evo:
        ready = _candidate(evo, "ready-big", status="ready_for_decision", target_days=20)
        for offset in range(12):
            day = START + dt.timedelta(days=offset)
            diffs = tuple(
                CounterfactualDiff(
                    ts_code=f"0000{idx:02d}.SZ",
                    baseline_action="buy",
                    candidate_effect="would_block",
                    reason="x" * 300,
                    factor_values={f"factor_{i:02d}": 80.0 + i for i in range(12)},
                )
                for idx in range(10)
            )
            evo.save_probation_observation(
                ProbationObservation(
                    observation_id=f"obs-{offset}",
                    probation_id=ready.probation_id,
                    trade_date=day,
                    baseline_nav=1.0 + offset * 0.01,
                    evaluated_codes=tuple(d.ts_code for d in diffs),
                    counterfactual_diffs=diffs,
                    notes=tuple(f"note-{i}" for i in range(6)),
                )
            )
        for idx in range(14):
            _candidate(evo, f"obs-{idx}", status="observing")

    with (
        StateStore(tmp_path / "state.sqlite3") as state,
        EvolutionStore(evolution_db, read_only=True) as evo,
    ):
        report = build_report(
            _run(), builtin_definitions(), state, persist=False, evolution_store=evo
        )

    assert len(report.evolution_summary.probations) == 15
    compact = compact_report(report)["evolution"]
    assert len(compact["probations"]) == COMPACT_PROBATION_LIMIT
    first = compact["probations"][0]
    assert first["probation_id"] == "prob-ready-big"
    assert len(first["counterfactual_details"]) == COMPACT_COUNTERFACTUAL_DAYS
    assert first["counterfactual_details"][-1]["trade_date"] == str(START + dt.timedelta(days=11))
    assert len(first["counterfactual_details"][0]["counterfactual_diffs"]) == COMPACT_DIFFS_PER_DAY
    first_diff = first["counterfactual_details"][0]["counterfactual_diffs"][0]
    assert len(first_diff["reason"]) <= 140
    assert len(first_diff["factor_values"]) == COMPACT_FACTOR_VALUES_LIMIT


def test_evolution_list_attributes_attempts_per_hypothesis(tmp_path, capsys):
    path = tmp_path / "evolution.sqlite3"
    scope = _scope()
    with EvolutionStore(path) as evo:
        for key, val_passed, total in (("h1", 1, 3), ("h2", 2, 5)):
            hyp = evo.save_hypothesis(
                EvolutionHypothesis(
                    hypothesis_id=f"hyp-{key}",
                    request_id="req-shared",
                    scope=scope,
                    created_on=START,
                    kind="factor_screen",
                    summary=f"hypothesis {key}",
                    rationale="test",
                    source_window=PerformanceWindow(
                        start_date=dt.date(2026, 11, 2),
                        end_date=dt.date(2026, 11, 19),
                        intervals=1,
                        total_return=-0.04,
                        source_refs=("nav:1", "nav:2"),
                    ),
                )
            )
            exp = evo.save_experiment(
                EvolutionExperiment(
                    experiment_id=f"exp-{key}",
                    hypothesis_id=hyp.hypothesis_id,
                    request_id="req-shared",
                    scope=scope,
                    evaluated_on=START,
                    train_start=dt.date(2026, 8, 1),
                    train_end=dt.date(2026, 10, 1),
                    oos_start=dt.date(2026, 10, 2),
                    oos_end=dt.date(2026, 11, 19),
                    stage="holdout",
                    verdict="pass",
                    summary="eval",
                )
            )
            evo.save_advisory(
                EvolutionAdvisory(
                    advisory_id=f"adv-{key}",
                    request_id="req-shared",
                    hypothesis_id=hyp.hypothesis_id,
                    experiment_id=exp.experiment_id,
                    scope=scope,
                    created_on=START,
                    style_fit_note="note",
                    attempt_stats=AttemptStats(
                        total_experiments=total, val_passed=val_passed, holdout_passed=1
                    ),
                    recommended_action="observe",
                    summary=f"summary {key}",
                )
            )

    assert cli_main(["evolution", "--evolution-db", str(path), "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    exp_h1 = next(line for line in lines if "exp-h1" in line)
    exp_h2 = next(line for line in lines if "exp-h2" in line)
    assert "attempts=1/3" in exp_h1
    assert "attempts=2/5" in exp_h2


def test_harness_skips_evolve_when_no_new_proposals(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch)
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db):
        pass

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=tmp_path / "state.sqlite3",
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    router_phases = [item["instruction"] for item in compiled if item["role"] == "router"]
    assert len(router_phases) == 1
    assert "阶段 summary" in router_phases[0]
    assert all("阶段 evolve" not in instruction for instruction in router_phases)
    assert report.source_run.status.value == "done"


def test_harness_evolves_new_answered_request_once_experiments_exist(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    state_db = tmp_path / "state.sqlite3"
    definition, request = _seed_pending_request(state_db)
    evolution_db = tmp_path / "evolution.sqlite3"

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.status.value == "done"
    researcher = next(item for item in compiled if item["role"] == "factor_researcher")
    assert researcher["tools"] == (
        "review_context",
        "list_available_factors",
        "run_explore_experiment",
        "submit_for_holdout",
        "record_no_viable_candidate",
    )
    evolve_phase = next(
        item
        for item in compiled
        if item["role"] == "router" and "阶段 evolve" in item["instruction"]
    )
    assert [child["name"] for child in evolve_phase["subagents"]] == ["factor_researcher"]

    with EvolutionStore(evolution_db) as evo:
        _seed_request_experiment(evo, request, definition)
    compiled.clear()

    runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert not any(item["role"] == "factor_researcher" for item in compiled)
    assert all("阶段 evolve" not in item["instruction"] for item in compiled)


def test_harness_records_insufficient_data_without_waking_researcher(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=15)
    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db)
    evolution_db = tmp_path / "evolution.sqlite3"

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert not any(item["role"] == "factor_researcher" for item in compiled)
    assert all("阶段 evolve" not in item["instruction"] for item in compiled)
    with EvolutionStore(evolution_db, read_only=True) as evo:
        advisories = evo.list_advisories(request_id="req-harness", as_of=DAY)
    assert len(advisories) == 1
    assert advisories[0].recommended_action == "defer"
    assert "insufficient_data" in advisories[0].summary
    assert report.evolution_summary.recent_advisories[0].recommended_action == "defer"


def test_daily_harness_advances_probation_after_settlement_and_reports_progress(
    tmp_path, monkeypatch
):
    _stub_harness_graphs(monkeypatch, complete_research=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=5)
    definition = load_roles()["buffett"].definition()
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    state_db = tmp_path / "state.sqlite3"
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db) as evo:
        probation = _candidate(
            evo, "daily", scope=scope, status="observing", created_on=START, target_days=2
        )
        _observe(evo, probation, DAY - dt.timedelta(days=1), "aligned", 1.0)

    def settle_paper(ledger, _report):
        ledger.store.import_snapshots(
            [
                PerformanceSnapshot(
                    investor=definition.investor,
                    account_id=definition.account_id,
                    strategy_version=definition.strategy_version,
                    trade_date=DAY,
                    unit_nav=1.25,
                    cash=100_000,
                    equity=100_000,
                    source="paper",
                    source_ref="settle:daily-test",
                )
            ]
        )

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY, candidates=lambda _pool, **_kw: {}),
        model=object(),
        temporary_replay=True,
        settle_paper=settle_paper,
    )

    assert len(report.evolution_summary.probations) == 1
    progress = report.evolution_summary.probations[0]
    assert progress.probation_id == probation.probation_id
    assert progress.status == "ready_for_decision"
    assert progress.progress == "2/2"
    with EvolutionStore(evolution_db, read_only=True) as evo:
        latest = evo.list_probation_observations(probation.probation_id, as_of=DAY)[-1]
    assert latest.trade_date == DAY
    assert latest.baseline_nav == pytest.approx(1.25)


def test_harness_evolution_dry_run_leaves_source_databases_untouched(tmp_path, monkeypatch):
    _stub_harness_graphs(monkeypatch, answer_pending=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=15)
    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db)
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db):
        pass
    state_before = state_db.read_bytes()
    evolution_before = evolution_db.read_bytes()

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        dry_run=True,
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
    )

    assert report.preview is True
    assert report.evolution_summary.recent_advisories[0].recommended_action == "defer"
    assert state_db.read_bytes() == state_before
    assert evolution_db.read_bytes() == evolution_before
    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert evo.list_advisories(request_id="req-harness") == ()


def test_daily_harness_advances_only_selected_investor_probations(tmp_path, monkeypatch):
    _stub_harness_graphs(monkeypatch, complete_research=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=5)
    roles = load_roles()
    buffett_def = roles["buffett"].definition()
    yangjia_def = roles["yangjia"].definition()
    buffett_scope = InvestorScope(
        investor=buffett_def.investor,
        account_id=buffett_def.account_id,
        strategy_version=buffett_def.strategy_version,
    )
    yangjia_scope = InvestorScope(
        investor=yangjia_def.investor,
        account_id=yangjia_def.account_id,
        strategy_version=yangjia_def.strategy_version,
    )
    state_db = tmp_path / "state.sqlite3"
    evolution_db = tmp_path / "evolution.sqlite3"
    with StateStore(state_db) as store:
        store.import_snapshots(
            [
                PerformanceSnapshot(
                    investor=yangjia_def.investor,
                    account_id=yangjia_def.account_id,
                    strategy_version=yangjia_def.strategy_version,
                    trade_date=DAY,
                    unit_nav=1.12,
                    cash=100_000,
                    equity=100_000,
                    source="paper",
                    source_ref="settle:yangjia",
                )
            ]
        )
    with EvolutionStore(evolution_db) as evo:
        buffett_prob = _candidate(
            evo, "b-sel", scope=buffett_scope, status="observing", created_on=START, target_days=2
        )
        yangjia_prob = _candidate(
            evo, "y-unsel", scope=yangjia_scope, status="observing", created_on=START, target_days=1
        )

    runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY, candidates=lambda _pool, **_kw: {}),
        model=object(),
        temporary_replay=True,
    )

    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert len(evo.list_probation_observations(buffett_prob.probation_id, as_of=DAY)) == 1
        assert evo.list_probation_observations(yangjia_prob.probation_id, as_of=DAY) == ()
        assert evo.latest_probation_status(yangjia_prob.probation_id, as_of=DAY) == "observing"


def test_daily_harness_records_probation_error_when_calendar_table_missing(tmp_path, monkeypatch):
    _stub_harness_graphs(monkeypatch)
    empty_db = tmp_path / "empty.duckdb"
    duckdb.connect(str(empty_db)).close()

    @contextmanager
    def connect_empty(*_args, **_kwargs):
        con = duckdb.connect(str(empty_db), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(stock_cache, "connect", connect_empty)
    definition = load_roles()["buffett"].definition()
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db) as evo:
        _candidate(evo, "missing-cal", scope=scope, status="observing", created_on=START)

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=tmp_path / "state.sqlite3",
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.status.value == "degraded"
    assert any(err.startswith("probation:") for err in report.source_run.errors)


def test_harness_evolve_skips_requests_with_existing_advisory_across_dates_and_rejections(
    tmp_path, monkeypatch
):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=15)
    state_db = tmp_path / "state.sqlite3"
    definition, _req1 = _seed_pending_request(state_db, request_id="req-defer")
    _seed_pending_request(state_db, request_id="req-reject")
    evolution_db = tmp_path / "evolution.sqlite3"
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    with EvolutionStore(evolution_db) as evo:
        evo.save_advisory(
            EvolutionAdvisory(
                advisory_id="adv-existing-reject",
                request_id="req-reject",
                scope=scope,
                created_on=START,
                style_fit_note="无有效候选",
                attempt_stats=AttemptStats(total_experiments=0, val_passed=0, holdout_passed=0),
                recommended_action="reject",
                summary="已人工拒绝，无需重复唤醒",
            )
        )

    # Day 1: insufficient data -> records one defer advisory, does not wake researcher.
    runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )
    assert not any(item["role"] == "factor_researcher" for item in compiled)
    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert len(evo.list_advisories(request_id="req-defer")) == 1

    # Later date with still insufficient data -> does not append a second advisory.
    next_day = DAY + dt.timedelta(days=1)
    compiled.clear()
    runner.run_harness(
        next_day,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=next_day),
        model=object(),
        clock=lambda: dt.datetime(2026, 12, 2, 16, tzinfo=dt.UTC),
        temporary_replay=True,
    )
    assert not any(item["role"] == "factor_researcher" for item in compiled)
    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert len(evo.list_advisories(request_id="req-defer")) == 1

    # Once sufficient data is available -> still skips both req-defer and req-reject.
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    _install_market_cache(monkeypatch, full_dir, trading_days=100)
    compiled.clear()
    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )
    assert report.source_run.errors == ()
    assert not any(item["role"] == "factor_researcher" for item in compiled)
    assert all("阶段 evolve" not in item["instruction"] for item in compiled)


def test_harness_evolve_locks_universe_from_investor_historical_pool_union(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    cache_path = tmp_path / "pool_market.duckdb"
    con = duckdb.connect(str(cache_path))
    con.execute(
        "CREATE TABLE stock_stk_factor_pro (trade_date DATE, ts_code VARCHAR, close_qfq DOUBLE)"
    )
    days = []
    current = DAY
    while len(days) < 100:
        if current.weekday() < 5:
            days.append(current)
        current -= dt.timedelta(days=1)
    days.reverse()
    rows = [
        (day, code, 10.0 + idx * 0.01)
        for idx, day in enumerate(days)
        for code in ("000001.SZ", "000002.SZ", "600000.SH")
    ]
    con.executemany("INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?)", rows)
    con.close()

    @contextmanager
    def connect_pool(*_args, **_kwargs):
        c = duckdb.connect(str(cache_path), read_only=True)
        try:
            yield c
        finally:
            c.close()

    monkeypatch.setattr(stock_cache, "connect", connect_pool)

    captured_sessions = []
    orig_session = runner.EvolutionToolSession

    def capture_session(*args, **kwargs):
        sess = orig_session(*args, **kwargs)
        captured_sessions.append(sess)
        return sess

    monkeypatch.setattr(runner, "EvolutionToolSession", capture_session)
    monkeypatch.setattr(
        runner,
        "quality_screen_pool",
        lambda con, day, top_n=10, fundamentals_fetcher=None: pl.DataFrame(
            {
                "ts_code": ["000001.SZ" if day == days[10] else "000002.SZ"]
                if day in {days[10], days[-5]}
                else []
            },
            schema={"ts_code": pl.Utf8},
        ),
    )

    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db)
    evolution_db = tmp_path / "evolution.sqlite3"

    runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert len(captured_sessions) == 1
    assert captured_sessions[0].split.universe == ("000001.SZ", "000002.SZ")
    assert any(item["role"] == "factor_researcher" for item in compiled)


def test_harness_evolve_real_graph_enrolls_probation_and_blocks_forbidden_tool(
    tmp_path, monkeypatch
):
    cache_path = tmp_path / "real_evo.duckdb"
    con = duckdb.connect(str(cache_path))
    con.execute(
        "CREATE TABLE stock_stk_factor_pro "
        "(trade_date DATE, ts_code VARCHAR, close_qfq DOUBLE, rsi_qfq_6 DOUBLE)"
    )
    days = []
    current = DAY
    while len(days) < 100:
        if current.weekday() < 5:
            days.append(current)
        current -= dt.timedelta(days=1)
    days.reverse()
    codes = [f"00000{i}.SZ" for i in range(1, 6)]
    rows = []
    for d_idx, day in enumerate(days):
        for s_idx, code in enumerate(codes):
            # Higher rsi_6 -> stronger future return so rsi_6 passes Val and Holdout.
            growth = 1.0 + 0.002 * (s_idx + 1)
            close_qfq = 10.0 * (growth**d_idx)
            rsi_6 = 30.0 + 10.0 * s_idx
            rows.append((day, code, close_qfq, rsi_6))
    con.executemany("INSERT INTO stock_stk_factor_pro VALUES (?, ?, ?, ?)", rows)
    con.close()

    @contextmanager
    def connect_real(*_args, **_kwargs):
        c = duckdb.connect(str(cache_path), read_only=True)
        try:
            yield c
        finally:
            c.close()

    monkeypatch.setattr(stock_cache, "connect", connect_real)

    def _tc(name, **args):
        return AIMessage(
            content="",
            tool_calls=[{"id": f"call_{uuid4().hex[:8]}", "name": name, "args": args}],
        )

    class _Bound:
        def __init__(self, tool_names, parent):
            self.tool_names = tool_names
            self.parent = parent

        def invoke(self, messages, config=None):
            return self.parent.reply(self.tool_names, messages)

    class _RealEvolveModel(GenericFakeChatModel):
        forbidden_rejected: bool = False
        researcher_wakes: int = 0

        def __init__(self):
            super().__init__(messages=iter([]))

        def bind_tools(self, tools, **kwargs):
            names = {getattr(t, "name", getattr(t, "__name__", "")) for t in tools}
            return _Bound(names, self)

        def reply(self, tool_names, messages):
            system = next((m.text for m in messages if m.type == "system"), "")
            last = messages[-1]
            if "report_summary" in tool_names:
                if last.type == "tool":
                    return AIMessage(content="router done")
                if "阶段 review" in system:
                    return _tc(
                        "task",
                        subagent_type="buffett",
                        description="回答自身待答复盘追问。",
                    )
                if "阶段 evolve" in system:
                    return _tc(
                        "task",
                        subagent_type="factor_researcher",
                        description="执行受控因子进化探索并提交终审。",
                    )
                return _tc("report_summary")
            if "respond_review" in tool_names:
                if last.type == "human":
                    return _tc("state")
                if last.type == "tool" and last.name == "state":
                    req_id = json.loads(last.text)["pending_requests"][0]["request_id"]
                    return _tc(
                        "respond_review",
                        request_id=req_id,
                        analysis="检查近期收益与风格适配。",
                        changes=["评估候选技术因子 rsi_6"],
                        validation_plan="按时间顺序切分 Train / Val / Locked Holdout 验证。",
                    )
                return AIMessage(content="已完成复盘回答。")
            if "run_explore_experiment" in tool_names:
                if last.type == "human":
                    self.researcher_wakes += 1
                    return _tc("record_action", ts_code=codes[0], action="buy")
                if last.type == "tool" and last.name == "record_action":
                    if last.status == "error" and "unavailable" in last.text.lower():
                        self.forbidden_rejected = True
                    return _tc("review_context")
                if last.type == "tool" and last.name == "review_context":
                    return _tc(
                        "run_explore_experiment",
                        kind="factor_screen",
                        summary="测试 rsi_6 候选因子",
                        rationale="检验短线强弱分化",
                        candidate_factors=[
                            {
                                "factor_id": "rsi_6",
                                "factor_version": "1",
                                "role": "context_filter",
                                "interpretation": "短线强弱过滤",
                            }
                        ],
                        expressions=[],
                    )
                if last.type == "tool" and last.name == "run_explore_experiment":
                    exp_id = json.loads(last.text)["experiment_id"]
                    return _tc(
                        "submit_for_holdout",
                        experiment_id=exp_id,
                        factor_explanations=[
                            {
                                "factor_id": "rsi_6",
                                "factor_version": "1",
                                "economic_rationale": "短线动量强弱反映资金承接",
                                "suitable_regime": "结构性轮动",
                                "invalidation_conditions": ["极端流动性冲击"],
                            }
                        ],
                        style_fit_note="仅作参考过滤，不替代估值锚",
                        recommended_action="observe",
                    )
                return AIMessage(content="因子进化终审完成。")
            return AIMessage(content="done")

    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db)
    evolution_db = tmp_path / "evolution.sqlite3"
    model = _RealEvolveModel()

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=model,
        temporary_replay=True,
    )

    assert report.source_run.status.value == "done"
    assert model.researcher_wakes == 1
    assert model.forbidden_rejected is True
    with EvolutionStore(evolution_db, read_only=True) as evo:
        holdouts = evo.list_experiments(request_id="req-harness", stage="holdout")
        advisories = evo.list_advisories(request_id="req-harness")
        probations = evo.list_probations(as_of=DAY)
    assert len(holdouts) == 1
    assert holdouts[0].verdict == "pass"
    assert len(advisories) == 1
    assert advisories[0].recommended_action == "observe"
    assert len(probations) == 1
    assert report.evolution_summary is not None
    assert len(report.evolution_summary.probations) == 1
    assert report.evolution_summary.probations[0].status == "observing"

    # Second run must not wake factor_researcher again.
    runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=model,
        temporary_replay=True,
    )
    assert model.researcher_wakes == 1


def test_harness_evolve_historical_replay_ignores_future_advisory(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    state_db = tmp_path / "state.sqlite3"
    definition, _req = _seed_pending_request(state_db, request_id="req-replay")
    evolution_db = tmp_path / "evolution.sqlite3"
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    future_day = DAY + dt.timedelta(days=2)
    with EvolutionStore(evolution_db) as evo:
        evo.save_advisory(
            EvolutionAdvisory(
                advisory_id="adv-future-reject",
                request_id="req-replay",
                scope=scope,
                created_on=future_day,
                style_fit_note="未来日期拒绝记录",
                attempt_stats=AttemptStats(total_experiments=0, val_passed=0, holdout_passed=0),
                recommended_action="reject",
                summary="未来日期才写入的拒绝建议",
            )
        )

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.errors == ()
    assert any(item["role"] == "factor_researcher" for item in compiled)


def test_harness_evolve_pool_union_scans_full_window_without_early_cutoff(tmp_path, monkeypatch):
    _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)

    captured_sessions = []
    orig_session = runner.EvolutionToolSession

    def capture_session(*args, **kwargs):
        sess = orig_session(*args, **kwargs)
        captured_sessions.append(sess)
        return sess

    monkeypatch.setattr(runner, "EvolutionToolSession", capture_session)

    call_idx = {"n": 0}

    def fake_quality_pool(con, day, top_n=10):
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx < 7:
            codes = [f"{idx * 10 + j:06d}.SZ" for j in range(10)]
        elif idx == 89:
            codes = ["999999.SH"]
        else:
            codes = []
        return pl.DataFrame({"ts_code": codes}, schema={"ts_code": pl.Utf8})

    monkeypatch.setattr(runner, "quality_screen_pool", fake_quality_pool)

    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db)
    evolution_db = tmp_path / "evolution.sqlite3"

    runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert len(captured_sessions) == 1
    universe = captured_sessions[0].split.universe
    assert len(universe) == 71
    assert "999999.SH" in universe
    assert call_idx["n"] == 90


def test_harness_skips_evolve_for_prior_day_answered_request(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    state_db = tmp_path / "state.sqlite3"
    _seed_answered_request(state_db, request_id="req-prior")
    evolution_db = tmp_path / "evolution.sqlite3"

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.status.value == "done"
    assert not any(item["role"] == "factor_researcher" for item in compiled)
    assert all("阶段 evolve" not in item["instruction"] for item in compiled)


def test_harness_evolve_degrades_when_router_skips_task_and_writes_summary(tmp_path, monkeypatch):
    _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=False)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db, request_id="req-noop")
    evolution_db = tmp_path / "evolution.sqlite3"

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.status.value == "degraded"
    assert any(
        err == "evolve req-noop: no terminal advisory recorded" for err in report.source_run.errors
    )
    assert report.router_summary == "stub summary"


def test_harness_temporary_replay_rejects_evolution_db_outside_temp_root(tmp_path, monkeypatch):
    import tempfile

    allowed_tmp = tmp_path / "allowed_tmp"
    outside_dir = tmp_path / "outside"
    allowed_tmp.mkdir()
    outside_dir.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(allowed_tmp))

    _stub_harness_graphs(monkeypatch, answer_pending=True)
    _install_market_cache(monkeypatch, allowed_tmp, trading_days=15)
    state_db = allowed_tmp / "state.sqlite3"
    _seed_pending_request(state_db)
    outside_evo = outside_dir / "evolution.sqlite3"
    with pytest.raises(ValueError, match="temporary evolution store"):
        runner.run_harness(
            DAY,
            investors=("buffett",),
            mode="review",
            state_db=state_db,
            evolution_db=outside_evo,
            research_data=SimpleNamespace(as_of=DAY),
            model=object(),
            temporary_replay=True,
        )
    assert not outside_evo.exists()


def test_harness_dry_run_replay_excludes_future_proposal_and_allows_answering(
    tmp_path, monkeypatch
):
    _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    state_db = tmp_path / "state.sqlite3"
    _seed_answered_request(
        state_db,
        request_id="req-future-proposal",
        submitted_on=DAY + dt.timedelta(days=2),
    )
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db):
        pass
    state_before = state_db.read_bytes()

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        dry_run=True,
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
    )

    assert report.source_run.status.value == "done"
    assert report.source_run.errors == ()
    assert report.evolution_summary is not None
    assert len(report.evolution_summary.recent_advisories) == 1
    assert state_db.read_bytes() == state_before


def test_daily_harness_rerun_on_enrollment_date_does_not_advance_probation(tmp_path, monkeypatch):
    _stub_harness_graphs(monkeypatch)
    _install_market_cache(monkeypatch, tmp_path, trading_days=5)
    definition = load_roles()["buffett"].definition()
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db) as evo:
        prob = _candidate(
            evo, "same-day", scope=scope, status="observing", created_on=DAY, target_days=1
        )

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=tmp_path / "state.sqlite3",
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert not any(err.startswith("probation:") for err in report.source_run.errors)
    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert evo.list_probation_observations(prob.probation_id, as_of=DAY) == ()
        assert evo.latest_probation_status(prob.probation_id, as_of=DAY) == "observing"


def test_daily_harness_records_probation_error_when_calendar_table_missing_trade_date(
    tmp_path, monkeypatch
):
    _stub_harness_graphs(monkeypatch)
    bad_db = tmp_path / "bad_cal.duckdb"
    con = duckdb.connect(str(bad_db))
    con.execute("CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR)")
    con.execute("INSERT INTO stock_stk_factor_pro VALUES (?)", [CODE])
    con.close()

    @contextmanager
    def connect_bad(*_args, **_kwargs):
        c = duckdb.connect(str(bad_db), read_only=True)
        try:
            yield c
        finally:
            c.close()

    monkeypatch.setattr(stock_cache, "connect", connect_bad)
    definition = load_roles()["buffett"].definition()
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    evolution_db = tmp_path / "evolution.sqlite3"
    with EvolutionStore(evolution_db) as evo:
        _candidate(evo, "bad-cal", scope=scope, status="observing", created_on=START)

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=tmp_path / "state.sqlite3",
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.status.value == "degraded"
    assert any(err.startswith("probation:") for err in report.source_run.errors)


def test_harness_retries_stranded_proposal_after_cache_failure_and_preserves_split_budget(
    tmp_path, monkeypatch
):
    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db, request_id="req-retry")
    evolution_db = tmp_path / "evolution.sqlite3"

    # Run 1: review answers proposal, then cache fails during evolve.
    _stub_harness_graphs(monkeypatch, answer_pending=True)

    @contextmanager
    def broken_cache(*_args, **_kwargs):
        raise OSError("transient cache outage")
        yield  # pragma: no cover

    monkeypatch.setattr(stock_cache, "connect", broken_cache)
    first = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )
    assert first.source_run.status.value == "degraded"
    assert any(err.startswith("evolve:") for err in first.source_run.errors)

    # Run 2: cache recovers; evolve runs 1 explore experiment and stops before terminal advisory.
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    captured_splits: list[tuple[str, str, int]] = []

    def explore_only(tools):
        ctx = tools["review_context"]()
        captured_splits.append((ctx["train_start"], ctx["val_end"], ctx["remaining_experiments"]))
        tools["run_explore_experiment"](
            "factor_screen",
            "retry explore 1",
            "test durable retry after partial exploration",
            candidate_factors=[
                {"factor_id": "rsi_6", "role": "context_filter", "interpretation": "overbought"}
            ],
        )

    _stub_harness_graphs(monkeypatch, answer_pending=True, evolve_handler=explore_only)
    second = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )
    assert second.source_run.status.value == "degraded"
    assert any(
        err == "evolve req-retry: no terminal advisory recorded" for err in second.source_run.errors
    )
    assert captured_splits == [(captured_splits[0][0], captured_splits[0][1], 6)]

    # Run 3: retry reuses locked split with remaining budget (5) and records terminal advisory.
    def finish_evolve(tools):
        ctx = tools["review_context"]()
        captured_splits.append((ctx["train_start"], ctx["val_end"], ctx["remaining_experiments"]))
        assert len(ctx["prior_experiments"]) == 1
        tools["record_no_viable_candidate"](
            style_fit_note="completed on retry",
            summary="terminal advisory after retry",
        )

    _stub_harness_graphs(monkeypatch, answer_pending=True, evolve_handler=finish_evolve)
    third = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )
    assert third.source_run.status.value == "done"
    assert third.source_run.errors == ()
    assert captured_splits[1] == (captured_splits[0][0], captured_splits[0][1], 5)

    # Run 4: completed work is not re-run.
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    fourth = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )
    assert fourth.source_run.status.value == "done"
    assert not any(item["role"] == "factor_researcher" for item in compiled)


def test_daily_harness_incomplete_research_leaves_probation_retryable_while_settling_prior(
    tmp_path, monkeypatch
):
    _install_market_cache(monkeypatch, tmp_path, trading_days=10)
    definition = load_roles()["buffett"].definition()
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    state_db = tmp_path / "state.sqlite3"
    evolution_db = tmp_path / "evolution.sqlite3"
    prior_day = DAY - dt.timedelta(days=1)
    with EvolutionStore(evolution_db) as evo:
        probation = _candidate(
            evo, "retry-prob", scope=scope, status="observing", created_on=START, target_days=2
        )
        evo.save_probation_observation(
            ProbationObservation(
                observation_id="obs-prior-retry",
                probation_id=probation.probation_id,
                trade_date=prior_day,
                evaluated_codes=(CODE,),
                counterfactual_diffs=(
                    CounterfactualDiff(
                        ts_code=CODE,
                        baseline_action="buy",
                        candidate_effect="would_block",
                        factor_values={"bias_6": 10.0},
                        reason="blocked",
                        horizon_days=1,
                    ),
                ),
                baseline_nav=1.0,
            )
        )

    # Run 1: research misses candidate pool -> prior observation settles, DAY is NOT recorded.
    _stub_harness_graphs(monkeypatch, complete_research=False)
    first = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY, candidates=lambda _pool, **_kw: {}),
        model=object(),
        temporary_replay=True,
    )
    assert first.source_run.status.value == "degraded"
    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert [o.trade_date for o in evo.list_probation_observations(probation.probation_id)] == [
            prior_day
        ]
        assert evo.latest_probation_status(probation.probation_id, as_of=DAY) == "observing"
        assert len(evo.list_probation_settlements(probation.probation_id, as_of=DAY)) == 1

    # Run 2: same-day retry with complete research records DAY and advances to ready_for_decision.
    _stub_harness_graphs(monkeypatch, complete_research=True)
    second = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="daily",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY, candidates=lambda _pool, **_kw: {}),
        model=object(),
        temporary_replay=True,
    )
    assert second.source_run.status.value == "done"
    with EvolutionStore(evolution_db, read_only=True) as evo:
        assert [o.trade_date for o in evo.list_probation_observations(probation.probation_id)] == [
            prior_day,
            DAY,
        ]
        assert (
            evo.latest_probation_status(probation.probation_id, as_of=DAY) == "ready_for_decision"
        )


def test_harness_evolve_propagates_duckdb_io_error_with_pool_and_date(tmp_path, monkeypatch):
    compiled = _stub_harness_graphs(monkeypatch, answer_pending=True, record_evolve_reject=True)
    _install_market_cache(monkeypatch, tmp_path, trading_days=100)
    state_db = tmp_path / "state.sqlite3"
    _seed_pending_request(state_db, request_id="req-io-err")
    evolution_db = tmp_path / "evolution.sqlite3"

    seen_dates: list[dt.date] = []

    def flaky_quality_pool(_con, day, top_n=10, point_in_time=False):
        seen_dates.append(day)
        if len(seen_dates) == 2:
            raise duckdb.IOException("simulated disk I/O error")
        return pl.DataFrame({"ts_code": [CODE]}, schema={"ts_code": pl.Utf8})

    monkeypatch.setattr(runner, "quality_screen_pool", flaky_quality_pool)

    report = runner.run_harness(
        DAY,
        investors=("buffett",),
        mode="review",
        state_db=state_db,
        evolution_db=evolution_db,
        research_data=SimpleNamespace(as_of=DAY),
        model=object(),
        temporary_replay=True,
    )

    assert report.source_run.status.value == "degraded"
    assert not any(item["role"] == "factor_researcher" for item in compiled)
    failing_day = seen_dates[1].isoformat()
    assert any("quality_screen" in err and failing_day in err for err in report.source_run.errors)
