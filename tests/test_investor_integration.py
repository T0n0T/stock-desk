"""Host-bound integration, using only temporary state and immutable inputs."""

import datetime as dt
import json
import sqlite3

import pytest

from qr.contracts import DbEvidence, Decision, JobKind, RunReport
from qr.investor.tools import InvestorTools
from qr.router.models import InvestorDefinition
from qr.router.state import StateStore
from qr.router.summary import build_report

DAY = dt.date(2026, 11, 27)
NOW = dt.datetime(2026, 11, 27, 16, tzinfo=dt.UTC)
CODE = "000001.SZ"


def definition(name="weak_to_strong"):
    return InvestorDefinition(
        investor=name, display_name=name, strategy_version="1", account_id="paper"
    )


def run(name="weak_to_strong"):
    return RunReport(
        run_id="integration-run",
        trade_date=DAY,
        kind=JobKind.DAILY_SIGNAL,
        started_at=f"{DAY}T15:00:00",
        decisions=(
            Decision(
                agent=name,
                ts_code=CODE,
                trade_date=DAY,
                stance="bullish",
                conviction=80,
                thesis="Original remains intact",
                llm_called=False,
                db_evidence=(
                    DbEvidence(table="cycle", field="mkt_phase", value="ebb", trade_date=DAY),
                ),
            ),
        ),
    )


def test_full_tool_chain_aggregates_actions_research_and_sources(tmp_path):
    from qr.investor.models import ThesisReview
    from qr.investor.store import InvestorRepository
    from qr.router.display import MarkdownDisplaySkill

    d, source = definition(), run()
    with StateStore(tmp_path / "state.db") as store:
        tools = InvestorTools(d, DAY, store, clock=lambda: NOW)
        package = InvestorRepository(store).import_run(source, tools.scope, CODE, clock=lambda: NOW)
        ref = f"evidence:{package.package_id}"
        note = tools.append_note(
            CODE, "Track an invalidation", source_refs=(ref,), idempotency_key="note"
        )
        tools.watch(CODE, True, reason="research", idempotency_key="watch")
        tools.review_thesis(
            CODE,
            ThesisReview(
                hypothesis_ref=f"event:{note.event_id}",
                status="weakened",
                evidence_refs=(ref,),
                invalidation_conditions=("no mainline",),
            ),
            idempotency_key="thesis",
        )
        plan = tools.save_plan(
            CODE,
            run_ref=f"run:{source.run_id}",
            observation_conditions=("confirmation",),
            invalidation_conditions=("ebb persists",),
            idempotency_key="plan",
        )
        args = {"source_refs": (ref, f"plan:{plan.event_id}"), "idempotency_key": "action"}
        check = tools.check_action(CODE, "buy", "proposal", **args)
        audit = tools.record_action(CODE, "buy", "proposal", **args)
        assert check == audit.check
        assert check.status == "blocked"
        future = InvestorTools(
            d, DAY + dt.timedelta(days=1), store, clock=lambda: NOW + dt.timedelta(days=1)
        )
        future.append_note(CODE, "future event", idempotency_key="future")
        report = build_report(source, [d], store, persist=False)
    investor = report.investors[0]
    assert report.schema_version == 2
    assert source.schema_version == 1
    assert investor.decisions == source.decisions
    assert investor.tools_available
    assert investor.actions == (audit,)
    assert investor.watchlist == (CODE,)
    assert investor.thesis_changes[0].kind == "thesis_review"
    assert investor.status.state == "insufficient_data"
    assert all(e.body != "future event" for e in investor.research_events)
    assert investor.research_audits[0].status == "blocked"
    text = MarkdownDisplaySkill().render(report)
    for expected in (
        "Original remains intact",
        "blocked",
        check.input_hash,
        check.checker_revision,
        "ebb",
        note.event_id,
    ):
        assert expected in text


def test_explicit_legacy_report_reader_and_unknown_checker(tmp_path):
    from qr.router.models import RouterReportV1, parse_router_report

    d = definition("stock_select")
    with StateStore(tmp_path / "state.db") as store:
        report = build_report(run("stock_select"), [d], store, persist=False)
    assert report.investors[0].checker_unavailable
    payload = report.model_dump(mode="json")
    payload["schema_version"] = 1
    payload["investors"] = [
        {
            k: v
            for k, v in payload["investors"][0].items()
            if k
            in (
                "schema_version",
                "definition",
                "status",
                "decisions",
                "plans",
                "latest_snapshot",
                "requests",
            )
        }
    ]
    payload["investors"][0]["schema_version"] = 1
    legacy = parse_router_report(json.dumps(payload))
    assert isinstance(legacy, RouterReportV1)
    assert legacy.schema_version == 1
    with pytest.raises(ValueError):
        parse_router_report(json.dumps(payload | {"schema_version": 99}))


def test_worker_binding_prompt_and_safe_memory(tmp_path):
    from qr.agents.buffett import BuffettInvestor

    with StateStore(tmp_path / "state.db") as store:
        tools = InvestorTools(definition("buffett"), DAY, store, clock=lambda: NOW)
        tools.append_note(CODE, "scoped context", idempotency_key="note")
        worker = BuffettInvestor(tools=tools)
        assert "paper" in worker.build_system_prompt()
        assert "scoped context" in worker.tool_context(CODE)
        with pytest.raises(ValueError, match="binding|identity|match"):
            BuffettInvestor(tools=InvestorTools(definition(), DAY, store, clock=lambda: NOW))


def test_cli_dry_run_is_single_json_and_creates_nothing(tmp_path, capsys, monkeypatch):
    from qr.cli import main

    statements = []
    connect = sqlite3.connect

    def trace_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", trace_connect)
    missing = tmp_path / "missing" / "state.db"
    assert (
        main(
            [
                "investor-note",
                "--investor",
                "buffett",
                "--state-db",
                str(missing),
                "--code",
                CODE,
                "--body",
                "preview",
                "--key",
                "note",
                "--dry-run",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "note"
    assert not missing.parent.exists()
    assert not any(sql.lstrip().upper().startswith("CREATE") for sql in statements)


def test_daily_binds_tools_after_date_resolution_and_validates_before_fetch(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import polars as pl

    from qr.agents.buffett import BuffettInvestor
    from qr.factors import sentiment_cycle, themes
    from qr.router import daily

    d = definition("buffett")
    monkeypatch.setattr(daily, "all_investors", lambda **kw: [BuffettInvestor(**kw)])
    fetched = []
    monkeypatch.setattr(daily.sc, "connect", lambda: fetched.append(True) or nullcontext(object()))
    with pytest.raises(ValueError, match="match|version"):
        daily.run_daily_signal(
            DAY,
            use_llm=False,
            write=False,
            definitions=[d.model_copy(update={"strategy_version": "2"})],
        )
    assert fetched == []
    monkeypatch.setattr(daily.sc, "latest_trade_date", lambda *a: DAY)
    monkeypatch.setattr(daily.sc, "data_is_ready", lambda *a: True)
    monkeypatch.setattr(daily.sc, "tradable_universe", lambda *a: SimpleNamespace(height=1))
    monkeypatch.setattr(daily.sc, "prev_trade_date", lambda *a: DAY - dt.timedelta(days=2))
    monkeypatch.setattr(sentiment_cycle, "assess", lambda *a: None)
    monkeypatch.setattr(themes, "market_mainline", lambda *a: {})
    monkeypatch.setattr(
        daily.pools,
        "pool_for",
        lambda *a, **kw: pl.DataFrame(
            {"ts_code": [CODE], "name": ["test"], "close": [10.0], "gain": [0.2]}
        ),
    )
    bound = []
    with StateStore(tmp_path / "state.db", read_only=True) as store:

        def factory(worker, day):
            bound.append((worker.name, day))
            return InvestorTools(d, day, store, clock=lambda: NOW)

        result = daily.run_daily_signal(
            DAY, use_llm=False, write=False, definitions=[d], tools_factory=factory
        )
        assert not InvestorTools(d, DAY, store, clock=lambda: NOW).history().events
    assert result.decisions
    assert bound == [("buffett", DAY)]


def test_cli_check_rejects_forged_verdict_and_answer_is_scoped(tmp_path, capsys):
    from qr.cli import main

    path = tmp_path / "fake.json"
    path.write_text(json.dumps({"action": "buy", "reason": "try", "verdict": "pass"}))
    assert (
        main(
            [
                "investor-action",
                "--investor",
                "buffett",
                "--state-db",
                str(tmp_path / "s.db"),
                "--code",
                CODE,
                "--file",
                str(path),
                "--key",
                "fake",
                "--dry-run",
            ]
        )
        == 1
    )
    assert "verdict" in capsys.readouterr().err
    assert not (tmp_path / "s.db").exists()


def test_tool_review_answer_visible_in_router(tmp_path, capsys):
    from qr.router.models import PerformanceSnapshot, ReviewPolicy

    d = definition("buffett").model_copy(update={"review_policy": ReviewPolicy(window_size=1)})
    source = run("buffett")
    with StateStore(tmp_path / "state.db") as store:
        store.import_snapshots(
            [
                PerformanceSnapshot(
                    investor=d.investor,
                    account_id=d.account_id,
                    strategy_version=d.strategy_version,
                    trade_date=DAY - dt.timedelta(days=1 - i),
                    unit_nav=1.0 - i * 0.1,
                    cash=100.0,
                    equity=100.0,
                    source_ref=f"ledger:{i}",
                )
                for i in range(2)
            ]
        )
        request = build_report(source, [d], store).investors[0].requests[0]
        tools = InvestorTools(d, DAY, store, clock=lambda: NOW)
        answer = tools.respond_review(
            request.request_id,
            analysis="test drawdown",
            changes=("test horizon",),
            validation_plan="replay same version",
        )
        report = build_report(source, [d], store, persist=False)
        assert report.investors[0].requests[0].proposal == answer
        other = InvestorTools(
            d.model_copy(update={"account_id": "other"}), DAY, store, clock=lambda: NOW
        )
        with pytest.raises(ValueError, match="scope"):
            other.respond_review(
                request.request_id, analysis="x", changes=("y",), validation_plan="z"
            )
    from qr.cli import main

    path = tmp_path / "answer.json"
    path.write_text(
        json.dumps(
            {
                "analysis": answer.analysis,
                "changes": answer.changes,
                "validation_plan": answer.validation_plan,
            }
        )
    )
    before = (tmp_path / "state.db").read_bytes()
    assert (
        main(
            [
                "investor-answer",
                "--investor",
                "buffett",
                "--account-id",
                "paper",
                "--state-db",
                str(tmp_path / "state.db"),
                "--date",
                str(DAY),
                "--file",
                str(path),
                "--request-id",
                request.request_id,
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["request_id"] == request.request_id
    assert (tmp_path / "state.db").read_bytes() == before


def test_cli_real_run_plan_check_action_roundtrip_and_all_previews_are_readonly(tmp_path, capsys):
    from qr.cli import main
    from qr.investor.models import ThesisReview
    from qr.investor.store import InvestorAssessment

    today = dt.datetime.now(dt.UTC).date()
    source = run().model_copy(
        update={
            "trade_date": today,
            "started_at": f"{today}T00:00:00",
            "decisions": tuple(
                d.model_copy(
                    update={
                        "trade_date": today,
                        "db_evidence": tuple(
                            e.model_copy(update={"trade_date": today}) for e in d.db_evidence
                        ),
                    }
                )
                for d in run().decisions
            ),
        }
    )
    path = tmp_path / "state.db"
    base = [
        "--investor",
        "weak_to_strong",
        "--account-id",
        "paper",
        "--state-db",
        str(path),
        "--code",
        CODE,
        "--date",
        str(today),
    ]

    def call(command, *args):
        assert main(["investor-" + command, *base, *args]) == 0
        return json.loads(capsys.readouterr().out)

    def file(name, data):
        result = tmp_path / f"{name}.json"
        result.write_text(json.dumps(data))
        return str(result)

    package = call("import-run", "--file", file("run", source.model_dump(mode="json")))
    ref = "evidence:" + package["package_id"]
    note = call("note", "--body", "hypothesis", "--key", "n", "--source-ref", ref)
    plan = call(
        "plan",
        "--file",
        file(
            "plan",
            {
                "run_ref": "run:integration-run",
                "observation_conditions": ["confirmation"],
                "invalidation_conditions": ["ebb persists"],
            },
        ),
        "--key",
        "p",
    )
    payload = {
        "action": "buy",
        "reason": "proposal",
        "source_refs": [ref, "plan:" + plan["event_id"]],
    }
    action_path = file("action", payload)
    check = call("check", "--file", action_path, "--key", "a")
    audit = call("action", "--file", action_path, "--key", "a")
    assert check == audit["check"]
    assert check["status"] == "blocked"
    thesis = ThesisReview(
        hypothesis_ref="event:" + note["event_id"],
        status="weakened",
        evidence_refs=(ref,),
        invalidation_conditions=("ebb persists",),
    )
    previews = [
        ("note", ["--body", "preview", "--key", "n-preview"]),
        ("watch", ["--reason", "track", "--key", "w"]),
        ("thesis", ["--file", file("thesis", thesis.model_dump(mode="json")), "--key", "t"]),
        (
            "assessment",
            [
                "--file",
                file(
                    "assessment",
                    InvestorAssessment(
                        ability_circle_understood=True, ability_circle_explanation="known model"
                    ).model_dump(mode="json"),
                ),
                "--source-ref",
                ref,
                "--key",
                "s",
            ],
        ),
        ("plan", ["--file", str(tmp_path / "plan.json"), "--key", "p-preview"]),
        ("action", ["--file", action_path, "--key", "a-preview"]),
        ("import-run", ["--file", str(tmp_path / "run.json")]),
        (
            "import-evidence",
            [
                "--file",
                file("evidence", package["context"]),
                "--key",
                "e-preview",
                "--source-ref",
                "host:cycle",
            ],
        ),
    ]
    before = path.read_bytes()
    for command, args in previews:
        call(command, *args, "--dry-run")
        assert path.read_bytes() == before
