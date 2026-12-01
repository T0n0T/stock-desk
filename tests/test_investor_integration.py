"""Host-bound integration, using only temporary state and immutable inputs."""

import datetime as dt
import json

import pytest

from stock_desk.contracts import DbEvidence, Decision, JobKind, RunReport
from stock_desk.router.models import InvestorDefinition
from stock_desk.router.summary import build_report
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools

DAY = dt.date(2026, 11, 27)
NOW = dt.datetime(2026, 11, 27, 16, tzinfo=dt.UTC)
CODE = "000001.SZ"


def definition(name="yangjia"):
    return InvestorDefinition(
        investor=name, display_name=name, strategy_version="1", account_id="paper"
    )


def run(name="yangjia"):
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
    from stock_desk.investor.models import ThesisReview
    from stock_desk.router.display import MarkdownDisplaySkill
    from stock_desk.store.repository import InvestorRepository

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


def test_cli_check_rejects_forged_verdict_and_answer_is_scoped(tmp_path, capsys):
    from stock_desk.cli import main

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
    from stock_desk.router.models import PerformanceSnapshot, ReviewPolicy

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
    from stock_desk.cli import main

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
    from stock_desk.cli import main
    from stock_desk.investor.models import ThesisReview
    from stock_desk.store.repository import InvestorAssessment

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
        "yangjia",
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
