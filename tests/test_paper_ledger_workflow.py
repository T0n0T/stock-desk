"""Deterministic agent workflow through real host CLI subprocesses."""

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

from qr.contracts import DbEvidence, Decision, JobKind, RunReport
from qr.investor.models import EvidenceFact, PolicyContext, ThesisReview
from qr.router.models import InvestorDefinition, ReviewPolicy
from qr.store.repository import InvestorRepository
from qr.store.sqlite import StateStore
from qr.tools.investor_tools import InvestorTools

CODE = "000001.SZ"
FIRST = dt.date(2026, 11, 24)
SECOND = dt.date(2026, 11, 25)
THIRD = dt.date(2026, 11, 26)
INVESTOR = "weak_to_strong"


def _now(day):
    return dt.datetime.combine(day, dt.time(16), dt.UTC)


def _run(day):
    evidence = (
        {
            "mkt_phase": "launch",
            "theme_is_mainline": "true",
            "limit_up_t0": "true",
            "broken_t1": "true",
            "t0_date": "2026-11-20",
            "t1_date": "2026-11-23",
            "t2_date": str(FIRST),
            "dist_ma5_pct": 0.01,
        }
        if day == FIRST
        else {"mkt_phase": "ebb"}
    )
    return RunReport(
        run_id=f"paper-workflow-{day}",
        trade_date=day,
        kind=JobKind.DAILY_SIGNAL,
        started_at=_now(day).isoformat(),
        decisions=(
            Decision(
                agent=INVESTOR,
                ts_code=CODE,
                trade_date=day,
                stance="neutral" if day == FIRST else "bearish",
                conviction=48,
                thesis="回放样本中的承接假设",
                llm_called=False,
                db_evidence=tuple(
                    DbEvidence(table="offline-fixture", field=field, value=value, trade_date=day)
                    for field, value in evidence.items()
                ),
            ),
        ),
    )


def test_paper_workflow_agent_and_cli(tmp_path):
    state_path = tmp_path / "state.sqlite3"
    config = tmp_path / "investors.json"
    definition = InvestorDefinition(
        investor=INVESTOR,
        account_id="workflow-paper",
        strategy_version="1",
        display_name="弱转强",
        review_policy=ReviewPolicy(window_size=2, return_threshold=0),
    )
    config.write_text(json.dumps([definition.model_dump(mode="json")]))

    def cli(*args, ok=True):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "qr.cli",
                *args,
                "--state-db",
                str(state_path),
                "--investors-file",
                str(config),
            ],
            env=os.environ | {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == (0 if ok else 1), result.stderr
        return result.stdout if ok else result.stderr

    def host(operation, day, *args, ok=True):
        result = cli("ledger", operation, "--investor", INVESTOR, "--date", str(day), *args, ok=ok)
        return json.loads(result) if ok else result

    def mark(day, values):
        prices = tmp_path / f"prices-{day}.json"
        prices.write_text(json.dumps(values))
        return host("mark-to-market", day, "--prices-file", str(prices))

    assert host("state", FIRST) is None
    host("init", FIRST, "--amount", "1000", "--key", "initial-cash")
    first_run = _run(FIRST)
    with StateStore(state_path) as store:
        tools = InvestorTools(definition, FIRST, store, clock=lambda: _now(FIRST))
        repo = InvestorRepository(store)
        evidence = repo.import_run(first_run, tools.scope, CODE, clock=lambda: _now(FIRST))
        evidence_ref = f"evidence:{evidence.package_id}"
        sessions = repo.import_evidence(
            PolicyContext(
                scope=tools.scope,
                as_of=FIRST,
                facts=(
                    EvidenceFact(
                        field="trading_sessions",
                        value=["2026-11-20", "2026-11-23", str(FIRST)],
                        source_ref="fixture:calendar",
                        trade_date=FIRST,
                        available_on=FIRST,
                    ),
                ),
            ),
            CODE,
            source_refs=("fixture:calendar",),
            idempotency_key="sessions",
            clock=lambda: _now(FIRST),
        )
        note = tools.append_note(
            CODE, "观察承接", source_refs=(evidence_ref,), idempotency_key="note"
        )
        tools.review_thesis(
            CODE,
            ThesisReview(
                hypothesis_ref=f"event:{note.event_id}",
                status="supported",
                evidence_refs=(evidence_ref,),
                invalidation_conditions=("跌破承接位",),
            ),
            idempotency_key="hypothesis",
        )
        plan = tools.save_plan(
            CODE,
            run_ref=f"run:{first_run.run_id}",
            observation_conditions=("回踩企稳",),
            invalidation_conditions=("跌破承接位",),
            idempotency_key="plan",
        )
        inputs = {
            "source_refs": (
                evidence_ref,
                f"evidence:{sessions.package_id}",
                f"plan:{plan.event_id}",
            ),
            "quantity": 10,
            "limit_price": 20,
            "idempotency_key": "buy",
        }
        check = tools.check_action(CODE, "buy", "确认承接", **inputs)
        assert check.status == "review_required", check.model_dump_json()
        buy = tools.record_action(CODE, "buy", "确认承接", **inputs)
        assert buy.check == check

    purchase = (
        "--action",
        "buy",
        "--code",
        CODE,
        "--quantity",
        "10",
        "--price",
        "20",
        "--key",
        "buy-fill",
        "--action-id",
        buy.action.action_id,
    )
    assert "review" in host("fill", FIRST, *purchase, ok=False)
    host("fill", FIRST, *purchase, "--review-note", "宿主确认观察条件成立，失效条件未触发")
    assert mark(FIRST, {CODE: 20})["unit_nav"] == 1

    with StateStore(state_path) as store:
        tools = InvestorTools(definition, SECOND, store, clock=lambda: _now(SECOND))
        reduce = tools.record_action(
            CODE, "reduce", "降低风险", quantity=4, limit_price=15, idempotency_key="reduce"
        )
        assert reduce.check.status == "pass"
        assert tools.state().account.equity is None
    host(
        "fill",
        SECOND,
        "--action",
        "reduce",
        "--code",
        CODE,
        "--quantity",
        "4",
        "--price",
        "15",
        "--key",
        "reduce-fill",
        "--action-id",
        reduce.action.action_id,
    )
    assert mark(SECOND, {CODE: 15})["unit_nav"] == 0.95

    with StateStore(state_path) as store:
        tools = InvestorTools(definition, THIRD, store, clock=lambda: _now(THIRD))
        exit_audit = tools.record_action(
            CODE, "exit", "假设失效", quantity=6, limit_price=15, idempotency_key="exit"
        )
        assert exit_audit.check.status == "pass"
    host(
        "fill",
        THIRD,
        "--action",
        "exit",
        "--code",
        CODE,
        "--quantity",
        "6",
        "--price",
        "15",
        "--key",
        "exit-fill",
        "--action-id",
        exit_audit.action.action_id,
    )
    assert mark(THIRD, {})["unit_nav"] == 0.95
    assert host("state", FIRST)["positions"][0]["quantity"] == 10
    assert host("state", THIRD)["positions"] == []

    run = tmp_path / "review-run.json"
    run.write_text(_run(THIRD).model_dump_json())
    command = ("router-report", "--run", str(run), "--output-dir", str(tmp_path / "reports"))
    report = json.loads(cli(*command, "--format", "json"))["investors"][0]
    assert report["status"]["state"] == "needs_review"
    assert report["status"]["window"]["total_return"] < 0
    request = report["requests"][0]["request_id"]
    with StateStore(state_path) as store:
        tools = InvestorTools(definition, THIRD, store, clock=lambda: _now(THIRD))
        assert tools.state().pending_requests[0].request_id == request
        tools.respond_review(
            request,
            analysis="承接假设失效导致回撤",
            changes=("记录开盘后承接强弱",),
            validation_plan="同版本复核随后的估值窗口",
        )
    final = json.loads(cli(*command, "--format", "json"))["investors"][0]
    assert final["latest_snapshot"]["source"] == "paper"
    assert len(final["actions"]) == 3 and len(final["plans"]) == 1
    assert final["thesis_changes"][0]["kind"] == "thesis_review"
    assert final["requests"][0]["proposal"]["analysis"] == "承接假设失效导致回撤"
    markdown = cli(*command, "--format", "markdown", "--dry-run")
    assert "承接假设失效导致回撤" in markdown
    assert "paper-mark:" in markdown
    assert list((tmp_path / "reports").glob("*.json")) and list((tmp_path / "reports").glob("*.md"))
