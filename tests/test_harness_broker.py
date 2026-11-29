"""Exercise the daily broker loop through the offline Deep Agents tool calls."""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr
from test_harness_deepagents import DAY, OTHER_CODE, ScriptedModel

from qr.broker.models import BrokerAccountView, MarketBar
from qr.broker.service import PaperBroker
from qr.broker.store import BrokerStore
from qr.cli import main
from qr.contracts import DbEvidence, FilterHit, JobStatus
from qr.harness.runner import run_harness
from qr.investor.models import InvestorScope
from qr.ledger.models import CashFlow
from qr.ledger.service import PaperLedger
from qr.policy.rules import POLICIES
from qr.roles.loader import load_roles
from qr.store.sqlite import StateStore
from qr.tools.investor_tools import InvestorTools

NEXT = DAY + dt.timedelta(days=3)
CODE = OTHER_CODE
INVESTOR = "weak_to_strong"
SCOPE = InvestorScope(investor=INVESTOR, account_id="weak_to_strong-paper", strategy_version="1")
BAR = MarketBar(open="9", low="8", high="11", close="10", volume=1000)


class BrokerResearch:
    def __init__(self, day):
        self.as_of = day

    def candidates(self, pool):
        assert pool == "broken_limit_up"
        sessions = [str(self.as_of - dt.timedelta(days=offset)) for offset in (2, 1, 0)]
        fields = {
            "mkt_phase": "launch",
            "theme_is_mainline": True,
            "limit_up_t0": True,
            "broken_t1": True,
            "dist_ma5_pct": 0.01,
            "t0_date": sessions[0],
            "t1_date": sessions[1],
            "t2_date": sessions[2],
            "trading_sessions": json.dumps(sessions),
        }
        evidence = tuple(
            DbEvidence(table="stock_limit_list_ths", field=key, value=value, trade_date=self.as_of)
            for key, value in fields.items()
        )
        return {CODE: (CODE, evidence, (FilterHit(condition="sample", passed=True),))}


class BrokerScriptedModel(ScriptedModel):
    record_buy: bool = False
    _states: list[BrokerAccountView] = PrivateAttr(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, qr_tools=(), **kwargs):
        system = messages[0].text
        previous = [message for message in messages if isinstance(message, ToolMessage)]
        last = previous[-1] if previous else None

        def call(name, **args):
            return {"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"}

        calls = []
        if "阶段 invest。" in system:
            if not last:
                calls = [call("task", subagent_type=INVESTOR, description="完成当日研究")]
        elif "candidate_pool" in qr_tools:
            if not last:
                calls = [call("candidate_pool", pool="broken_limit_up")]
            elif last.name == "candidate_pool":
                calls = [call("save_analysis", ts_code=CODE, summary="弱转强研究")]
        elif "assigned_research" in qr_tools:
            if not last:
                calls = [call("state")]
            elif last.name == "state":
                self._states.append(
                    BrokerAccountView.model_validate(json.loads(last.text)["broker"])
                )
                calls = [call("assigned_research")]
            elif last.name == "assigned_research":
                calls = [
                    call(
                        "record_decision",
                        ts_code=CODE,
                        stance="neutral",
                        conviction=50,
                        thesis="继续观察承接",
                    )
                ]
            elif last.name == "record_decision" and self.record_buy:
                assigned = json.loads(previous[1].text)[CODE]
                calls = [
                    call(
                        "save_plan",
                        ts_code=CODE,
                        run_ref=assigned["run_ref"],
                        observation_conditions=["确认承接"],
                        invalidation_conditions=["跌破均线"],
                        idempotency_key="plan",
                    )
                ]
            elif last.name == "save_plan":
                assigned = json.loads(previous[1].text)[CODE]
                decision = json.loads(previous[2].text)["decision_ref"]
                plan = json.loads(last.text)["event_id"]
                calls = [
                    call(
                        "record_action",
                        ts_code=CODE,
                        action="buy",
                        reason="通过入场规则",
                        quantity=100,
                        limit_price="10",
                        idempotency_key="buy",
                        source_refs=[assigned["package"], decision, f"plan:{plan}"],
                    )
                ]
            if last:
                assert last.status == "success", last.text
        else:
            return super()._generate(messages, stop, run_manager, qr_tools, **kwargs)
        message = AIMessage(content="工作已汇总" if not calls else "", tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture
def databases(tmp_path):
    state, broker = tmp_path / "state.sqlite3", tmp_path / "broker.sqlite3"
    with StateStore(state) as store:
        PaperLedger(store).cash(SCOPE, CashFlow(trade_date=DAY, amount="2000"), key="seed")
    return {"state_db": state, "broker_db": broker}


@pytest.fixture
def passing_entry_policy(monkeypatch):
    # The built-in strategy always requires review of free-text entry conditions.
    # Keep the real checker and all hard rules in this test-only policy.
    key = (INVESTOR, "1")
    policy = POLICIES[key]
    rules = tuple(rule for rule in policy.rules if rule.rule_id != "common.plan_conditions")
    monkeypatch.setitem(POLICIES, key, policy.model_copy(update={"rules": rules}))


def clock(day):
    return dt.datetime.combine(day, dt.time(18), tzinfo=dt.UTC)


def run_day(day, databases, *, record_buy=False, **options):
    model = BrokerScriptedModel(record_buy=record_buy)
    report = run_harness(
        day,
        investors=(INVESTOR,),
        model=model,
        research_data=BrokerResearch(day),
        clock=lambda: clock(day),
        **databases,
        **options,
    )
    assert report.source_run.status == JobStatus.DONE, report.source_run.errors
    return report, model


def test_daily_submits_after_investor_and_settles_before_next_daily(
    databases, passing_entry_policy
):
    def market_bars(day, symbols):
        assert day == NEXT and symbols == {CODE}
        return {CODE: BAR}

    report, model = run_day(DAY, databases, record_buy=True, submit_broker_orders=True)
    (audit,) = report.investors[0].actions
    assert audit.check.status == "pass"
    (before_submission,) = model._states
    assert before_submission.reserved_cash == 0
    with StateStore(databases["state_db"]) as state, BrokerStore(databases["broker_db"]) as store:
        reserved = PaperBroker(store, PaperLedger(state)).account_view(SCOPE, DAY)
        (order,) = reserved.working_orders
        assert order.action_id == audit.action.action_id and order.tif == "gtc"
        assert reserved.settled_cash == 2000
        assert reserved.reserved_cash == 1005
        assert reserved.available_cash == 995

    _, retry = run_day(DAY, databases, submit_broker_orders=True, order_tif="day")
    assert retry._states[0].working_orders == (order,)
    _, next_model = run_day(NEXT, databases, market_bars=market_bars, submit_broker_orders=True)
    (settled,) = next_model._states
    assert settled.settled_cash == settled.available_cash == 1095
    assert settled.reserved_cash == 0 and settled.working_orders == ()
    (position,) = settled.positions
    assert (position.ts_code, position.quantity, position.available_sell_quantity) == (CODE, 100, 0)
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        assert len(store.orders(NEXT)) == 1
        (receipt,) = store.receipts(NEXT)
        assert receipt.status == "filled" and receipt.ledger_key and receipt.trade_date == NEXT
        assert receipt.fill_price == Decimal(9)


@pytest.mark.parametrize("expire_on_submission_day", (False, True))
def test_day_order_expires_without_next_day_match(
    databases, passing_entry_policy, expire_on_submission_day
):
    run_day(DAY, databases, record_buy=True, submit_broker_orders=True, order_tif="day")
    if expire_on_submission_day:
        _, model = run_day(DAY, databases, market_bars={}, expire_broker_orders=True)
        assert model._states[0].reserved_cash == 0
    _, model = run_day(NEXT, databases, market_bars={CODE: BAR})
    assert model._states[0].settled_cash == 2000
    assert model._states[0].working_orders == ()
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        (order,) = store.orders(NEXT)
        assert order.status == "expired"
        assert not store.receipts(NEXT)


def test_dry_run_matches_in_copies_only(databases, passing_entry_policy):
    run_day(DAY, databases, record_buy=True, submit_broker_orders=True)
    before = {key: path.read_bytes() for key, path in databases.items()}
    report, model = run_day(NEXT, databases, market_bars={CODE: BAR}, dry_run=True)
    assert report.preview
    assert model._states[0].settled_cash == 1095
    assert model._states[0].reserved_cash == 0
    assert {key: path.read_bytes() for key, path in databases.items()} == before


def test_review_required_trade_never_creates_a_broker_order(databases):
    report, _ = run_day(DAY, databases, record_buy=True, submit_broker_orders=True)
    (audit,) = report.investors[0].actions
    assert audit.action.action == "buy" and audit.check.status == "review_required"
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        assert store.orders(DAY) == ()


def test_investor_state_reads_broker_from_worker_thread(databases):
    with (
        StateStore(databases["state_db"], threaded=True) as state,
        BrokerStore(databases["broker_db"], threaded=True) as store,
        ThreadPoolExecutor() as executor,
    ):
        definition = load_roles()[INVESTOR].definition()
        tools = InvestorTools(definition, DAY, state, broker_store=store)
        view = executor.submit(tools.state).result(timeout=5)
    assert view.broker.settled_cash == 2000
    assert view.broker.working_orders == ()


def test_cli_accepts_explicit_broker_and_market_bars(tmp_path, monkeypatch, capsys, databases):
    from qr.harness import runner

    received = {}

    def capture(day, **options):
        received.update(options)
        return run_harness(
            day,
            **options,
            model=BrokerScriptedModel(),
            research_data=BrokerResearch(day),
            clock=lambda: clock(day),
        )

    monkeypatch.setattr(runner, "run_harness", capture)
    bars_file = tmp_path / "bars.json"
    bars_file.write_text(json.dumps({CODE: BAR.model_dump(mode="json")}), encoding="utf-8")
    assert (
        main(
            [
                "run-harness",
                "--date",
                str(DAY),
                "--investor",
                INVESTOR,
                "--state-db",
                str(databases["state_db"]),
                "--broker-db",
                str(databases["broker_db"]),
                "--market-bars-file",
                str(bars_file),
                "--submit-broker-orders",
                "--order-tif",
                "day",
                "--dry-run",
                "--format",
                "json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["preview"] is True
    assert received["broker_db"] == databases["broker_db"]
    assert received["market_bars"] == {CODE: BAR}
    assert received["submit_broker_orders"] is True and received["order_tif"] == "day"
    assert not databases["broker_db"].exists()
