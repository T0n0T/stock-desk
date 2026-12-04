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

from stock_desk.broker.models import BrokerAccountView, MarketBar
from stock_desk.broker.service import PaperBroker
from stock_desk.broker.store import BrokerStore
from stock_desk.cli import main
from stock_desk.contracts import DbEvidence, FilterHit, JobStatus
from stock_desk.harness.runner import _Run, run_harness
from stock_desk.investor.models import ActionAudit, ActionCheck, ActionIntent, InvestorScope
from stock_desk.ledger.models import CashFlow, PaperFill
from stock_desk.ledger.service import PaperLedger
from stock_desk.policy.rules import POLICIES
from stock_desk.roles.loader import load_roles
from stock_desk.store.repository import InvestorRepository
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools

NEXT = DAY + dt.timedelta(days=3)
CODE = OTHER_CODE
INVESTOR = "yangjia"
SCOPE = InvestorScope(investor=INVESTOR, account_id="yangjia-paper", strategy_version="1")
BAR = MarketBar(open="9", low="8", high="11", close="10", volume=1000)


def _append_exit_audit(repository, suffix: str, price: str) -> ActionAudit:
    from stock_desk.investor.models import PolicyContext

    action_id = f"action-{suffix}"
    intent = ActionIntent(
        action_id=action_id,
        scope=SCOPE,
        ts_code=CODE,
        as_of=DAY,
        action="exit",
        reason=f"退出持仓，限价 {price}",
        quantity=6300,
        limit_price=float(price),
    )
    audit = ActionAudit(
        action=intent,
        check=ActionCheck(
            action_id=action_id,
            strategy_version=SCOPE.strategy_version,
            checker_revision="test",
            input_hash=f"input-{suffix}",
            rules_hash=f"rules-{suffix}",
            checked_at=DAY,
            status="pass",
        ),
        recorded_at=clock(DAY),
    )
    return repository.append_action(
        audit,
        context=PolicyContext(scope=SCOPE, as_of=DAY),
        idempotency_key=f"exit-{suffix}",
        request={"action": intent, "supersedes_action_id": None},
    )


def _submission_run(day, bound, repository):
    return _Run(
        model=None,
        roles={},
        definitions=[bound.definition],
        store=repository.store,
        data=None,
        as_of=day,
        clock=lambda: clock(day),
        max_calls=10,
        dry_run=False,
        broker_store=bound._broker.store if bound._broker else None,
    )


class BrokerResearch:
    def __init__(self, day):
        self.as_of = day

    def candidates(self, pool):
        assert pool == "yangjia_emotion_pool"
        fields = {
            "mkt_phase": "launch",
            "theme_is_mainline": True,
            "board_height": 3,
            "recent_lu_count": 2,
            "pct_chg": 5.8,
            "dist_ma5_pct": 0.01,
        }
        evidence = tuple(
            DbEvidence(table="stock_stk_factor_pro", field=key, value=value, trade_date=self.as_of)
            for key, value in fields.items()
        )
        return {CODE: (CODE, evidence, (FilterHit(condition="sample", passed=True),))}


class BrokerMarketResearch(BrokerResearch):
    def candidates(self, pool):
        result = super().candidates(pool)
        code, evidence, hits = result[CODE]
        return {
            code: (
                code,
                (
                    *evidence,
                    DbEvidence(
                        table="stock_stk_factor_pro",
                        field="close",
                        value=10.0,
                        trade_date=self.as_of,
                    ),
                ),
                hits,
            )
        }


class BrokerScriptedModel(ScriptedModel):
    record_buy: bool = False
    record_market_buy: bool = False
    _states: list[BrokerAccountView] = PrivateAttr(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, stock_desk_tools=(), **kwargs):
        system = messages[0].text
        previous = [message for message in messages if isinstance(message, ToolMessage)]
        last = previous[-1] if previous else None

        def call(name, **args):
            return {"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"}

        calls = []
        if "阶段 invest。" in system:
            if not last:
                calls = [call("task", subagent_type=INVESTOR, description="完成当日研究")]
        elif "candidate_pool" in stock_desk_tools:
            if not last:
                calls = [call("candidate_pool", pool="yangjia_emotion_pool")]
            elif last.name == "candidate_pool":
                calls = [call("save_analysis", ts_code=CODE, summary="养家主线研究")]
        elif "assigned_research" in stock_desk_tools:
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
                        limit_price=None if self.record_market_buy else "10",
                        idempotency_key="buy",
                        source_refs=[assigned["package"], decision, f"plan:{plan}"],
                    )
                ]
            if last:
                assert last.status == "success", last.text
        else:
            return super()._generate(messages, stop, run_manager, stock_desk_tools, **kwargs)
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


def test_submission_prefers_latest_same_day_exit_audit(tmp_path):
    state_db, broker_db = tmp_path / "state.sqlite3", tmp_path / "broker.sqlite3"
    prior_day = DAY - dt.timedelta(days=3)
    with StateStore(state_db) as state, BrokerStore(broker_db) as broker_store:
        ledger = PaperLedger(state)
        ledger.cash(SCOPE, CashFlow(trade_date=prior_day, amount=200_000), key="seed")
        ledger.fill(
            SCOPE,
            PaperFill(
                trade_date=prior_day,
                ts_code=CODE,
                action="buy",
                quantity=6300,
                price=Decimal(10),
            ),
            key="position",
        )
        repository = InvestorRepository(state)
        old = _append_exit_audit(repository, "old", "16.70")
        new = _append_exit_audit(repository, "new", "16.15")
        bound = InvestorTools(load_roles()[INVESTOR].definition(), DAY, state)
        run = _submission_run(DAY, bound, repository)

        run.submit_broker_orders(PaperBroker(broker_store, ledger), "gtc")

        orders = broker_store.orders(DAY, scope=SCOPE)
        assert len(orders) == 1
        assert orders[0].action_id == new.action.action_id
        assert orders[0].limit_price == Decimal("16.15")
        assert orders[0].status == "working"
        assert old.action.action_id != orders[0].action_id


def test_submission_uses_new_exit_after_prior_same_day_order_is_cancelled(tmp_path):
    state_db, broker_db = tmp_path / "state.sqlite3", tmp_path / "broker.sqlite3"
    prior_day = DAY - dt.timedelta(days=3)
    with StateStore(state_db) as state, BrokerStore(broker_db) as broker_store:
        ledger = PaperLedger(state)
        ledger.cash(SCOPE, CashFlow(trade_date=prior_day, amount=200_000), key="seed")
        ledger.fill(
            SCOPE,
            PaperFill(
                trade_date=prior_day,
                ts_code=CODE,
                action="buy",
                quantity=6300,
                price=Decimal(10),
            ),
            key="position",
        )
        repository = InvestorRepository(state)
        old = _append_exit_audit(repository, "old", "16.70")
        bound = InvestorTools(load_roles()[INVESTOR].definition(), DAY, state)
        run = _submission_run(DAY, bound, repository)
        broker = PaperBroker(broker_store, ledger)
        run.submit_broker_orders(broker, "gtc")
        (old_order,) = broker_store.orders(DAY, scope=SCOPE)
        broker.cancel_order(old_order.order_id, DAY, reason="replaced")

        new = _append_exit_audit(repository, "new", "16.15")
        run.submit_broker_orders(broker, "gtc")

        orders = broker_store.orders(DAY, scope=SCOPE)
        assert len(orders) == 2
        assert orders[0].action_id == old.action.action_id
        assert orders[0].status == "cancelled"
        assert orders[1].action_id == new.action.action_id
        assert orders[1].limit_price == Decimal("16.15")
        assert orders[1].status == "working"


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


def test_tacit_review_approval_submits_review_required_trade(databases):
    report, _ = run_day(
        DAY, databases, record_buy=True, submit_broker_orders=True, tacit_review_approval=True
    )
    (audit,) = report.investors[0].actions
    assert audit.check.status == "review_required"
    assert all(rule.status == "pass" for rule in audit.check.results if rule.hard)
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        (order,) = store.orders(DAY)
        assert order.action_id == audit.action.action_id
        assert order.status == "working"
        assert order.review_note == (
            f"tacit host approval on {DAY.isoformat()} "
            "(hard rules passed; soft rules subject to human objection)"
        )
    _, model = run_day(NEXT, databases, market_bars={CODE: BAR})
    (settled,) = model._states
    assert settled.settled_cash == settled.available_cash == 1095
    assert settled.positions[0].quantity == 100


def test_tacit_review_approval_skips_hard_rule_failure(tmp_path):
    state, broker_db = tmp_path / "state.sqlite3", tmp_path / "broker.sqlite3"
    with StateStore(state) as store:
        PaperLedger(store).cash(SCOPE, CashFlow(trade_date=DAY, amount="500"), key="seed")
    databases = {"state_db": state, "broker_db": broker_db}
    report, _ = run_day(
        DAY, databases, record_buy=True, submit_broker_orders=True, tacit_review_approval=True
    )
    (audit,) = report.investors[0].actions
    assert audit.check.status == "blocked"
    assert any(rule.hard and rule.status == "fail" for rule in audit.check.results)
    with BrokerStore(broker_db, read_only=True) as store:
        assert store.orders(DAY) == ()


def test_tacit_review_approval_skips_hard_rule_unknown(databases, monkeypatch):
    key = (INVESTOR, "1")
    policy = POLICIES[key]
    rules = tuple(
        rule.model_copy(update={"hard": True}) if rule.rule_id == "common.plan_conditions" else rule
        for rule in policy.rules
    )
    monkeypatch.setitem(POLICIES, key, policy.model_copy(update={"rules": rules}))
    report, _ = run_day(
        DAY, databases, record_buy=True, submit_broker_orders=True, tacit_review_approval=True
    )
    (audit,) = report.investors[0].actions
    assert audit.check.status == "needs_evidence"
    assert any(rule.hard and rule.status == "unknown" for rule in audit.check.results)
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        assert store.orders(DAY) == ()


def test_market_buy_uses_assigned_close_for_conservative_reservation(
    databases, passing_entry_policy
):
    report = run_harness(
        DAY,
        investors=(INVESTOR,),
        model=BrokerScriptedModel(record_buy=True, record_market_buy=True),
        research_data=BrokerMarketResearch(DAY),
        clock=lambda: clock(DAY),
        submit_broker_orders=True,
        **databases,
    )
    assert report.source_run.status == JobStatus.DONE, report.source_run.errors
    (audit,) = report.investors[0].actions
    assert audit.action.limit_price is None and audit.check.status == "pass"
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        (order,) = store.orders(DAY)
        assert order.limit_price is None
        # 10.00 x 1.10 = 11.00; 100 shares + minimum fee.
        assert order.reserved_cash == Decimal("1105.00")
        assert order.estimated_fee == Decimal(5)
    _, model = run_day(NEXT, databases, market_bars={CODE: BAR})
    (settled,) = model._states
    assert settled.settled_cash == settled.available_cash == 1095
    assert settled.positions[0].quantity == 100


def test_market_buy_without_reference_price_is_rejected(databases, passing_entry_policy):
    report = run_harness(
        DAY,
        investors=(INVESTOR,),
        model=BrokerScriptedModel(record_buy=True, record_market_buy=True),
        research_data=BrokerResearch(DAY),
        clock=lambda: clock(DAY),
        submit_broker_orders=True,
        **databases,
    )
    assert report.source_run.status == JobStatus.DONE, report.source_run.errors
    with BrokerStore(databases["broker_db"], read_only=True) as store:
        (order,) = store.orders(DAY)
        assert order.status == "rejected"
        assert "reference price" in order.reason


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
    from stock_desk.harness import runner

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
                "--tacit-review-approval",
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
    assert received["tacit_review_approval"] is True
    assert not databases["broker_db"].exists()


def test_cli_pauses_on_review_required_trade_with_stderr_notice(monkeypatch, capsys, databases):
    from stock_desk.harness import runner

    def capture(day, **options):
        return run_harness(
            day,
            **options,
            model=BrokerScriptedModel(record_buy=True),
            research_data=BrokerResearch(day),
            clock=lambda: clock(day),
        )

    monkeypatch.setattr(runner, "run_harness", capture)
    code = main(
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
            "--pause-on-review-required",
            "--dry-run",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 2
    report = json.loads(captured.out)
    (audit,) = report["investors"][0]["actions"]
    assert audit["check"]["status"] == "review_required"
    intent = audit["action"]
    assert intent["action_id"] in captured.err
    assert INVESTOR in captured.err and CODE in captured.err
    assert "动作 buy" in captured.err
    assert "数量 100" in captured.err and "价格 10" in captured.err


def test_cli_pause_flag_returns_zero_without_review_required(monkeypatch, capsys, databases):
    from stock_desk.harness import runner

    def capture(day, **options):
        return run_harness(
            day,
            **options,
            model=BrokerScriptedModel(),
            research_data=BrokerResearch(day),
            clock=lambda: clock(day),
        )

    monkeypatch.setattr(runner, "run_harness", capture)
    code = main(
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
            "--pause-on-review-required",
            "--dry-run",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    json.loads(captured.out)
    assert captured.err == ""
