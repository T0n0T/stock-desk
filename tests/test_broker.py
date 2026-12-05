"""Deterministic broker tests using isolated state and broker databases."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, date, datetime, time
from decimal import Decimal
from threading import Barrier

import pytest

from stock_desk.cli import main
from stock_desk.investor.models import (
    ActionAudit,
    ActionCheck,
    ActionIntent,
    InvestorScope,
    PolicyContext,
)
from stock_desk.ledger.models import CashFlow, PaperFill
from stock_desk.ledger.service import PaperLedger
from stock_desk.router.models import InvestorDefinition
from stock_desk.store.repository import InvestorRepository
from stock_desk.store.sqlite import StateStore
from stock_desk.tools.investor_tools import InvestorTools

DAY = date(2026, 11, 24)
NEXT = date(2026, 11, 25)
CODE = "000001.SZ"
OTHER = "000002.SZ"
DEFINITION = InvestorDefinition(
    investor="buffett", account_id="buffett-paper", strategy_version="1", display_name="巴菲特"
)
SCOPE = InvestorScope(
    investor=DEFINITION.investor,
    account_id=DEFINITION.account_id,
    strategy_version=DEFINITION.strategy_version,
)


def audit(
    ledger,
    action_id,
    *,
    day=DAY,
    code=CODE,
    action="buy",
    quantity=100,
    limit_price=10,
    stop_price=None,
    status="pass",
    supersedes=None,
    available=None,
    persisted=True,
):
    record = ActionAudit(
        action=ActionIntent(
            action_id=action_id,
            scope=SCOPE,
            ts_code=code,
            as_of=day,
            action=action,
            reason="test intent",
            quantity=quantity,
            limit_price=limit_price,
            stop_price=stop_price,
        ),
        check=ActionCheck(
            action_id=action_id,
            strategy_version=SCOPE.strategy_version,
            checker_revision="test",
            input_hash="input",
            rules_hash="rules",
            checked_at=day,
            status=status,
        ),
        recorded_at=datetime.combine(available or day, time(9), UTC),
        supersedes_action_id=supersedes,
    )
    if not persisted:
        return record
    return InvestorRepository(ledger.store).append_action(
        record,
        context=PolicyContext(scope=SCOPE, as_of=day),
        idempotency_key=action_id,
        request=record,
    )


@pytest.fixture
def broker(tmp_path):
    from stock_desk.broker.service import PaperBroker
    from stock_desk.broker.store import BrokerStore

    with StateStore(tmp_path / "state.db") as state, BrokerStore(tmp_path / "broker.db") as store:
        ledger = PaperLedger(state)
        ledger.cash(SCOPE, CashFlow(trade_date=DAY, amount="2000"), key="init", initial=True)
        yield PaperBroker(store, ledger)


def bar(**updates):
    from stock_desk.broker.models import MarketBar

    values = {"open": "9", "low": "8", "high": "11", "close": "10", "volume": 1000}
    return MarketBar(**(values | updates))


def test_buy_reserves_gross_plus_minimum_fee_and_prevents_overbooking(broker):
    first_audit = audit(broker.ledger, "first")
    first = broker.submit_from_audit(first_audit)
    assert first.status == "working"
    assert first.reserved_cash == Decimal(1005)
    assert first.estimated_fee == Decimal(5)
    view = broker.account_view(SCOPE, DAY)
    assert view.settled_cash == Decimal(2000)
    assert view.available_cash == Decimal(995)
    assert view.working_orders == (first,)
    second = broker.submit_from_audit(audit(broker.ledger, "second", code=OTHER))
    assert second.status == "rejected"
    assert "cash" in second.reason
    assert broker.submit_from_audit(first_audit) == first
    with pytest.raises(ValueError, match="conflict"):
        broker.submit_from_audit(first_audit, tif="gtc")
    assert len(broker.store.orders(DAY, scope=SCOPE)) == 2


@pytest.mark.parametrize(
    ("overrides", "reason"),
    (
        ({"quantity": 101}, "100"),
        ({"quantity": 100.5}, "whole"),
        ({"quantity": None}, "quantity"),
        ({"limit_price": None}, "limit"),
        ({"status": "blocked"}, "policy"),
        ({"status": "needs_evidence"}, "policy"),
        ({"status": "review_required"}, "review"),
        ({"action": "hold"}, "trade"),
        ({"persisted": False}, "audit"),
        ({"available": NEXT}, "audit"),
    ),
)
def test_ineligible_audits_record_rejection(broker, overrides, reason):
    order = broker.submit_from_audit(audit(broker.ledger, "bad", **overrides))
    assert order.status == "rejected"
    assert reason in order.reason
    assert order.reserved_cash == 0
    assert order.reserved_shares == 0


def test_sell_reserves_t_plus_one_shares_and_allows_full_odd_lot(broker):
    ledger = broker.ledger
    ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=150, price="5"),
        key="seed",
    )
    today = broker.submit_from_audit(audit(ledger, "today", action="reduce"))
    assert today.status == "rejected"
    assert "sellable" in today.reason

    odd = broker.submit_from_audit(audit(ledger, "odd", day=NEXT, action="reduce", quantity=50))
    assert odd.status == "rejected"
    assert "odd lot" in odd.reason
    reduce = broker.submit_from_audit(audit(ledger, "partial-sale", day=NEXT, action="reduce"))
    assert reduce.reserved_shares == 100
    original = audit(ledger, "blocked-exit", day=NEXT, action="exit", quantity=150)
    blocked = broker.submit_from_audit(original)
    assert blocked.status == "rejected"
    (position,) = broker.account_view(SCOPE, NEXT).positions
    assert (position.quantity, position.sellable_quantity) == (150, 150)
    assert (position.reserved_sell_quantity, position.available_sell_quantity) == (100, 50)

    broker.cancel_order(reduce.order_id, NEXT)
    exit_order = broker.submit_from_audit(
        audit(ledger, "full-exit", day=NEXT, action="exit", quantity=150)
    )
    assert exit_order.status == "working"
    assert (
        broker.match_and_settle(
            NEXT,
            {CODE: bar(open="11", high="11", low="11", close="11", limit_down="11")},
        )
        == ()
    )
    (receipt,) = broker.match_and_settle(NEXT, {CODE: bar(open="10.5")})
    assert receipt.fill_price == Decimal("10.5")
    assert receipt.stamp_tax == Decimal("0.79")
    assert ledger.state(SCOPE, NEXT).positions == ()


def test_market_matching_locks_and_price_improvement(broker):
    order = broker.submit_from_audit(audit(broker.ledger, "buy"))
    assert broker.match_and_settle(DAY, {CODE: bar(suspended=True)}) == ()
    assert broker.match_and_settle(DAY, {CODE: bar(volume=0)}) == ()
    assert (
        broker.match_and_settle(
            DAY, {CODE: bar(open="10", low="10", high="10", close="10", limit_up="10")}
        )
        == ()
    )
    assert (
        broker.match_and_settle(DAY, {CODE: bar(open="11", low="10.5", high="11", close="11")})
        == ()
    )
    (receipt,) = broker.match_and_settle(DAY, {CODE: bar()})
    assert receipt.order_id == order.order_id
    assert receipt.action_id == order.action_id
    assert receipt.status == "filled"
    assert receipt.fill_price == Decimal(9)
    assert receipt.filled_quantity == 100
    assert receipt.fee == Decimal(5)
    assert receipt.stamp_tax == 0
    assert receipt.ledger_key and receipt.receipt_id in receipt.ledger_key
    assert broker.match_and_settle(DAY, {CODE: bar(open="10")}) == (receipt,)
    view = broker.account_view(SCOPE, DAY)
    assert view.working_orders == ()
    assert view.reserved_cash == 0
    assert view.settled_cash == view.available_cash == Decimal(1095)
    assert view.positions[0].sellable_quantity == 0
    assert broker.account_view(SCOPE, NEXT).positions[0].available_sell_quantity == 100


@pytest.mark.parametrize(
    ("action", "open_price", "expected"),
    (("buy", "10.5", "10"), ("reduce", "9.5", "10")),
)
def test_intraday_limit_touch_fills_at_limit(broker, action, open_price, expected):
    if action == "reduce":
        broker.ledger.fill(
            SCOPE,
            PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=200, price="5"),
            key="seed",
        )
    broker.submit_from_audit(audit(broker.ledger, "limit", day=NEXT, action=action))
    (receipt,) = broker.match_and_settle(NEXT, {CODE: bar(open=open_price)})
    assert receipt.fill_price == Decimal(expected)


def test_market_buy_reserves_board_buffer_and_fills_at_next_open(broker):
    market = audit(broker.ledger, "market-buy", limit_price=None)
    order = broker.submit_from_audit(market, tif="gtc", reference_price=Decimal(10))
    assert order.status == "working"
    assert order.limit_price is None
    # Main board: 10.00 x 1.10 = 11.00; 100 shares + minimum fee.
    assert order.reserved_cash == Decimal("1105.00")
    assert order.estimated_fee == Decimal(5)
    view = broker.account_view(SCOPE, DAY)
    assert view.available_cash == Decimal("895.00")
    (receipt,) = broker.match_and_settle(NEXT, {CODE: bar(open="10.5")})
    assert receipt.fill_price == Decimal("10.5")
    assert broker.ledger.state(SCOPE, NEXT).cash == Decimal("945.00")


@pytest.mark.parametrize(
    ("code", "reserved_cash"),
    (
        ("000001.SZ", "1105.00"),
        ("300001.SZ", "1205.00"),
        ("301001.SZ", "1205.00"),
        ("688001.SH", "1205.00"),
        ("689001.SH", "1205.00"),
        ("430001.BJ", "1305.00"),
    ),
)
def test_market_buy_reservation_uses_board_limit_up_buffer(broker, code, reserved_cash):
    order = broker.submit_from_audit(
        audit(broker.ledger, f"market-{code}", code=code, limit_price=None),
        reference_price=Decimal(10),
    )
    assert order.status == "working"
    assert order.reserved_cash == Decimal(reserved_cash)


def test_market_buy_skips_locked_limit_up_and_fills_at_unlocked_open(broker):
    broker.submit_from_audit(
        audit(broker.ledger, "market-buy", limit_price=None),
        reference_price=Decimal(10),
    )
    assert (
        broker.match_and_settle(
            DAY, {CODE: bar(open="10", low="10", high="10", close="10", limit_up="10")}
        )
        == ()
    )
    (receipt,) = broker.match_and_settle(DAY, {CODE: bar(open="9.8", limit_up="10")})
    assert receipt.fill_price == Decimal("9.8")


def test_market_buy_requires_reference_price(broker):
    order = broker.submit_from_audit(audit(broker.ledger, "market-buy", limit_price=None))
    assert order.status == "rejected"
    assert "reference price" in order.reason
    assert order.reserved_cash == 0


def test_market_buy_rejects_when_board_buffer_exceeds_available_cash(broker):
    order = broker.submit_from_audit(
        audit(broker.ledger, "market-buy", quantity=200, limit_price=None),
        reference_price=Decimal(10),
    )
    # 10.00 x 1.10 x 200 shares + fee = 2205 exceeds the 2000 available.
    assert order.status == "rejected"
    assert "cash" in order.reason


def test_market_order_reference_price_participates_in_idempotency(broker):
    market = audit(broker.ledger, "market-buy", limit_price=None)
    first = broker.submit_from_audit(market, reference_price=Decimal(10))
    assert first.status == "working"
    assert broker.submit_from_audit(market, reference_price=Decimal(10)) == first
    with pytest.raises(ValueError, match="conflict"):
        broker.submit_from_audit(market, reference_price=Decimal("10.5"))


def test_market_sell_reserves_shares_and_fills_at_next_open(broker):
    broker.ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=200, price="5"),
        key="seed",
    )
    order = broker.submit_from_audit(
        audit(broker.ledger, "market-sell", day=NEXT, action="reduce", limit_price=None)
    )
    assert order.status == "working"
    assert order.limit_price is None
    assert order.reserved_shares == 100
    assert order.reserved_cash == 0
    assert order.estimated_fee == Decimal(5)
    assert broker.account_view(SCOPE, NEXT).positions[0].available_sell_quantity == 100
    assert (
        broker.match_and_settle(
            NEXT, {CODE: bar(open="9", high="9", low="9", close="9", limit_down="9")}
        )
        == ()
    )
    (receipt,) = broker.match_and_settle(NEXT, {CODE: bar(open="9.6")})
    assert receipt.fill_price == Decimal("9.6")


def test_deferred_receipt_uses_original_price_and_reservation_until_settled(broker):
    broker.submit_from_audit(audit(broker.ledger, "buy"))
    (preview,) = broker.match_and_settle(DAY, {CODE: bar()}, settle_to_ledger=False)
    assert preview.status == "matched"
    assert preview.ledger_key is None
    assert broker.ledger.state(SCOPE, DAY).cash == 2000
    assert broker.account_view(SCOPE, DAY).reserved_cash == 1005
    (final,) = broker.match_and_settle(NEXT, {})
    assert final.receipt_id == preview.receipt_id
    assert final.fill_price == preview.fill_price
    assert final.trade_date == DAY
    assert final.ledger_key
    assert broker.match_and_settle(DAY, {}) == (final,)


def test_recovers_if_interrupted_after_ledger_commit(broker, monkeypatch):
    broker.submit_from_audit(audit(broker.ledger, "buy"))
    append_event = broker.store.save_event

    def fail_after_fill(event):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(broker.store, "save_event", fail_after_fill)
    with pytest.raises(RuntimeError, match="interruption"):
        broker.match_and_settle(DAY, {CODE: bar()})
    assert broker.ledger.state(SCOPE, DAY).cash == 1095
    assert broker.account_view(SCOPE, DAY).reserved_cash == 0
    monkeypatch.setattr(broker.store, "save_event", append_event)
    (receipt,) = broker.match_and_settle(DAY, {})
    assert receipt.status == "filled"
    assert broker.ledger.state(SCOPE, DAY).cash == 1095


def test_audit_superseded_before_match_releases_reservation(broker):
    ledger = broker.ledger
    first = broker.submit_from_audit(audit(ledger, "initial", day=DAY), tif="gtc")
    audit(ledger, "revision", day=NEXT, supersedes=first.action_id)
    (receipt,) = broker.match_and_settle(NEXT, {CODE: bar()})
    assert receipt.status == "rejected"
    assert receipt.ledger_key is None
    assert "current action audit" in receipt.reason
    assert broker.account_view(SCOPE, NEXT).available_cash == 2000


def test_settlement_does_not_consume_shares_reserved_by_another_order(broker):
    ledger = broker.ledger
    ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=250, price=5),
        key="seed",
    )
    first = broker.submit_from_audit(audit(ledger, "working", day=NEXT, action="reduce"))
    second = broker.submit_from_audit(audit(ledger, "matching", day=NEXT, action="reduce"))
    ledger.fill(
        SCOPE,
        PaperFill(trade_date=NEXT, ts_code=CODE, action="reduce", quantity=100, price=10),
        key="manual-reduce",
    )

    rejected, settled = broker.match_and_settle(NEXT, {CODE: bar()})
    assert rejected.order_id == first.order_id
    assert rejected.status == "rejected"
    assert "other broker reservations" in rejected.reason
    assert settled.order_id == second.order_id
    assert settled.status == "filled"
    assert broker.ledger.state(SCOPE, NEXT).positions[0].quantity == 50


def test_expire_cancel_release_reservations_and_keep_history(broker):
    ledger = broker.ledger
    day_order = broker.submit_from_audit(audit(ledger, "day", limit_price=5))
    gtc = broker.submit_from_audit(audit(ledger, "gtc", code=OTHER), tif="gtc")
    assert broker.account_view(SCOPE, DAY).reserved_cash == 1510
    (expired,) = broker.expire_orders(NEXT)
    assert (expired.order_id, expired.status) == (day_order.order_id, "expired")
    assert broker.expire_orders(NEXT) == ()
    assert broker.account_view(SCOPE, NEXT).reserved_cash == 1005
    assert broker.account_view(SCOPE, DAY).working_orders == (day_order, gtc)
    cancelled = broker.cancel_order(gtc.order_id, NEXT)
    assert cancelled.status == "cancelled"
    assert broker.cancel_order(gtc.order_id, NEXT) == cancelled
    assert broker.account_view(SCOPE, NEXT).available_cash == 2000
    assert broker.match_and_settle(NEXT, {CODE: bar(), OTHER: bar()}) == ()


def test_day_order_cannot_match_on_the_next_day(broker):
    order = broker.submit_from_audit(audit(broker.ledger, "day"))
    assert broker.match_and_settle(NEXT, {CODE: bar()}) == ()
    assert broker.store.orders(NEXT) == (
        order.model_copy(
            update={
                "status": "expired",
                "reason": "day order expired at close",
                "reserved_cash": Decimal(0),
                "reserved_shares": 0,
            }
        ),
    )


def test_concurrent_submit_serializes_reservations(broker, tmp_path):
    from stock_desk.broker.service import PaperBroker
    from stock_desk.broker.store import BrokerStore

    orders = (audit(broker.ledger, "one"), audit(broker.ledger, "two", code=OTHER))
    latch = Barrier(2)

    def submit(record):
        with (
            StateStore(tmp_path / "state.db") as state,
            BrokerStore(broker.store.path) as store,
        ):
            latch.wait(timeout=5)
            return PaperBroker(store, PaperLedger(state)).submit_from_audit(record)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(submit, orders))
    assert sorted(order.status for order in results) == ["rejected", "working"]
    assert broker.account_view(SCOPE, DAY).reserved_cash == 1005


def test_store_append_only_and_idempotent(broker):
    order = broker.submit_from_audit(audit(broker.ledger, "buy"))
    broker.match_and_settle(DAY, {CODE: bar()})
    for table in ("broker_orders", "broker_order_events", "broker_receipts"):
        for statement in (f"UPDATE {table} SET payload=payload", f"DELETE FROM {table}"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                broker.store.con.execute(statement)
            broker.store.con.rollback()
    assert broker.store.orders(DAY)[0].order_id == order.order_id
    assert len(broker.store.receipts(DAY)) == 1
    with (
        closing(sqlite3.connect(broker.store.path)) as external,
        pytest.raises(sqlite3.IntegrityError, match="immutable"),
    ):
        external.execute("INSERT OR REPLACE INTO broker_orders SELECT * FROM broker_orders")


def test_investor_tools_exposes_optional_read_only_scoped_view(broker):
    order = broker.submit_from_audit(audit(broker.ledger, "buy"))
    state = InvestorTools(DEFINITION, DAY, broker.ledger.store).state()
    assert state.broker is None
    assert "broker" not in state.model_dump()
    attached = InvestorTools(
        DEFINITION, DAY, broker.ledger.store, broker_store=broker.store
    ).state()
    assert attached.broker.working_orders == (order,)
    assert attached.broker.available_cash == 995
    assert attached.account == state.account
    other = DEFINITION.model_copy(update={"account_id": "other-paper"})
    assert (
        InvestorTools(other, DAY, broker.ledger.store, broker_store=broker.store)
        .state()
        .broker.working_orders
        == ()
    )


def test_cli_smoke(broker, capsys, tmp_path):
    def invoke(operation, *extra):
        assert (
            main(
                [
                    "broker",
                    operation,
                    "--investor",
                    "buffett",
                    "--date",
                    DAY.isoformat(),
                    "--state-db",
                    str(tmp_path / "state.db"),
                    "--broker-db",
                    str(broker.store.path),
                    *extra,
                ]
            )
            == 0
        )
        return json.loads(capsys.readouterr().out)

    order = broker.submit_from_audit(audit(broker.ledger, "buy"))
    assert invoke("status")["reserved_cash"] == "1005.00"
    assert invoke("orders")[0]["order_id"] == order.order_id
    assert invoke("receipts") == []
    assert invoke("cancel", "--order-id", order.order_id)["status"] == "cancelled"
    again = broker.submit_from_audit(audit(broker.ledger, "remaining"))
    assert invoke("expire")[0]["order_id"] == again.order_id


def test_stop_loss_sell_triggers_intraday_and_holds_when_not_breached(broker):
    broker.ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=100, price="10.73"),
        key="seed",
    )
    order = broker.submit_from_audit(
        audit(
            broker.ledger,
            "stop-exit",
            day=NEXT,
            action="exit",
            quantity=100,
            limit_price=None,
            stop_price=10.10,
        ),
        tif="gtc",
    )
    assert order.status == "working"
    assert order.stop_price == Decimal("10.10")
    assert order.limit_price is None
    assert order.reserved_shares == 100

    # Low stays above 10.10 -> not triggered, position remains held.
    assert (
        broker.match_and_settle(
            NEXT,
            {CODE: bar(open="10.35", high="10.60", low="10.15", close="10.40")},
        )
        == ()
    )
    # One-word limit-down -> cannot exit even though low <= stop_price.
    assert (
        broker.match_and_settle(
            NEXT,
            {CODE: bar(open="9.35", high="9.35", low="9.35", close="9.35", limit_down="9.35")},
        )
        == ()
    )
    # Opened at 10.33 above stop 10.10 and broke intraday to 9.35 -> fills at 10.10.
    (receipt,) = broker.match_and_settle(
        NEXT,
        {CODE: bar(open="10.33", high="10.39", low="9.35", close="9.35", limit_down="9.35")},
    )
    assert receipt.status == "filled"
    assert receipt.fill_price == Decimal("10.10")
    assert broker.ledger.state(SCOPE, NEXT).positions == ()


def test_stop_loss_sell_fills_at_open_on_gap_down_and_respects_stop_limit(broker):
    broker.ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=200, price="5"),
        key="seed",
    )
    gap_order = broker.submit_from_audit(
        audit(
            broker.ledger,
            "stop-gap",
            day=NEXT,
            action="reduce",
            quantity=100,
            limit_price=None,
            stop_price=10.10,
        ),
        tif="gtc",
    )
    assert gap_order.status == "working"
    (receipt,) = broker.match_and_settle(
        NEXT,
        {CODE: bar(open="9.80", high="10.00", low="9.50", close="9.60", limit_down="9.35")},
    )
    assert receipt.fill_price == Decimal("9.80")

    # Stop-limit sell (stop=10.10, limit=9.90) does not fill when gapped open at 9.80 < 9.90.
    stop_limit = broker.submit_from_audit(
        audit(
            broker.ledger,
            "stop-limit-exit",
            day=NEXT,
            action="exit",
            quantity=100,
            limit_price=9.90,
            stop_price=10.10,
        ),
        tif="gtc",
    )
    assert stop_limit.status == "working"
    assert broker.match_and_settle(
        NEXT,
        {CODE: bar(open="9.80", high="10.00", low="9.50", close="9.60", limit_down="9.35")},
    ) == (receipt,)
    _, limit_receipt = broker.match_and_settle(
        NEXT,
        {CODE: bar(open="10.20", high="10.30", low="9.95", close="10.00", limit_down="9.35")},
    )
    assert limit_receipt.order_id == stop_limit.order_id
    assert limit_receipt.fill_price == Decimal("10.10")


def test_overnight_gtc_sell_and_stop_loss_submitted_on_buy_day_match_on_t_plus_one(broker):
    broker.ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=100, price="10.73"),
        key="seed",
    )
    # Same-day tif="day" still enforces T+1 rejection.
    day_exit = broker.submit_from_audit(
        audit(broker.ledger, "day-exit", day=DAY, action="exit", quantity=100, limit_price=None),
        tif="day",
    )
    assert day_exit.status == "rejected"
    assert "sellable" in day_exit.reason

    # Overnight tif="gtc" protective stop submitted post-market on buy day is accepted,
    # cannot match on buy day (T+1), and matches cleanly on NEXT.
    gtc_stop = broker.submit_from_audit(
        audit(
            broker.ledger,
            "overnight-stop",
            day=DAY,
            action="exit",
            quantity=100,
            limit_price=None,
            stop_price=10.10,
        ),
        tif="gtc",
    )
    assert gtc_stop.status == "working"
    assert gtc_stop.reserved_shares == 100
    assert (
        broker.match_and_settle(
            DAY, {CODE: bar(open="10.00", high="10.20", low="9.80", close="9.90")}
        )
        == ()
    )
    (receipt,) = broker.match_and_settle(
        NEXT, {CODE: bar(open="10.33", high="10.39", low="9.35", close="9.35")}
    )
    assert receipt.status == "filled"
    assert receipt.fill_price == Decimal("10.10")
    assert broker.ledger.state(SCOPE, NEXT).positions == ()


def test_ledger_rejects_sell_fill_above_audited_stop_price(broker):
    broker.ledger.fill(
        SCOPE,
        PaperFill(trade_date=DAY, ts_code=CODE, action="buy", quantity=100, price="10.73"),
        key="seed",
    )
    stop_audit = audit(
        broker.ledger,
        "stop-check",
        day=NEXT,
        action="exit",
        quantity=100,
        limit_price=None,
        stop_price=10.10,
    )
    with pytest.raises(ValueError, match="stop price"):
        broker.ledger.fill(
            SCOPE,
            PaperFill(
                trade_date=NEXT,
                ts_code=CODE,
                action="exit",
                quantity=100,
                price="10.25",
                action_id=stop_audit.action.action_id,
            ),
            key="bad-stop-fill",
        )
