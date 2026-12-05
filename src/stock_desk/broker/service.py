"""Host service for paper orders, deterministic matching, and ledger settlement."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext

from stock_desk.broker.models import (
    ZERO,
    BrokerAccountView,
    BrokerOrder,
    BrokerPositionView,
    ExecutionReceipt,
    MarketBar,
    OrderEvent,
    OrderStatus,
    TimeInForce,
)
from stock_desk.broker.store import BrokerStore
from stock_desk.investor.models import ActionAudit, Frozen, InvestorScope
from stock_desk.ledger.models import Money, PaperFill
from stock_desk.ledger.service import PaperLedger
from stock_desk.policy.rules import canonical_hash
from stock_desk.store.repository import InvestorRepository, record_id

_DEFAULT_FEE_RATE = Decimal("0.00025")
_DEFAULT_MIN_FEE = Decimal(5)
_DEFAULT_STAMP_TAX_RATE = Decimal("0.0005")
_CENT = Decimal("0.01")
_TRADES = {"buy", "increase", "reduce", "exit"}
_GROWTH_BOARD_PREFIXES = ("300", "301", "688", "689")


def _market_buy_reserve_price(reference_price: Decimal, ts_code: str) -> Decimal:
    """Conservative cash ceiling for a market buy using the board limit-up buffer."""
    if ts_code.startswith(_GROWTH_BOARD_PREFIXES):
        multiplier = Decimal("1.20")
    elif ts_code.endswith(".BJ"):
        multiplier = Decimal("1.30")
    else:
        multiplier = Decimal("1.10")
    return (reference_price * multiplier).quantize(_CENT, rounding=ROUND_HALF_UP)


class _TradingCosts(Frozen):
    fee_rate: Money
    min_fee: Money
    stamp_tax_rate: Money = ZERO

    def fee(self, gross: Decimal) -> Decimal:
        return max(self.min_fee, gross * self.fee_rate).quantize(_CENT, rounding=ROUND_HALF_UP)

    def tax(self, gross: Decimal) -> Decimal:
        return (gross * self.stamp_tax_rate).quantize(_CENT, rounding=ROUND_HALF_UP)


class PaperBroker:
    def __init__(self, store: BrokerStore, ledger: PaperLedger):
        self.store = store
        self.ledger = ledger
        self._audits = InvestorRepository(ledger.store)

    def account_view(self, scope: InvestorScope, as_of: date) -> BrokerAccountView:
        with (
            self.store.transaction(write=False),
            self.ledger.store.transaction(write=False),
            localcontext(prec=40),
        ):
            working = tuple(
                order for order in self.store.orders(as_of, scope=scope) if order.is_working
            )
            state = self.ledger.state(scope, as_of)
            # A crash can leave the ledger committed while the receipt is still pending.
            settled = {
                receipt.order_id
                for receipt in self.store.receipts(as_of, scope=scope)
                if receipt.status == "matched"
                and self.ledger.recorded_fill(scope, key=self._ledger_key(receipt)) is not None
            }
            working = tuple(order for order in working if order.order_id not in settled)
            reserved_cash = sum((order.reserved_cash for order in working), ZERO)
            reserved_shares = Counter()
            for order in working:
                reserved_shares[order.ts_code] += order.reserved_shares
            positions = tuple(
                BrokerPositionView(
                    **position.model_dump(),
                    reserved_sell_quantity=reserved_shares[position.ts_code],
                    available_sell_quantity=max(
                        0, position.sellable_quantity - reserved_shares[position.ts_code]
                    ),
                )
                for position in (state.positions if state else ())
            )
            cash = state.cash if state else ZERO
            return BrokerAccountView(
                scope=scope,
                as_of=as_of,
                settled_cash=cash,
                reserved_cash=reserved_cash,
                available_cash=cash - reserved_cash,
                positions=positions,
                working_orders=working,
            )

    def submit_from_audit(
        self,
        audit: ActionAudit,
        *,
        submitted_on: date | None = None,
        tif: TimeInForce = "day",
        fee_rate: Decimal = _DEFAULT_FEE_RATE,
        min_fee: Decimal = _DEFAULT_MIN_FEE,
        review_note: str | None = None,
        reference_price: Decimal | None = None,
    ) -> BrokerOrder:
        intent = audit.action
        if self.ledger.store.con.in_transaction:
            raise ValueError("broker submission requires a committed action audit")
        day = intent.as_of if submitted_on is None else submitted_on
        costs = _TradingCosts(fee_rate=fee_rate, min_fee=min_fee)
        order = BrokerOrder(
            order_id=record_id("order", intent.scope, intent.action_id),
            scope=intent.scope,
            action_id=intent.action_id,
            ts_code=intent.ts_code,
            action=intent.action,
            quantity=int(intent.quantity)
            if intent.quantity and intent.quantity.is_integer()
            else None,
            limit_price=Decimal(str(intent.limit_price))
            if intent.limit_price is not None
            else None,
            stop_price=Decimal(str(intent.stop_price)) if intent.stop_price is not None else None,
            submitted_on=day,
            tif=tif,
            status=OrderStatus.WORKING,
            review_note=review_note,
        )
        order_payload = (
            order.model_dump(mode="json")
            if order.stop_price is not None
            else order.model_dump(mode="json", exclude={"stop_price"})
        )
        request = [audit, order_payload, costs.model_dump(mode="json")]
        if order.limit_price is None:
            # Market orders depend on the reference price used for cash reservation;
            # limit orders keep their historical idempotency hash unchanged.
            request.append(
                {"reference_price": str(reference_price) if reference_price is not None else None}
            )
        request_hash = canonical_hash(request)
        with (
            self.store.transaction(),
            self.ledger.store.transaction(write=False),
            localcontext(prec=40),
        ):
            old = self.store.existing_submission(order.order_id, request_hash)
            if old is not None:
                return old
            self.store.require_chronological(order.scope, day)
            self._expire(day, scope=order.scope, include_today=False)
            order = self._reserve(audit, order, costs, reference_price=reference_price)
            self.store.save_order(order, request_hash)
            self._transition(order, day, order.status, order.reason)
            return order

    def _reserve(
        self,
        audit: ActionAudit,
        order: BrokerOrder,
        costs: _TradingCosts,
        *,
        reference_price: Decimal | None = None,
    ) -> BrokerOrder:
        visible = self._audits.actions(order.scope, order.submitted_on, order.ts_code, current=True)
        if audit not in visible:
            return self._rejected(order, "a current persisted action audit must be visible")
        check = audit.check
        if check.status not in {"pass", "review_required"} or any(
            rule.hard and rule.status != "pass" for rule in check.results
        ):
            return self._rejected(order, "policy check has failed or unknown hard rules")
        if check.status == "review_required" and not order.review_note:
            return self._rejected(order, "a host review note is required")
        if order.action not in _TRADES:
            return self._rejected(order, "action is not a trade order")
        if order.quantity is None:
            return self._rejected(order, "explicit whole-share quantity is required")

        if order.is_buy and order.quantity % 100:
            return self._rejected(order, "buy quantity must be a multiple of 100 shares")
        view = self.account_view(order.scope, order.submitted_on)
        if order.is_buy:
            if order.limit_price is not None:
                gross = order.limit_price * order.quantity
            else:
                if reference_price is None or reference_price <= 0:
                    return self._rejected(
                        order, "market buy order requires a reference price or limit price"
                    )
                gross = _market_buy_reserve_price(reference_price, order.ts_code) * order.quantity
            fee = costs.fee(gross)
            if view.available_cash < gross + fee:
                return self._rejected(order, "insufficient available cash including estimated fee")
            return order.model_copy(update={"reserved_cash": gross + fee, "estimated_fee": fee})

        position = next((pos for pos in view.positions if pos.ts_code == order.ts_code), None)
        if order.tif == "gtc":
            # Overnight GTC sell/stop orders submitted on T can reserve T-day bought shares
            # because they unlock under T+1 on the next trading day (match_and_settle skips
            # same-day matching until T+1 shares are sellable).
            reservable_shares = (
                max(0, position.quantity - position.reserved_sell_quantity)
                if position is not None
                else 0
            )
            odd_lot_full_qty = position.quantity if position is not None else 0
        else:
            reservable_shares = position.available_sell_quantity if position is not None else 0
            odd_lot_full_qty = position.sellable_quantity if position is not None else 0
        if position is None or order.quantity > reservable_shares:
            return self._rejected(order, "insufficient available T+1 sellable shares")
        if order.quantity % 100 and order.quantity != odd_lot_full_qty:
            return self._rejected(order, "an odd lot sale must close the full sellable position")
        if order.action == "exit" and order.quantity != position.quantity:
            return self._rejected(order, "exit must close the full position")
        if order.action == "reduce" and order.quantity == position.quantity:
            return self._rejected(order, "reduce must leave a position")
        est_price = order.limit_price if order.limit_price is not None else order.stop_price
        fee = costs.min_fee if est_price is None else costs.fee(est_price * order.quantity)
        return order.model_copy(update={"reserved_shares": order.quantity, "estimated_fee": fee})

    @staticmethod
    def _rejected(order: BrokerOrder, reason: str) -> BrokerOrder:
        return order.model_copy(update={"status": OrderStatus.REJECTED, "reason": reason})

    def _transition(
        self,
        order: BrokerOrder,
        day: date,
        status: OrderStatus,
        reason: str | None,
        *,
        receipt: ExecutionReceipt | None = None,
        ledger_key: str | None = None,
    ) -> OrderEvent:
        return self.store.save_event(
            OrderEvent(
                event_id=record_id("broker-event", order.scope, f"{order.order_id}:{status.value}"),
                order_id=order.order_id,
                occurred_on=day,
                status=status,
                reason=reason,
                receipt_id=receipt.receipt_id if receipt else None,
                ledger_key=ledger_key,
            )
        )

    def cancel_order(
        self,
        order_id: str,
        as_of: date,
        *,
        scope: InvestorScope | None = None,
        reason: str = "cancelled by host",
    ) -> BrokerOrder:
        reason = reason.strip()
        if not reason:
            raise ValueError("broker cancellation requires a reason")
        with self.store.transaction():
            orders = self.store.orders(as_of, scope=scope, order_id=order_id)
            if not orders:
                raise ValueError("broker order is not visible")
            order = orders[0]
            if (
                order.status == OrderStatus.CANCELLED
                and self.store.events(order_id)[-1].occurred_on == as_of
            ):
                if order.reason != reason:
                    raise ValueError("broker cancellation idempotency conflict")
                return order
            self.store.require_chronological(order.scope, as_of)
            if not order.is_working or any(
                receipt.order_id == order_id for receipt in self.store.receipts(scope=order.scope)
            ):
                raise ValueError("cancellation requires an unmatched working order")
            event = self._transition(order, as_of, OrderStatus.CANCELLED, reason)
            return order.with_event(event)

    def expire_orders(
        self, as_of: date, *, scope: InvestorScope | None = None
    ) -> tuple[BrokerOrder, ...]:
        with self.store.transaction():
            return self._expire(as_of, scope=scope, include_today=True)

    def _expire(
        self, as_of: date, *, scope: InvestorScope | None, include_today: bool
    ) -> tuple[BrokerOrder, ...]:
        matched = {receipt.order_id for receipt in self.store.receipts(scope=scope)}
        expired = []
        for order in self.store.orders(as_of, scope=scope):
            if (
                (include_today or order.submitted_on < as_of)
                and order.tif == "day"
                and order.is_working
                and order.order_id not in matched
            ):
                self.store.require_chronological(order.scope, as_of)
                event = self._transition(
                    order, as_of, OrderStatus.EXPIRED, "day order expired at close"
                )
                expired.append(order.with_event(event))
        return tuple(expired)

    def match_and_settle(
        self,
        as_of: date,
        market_bars: Mapping[str, MarketBar],
        *,
        fee_rate: Decimal = _DEFAULT_FEE_RATE,
        min_fee: Decimal = _DEFAULT_MIN_FEE,
        stamp_tax_rate: Decimal = _DEFAULT_STAMP_TAX_RATE,
        settle_to_ledger: bool = True,
    ) -> tuple[ExecutionReceipt, ...]:
        costs = _TradingCosts(fee_rate=fee_rate, min_fee=min_fee, stamp_tax_rate=stamp_tax_rate)
        if self.store.con.in_transaction or self.ledger.store.con.in_transaction:
            raise ValueError("broker matching requires independent database transactions")
        if settle_to_ledger and self.ledger.store.read_only:
            raise ValueError("settlement requires a writable ledger")
        with self.store.transaction(), localcontext(prec=40):
            self._expire(as_of, scope=None, include_today=False)
            matched = {receipt.order_id for receipt in self.store.receipts()}
            for order in self.store.orders(as_of):
                bar = market_bars.get(order.ts_code)
                if not order.is_working or order.order_id in matched or bar is None:
                    continue
                if not order.is_buy and order.tif == "gtc" and order.submitted_on == as_of:
                    state = self.ledger.state(order.scope, as_of)
                    pos = (
                        next((p for p in state.positions if p.ts_code == order.ts_code), None)
                        if state is not None
                        else None
                    )
                    if (
                        pos is None
                        or order.quantity is None
                        or order.quantity > pos.sellable_quantity
                    ):
                        continue
                price = bar.match_price(order)
                if price is None:
                    continue
                self.store.require_chronological(order.scope, as_of)
                assert order.quantity is not None
                gross = price * order.quantity
                self.store.save_receipt(
                    ExecutionReceipt(
                        receipt_id=record_id("receipt", order.scope, order.order_id),
                        order_id=order.order_id,
                        action_id=order.action_id,
                        scope=order.scope,
                        trade_date=as_of,
                        ts_code=order.ts_code,
                        action=order.action,
                        filled_quantity=order.quantity,
                        fill_price=price,
                        fee=costs.fee(gross),
                        stamp_tax=ZERO if order.is_buy else costs.tax(gross),
                    )
                )

        # Commit matches first. Each ledger write can then be retried by the immutable receipt ID.
        with self.store.transaction(write=settle_to_ledger), localcontext(prec=40):
            results = []
            for receipt in self.store.receipts(as_of):
                if settle_to_ledger and receipt.status == "matched":
                    results.append(self._settle(receipt))
                elif receipt.trade_date == as_of:
                    results.append(receipt)
            return tuple(results)

    def _settle(self, receipt: ExecutionReceipt) -> ExecutionReceipt:
        order = self.store.orders(receipt.trade_date, order_id=receipt.order_id)[0]
        key = self._ledger_key(receipt)
        fill = PaperFill(
            trade_date=receipt.trade_date,
            ts_code=receipt.ts_code,
            action=receipt.action,
            quantity=receipt.filled_quantity,
            price=receipt.fill_price,
            fee=receipt.fee,
            stamp_tax=receipt.stamp_tax,
            action_id=receipt.action_id,
            review_note=order.review_note,
        )
        try:
            with self.ledger.store.transaction():
                if self.ledger.recorded_fill(order.scope, key=key) is None:
                    self._check_settlement_reservations(order, fill)
                self.ledger.fill(order.scope, fill, key=key)
        except ValueError as exc:
            event = self._transition(
                order, receipt.trade_date, OrderStatus.REJECTED, str(exc), receipt=receipt
            )
        else:
            event = self._transition(
                order, receipt.trade_date, OrderStatus.FILLED, None, receipt=receipt, ledger_key=key
            )
        return receipt.with_event(event)

    def _check_settlement_reservations(self, order: BrokerOrder, fill: PaperFill) -> None:
        view = self.account_view(order.scope, fill.trade_date)
        if fill.is_buy:
            cost = fill.price * fill.quantity + fill.fee
            if cost > view.available_cash + order.reserved_cash:
                raise ValueError("insufficient cash for settlement after other broker reservations")
            return
        position = next((pos for pos in view.positions if pos.ts_code == order.ts_code), None)
        if position is None or (
            fill.quantity
            > position.sellable_quantity - position.reserved_sell_quantity + order.reserved_shares
        ):
            raise ValueError(
                "insufficient sellable shares for settlement after other broker reservations"
            )

    @staticmethod
    def _ledger_key(receipt: ExecutionReceipt) -> str:
        return f"broker:{receipt.receipt_id}"
