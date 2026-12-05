"""Immutable contracts for simulated trading and settlement."""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from stock_desk.investor.models import ActionKind, Frozen, Identifier, InvestorScope
from stock_desk.ledger.models import Money, PositionView, Price, StockCode

TimeInForce = Literal["day", "gtc"]
TradeAction = Literal["buy", "increase", "reduce", "exit"]
ZERO = Decimal(0)


class OrderStatus(StrEnum):
    WORKING = "working"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class BrokerOrder(Frozen):
    order_id: Identifier
    scope: InvestorScope
    action_id: Identifier
    ts_code: StockCode
    action: ActionKind
    quantity: int | None = Field(gt=0, strict=True)
    limit_price: Price | None
    stop_price: Price | None = None
    submitted_on: date
    tif: TimeInForce
    reserved_cash: Money = ZERO
    reserved_shares: int = Field(default=0, ge=0)
    estimated_fee: Money = ZERO
    status: OrderStatus
    reason: str | None = None
    review_note: str | None = Field(default=None, min_length=1)

    @property
    def is_buy(self) -> bool:
        return self.action in {"buy", "increase"}

    @property
    def is_working(self) -> bool:
        return self.status in {OrderStatus.WORKING, OrderStatus.PARTIALLY_FILLED}

    def with_event(self, event: "OrderEvent") -> "BrokerOrder":
        released = event.status not in {OrderStatus.WORKING, OrderStatus.PARTIALLY_FILLED}
        return self.model_copy(
            update={
                "status": event.status,
                "reason": event.reason,
                "reserved_cash": ZERO if released else self.reserved_cash,
                "reserved_shares": 0 if released else self.reserved_shares,
            }
        )


class MarketBar(Frozen):
    open: Price
    high: Price
    low: Price
    close: Price
    volume: Money
    limit_up: Price | None = None
    limit_down: Price | None = None
    suspended: bool = False

    @model_validator(mode="after")
    def check_price_ranges(self) -> "MarketBar":
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError("market bar OHLC is inconsistent")
        if (
            self.limit_up is not None
            and self.limit_down is not None
            and self.limit_down > self.limit_up
        ):
            raise ValueError("limit down exceeds limit up")
        return self

    def match_price(self, order: BrokerOrder) -> Decimal | None:
        limit = order.limit_price
        if self.suspended or self.volume == 0:
            return None
        if order.is_buy:
            locked = (
                self.limit_up is not None
                and self.open >= self.limit_up
                and self.low >= self.limit_up
            )
            if limit is None:
                # Market-on-open: an unlocked bar fills at the open price.
                return None if locked else self.open
            if self.low <= limit and not locked:
                return min(limit, self.open)
        else:
            locked = (
                self.limit_down is not None
                and self.open <= self.limit_down
                and self.high <= self.limit_down
            )
            if order.stop_price is not None:
                if locked or self.low > order.stop_price:
                    return None
                # Protective stop triggers intraday when low <= stop_price;
                # a gap below stop_price fills at open, otherwise at stop_price.
                trigger_fill = min(self.open, order.stop_price)
                if limit is None:
                    return trigger_fill
                return trigger_fill if trigger_fill >= limit else None
            if limit is None:
                # Market-on-open: an unlocked bar fills at the open price.
                return None if locked else self.open
            if self.high >= limit and not locked:
                return max(limit, self.open)
        return None


class ExecutionReceipt(Frozen):
    receipt_id: Identifier
    order_id: Identifier
    action_id: Identifier
    scope: InvestorScope
    trade_date: date
    ts_code: StockCode
    action: TradeAction
    filled_quantity: int = Field(gt=0, strict=True)
    fill_price: Price
    fee: Money
    stamp_tax: Money
    status: Literal["matched", "filled", "rejected"] = "matched"
    reason: str | None = None
    ledger_key: str | None = None

    def with_event(self, event: "OrderEvent") -> "ExecutionReceipt":
        return self.model_copy(
            update={
                "status": event.status.value,
                "reason": event.reason,
                "ledger_key": event.ledger_key,
            }
        )


class OrderEvent(Frozen):
    event_id: Identifier
    order_id: Identifier
    occurred_on: date
    status: OrderStatus
    reason: str | None = None
    receipt_id: Identifier | None = None
    ledger_key: str | None = None


class BrokerPositionView(PositionView):
    reserved_sell_quantity: int = Field(ge=0)
    available_sell_quantity: int = Field(ge=0)


class BrokerAccountView(Frozen):
    scope: InvestorScope
    as_of: date
    settled_cash: Money
    reserved_cash: Money
    available_cash: Decimal = Field(allow_inf_nan=False)
    positions: tuple[BrokerPositionView, ...]
    working_orders: tuple[BrokerOrder, ...]
