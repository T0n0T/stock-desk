"""Paper execution and valuation contracts."""

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from stock_desk.contracts import Frozen

StockCode = Annotated[str, Field(pattern=r"^[0-9]{6}\.(SH|SZ|BJ)$")]
Price = Annotated[Decimal, Field(gt=0, allow_inf_nan=False)]
Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
PRICES = TypeAdapter(dict[StockCode, Price])


class CashFlow(Frozen):
    trade_date: date
    amount: Decimal = Field(allow_inf_nan=False)


class PaperFill(Frozen):
    trade_date: date
    ts_code: StockCode
    action: Literal["buy", "increase", "reduce", "exit"]
    quantity: int = Field(gt=0, strict=True)
    price: Price
    fee: Money = Decimal(0)
    stamp_tax: Money = Decimal(0)
    action_id: str | None = Field(default=None, min_length=1)
    review_note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = (
        None
    )

    @model_validator(mode="after")
    def note_requires_audit(self):
        if self.review_note and not self.action_id:
            raise ValueError("review note requires an action audit reference")
        return self

    @property
    def is_buy(self) -> bool:
        return self.action in {"buy", "increase"}


class PositionView(Frozen):
    ts_code: StockCode
    quantity: int = Field(gt=0)
    sellable_quantity: int = Field(ge=0)


class AccountLedgerState[Scope](Frozen):
    scope: Scope
    as_of: date
    cash: Money
    positions: tuple[PositionView, ...]
    shares: Money
    equity: Money | None
    unit_nav: Money | None
    source_refs: tuple[str, ...]
