"""Host-only paper ledger. Rebuild dated balances from immutable events."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

from pydantic import Field

from stock_desk.contracts import Frozen
from stock_desk.investor.models import ActionAudit, InvestorScope
from stock_desk.ledger.models import (
    PRICES,
    AccountLedgerState,
    CashFlow,
    PaperFill,
    PositionView,
    Price,
)
from stock_desk.policy.rules import canonical_hash
from stock_desk.router.models import PerformanceSnapshot
from stock_desk.store.sqlite import StateStore

_SCOPE = "investor=? AND account=? AND version=?"
_ZERO = Decimal(0)
_ONE = Decimal(1)


def _identity(scope: InvestorScope) -> tuple[str, str, str]:
    return scope.investor, scope.account_id, scope.strategy_version


class _Transfer(Frozen):
    flow: CashFlow
    prices: dict[str, Price] = Field(default_factory=dict)
    shares_delta: Decimal
    transfer_nav: Price


class _Mark(Frozen):
    prices: dict[str, Price]
    price_source: str
    snapshot: PerformanceSnapshot


@dataclass
class _Balances:
    cash: Decimal = _ZERO
    shares: Decimal = _ZERO
    last_transfer_nav: Decimal = _ONE
    quantities: dict[str, int] = field(default_factory=dict)
    bought_today: dict[str, int] = field(default_factory=dict)
    filled_by_action: dict[str, int] = field(default_factory=dict)
    refs: list[str] = field(default_factory=list)

    def apply(self, event: _Transfer | PaperFill, *, as_of: date) -> None:
        if isinstance(event, _Transfer):
            self.cash += event.flow.amount
            self.shares += event.shares_delta
            self.last_transfer_nav = event.transfer_nav
            return
        code = event.ts_code
        gross = event.price * event.quantity
        direction = 1 if event.is_buy else -1
        self.cash -= direction * gross + event.fee + event.stamp_tax
        self.quantities[code] = self.quantities.get(code, 0) + direction * event.quantity
        if event.is_buy and event.trade_date == as_of:
            self.bought_today[code] = self.bought_today.get(code, 0) + event.quantity
        if event.action_id:
            self.filled_by_action[event.action_id] = (
                self.filled_by_action.get(event.action_id, 0) + event.quantity
            )

    def equity(self, prices: dict[str, Decimal]) -> Decimal:
        missing = {code for code, qty in self.quantities.items() if qty and code not in prices}
        if missing:
            raise ValueError(f"missing same-day prices for {', '.join(sorted(missing))}")
        return self.cash + sum(qty * prices[code] for code, qty in self.quantities.items() if qty)


class PaperLedger:
    def __init__(self, store: StateStore):
        self.store = store

    def _available(self) -> bool:
        return (
            self.store.con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_events'"
            ).fetchone()
            is not None
        )

    def _balances(self, scope: InvestorScope, day: date) -> _Balances:
        balances = _Balances()
        if self._available():
            for key, kind, payload in self.store.con.execute(
                f"SELECT key,kind,payload FROM paper_events WHERE {_SCOPE} AND day<=? "
                "ORDER BY day,sequence",
                (*_identity(scope), day.isoformat()),
            ):
                model = _Transfer if kind == "cash" else PaperFill
                balances.apply(model.model_validate_json(payload), as_of=day)
                ref = canonical_hash([scope, key, kind, payload])
                balances.refs.append(f"paper-event:{ref}")
        return balances

    def _mark(self, scope: InvestorScope, day: date) -> _Mark | None:
        if not self._available():
            return None
        row = self.store.con.execute(
            f"SELECT payload FROM paper_marks WHERE {_SCOPE} AND day=?",
            (*_identity(scope), day.isoformat()),
        ).fetchone()
        return _Mark.model_validate_json(row[0]) if row else None

    def _event(self, scope: InvestorScope, key: str) -> tuple[str, str] | None:
        if not key or key.strip() != key:
            raise ValueError("invalid ledger idempotency key")
        if not self._available():
            return None
        return self.store.con.execute(
            f"SELECT kind,payload FROM paper_events WHERE {_SCOPE} AND key=?",
            (*_identity(scope), key),
        ).fetchone()

    def _validate_order(self, scope: InvestorScope, day: date) -> None:
        if not self._available():
            return
        for table, comparison in (("paper_events", ">"), ("paper_marks", ">=")):
            if self.store.con.execute(
                f"SELECT 1 FROM {table} WHERE {_SCOPE} AND day{comparison}? LIMIT 1",
                (*_identity(scope), day.isoformat()),
            ).fetchone():
                raise ValueError("ledger dates must be chronological and the marked day is closed")

    def _insert(self, scope, day, key, kind, record) -> None:
        self.store.con.execute(
            "INSERT INTO paper_events(investor,account,version,day,key,kind,payload) "
            "VALUES (?,?,?,?,?,?,?)",
            (*_identity(scope), day.isoformat(), key, kind, record.model_dump_json()),
        )

    def state(self, scope: InvestorScope, as_of: date) -> AccountLedgerState[InvestorScope] | None:
        with self.store.transaction(write=False), localcontext(prec=40):
            balances = self._balances(scope, as_of)
            if not balances.refs:
                return None
            positions = tuple(
                PositionView(
                    ts_code=code,
                    quantity=qty,
                    sellable_quantity=qty - balances.bought_today.get(code, 0),
                )
                for code, qty in sorted(balances.quantities.items())
                if qty
            )
            mark = self._mark(scope, as_of)
            equity = balances.equity(mark.prices) if mark else None if positions else balances.cash
            nav = equity / balances.shares if balances.shares and equity is not None else None
            return AccountLedgerState[InvestorScope](
                scope=scope,
                as_of=as_of,
                cash=balances.cash,
                shares=balances.shares,
                positions=positions,
                equity=equity,
                unit_nav=nav,
                source_refs=tuple(balances.refs) + ((mark.snapshot.source_ref,) if mark else ()),
            )

    def cash(
        self,
        scope: InvestorScope,
        flow: CashFlow,
        *,
        key,
        prices=None,
        initial=False,
        dry_run=False,
    ):
        flow = CashFlow.model_validate(flow.model_dump())
        if initial and flow.amount <= 0:
            raise ValueError("initial deposit must be positive")
        prices = PRICES.validate_python({} if prices is None else prices)
        with self.store.transaction(write=not dry_run), localcontext(prec=40):
            old = self._event(scope, key)
            if old:
                if old[0] == "cash":
                    saved = _Transfer.model_validate_json(old[1])
                    if saved.flow == flow and saved.prices == prices:
                        return saved
                raise ValueError(f"ledger idempotency conflict: {key}")
            self._validate_order(scope, flow.trade_date)
            balances = self._balances(scope, flow.trade_date)
            if initial and balances.refs:
                raise ValueError("ledger already initialized")
            if flow.amount == 0:
                raise ValueError("cash flow cannot be zero")
            if balances.cash + flow.amount < 0:
                raise ValueError("insufficient cash for withdrawal")
            equity = balances.equity(prices)
            nav = equity / balances.shares if balances.shares else balances.last_transfer_nav
            if nav <= 0:
                raise ValueError("cash flows require positive pre-transfer unit NAV")
            delta = -balances.shares if flow.amount == -equity else flow.amount / nav
            record = _Transfer(flow=flow, prices=prices, shares_delta=delta, transfer_nav=nav)
            if not dry_run:
                self._insert(scope, flow.trade_date, key, "cash", record)
            return record

    def _validate_audit(self, scope: InvestorScope, fill: PaperFill, balances: _Balances) -> None:
        key = _identity(scope)
        day = fill.trade_date.isoformat()
        row = (
            self.store.con.execute(
                f"SELECT payload FROM action_audits WHERE {_SCOPE} AND id=? AND stock=? "
                "AND business_date<=? AND available_on<=?",
                (*key, fill.action_id, fill.ts_code, day, day),
            ).fetchone()
            if self._available()
            else None
        )
        if not row:
            raise ValueError("action audit not visible for this fill")
        audit = ActionAudit.model_validate_json(row[0])
        later = self.store.con.execute(
            f"SELECT 1 FROM action_audits WHERE {_SCOPE} AND business_date<=? AND available_on<=? "
            "AND json_extract(payload,'$.supersedes_action_id')=? LIMIT 1",
            (*key, day, day, fill.action_id),
        ).fetchone()
        if later or audit.action.action != fill.action:
            raise ValueError("fill requires a matching current action audit")
        if audit.check.status not in {"pass", "review_required"}:
            raise ValueError("fill audit has failed or unknown hard rules")
        if audit.check.status == "review_required" and not fill.review_note:
            raise ValueError("fill requires a host review note for the audit's outstanding review")
        total = balances.filled_by_action.get(fill.action_id, 0) + fill.quantity
        if audit.action.quantity is not None and total > Decimal(str(audit.action.quantity)):
            raise ValueError("fill exceeds audited quantity")
        if audit.action.limit_price is not None:
            limit = Decimal(str(audit.action.limit_price))
            if (fill.is_buy and fill.price > limit) or (not fill.is_buy and fill.price < limit):
                raise ValueError("fill violates audited limit price")
        if audit.action.stop_price is not None and not fill.is_buy:
            stop = Decimal(str(audit.action.stop_price))
            if fill.price > stop:
                raise ValueError("fill violates audited stop price")

    def recorded_fill(self, scope: InvestorScope, *, key: str) -> PaperFill | None:
        """Read a settled fill by its scoped idempotency key."""
        with self.store.transaction(write=False):
            event = self._event(scope, key)
            if event and event[0] == "fill":
                return PaperFill.model_validate_json(event[1])
            return None

    def fill(self, scope: InvestorScope, fill: PaperFill, *, key, dry_run=False) -> PaperFill:
        fill = PaperFill.model_validate(fill.model_dump())
        with self.store.transaction(write=not dry_run), localcontext(prec=40):
            old = self._event(scope, key)
            if old:
                if old[0] == "fill" and PaperFill.model_validate_json(old[1]) == fill:
                    return fill
                raise ValueError(f"ledger idempotency conflict: {key}")
            self._validate_order(scope, fill.trade_date)
            balances = self._balances(scope, fill.trade_date)
            if not balances.shares:
                raise ValueError("initialize ledger cash before recording fills")
            quantity = balances.quantities.get(fill.ts_code, 0)
            if fill.is_buy:
                if fill.action == "increase" and not quantity:
                    raise ValueError("increase requires existing holdings")
                if (
                    fill.action == "buy"
                    and quantity
                    and not (fill.action_id and balances.filled_by_action.get(fill.action_id))
                ):
                    raise ValueError("buy requires no existing holdings")
            else:
                if fill.quantity > quantity:
                    raise ValueError("insufficient holdings")
                if fill.quantity > quantity - balances.bought_today.get(fill.ts_code, 0):
                    raise ValueError("T+1 limits sellable holdings")
                if fill.action == "exit" and fill.quantity != quantity:
                    raise ValueError("exit must close the full position")
                if fill.action == "reduce" and fill.quantity == quantity:
                    raise ValueError("reduce must leave a position")
            if fill.action_id:
                self._validate_audit(scope, fill, balances)
            balances.apply(fill, as_of=fill.trade_date)
            if balances.cash < 0:
                raise ValueError("insufficient cash after fees")
            if not dry_run:
                self._insert(scope, fill.trade_date, key, "fill", fill)
            return fill

    def mark_to_market(
        self,
        scope: InvestorScope,
        trade_date: date,
        prices=None,
        *,
        stock_cache: Path | None = None,
        price_source="explicit",
        dry_run=False,
    ) -> PerformanceSnapshot:
        if (prices is None) == (stock_cache is None):
            raise ValueError("provide exactly one of explicit prices and stock-cache")
        with self.store.transaction(write=not dry_run), localcontext(prec=40):
            balances = self._balances(scope, trade_date)
            if not balances.shares:
                raise ValueError("valuation requires outstanding account shares")
            if stock_cache is not None:
                from stock_desk.ledger.prices import closing_prices

                symbols = sorted(code for code, qty in balances.quantities.items() if qty)
                prices = closing_prices(stock_cache, trade_date, symbols)
                price_source = f"stock-cache:{stock_cache.resolve()}"
            prices = PRICES.validate_python(prices)
            if not price_source.strip():
                raise ValueError("price source is required")
            old = self._mark(scope, trade_date)
            if old:
                if old.prices == prices and old.price_source == price_source:
                    return old.snapshot
                raise ValueError("paper valuation conflict")
            equity = balances.equity(prices)
            ref = canonical_hash(
                [
                    scope,
                    trade_date,
                    balances.refs,
                    price_source,
                    {code: format(price.normalize(), "f") for code, price in prices.items()},
                ]
            )
            snapshot = PerformanceSnapshot(
                **scope.model_dump(),
                trade_date=trade_date,
                cash=float(balances.cash),
                equity=float(equity),
                unit_nav=float(equity / balances.shares),
                source="paper",
                source_ref=f"paper-mark:{ref}",
            )
            old_snapshot = self.store.con.execute(
                f"SELECT payload FROM snapshots WHERE {_SCOPE} AND source='paper' AND day=?",
                (*_identity(scope), trade_date.isoformat()),
            ).fetchone()
            if (
                old_snapshot
                and PerformanceSnapshot.model_validate_json(old_snapshot[0]) != snapshot
            ):
                raise ValueError("paper snapshot conflict")
            if not dry_run:
                self.store.import_snapshots([snapshot])
                mark = _Mark(prices=prices, price_source=price_source, snapshot=snapshot)
                self.store.con.execute(
                    "INSERT INTO paper_marks VALUES (?,?,?,?,?)",
                    (*_identity(scope), trade_date.isoformat(), mark.model_dump_json()),
                )
            return snapshot
