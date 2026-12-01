"""Host CLI for inspecting and recording dated paper execution."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from stock_desk.investor.models import InvestorScope
from stock_desk.ledger.models import PRICES, CashFlow, PaperFill
from stock_desk.ledger.service import PaperLedger
from stock_desk.store.sqlite import DEFAULT_DB, StateStore
from stock_desk.tools.investor_commands import selected_definition


def _prices(path: Path | None):
    if path is None:
        return None
    return PRICES.validate_python(json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal))


def cmd_ledger(args) -> int:
    definition = selected_definition(args)
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    day = date.fromisoformat(args.date)
    operation = args.ledger_operation
    readonly = operation == "state" or args.dry_run
    with StateStore(args.state_db, read_only=readonly) as store:
        ledger = PaperLedger(store)
        if operation == "state":
            result = ledger.state(scope, day)
        elif operation in {"init", "cash"}:
            result = ledger.cash(
                scope,
                CashFlow(trade_date=day, amount=args.amount),
                key=args.key,
                initial=operation == "init",
                prices=_prices(args.prices_file),
                dry_run=args.dry_run,
            )
        elif operation == "fill":
            result = ledger.fill(
                scope,
                PaperFill(
                    trade_date=day,
                    ts_code=args.code,
                    action=args.action,
                    quantity=args.quantity,
                    price=args.price,
                    fee=args.fee,
                    stamp_tax=args.stamp_tax,
                    action_id=args.action_id,
                    review_note=args.review_note,
                ),
                key=args.key,
                dry_run=args.dry_run,
            )
        else:
            result = ledger.mark_to_market(
                scope,
                day,
                _prices(args.prices_file),
                stock_cache=args.stock_cache,
                dry_run=args.dry_run,
            )
    print("null" if result is None else result.model_dump_json(indent=2))
    return 0


def register_commands(sub):
    ledger = sub.add_parser("ledger", help="宿主模拟盘账本与收盘估值")
    operations = ledger.add_subparsers(dest="ledger_operation", required=True)
    for operation, help_text in {
        "init": "记录账户的首笔入金",
        "cash": "追加出入金，负数代表出金",
        "fill": "追加模拟成交，可关联通过的动作审计",
        "mark-to-market": "按当日不复权收盘价写入模拟盘净值快照",
        "state": "只读查询截至业务日的模拟盘账本",
    }.items():
        parser = operations.add_parser(operation, help=help_text)
        parser.add_argument("--state-db", type=Path, default=DEFAULT_DB)
        parser.add_argument("--investor", required=True)
        parser.add_argument("--investors-file", type=Path)
        parser.add_argument("--account-id")
        parser.add_argument("--strategy-version")
        parser.add_argument("--date", required=True, help="业务日期 YYYY-MM-DD")
        if operation != "state":
            parser.add_argument("--dry-run", action="store_true")
        if operation in {"init", "cash", "fill"}:
            parser.add_argument("--key", required=True, help="身份内唯一的幂等键")
        if operation in {"init", "cash"}:
            parser.add_argument("--amount", required=True)
            parser.add_argument("--prices-file", type=Path, help="持仓时所需的当日价格 JSON 对象")
        if operation == "fill":
            parser.add_argument("--code", required=True)
            parser.add_argument(
                "--action", choices=("buy", "increase", "reduce", "exit"), required=True
            )
            parser.add_argument("--quantity", type=int, required=True)
            parser.add_argument("--price", required=True)
            parser.add_argument("--fee", default="0")
            parser.add_argument("--stamp-tax", default="0")
            parser.add_argument("--action-id")
            parser.add_argument("--review-note", help="宿主确认待复核条件的依据，随成交写入")
        if operation == "mark-to-market":
            source = parser.add_mutually_exclusive_group(required=True)
            source.add_argument("--prices-file", type=Path)
            source.add_argument("--stock-cache", type=Path)
        parser.set_defaults(func=cmd_ledger, dry_run=False)
