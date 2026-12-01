"""Host CLI for inspecting and managing paper orders."""

import json
from datetime import date
from pathlib import Path

from stock_desk.broker.service import PaperBroker
from stock_desk.broker.store import DEFAULT_BROKER_DB, BrokerStore
from stock_desk.investor.models import InvestorScope
from stock_desk.ledger.service import PaperLedger
from stock_desk.store.sqlite import DEFAULT_DB, StateStore
from stock_desk.tools.investor_commands import selected_definition


def cmd_broker(args) -> int:
    definition = selected_definition(args)
    scope = InvestorScope(
        investor=definition.investor,
        account_id=definition.account_id,
        strategy_version=definition.strategy_version,
    )
    operation = args.broker_operation
    day = args.date
    with BrokerStore(
        args.broker_db, read_only=operation in {"status", "orders", "receipts"}
    ) as store:
        if operation == "orders":
            result = store.orders(day, scope=scope)
        elif operation == "receipts":
            result = store.receipts(day, scope=scope)
        else:
            with StateStore(args.state_db, read_only=True) as state:
                broker = PaperBroker(store, PaperLedger(state))
                if operation == "status":
                    result = broker.account_view(scope, day)
                elif operation == "cancel":
                    result = broker.cancel_order(
                        args.order_id, day, scope=scope, reason=args.reason
                    )
                else:
                    result = broker.expire_orders(day, scope=scope)
    if isinstance(result, tuple):
        print(
            json.dumps(
                [item.model_dump(mode="json") for item in result], indent=2, ensure_ascii=False
            )
        )
    else:
        print(result.model_dump_json(indent=2))
    return 0


def register_commands(sub) -> None:
    broker = sub.add_parser("broker", help="宿主模拟盘订单、预留和交割回执")
    operations = broker.add_subparsers(dest="broker_operation", required=True)
    for operation, help_text in {
        "status": "按投资人身份查询可用现金、持仓与挂单",
        "orders": "查询截至业务日的订单",
        "receipts": "查询截至业务日的交割回执",
        "cancel": "撤销尚未撮合的挂单",
        "expire": "在收盘后让当日委托到期",
    }.items():
        parser = operations.add_parser(operation, help=help_text)
        parser.add_argument("--broker-db", type=Path, default=DEFAULT_BROKER_DB)
        parser.add_argument("--state-db", type=Path, default=DEFAULT_DB)
        parser.add_argument("--investor", required=True)
        parser.add_argument("--investors-file", type=Path)
        parser.add_argument("--account-id")
        parser.add_argument("--strategy-version")
        parser.add_argument(
            "--date", type=date.fromisoformat, required=True, help="业务日期 YYYY-MM-DD"
        )
        if operation == "cancel":
            parser.add_argument("--order-id", required=True)
            parser.add_argument("--reason", default="cancelled by host")
        parser.set_defaults(func=cmd_broker)
