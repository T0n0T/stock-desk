"""CLI for the research harness and deterministic host services."""

import argparse
import datetime as dt
import sqlite3
import sys

from stock_desk.router.commands import register_commands


def cmd_investors(_args):
    from stock_desk.roles.loader import load_roles

    for role in load_roles().values():
        if role.kind == "investor":
            print(
                f"{role.name}  {role.display_name}  {role.pool}  {role.policy_id}/{role.strategy_version}"
            )
    return 0


def cmd_sentiment(args):
    from stock_desk.research import sentiment

    day = args.date or dt.date.today()
    bundle = sentiment.collect(args.code, day, lookback_days=args.days)
    print(sentiment.format_for_prompt(bundle))
    return 0


def cmd_factors(args):
    from stock_desk.factors.builtin import DEFAULT_REGISTRY

    specs = DEFAULT_REGISTRY.list_specs(category=args.category, status=args.status)
    for spec in specs:
        print(
            f"{spec.qualified_id}  [{spec.category}/{spec.scope}/{spec.status}]  "
            f"{spec.name}  ({spec.unit or '-'})"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    from stock_desk.broker.commands import register_commands as register_broker
    from stock_desk.env import load_dotenv
    from stock_desk.evolution.commands import register_commands as register_evolution
    from stock_desk.ledger.commands import register_commands as register_ledger
    from stock_desk.tools.investor_commands import register_commands as register_investor

    load_dotenv()

    parser = argparse.ArgumentParser(prog="stock-desk", description="A股量化投研系统")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("investors", help="列出已注册投资人角色").set_defaults(func=cmd_investors)
    factors = commands.add_parser("factors", help="列出已注册因子库条目")
    factors.add_argument(
        "--category",
        choices=("price_volume", "sentiment", "theme", "fundamental"),
    )
    factors.add_argument(
        "--status",
        choices=("active", "candidate", "deprecated"),
    )
    factors.set_defaults(func=cmd_factors)
    sentiment = commands.add_parser("sentiment", help="查公告、研报和互动易")
    sentiment.add_argument("code")
    sentiment.add_argument("--date", type=dt.date.fromisoformat)
    sentiment.add_argument("--days", type=int, default=14)
    sentiment.set_defaults(func=cmd_sentiment)
    register_commands(commands)
    register_investor(commands)
    register_ledger(commands)
    register_broker(commands)
    register_evolution(commands)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
