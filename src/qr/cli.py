"""CLI 入口。

    python -m qr.cli daily              # 跑最新交易日的每日信号
    python -m qr.cli daily --date 2026-11-27
    python -m qr.cli backtest --date 2026-11-27 --top 10
    python -m qr.cli investors          # 列出已注册投资人插槽
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

from qr.agents.base import all_investors
from qr.backtest import engine
from qr.data import stock_cache as sc
from qr.router.daily import run_daily_signal


def _parse_date(s: str | None) -> dt.date | None:
    return dt.date.fromisoformat(s) if s else None


def cmd_daily(args: argparse.Namespace) -> int:
    report = run_daily_signal(_parse_date(args.date), top_n=args.top_n,
                              min_gain=args.min_gain, write=not args.dry_run,
                              use_llm=not args.no_llm,
                              max_llm_calls=args.max_llm_calls)
    print(f"交易日 {report.trade_date}  状态 {report.status.value}")
    print(f"决策 {len(report.decisions)} 条  错误 {len(report.errors)} 条")
    if report.errors:
        for e in report.errors:
            print(f"  ! {e}")
    if not args.dry_run:
        print(f"已落盘: data/runs/")
    counters: dict[str, int] = {}
    for d in report.decisions:
        counters[d.stance.value] = counters.get(d.stance.value, 0) + 1
    print("观点分布:", counters)
    return 0 if report.status.value != "failed" else 1


def cmd_backtest(args: argparse.Namespace) -> int:
    with sc.connect() as con:
        day = sc.latest_trade_date(con, _parse_date(args.date))
        screened = sc.momentum_screen(con, day, lookback=20,
                                      min_gain=args.min_gain, top_n=args.top)
    syms = screened["ts_code"].to_list()
    start = day - dt.timedelta(days=args.days)
    print(f"候选 {len(syms)} 只，回测区间 {start} ~ {day}")
    res = engine.run_buy_and_hold(syms, start, day)
    for k, v in res.as_dict().items():
        print(f"  {k:22s} {v}")
    return 0


def cmd_investors(_: argparse.Namespace) -> int:
    for w in all_investors():
        print(f"{w.name:16s} {w.display_name:10s} 关注: {w.focus}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="qr", description="A股量化投研系统")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("daily", help="生成每日信号")
    d.add_argument("--date", help="基准日 YYYY-MM-DD，缺省取最新有数据交易日")
    d.add_argument("--top-n", type=int, default=10)
    d.add_argument("--min-gain", type=float, default=0.15)
    d.add_argument("--dry-run", action="store_true", help="不落盘")
    d.add_argument("--no-llm", action="store_true", help="全部走规则兜底（零成本、可复现）")
    d.add_argument("--max-llm-calls", type=int, default=60, help="LLM 调用硬上限")
    d.set_defaults(func=cmd_daily)

    b = sub.add_parser("backtest", help="对筛选结果做等权买入持有回测")
    b.add_argument("--date")
    b.add_argument("--top", type=int, default=10)
    b.add_argument("--min-gain", type=float, default=0.15)
    b.add_argument("--days", type=int, default=365)
    b.set_defaults(func=cmd_backtest)

    i = sub.add_parser("investors", help="列出投资人插槽")
    i.set_defaults(func=cmd_investors)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
