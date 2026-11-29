"""CLI 入口。

python -m qr.cli daily              # 跑最新交易日的每日信号
python -m qr.cli daily --date 2026-11-27
python -m qr.cli backtest --date 2026-11-27 --top 10
python -m qr.cli investors          # 列出已注册投资人插槽
"""

from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
from contextlib import ExitStack

from qr.agents.base import all_investors
from qr.backtest import engine
from qr.data import stock_cache as sc
from qr.router.daily import run_daily_signal


def _parse_date(s: str | None) -> dt.date | None:
    return dt.date.fromisoformat(s) if s else None


def cmd_daily(args: argparse.Namespace) -> int:
    definitions = None
    if args.investors_file:
        from qr.router.commands import read_list
        from qr.router.models import InvestorDefinition
        from qr.router.summary import builtin_definitions

        definitions = read_list(args.investors_file, InvestorDefinition)
        configured = {d.investor: d for d in definitions}
        if len(configured) != len(definitions):
            raise ValueError("daily investor definitions contain duplicates")
        live_definitions = builtin_definitions()
        live_names = {d.investor for d in live_definitions}
        configured_names = set(configured)
        if configured_names != live_names:
            missing = sorted(live_names - configured_names)
            extra = sorted(configured_names - live_names)
            details = []
            if missing:
                details.append(f"missing={','.join(missing)}")
            if extra:
                details.append(f"unknown={','.join(extra)}")
            raise ValueError(
                "daily investor definitions must match live workers (" + "; ".join(details) + ")"
            )
        for live in live_definitions:
            selected = configured[live.investor]
            if selected.strategy_version != live.strategy_version or selected.mode != live.mode:
                raise ValueError(
                    f"investor {live.investor} config does not match live worker "
                    f"(worker version={live.strategy_version}, mode={live.mode})"
                )
    from qr.investor.tools import InvestorTools
    from qr.router.state import StateStore
    from qr.router.summary import builtin_definitions

    active_definitions = definitions if definitions is not None else builtin_definitions()
    selected = {d.investor: d for d in active_definitions}
    with ExitStack() as stack:
        stores = {}

        def tools_factory(worker, day):
            readonly = args.dry_run or day != dt.datetime.now(dt.UTC).date()
            if readonly not in stores:
                stores[readonly] = stack.enter_context(
                    StateStore(args.state_db, read_only=readonly)
                )
            from qr.agents.memory import MEMORY_DIR

            return InvestorTools(
                selected[worker.name], day, stores[readonly], memory_dir=MEMORY_DIR
            )

        report = run_daily_signal(
            _parse_date(args.date),
            top_n=args.top_n,
            min_gain=args.min_gain,
            write=not args.dry_run,
            use_llm=not args.no_llm,
            max_llm_calls=args.max_llm_calls,
            definitions=active_definitions if definitions is not None else None,
            tools_factory=tools_factory,
        )
    if args.format == "markdown":
        print(f"交易日 {report.trade_date}  状态 {report.status.value}")
        print(f"决策 {len(report.decisions)} 条  错误 {len(report.errors)} 条")
        if report.errors:
            for e in report.errors:
                print(f"  ! {e}")
        if not args.dry_run:
            print("已落盘: data/runs/")
        counters: dict[str, int] = {}
        for d in report.decisions:
            counters[d.stance.value] = counters.get(d.stance.value, 0) + 1
        print("观点分布:", counters)
    from qr.router.commands import summarize_run

    return summarize_run(report, args, definitions=definitions)


def cmd_backtest(args: argparse.Namespace) -> int:
    with sc.connect() as con:
        day = sc.latest_trade_date(con, _parse_date(args.date))
        screened = sc.momentum_screen(con, day, lookback=20, min_gain=args.min_gain, top_n=args.top)
    syms = screened["ts_code"].to_list()
    start = day - dt.timedelta(days=args.days)
    print(f"候选 {len(syms)} 只，回测区间 {start} ~ {day}")
    res = engine.run_buy_and_hold(syms, start, day)
    for k, v in res.as_dict().items():
        print(f"  {k:22s} {v}")
    return 0


def cmd_investors(_: argparse.Namespace) -> int:

    bad = 0
    for w in all_investors():
        h = w.persona_health()
        mark = (
            ""
            if all(h.values())
            else "  ⚠ 缺少 " + ",".join(k.upper() for k, ok in h.items() if not ok)
        )
        bad += 0 if all(h.values()) else 1
        print(f"{w.name:16s} {w.display_name:10s} 关注: {w.focus}  [池 {w.pool}]{mark}")
    if bad:
        print(f"\n{bad} 个投资人的人格文件不完整，会以无人格状态运行。")
        return 1
    return 0


def cmd_reflect(args: argparse.Namespace) -> int:
    """回看历史判断，判定对错并写回教训。"""
    from qr.agents import reflect as rf
    from qr.agents.base import list_investors
    from qr.agents.memory import MEMORY_DIR

    as_of = _parse_date(args.date) or dt.date.today()
    investors = [args.investor] if args.investor else list_investors()
    total = {"judged": 0, "correct": 0, "wrong": 0, "unlucky": 0, "insufficient": 0}
    for inv in investors:
        d = MEMORY_DIR / inv
        if not d.exists():
            continue
        for f in sorted(d.glob("*.jsonl")):
            code = f.stem.replace("_", ".")
            rs = rf.reflect(code, inv, as_of, horizon=args.horizon)
            if not rs:
                continue
            s = rf.summary(rs)
            for k in total:
                total[k] += s.get(k, 0) or 0
            wrong = [r for r in rs if r.verdict == "wrong"]
            if wrong:
                print(f"{inv} / {code}: 判定 {s['judged']} 条，其中判错 {len(wrong)} 条")
                for r in wrong:
                    ret = f"{r.actual_return:+.2%}" if r.actual_return is not None else "N/A"
                    print(
                        f"  {r.entry.trade_date} {r.entry.stance} 信心{r.entry.conviction} → {ret}"
                    )
                    if r.lesson:
                        print(f"    {r.lesson[:120]}")
    print()
    print(f"总计: {total}")
    return 0


def cmd_sentiment(args: argparse.Namespace) -> int:
    """查某只股票的公告/研报/互动易。"""
    from qr.data import sentiment as sent

    ok, msg = sent.available()
    if not ok:
        print(f"tushare 不可用: {msg}")
        return 1
    day = _parse_date(args.date) or dt.date.today()
    b = sent.collect(args.code, day, lookback_days=args.days)
    print(f"{args.code} 截至 {day} 近 {args.days} 天：{len(b.items)} 条")
    if b.failed_sources:
        print(f"  取数失败: {b.failed_sources}")
    print()
    print(sent.format_for_prompt(b))
    return 0


def main(argv: list[str] | None = None) -> int:
    from qr.router.commands import register_commands, report_options

    p = argparse.ArgumentParser(prog="qr", description="A股量化投研系统")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("daily", help="生成每日信号")
    d.add_argument("--date", help="基准日 YYYY-MM-DD，缺省取最新有数据交易日")
    d.add_argument("--top-n", type=int, default=10)
    d.add_argument("--min-gain", type=float, default=0.15)
    report_options(d)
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

    r = sub.add_parser("reflect", help="复盘历史判断，判定对错")
    r.add_argument("--date", help="截止日，缺省今天")
    r.add_argument("--horizon", type=int, default=5, help="验证窗口（交易日）")
    r.add_argument("--investor", help="只复盘某个投资人")
    r.set_defaults(func=cmd_reflect)

    s = sub.add_parser("sentiment", help="查公告/研报/互动易")
    s.add_argument("code", help="股票代码，如 600519.SH")
    s.add_argument("--date", help="截止日，缺省今天")
    s.add_argument("--days", type=int, default=14, help="回溯天数")
    s.set_defaults(func=cmd_sentiment)

    register_commands(sub)
    from qr.investor.commands import register_commands as register_investor_commands
    from qr.ledger.commands import register_commands as register_ledger_commands

    register_investor_commands(sub)
    register_ledger_commands(sub)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, sqlite3.Error) as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
