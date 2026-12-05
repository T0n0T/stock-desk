"""Offline adapters for the investor router CLI."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import sys
from pathlib import Path

from pydantic import TypeAdapter

from stock_desk.contracts import RunReport
from stock_desk.investor.models import ActionAudit
from stock_desk.router.display import JsonDisplaySkill, MarkdownDisplaySkill
from stock_desk.router.models import (
    DailyPlan,
    InvestorDefinition,
    OptimizationProposal,
    PerformanceSnapshot,
    RouterReport,
)
from stock_desk.router.summary import build_report, builtin_definitions
from stock_desk.store.sqlite import DEFAULT_DB, StateStore

REPORT_DIR = DEFAULT_DB.parent / "reports"


def read_list(path: Path, model):
    return TypeAdapter(list[model]).validate_json(path.read_text(encoding="utf-8"))


def summarize_run(
    run: RunReport, args, *, definitions: list[InvestorDefinition] | None = None
) -> int:
    if definitions is None:
        definitions = (
            read_list(args.investors_file, InvestorDefinition)
            if args.investors_file
            else builtin_definitions()
        )
    plans = tuple(read_list(args.plans_file, DailyPlan)) if args.plans_file else ()
    with StateStore(args.state_db, read_only=args.dry_run) as store:
        if not args.dry_run and run.trade_date == dt.datetime.now(dt.UTC).date():
            from stock_desk.investor.models import InvestorScope
            from stock_desk.store.repository import InvestorRepository

            repository = InvestorRepository(store)
            for definition in definitions:
                scope = InvestorScope(
                    investor=definition.investor,
                    account_id=definition.account_id,
                    strategy_version=definition.strategy_version,
                )
                for code in {d.ts_code for d in run.decisions if d.agent == definition.investor}:
                    if not any(
                        f"run:{run.run_id}" in package.source_refs
                        for package in repository.packages(scope, run.trade_date, code)
                    ):
                        repository.import_run(run, scope, code)
        report = build_report(run, definitions, store, plans=plans, persist=not args.dry_run)
    return output_report(report, args)


def output_report(report, args):
    run = report.source_run
    md = MarkdownDisplaySkill().render(report)
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # The run id may come from an external JSON; never use it as a filesystem path.
        digest = hashlib.sha256(run.run_id.encode()).hexdigest()[:12]
        stem = args.output_dir / f"{run.trade_date}_{digest}"
        stem.with_suffix(".json").write_text(JsonDisplaySkill().render(report), encoding="utf-8")
        stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(JsonDisplaySkill().render(report) if args.format == "json" else md)
    return 1 if run.status.value in {"failed", "degraded"} else 0


_TRADE_ACTIONS = {"buy", "increase", "reduce", "exit"}


def pending_review_trade_audits(report: RouterReport) -> list[tuple[str, ActionAudit]]:
    """Current same-day trade audits that await explicit human review."""
    trade_date = report.source_run.trade_date
    return [
        (item.definition.investor, audit)
        for item in report.investors
        for audit in item.actions
        if audit.action.as_of == trade_date
        and audit.action.action in _TRADE_ACTIONS
        and audit.check.status == "review_required"
        and not any(rule.hard and rule.status != "pass" for rule in audit.check.results)
    ]


def _format_quantity(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def _format_limit_price(value: float | None, stop_price: float | None = None) -> str:
    if stop_price is not None:
        return (
            f"stop<={stop_price:g}" if value is None else f"stop<={stop_price:g}/limit>={value:g}"
        )
    return "open" if value is None else f"{value:g}"


def cmd_harness(args):
    from stock_desk.broker.models import MarketBar
    from stock_desk.harness.runner import run_harness
    from stock_desk.ledger.models import StockCode

    bars = (
        TypeAdapter(dict[StockCode, MarketBar]).validate_json(args.market_bars_file.read_bytes())
        if args.market_bars_file is not None
        else None
    )
    report = run_harness(
        args.date,
        investors=tuple(args.investor or ()),
        mode=args.mode,
        state_db=args.state_db,
        dry_run=args.dry_run,
        temporary_replay=args.temporary_replay,
        max_model_calls=args.max_model_calls,
        top_n=args.top_n,
        broker_db=args.broker_db,
        market_bars=bars,
        submit_broker_orders=args.submit_broker_orders,
        order_tif=args.order_tif,
        tacit_review_approval=args.tacit_review_approval,
        overnight_proxy=args.overnight_proxy,
        evolution_db=args.evolution_db,
        parallel_investors=args.parallel_investors,
        max_workers=args.max_parallel_investors,
        delta_cache=args.delta_cache,
    )
    code = output_report(report, args)
    if code != 0 or not args.pause_on_review_required:
        return code
    pending = pending_review_trade_audits(report)
    if not pending:
        return code
    print(
        f"检测到 {len(pending)} 笔硬规则全部通过的待人工复核交易审计；"
        "当日结果已输出，暂停继续回放。",
        file=sys.stderr,
    )
    for investor, audit in pending:
        intent = audit.action
        print(
            f"- 投资人 {investor} 标的 {intent.ts_code} 动作 {intent.action} "
            f"数量 {_format_quantity(intent.quantity)} "
            f"价格 {_format_limit_price(intent.limit_price, intent.stop_price)} "
            f"审计 {intent.action_id}",
            file=sys.stderr,
        )
    return 2


def cmd_report(args) -> int:
    run = RunReport.model_validate_json(args.run.read_text(encoding="utf-8"))
    return summarize_run(run, args)


def cmd_import(args) -> int:
    snapshots = read_list(args.file, PerformanceSnapshot)
    with StateStore(args.state_db) as store:
        added = store.import_snapshots(snapshots)
    print(f"导入 {added} 条新净值快照；重复记录 {len(snapshots) - added} 条")
    return 0


def cmd_prompt(args) -> int:
    with StateStore(args.state_db, read_only=True) as store:
        request = store.request(args.request_id)
    print(f"请以投资人 {request.investor}、策略版本 {request.strategy_version} 回答以下复盘请求。")
    print(
        "请引用所附来源，区分原因与假设，并将回复保存为提案。严格规则模式保持现有规则，"
        "规则变更作为候选提案另行验证。"
    )
    print(request.model_dump_json(indent=2))
    print("回复 JSON 必须符合以下 schema；submitted_on 使用回答业务日期：")
    import json

    print(json.dumps(OptimizationProposal.model_json_schema(), ensure_ascii=False, indent=2))
    return 0


def cmd_answer(args) -> int:
    proposal = OptimizationProposal.model_validate_json(args.file.read_text(encoding="utf-8"))
    with StateStore(args.state_db) as store:
        store.answer(proposal)
    print(f"已记录投资人提案：{proposal.request_id}")
    return 0


def report_options(parser):
    parser.add_argument("--state-db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--investors-file", type=Path, help="投资人定义 JSON 数组，替代内建定义")
    parser.add_argument("--plans-file", type=Path, help="投资人提供的条件预案 JSON 数组")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只读预览，不写报告或源状态库",
    )


def register_commands(sub):
    harness = sub.add_parser("run-harness", help="运行 Deep Agents 投研与复盘")
    harness.add_argument("--date", type=dt.date.fromisoformat, required=True)
    harness.add_argument("--investor", action="append", help="可重复传入，默认所有投资人")
    harness.add_argument("--mode", choices=("daily", "premarket", "review"), default="daily")
    harness.add_argument(
        "--overnight-proxy",
        default=None,
        help="盘前外盘行情（Yahoo Finance）HTTP代理，默认读 STOCK_DESK_HTTP_PROXY / HTTPS_PROXY 或 192.168.2.8:7890",
    )
    harness.add_argument("--state-db", type=Path, default=DEFAULT_DB)
    harness.add_argument("--broker-db", type=Path, help="可选模拟盘委托库")
    harness.add_argument("--evolution-db", type=Path, default=None, help="可选因子进化库")
    harness.add_argument("--market-bars-file", type=Path, help="当日不复权 OHLCV JSON 对象")
    harness.add_argument(
        "--submit-broker-orders", action="store_true", help="由宿主提交当日策略通过的交易审计"
    )
    harness.add_argument(
        "--tacit-review-approval",
        action="store_true",
        help="将硬规则全部通过的 review_required 交易审计按宿主默许批准提交并记录复核留痕",
    )
    harness.add_argument(
        "--pause-on-review-required",
        action="store_true",
        help="当日出现待人工复核交易审计时，输出结果后以退出码 2 暂停",
    )
    harness.add_argument("--order-tif", choices=("day", "gtc"), default="gtc")
    harness.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    harness.add_argument("--format", choices=("markdown", "json"), default="markdown")
    harness.add_argument("--dry-run", action="store_true", help="在临时副本执行，保留源库")
    harness.add_argument(
        "--temporary-replay", action="store_true", help="允许指定临时库用于历史回放"
    )
    harness.add_argument(
        "--max-model-calls",
        type=int,
        default=None,
        help="模型调用硬上限；未指定时按 top-n 与投资人数自动计算，最低 200 次",
    )
    harness.add_argument("--top-n", type=int, default=10)
    harness.add_argument(
        "--parallel-investors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="并行运行每日与盘前投资人阶段（默认开启，最多三位）",
    )
    harness.add_argument(
        "--max-parallel-investors",
        type=int,
        default=3,
        help="每日与盘前投资人的最大并行数（默认 3）",
    )
    harness.add_argument(
        "--disable-delta-cache",
        dest="delta_cache",
        action="store_false",
        help="每日对所有已分配标的执行完整复核",
    )
    harness.set_defaults(delta_cache=True)
    harness.set_defaults(func=cmd_harness)
    report = sub.add_parser("router-report", help="离线汇总研究结果、投资人状态与优化追问")
    report.add_argument("--run", type=Path, required=True)
    report_options(report)
    report.set_defaults(func=cmd_report)
    imp = sub.add_parser("performance-import", help="导入有来源的模拟盘/回测净值快照 JSON 数组")
    imp.add_argument("file", type=Path)
    imp.add_argument("--state-db", type=Path, default=DEFAULT_DB)
    imp.set_defaults(func=cmd_import)
    prompt = sub.add_parser("review-prompt", help="导出交给对应投资人的优化追问与回复 schema")
    prompt.add_argument("request_id")
    prompt.add_argument("--state-db", type=Path, default=DEFAULT_DB)
    prompt.set_defaults(func=cmd_prompt)
    answer = sub.add_parser("review-answer", help="记录投资人的优化提案 JSON")
    answer.add_argument("file", type=Path)
    answer.add_argument("--state-db", type=Path, default=DEFAULT_DB)
    answer.set_defaults(func=cmd_answer)
