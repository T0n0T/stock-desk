"""Offline adapters for the investor router CLI."""

from __future__ import annotations

import datetime as dt
import hashlib
from inspect import Parameter, signature
from pathlib import Path

from pydantic import TypeAdapter

from stock_desk.contracts import RunReport
from stock_desk.router.display import JsonDisplaySkill, MarkdownDisplaySkill
from stock_desk.router.models import (
    DailyPlan,
    InvestorDefinition,
    OptimizationProposal,
    PerformanceSnapshot,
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


def cmd_harness(args):
    from stock_desk.broker.models import MarketBar
    from stock_desk.harness.runner import run_harness
    from stock_desk.ledger.models import StockCode

    evolution_options = {}
    if args.evolution_db is not None:
        parameters = signature(run_harness).parameters
        if "evolution_db" not in parameters and not any(
            parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
        ):
            raise ValueError("--evolution-db 需要已接入进化库的 Harness 运行器")
        evolution_options["evolution_db"] = args.evolution_db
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
        overnight_proxy=args.overnight_proxy,
        **evolution_options,
    )
    return output_report(report, args)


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
