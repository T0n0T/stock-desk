"""Offline adapters for the investor router CLI."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

from pydantic import TypeAdapter

from qr.contracts import RunReport
from qr.router.display import JsonDisplaySkill, MarkdownDisplaySkill
from qr.router.models import (
    DailyPlan,
    InvestorDefinition,
    OptimizationProposal,
    PerformanceSnapshot,
)
from qr.router.state import DEFAULT_DB, StateStore
from qr.router.summary import build_report, builtin_definitions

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
            from qr.investor.models import InvestorScope
            from qr.investor.store import InvestorRepository

            repository = InvestorRepository(store)
            for definition in definitions:
                scope = InvestorScope(
                    investor=definition.investor,
                    account_id=definition.account_id,
                    strategy_version=definition.strategy_version,
                )
                for code in {d.ts_code for d in run.decisions if d.agent == definition.investor}:
                    repository.import_run(run, scope, code)
        report = build_report(run, definitions, store, plans=plans, persist=not args.dry_run)
    md = MarkdownDisplaySkill().render(report)
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # The run id may come from an external JSON; never use it as a filesystem path.
        digest = hashlib.sha256(run.run_id.encode()).hexdigest()[:12]
        stem = args.output_dir / f"{run.trade_date}_{digest}"
        stem.with_suffix(".json").write_text(JsonDisplaySkill().render(report), encoding="utf-8")
        stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(JsonDisplaySkill().render(report) if args.format == "json" else md)
    return 1 if run.status.value == "failed" else 0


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
        help="不写运行产物、投资记忆或 router 状态；daily 可能更新取数/LLM缓存",
    )


def register_commands(sub):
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
