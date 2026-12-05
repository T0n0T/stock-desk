"""Host CLI adapters for a single bound investor capability; all results are JSON."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from pydantic import Field

from stock_desk.contracts import RunReport
from stock_desk.investor.models import ActionKind, Frozen, Number, PolicyContext, Text, ThesisReview
from stock_desk.router.commands import read_list
from stock_desk.router.models import InvestorDefinition
from stock_desk.router.summary import builtin_definitions
from stock_desk.store.repository import InvestorAssessment, InvestorRepository, utc_now
from stock_desk.store.sqlite import DEFAULT_DB, StateStore
from stock_desk.tools.investor_tools import InvestorTools


class PlanSubmission(Frozen):
    run_ref: Text
    observation_conditions: tuple[Text, ...] = Field(min_length=1)
    invalidation_conditions: tuple[Text, ...] = Field(min_length=1)


class ActionSubmission(Frozen):
    action: ActionKind
    reason: Text
    source_refs: tuple[Text, ...] = ()
    quantity: Number | None = Field(default=None, gt=0)
    limit_price: Number | None = Field(default=None, gt=0)
    stop_price: Number | None = Field(default=None, gt=0)
    supersedes_action_id: Text | None = None


class AnswerSubmission(Frozen):
    analysis: Text
    changes: tuple[Text, ...] = Field(min_length=1)
    validation_plan: Text


def selected_definition(args):
    definitions = (
        read_list(args.investors_file, InvestorDefinition)
        if args.investors_file
        else builtin_definitions()
    )
    if len({d.investor for d in definitions}) != len(definitions):
        raise ValueError("duplicate investor definitions")
    matches = [d for d in definitions if d.investor == args.investor]
    if len(matches) != 1:
        raise ValueError(f"unknown investor: {args.investor}")
    definition = matches[0]
    changes = {
        key: getattr(args, key)
        for key in ("account_id", "strategy_version")
        if getattr(args, key, None) is not None
    }
    return InvestorDefinition.model_validate(definition.model_dump() | changes)


def _read(args, model):
    return model.model_validate_json(args.file.read_text(encoding="utf-8"))


def cmd_investor(args):
    definition = selected_definition(args)
    day = dt.date.fromisoformat(args.date) if args.date else utc_now().date()
    operation = args.investor_operation
    readonly = args.dry_run or operation in {"state", "history", "check"}
    with StateStore(args.state_db, read_only=readonly) as store:
        tools = InvestorTools(definition, day, store)
        if operation == "state":
            result = tools.state()
        elif operation == "history":
            result = tools.history(args.code, current=args.current)
        elif operation == "note":
            body = args.body if args.body is not None else args.file.read_text(encoding="utf-8")
            result = tools.append_note(
                args.code,
                body,
                source_refs=args.source_ref,
                idempotency_key=args.key,
                supersedes_id=args.supersedes,
                dry_run=args.dry_run,
            )
        elif operation == "watch":
            result = tools.watch(
                args.code,
                not args.remove,
                reason=args.reason,
                idempotency_key=args.key,
                dry_run=args.dry_run,
            )
        elif operation == "thesis":
            result = tools.review_thesis(
                args.code, _read(args, ThesisReview), idempotency_key=args.key, dry_run=args.dry_run
            )
        elif operation == "assessment":
            result = tools.save_assessment(
                args.code,
                _read(args, InvestorAssessment),
                source_refs=args.source_ref,
                idempotency_key=args.key,
                supersedes_id=args.supersedes,
                dry_run=args.dry_run,
            )
        elif operation == "plan":
            result = tools.save_plan(
                args.code,
                **_read(args, PlanSubmission).model_dump(),
                idempotency_key=args.key,
                supersedes_id=args.supersedes,
                dry_run=args.dry_run,
            )
        elif operation in {"action", "check"}:
            submission = _read(args, ActionSubmission)
            payload = submission.model_dump()
            payload["source_refs"] = tuple(
                dict.fromkeys((*submission.source_refs, *args.source_ref))
            )
            method = tools.check_action if operation == "check" else tools.record_action
            if operation == "action":
                payload["dry_run"] = args.dry_run
            result = method(args.code, **payload, idempotency_key=args.key)
        elif operation == "answer":
            result = tools.respond_review(
                args.request_id, **_read(args, AnswerSubmission).model_dump(), dry_run=args.dry_run
            )
        elif operation == "import-run":
            report = _read(args, RunReport)
            if args.date and report.trade_date != day:
                raise ValueError("run business date does not match --date")
            result = InvestorRepository(store).import_run(
                report, tools.scope, args.code, dry_run=args.dry_run
            )
        elif operation == "import-evidence":
            context = _read(args, PolicyContext)
            if context.scope != tools.scope or context.as_of != day:
                raise ValueError("host evidence identity/date does not match selected scope/date")
            result = InvestorRepository(store).import_evidence(
                context,
                args.code,
                source_refs=args.source_ref,
                idempotency_key=args.key,
                available_on=dt.date.fromisoformat(args.available_on)
                if args.available_on
                else None,
                dry_run=args.dry_run,
            )
        else:
            raise ValueError(f"unknown investor operation: {operation}")
    print(result.model_dump_json(indent=2))
    return 0


def register_commands(sub):
    descriptions = {
        "state": "读取自身状态、账户未知项与待复盘请求",
        "history": "读取自身可用日期内的事件、动作与证据包",
        "note": "追加研究笔记",
        "watch": "追加关注/取消关注记录",
        "thesis": "追加核心假设复核",
        "assessment": "保存有来源的定性评估",
        "plan": "保存观察条件与失效条件",
        "check": "离线重算动作检查（只读）",
        "action": "重算并记录动作意图审计，不成交",
        "answer": "回答自身复盘请求",
        "import-run": "仅宿主：从原始 RunReport 导入不可变证据包",
        "import-evidence": "仅宿主：导入结构化 PolicyContext 证据，投资人工具不暴露此能力",
    }
    for operation, description in descriptions.items():
        parser = sub.add_parser("investor-" + operation, help=description, description=description)
        parser.add_argument("--investor", required=True, help="宿主选择的投资人身份")
        parser.add_argument("--investors-file", type=Path, help="宿主定义 JSON 数组")
        parser.add_argument("--account-id", help="宿主绑定的独立账户")
        parser.add_argument("--strategy-version", help="宿主绑定的策略版本")
        parser.add_argument("--state-db", type=Path, default=DEFAULT_DB)
        parser.add_argument(
            "--date", help="报告业务日期；实时写入只允许宿主今天，历史回放使用临时库 Python API"
        )
        parser.add_argument(
            "--dry-run", action="store_true", help="只读预览，不创建数据库或写入记录"
        )
        if operation not in {"state", "answer"}:
            parser.add_argument("--code", required=operation != "history", help="如 600519.SH")
        if operation == "history":
            parser.add_argument("--current", action="store_true", help="仅显示未被修订的记录")
        if operation not in {"state", "history", "answer", "import-run"}:
            parser.add_argument("--key", required=True, help="稳定幂等键；重试同值复用，异值冲突")
        if operation in {"note", "assessment", "action", "check", "import-evidence"}:
            parser.add_argument(
                "--source-ref", action="append", default=[], help="可重复；必须引用真实可见来源"
            )
        if operation in {"note", "plan", "assessment"}:
            parser.add_argument("--supersedes", help="修订原事件 ID，保留历史")
        if operation == "note":
            group = parser.add_mutually_exclusive_group(required=True)
            group.add_argument("--body", help="笔记正文")
            group.add_argument("--file", type=Path, help="UTF-8 笔记正文文件")
        elif operation == "watch":
            parser.add_argument("--remove", action="store_true", help="取消关注")
            parser.add_argument("--reason", required=True)
        elif operation not in {"state", "history"}:
            parser.add_argument(
                "--file", type=Path, required=True, help="严格类型 JSON；不接受额外身份/检查字段"
            )
        if operation == "answer":
            parser.add_argument("--request-id", required=True)
        if operation == "import-evidence":
            parser.add_argument("--available-on", help="宿主确认的真实公布/可用日期 YYYY-MM-DD")
        parser.set_defaults(func=cmd_investor, investor_operation=operation)
