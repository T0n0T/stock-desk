"""CLI subcommands for inspecting and governing post-reflection evolution records."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from qr.evolution.service import EvolutionService
from qr.evolution.store import DEFAULT_EVOLUTION_DB, EvolutionStore


def _parse_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def _cmd_list(args) -> int:
    with EvolutionStore(Path(args.evolution_db), read_only=True) as store:
        hyps = store.list_hypotheses(investor=args.investor, request_id=args.request_id)
        if not hyps:
            print("No evolution hypotheses recorded.")
            return 0
        for hyp in hyps:
            exps = store.list_experiments(hypothesis_id=hyp.hypothesis_id)
            print(
                f"{hyp.hypothesis_id}  req={hyp.request_id}  "
                f"{hyp.scope.investor}@{hyp.scope.strategy_version}  [{hyp.kind}]  "
                f"{hyp.created_on}  {hyp.summary}"
            )
            for exp in exps:
                approvals = store.list_approvals(experiment_id=exp.experiment_id)
                app_tag = (
                    f" -> {approvals[-1].action}"
                    + (
                        f" (v={approvals[-1].new_strategy_version})"
                        if approvals[-1].new_strategy_version
                        else ""
                    )
                    if approvals
                    else " -> pending_review"
                )
                print(
                    f"  └─ {exp.experiment_id}  oos={exp.oos_start}..{exp.oos_end}  "
                    f"verdict={exp.verdict}{app_tag}"
                )
    return 0


def _cmd_decide(args) -> int:
    with EvolutionStore(Path(args.evolution_db)) as store:
        service = EvolutionService(store)
        decision = service.decide_promotion(
            args.experiment_id,
            decided_on=args.date or dt.date.today(),
            reviewer=args.reviewer,
            action=args.action,
            rationale=args.rationale,
            new_strategy_version=args.new_strategy_version,
        )
    print(decision.model_dump_json(indent=2))
    return 0


def register_commands(subparsers) -> None:
    evo = subparsers.add_parser("evolution", help="查看与审批反思后策略/因子进化记录")
    evo.add_argument("--evolution-db", default=str(DEFAULT_EVOLUTION_DB))
    sub = evo.add_subparsers(dest="evolution_cmd", required=True)

    ls = sub.add_parser("list", help="列出假设、实验评估与审批状态")
    ls.add_argument("--investor")
    ls.add_argument("--request-id")
    ls.set_defaults(func=_cmd_list)

    decide = sub.add_parser("decide", help="对已评估实验记录独立审阅决定（不自动激活规则）")
    decide.add_argument("experiment_id")
    decide.add_argument("--action", choices=("approve", "reject", "defer"), required=True)
    decide.add_argument("--reviewer", required=True)
    decide.add_argument("--rationale", required=True)
    decide.add_argument("--new-strategy-version")
    decide.add_argument("--date", type=_parse_date)
    decide.set_defaults(func=_cmd_decide)
