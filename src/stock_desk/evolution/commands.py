"""CLI subcommands for inspecting and governing post-reflection evolution records."""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Sequence
from contextlib import ExitStack, closing
from pathlib import Path

import duckdb
import polars as pl

from stock_desk.evolution.models import EvolutionGate, EvolutionHypothesis
from stock_desk.evolution.service import EvolutionService
from stock_desk.evolution.store import DEFAULT_EVOLUTION_DB, EvolutionStore
from stock_desk.factors.builtin import DEFAULT_REGISTRY
from stock_desk.factors.expression import ExpressionFactor
from stock_desk.factors.models import FactorContext, FactorSpec, StrategyFactorBinding
from stock_desk.factors.registry import FactorRegistry
from stock_desk.research import stock_cache
from stock_desk.store.sqlite import DEFAULT_DB, StateStore

_KIND_CHOICES = ("factor_screen", "factor_binding_change", "threshold_tuning", "rule_candidate")
_FACTOR_ROLES = frozenset({"hard_gate", "weighted_score", "context_filter", "reference"})
# ``filter`` is the natural CLI spelling; the domain literal is ``context_filter``.
_ROLE_ALIASES = {"filter": "context_filter"}


def _parse_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def _parse_int_csv(value: str, *, option: str) -> tuple[int, ...]:
    items = [part.strip() for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError(f"{option} 需要至少一个整数")
    try:
        return tuple(int(item) for item in items)
    except ValueError:
        raise ValueError(f"{option} 必须是逗号分隔的整数，收到 {value!r}") from None


def _parse_factor_binding(raw: str, summary: str) -> StrategyFactorBinding:
    """Parse ``factor_id[:version[:role]]`` into a validated strategy binding."""
    parts = [part.strip() for part in raw.split(":")]
    if not parts[0]:
        raise ValueError("--factor 需要非空 factor_id")
    if len(parts) > 3:
        raise ValueError(f"非法 --factor 格式：{raw!r}（应为 factor_id[:version[:role]]）")
    factor_id = parts[0]
    version = (
        parts[1]
        if len(parts) > 1 and parts[1]
        else (DEFAULT_REGISTRY.default_version(factor_id) or "1")
    )
    role_raw = parts[2] if len(parts) > 2 and parts[2] else "filter"
    role = _ROLE_ALIASES.get(role_raw, role_raw)
    if role not in _FACTOR_ROLES:
        raise ValueError(
            f"非法 factor role：{role_raw!r}；可选 {sorted(_FACTOR_ROLES | set(_ROLE_ALIASES))}"
        )
    return StrategyFactorBinding(
        factor_id=factor_id,
        factor_version=version,
        role=role,
        interpretation=summary,
    )


def _cmd_list(args) -> int:
    with EvolutionStore(Path(args.evolution_db), read_only=True) as store:
        hyps = store.list_hypotheses(investor=args.investor, request_id=args.request_id)
        if not hyps:
            print("No evolution hypotheses recorded.")
            return 0
        for hyp in hyps:
            exps = store.list_experiments(hypothesis_id=hyp.hypothesis_id)
            advisories = [
                item
                for item in store.list_advisories(request_id=hyp.request_id)
                if item.scope == hyp.scope and item.hypothesis_id == hyp.hypothesis_id
            ]
            hyp_advisories = [item for item in advisories if item.experiment_id is None]
            hyp_attempts = ""
            if advisories:
                stats = (hyp_advisories[-1] if hyp_advisories else advisories[-1]).attempt_stats
                hyp_attempts = f"  attempts={stats.val_passed}/{stats.total_experiments}"
            print(
                f"{hyp.hypothesis_id}  req={hyp.request_id}  "
                f"{hyp.scope.investor}@{hyp.scope.strategy_version}  [{hyp.kind}]  "
                f"{hyp.created_on}  {hyp.summary}{hyp_attempts if not exps else ''}"
            )
            for exp in exps:
                exp_advisories = [
                    item for item in advisories if item.experiment_id == exp.experiment_id
                ]
                exp_attempts = ""
                if exp_advisories:
                    stats = exp_advisories[-1].attempt_stats
                    exp_attempts = f"  attempts={stats.val_passed}/{stats.total_experiments}"
                elif hyp_advisories:
                    stats = hyp_advisories[-1].attempt_stats
                    exp_attempts = f"  attempts={stats.val_passed}/{stats.total_experiments}"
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
                probation = store.get_probation_by_experiment(exp.experiment_id)
                status = (
                    store.latest_probation_status(probation.probation_id) if probation else None
                )
                if probation and status == "observing":
                    completed = len(store.list_probation_observations(probation.probation_id))
                    status = f"{status} {completed}/{probation.target_trading_days}"
                probation_tag = f"  probation={status}" if status else ""
                print(
                    f"  └─ {exp.experiment_id}  oos={exp.oos_start}..{exp.oos_end}  "
                    f"verdict={exp.verdict}{app_tag}{exp_attempts}{probation_tag}"
                )
    return 0


def _cmd_propose(args) -> int:
    bindings = tuple(_parse_factor_binding(raw, args.summary) for raw in (args.factor or ()))
    created_on = args.date or dt.date.today()
    with StateStore(Path(args.state_db), read_only=True) as state_store:
        request = state_store.request(args.request_id)
    with EvolutionStore(Path(args.evolution_db)) as store:
        hypothesis = EvolutionService(store).propose_from_review(
            request,
            created_on=created_on,
            kind=args.kind,
            summary=args.summary,
            rationale=args.rationale,
            candidate_factors=bindings,
            proposed_rule_notes=tuple(args.rule_note or ()),
            target_strategy_version=args.target_strategy_version,
        )
    print(hypothesis.model_dump_json(indent=2))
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


# ── evaluate helpers ──────────────────────────────────────────────────


def _load_dates(
    con: duckdb.DuckDBPyConnection, start: dt.date, end: dt.date
) -> tuple[dt.date, ...]:
    rows = con.execute(
        "SELECT DISTINCT trade_date FROM stock_stk_factor_pro "
        "WHERE trade_date >= ? AND trade_date <= ? ORDER BY trade_date",
        [start, end],
    ).fetchall()
    dates = tuple(row[0] for row in rows)
    if not dates:
        raise ValueError(f"stock_stk_factor_pro 在 {start}..{end} 内没有交易日数据")
    return dates


def _resolve_universe(
    con: duckdb.DuckDBPyConnection,
    args,
    start: dt.date,
    end: dt.date,
) -> tuple[str, ...]:
    if args.universe:
        codes = tuple(
            dict.fromkeys(code.strip() for code in args.universe.split(",") if code.strip())
        )
        if not codes:
            raise ValueError("--universe 不能为空")
        return codes

    rows = con.execute(
        "SELECT DISTINCT ts_code FROM stock_stk_factor_pro "
        "WHERE trade_date >= ? AND trade_date <= ? AND close_qfq IS NOT NULL "
        "ORDER BY ts_code LIMIT ?",
        [start, end, args.max_universe],
    ).fetchall()
    codes = tuple(str(row[0]) for row in rows)
    if not codes:
        raise ValueError(f"stock_stk_factor_pro 在 {start}..{end} 内没有可用 ts_code")
    return codes


def _load_price_panel(
    con: duckdb.DuckDBPyConnection,
    start: dt.date,
    end: dt.date,
    universe: Sequence[str],
) -> pl.DataFrame:
    schema = {"ts_code": pl.Utf8, "trade_date": pl.Date, "close": pl.Float64}
    placeholders = ",".join("?" for _ in universe)
    cursor = con.execute(
        f"""
        SELECT ts_code, trade_date, CAST(close_qfq AS DOUBLE) AS close
        FROM stock_stk_factor_pro
        WHERE trade_date >= ? AND trade_date <= ?
          AND close_qfq IS NOT NULL
          AND ts_code IN ({placeholders})
        ORDER BY trade_date, ts_code
        """,
        [start, end, *universe],
    )
    rows = cursor.fetchall()
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema, orient="row", strict=False)


def _build_gate(args) -> EvolutionGate:
    updates: dict[str, object] = {}
    if args.min_oos_dates is not None:
        updates["min_sample_dates"] = args.min_oos_dates
    if args.min_oos_ic is not None:
        updates["min_abs_oos_ic"] = args.min_oos_ic
    if args.min_oos_icir is not None:
        updates["min_abs_oos_icir"] = args.min_oos_icir
    if args.primary_horizon is not None:
        updates["primary_horizon_days"] = args.primary_horizon
    return EvolutionGate().model_copy(update=updates)


def _expression_registry(
    hypothesis: EvolutionHypothesis, args
) -> tuple[FactorRegistry, tuple[StrategyFactorBinding, ...]]:
    first = hypothesis.candidate_factors[0] if hypothesis.candidate_factors else None
    factor_id = args.expr_factor_id or (first.factor_id if first else "expr_candidate")
    factor_version = (
        first.factor_version if first is not None and first.factor_id == factor_id else "1"
    )
    hypothesis_text = args.expr_hypothesis or hypothesis.summary
    spec = FactorSpec(
        factor_id=factor_id,
        version=factor_version,
        name=f"受控表达式因子 {factor_id}",
        category="price_volume",
        status="candidate",
        as_of_rule="trade_date <= as_of (受控 akquant 表达式)",
        description=f"进化评估期间临时构造的受控表达式因子：{args.expression}",
    )
    factor = ExpressionFactor(spec, args.expression, hypothesis_text)

    # Clone so the ad-hoc candidate never leaks into the process-wide registry.
    registry = DEFAULT_REGISTRY.clone()
    registry.register(factor, replace=True)
    binding = StrategyFactorBinding(
        factor_id=factor_id,
        factor_version=factor_version,
        role=first.role if first is not None else "context_filter",
        interpretation=f"临时表达式因子评估：{args.expression}",
    )
    return registry, (binding,)


def _cmd_evaluate(args) -> int:
    horizons = _parse_int_csv(args.horizons, option="--horizons")
    gate = _build_gate(args)
    with EvolutionStore(Path(args.evolution_db)) as store:
        hypothesis = store.get_hypothesis(args.hypothesis_id)
        if hypothesis is None:
            raise ValueError(f"unknown hypothesis: {args.hypothesis_id}")

        registry = DEFAULT_REGISTRY
        candidate_override: tuple[StrategyFactorBinding, ...] | None = None
        if args.expression:
            registry, candidate_override = _expression_registry(hypothesis, args)
        service = EvolutionService(store, registry=registry)

        with ExitStack() as stack:
            if args.duckdb:
                db_path = Path(args.duckdb)
                if not db_path.exists():
                    raise ValueError(f"DuckDB 文件不存在：{db_path}")
                con = stack.enter_context(closing(duckdb.connect(str(db_path), read_only=True)))
            else:
                con = stack.enter_context(stock_cache.connect())

            dates = _load_dates(con, args.train_start, args.oos_end)
            universe = _resolve_universe(con, args, args.train_start, args.oos_end)
            price_panel = _load_price_panel(con, args.train_start, args.oos_end, universe)
            ctx = FactorContext(con=con)

            experiment = service.evaluate_hypothesis(
                hypothesis.hypothesis_id,
                evaluated_on=args.date or args.oos_end,
                train_start=args.train_start,
                train_end=args.train_end,
                oos_start=args.oos_start,
                oos_end=args.oos_end,
                price_panel=price_panel,
                ctx=ctx,
                dates=dates,
                universe=universe,
                horizons=horizons,
                gate=gate,
                candidate_factors=candidate_override,
            )
    print(experiment.model_dump_json(indent=2))
    return 0


def register_commands(subparsers) -> None:
    evo = subparsers.add_parser("evolution", help="查看与审批反思后策略/因子进化记录")
    evo.add_argument("--evolution-db", default=str(DEFAULT_EVOLUTION_DB))
    sub = evo.add_subparsers(dest="evolution_cmd", required=True)

    ls = sub.add_parser("list", help="列出假设、实验评估与审批状态")
    ls.add_argument("--investor")
    ls.add_argument("--request-id")
    ls.set_defaults(func=_cmd_list)

    propose = sub.add_parser("propose", help="从已回复复盘提案记录进化假设（不激活规则）")
    propose.add_argument("request_id")
    propose.add_argument("--state-db", default=str(DEFAULT_DB))
    propose.add_argument("--kind", choices=_KIND_CHOICES, default="factor_screen")
    propose.add_argument("--summary", required=True, help="一句话说明假设")
    propose.add_argument("--rationale", help="默认使用提案中的 analysis")
    propose.add_argument(
        "--factor",
        action="append",
        default=[],
        help="候选因子，可重复：factor_id[:version[:role]]",
    )
    propose.add_argument("--rule-note", action="append", default=[])
    propose.add_argument("--target-strategy-version")
    propose.add_argument("--date", type=_parse_date)
    propose.set_defaults(func=_cmd_propose)

    evaluate = sub.add_parser(
        "evaluate", help="按 train/OOS 窗口离线前推评估假设（只记录，不激活规则）"
    )
    evaluate.add_argument("hypothesis_id")
    evaluate.add_argument("--train-start", type=_parse_date, required=True)
    evaluate.add_argument("--train-end", type=_parse_date, required=True)
    evaluate.add_argument("--oos-start", type=_parse_date, required=True)
    evaluate.add_argument("--oos-end", type=_parse_date, required=True)
    evaluate.add_argument("--date", type=_parse_date, help="评估日期，默认取 oos_end")
    evaluate.add_argument("--duckdb", help="DuckDB 文件路径；缺省使用 stock-cache 只读连接")
    evaluate.add_argument("--universe", help="逗号分隔的 ts_code 列表；缺省自动选取")
    evaluate.add_argument("--max-universe", type=int, default=300)
    evaluate.add_argument("--horizons", default="1,5,20", help="逗号分隔的收益周期")
    evaluate.add_argument("--expression", help="临时受控 akquant 表达式因子")
    evaluate.add_argument("--expr-factor-id")
    evaluate.add_argument("--expr-hypothesis")
    evaluate.add_argument("--min-oos-dates", type=int)
    evaluate.add_argument("--min-oos-ic", type=float)
    evaluate.add_argument("--min-oos-icir", type=float)
    evaluate.add_argument("--primary-horizon", type=int)
    evaluate.set_defaults(func=_cmd_evaluate)

    decide = sub.add_parser("decide", help="对已评估实验记录独立审阅决定（不自动激活规则）")
    decide.add_argument("experiment_id")
    decide.add_argument("--evolution-db", default=argparse.SUPPRESS)
    decide.add_argument("--action", choices=("approve", "reject", "defer"), required=True)
    decide.add_argument("--reviewer", required=True)
    decide.add_argument("--rationale", required=True)
    decide.add_argument("--new-strategy-version")
    decide.add_argument("--date", type=_parse_date)
    decide.set_defaults(func=_cmd_decide)
