"""Router：把一次每日运行串起来。

分工原则
--------
**代码负责确定性的部分**（用户已确认）：
    读取交易日 → 检查数据 → SQL 全市场粗算 → 组装上下文
    → 派发给各投资人 → 校验输出 → 落盘

**我（LLM/agent）负责判断的部分**：
    今天该重点看什么、哪个结论可疑、报告怎么组织重点。

本模块只做前者。它不做任何"看起来聪明"的推断，所有数字都能追溯到表。
"""

from __future__ import annotations

import datetime as dt
import uuid
from pathlib import Path

from qr.agents.base import all_investors
from qr.contracts import (
    Budget,
    Candidate,
    DbEvidence,
    Decision,
    FilterHit,
    JobKind,
    JobStatus,
    MarketContext,
    RunReport,
    Security,
)
from qr.data import stock_cache as sc
from qr.factors import pools

REPORT_DIR = Path("/home/pi/Documents/agents/quant-research/data/runs")


def _build_candidate(
    row: dict, trade_date: dt.date, ctx_base: dict, pool_name: str = "momentum"
) -> Candidate:
    """把筛选结果的一行装配成 Candidate（含证据包）。

    证据字段按池子类型装配——不同池子的列不同，不能硬套同一套证据。
    """
    sec = Security(
        ts_code=row["ts_code"],
        name=row.get("name") or row["ts_code"],
        industry=row.get("industry"),
    )
    evidence: list[DbEvidence] = []
    hits: list[FilterHit] = []

    if row.get("close") is not None:
        evidence.append(
            DbEvidence(
                table="stock_stk_factor_pro",
                field="close_qfq",
                value=row["close"],
                trade_date=trade_date,
                note="前复权收盘",
            )
        )

    if pool_name == "momentum":
        gain = row.get("gain")
        if gain is not None:
            evidence.append(
                DbEvidence(
                    table="stock_stk_factor_pro",
                    field="gain_20d",
                    value=round(float(gain), 6),
                    trade_date=trade_date,
                    note="20 交易日涨幅，前复权口径",
                )
            )
            hits.append(
                FilterHit(
                    condition="close_qfq / close_qfq_20d_ago - 1 > 阈值",
                    passed=True,
                    observed=round(float(gain), 6),
                )
            )
        # 估值：价值派判断"贵不贵"必须用这些，不能用涨幅
        for fld, note in (
            ("pe_ttm", "市盈率 TTM"),
            ("pb", "市净率"),
            ("dv_ttm", "股息率 TTM（%）"),
            ("total_mv", "总市值（万元）"),
            ("turnover_rate", "换手率（%）"),
        ):
            v = row.get(fld)
            if v is not None:
                evidence.append(
                    DbEvidence(
                        table="stock_stk_factor_pro",
                        field=fld,
                        value=round(float(v), 4),
                        trade_date=trade_date,
                        note=note,
                    )
                )
        score = float(gain or 0.0)

    elif pool_name == "broken_limit_up":
        dist = row.get("dist_ma5_pct")
        if dist is not None:
            evidence.append(
                DbEvidence(
                    table="stock_stk_factor_pro",
                    field="dist_ma5_pct",
                    value=round(float(dist), 6),
                    trade_date=trade_date,
                    note="收盘价相对 5 日均线偏离",
                )
            )
        for fld in ("t1_long_lower_shadow", "t1_gap_up_recover"):
            if row.get(fld) is not None:
                evidence.append(
                    DbEvidence(
                        table="stock_stk_factor_pro",
                        field=fld,
                        value=bool(row[fld]),
                        trade_date=trade_date,
                        note="T+1 形态标记",
                    )
                )
        for fld in ("limit_up_t0", "broken_t1"):
            if row.get(fld) is not None:
                evidence.append(
                    DbEvidence(
                        table="stock_limit_list_ths",
                        field=fld,
                        value=bool(row[fld]),
                        trade_date=trade_date,
                        note="涨停池时间轴标记（T+0 涨停 / T+1 断板）",
                    )
                )
        hits.append(
            FilterHit(condition="T+0 涨停 且 T+1 未涨停（断板）", passed=True, observed=None)
        )
        score = 1.0 - abs(float(dist or 0.0))  # 越贴近 5 日线分越高

        # 题材主线：养家体系"只做主线"的落地。
        # 题材标签来自 T+0 涨停那天的 lu_desc，不是断板日——
        # 断板日不在涨停池，取不到标签。
        if ctx_base.get("themes"):
            info = ctx_base["themes"].get(row["ts_code"])
            if info is not None:
                for f, v, note in info.as_evidence():
                    evidence.append(
                        DbEvidence(
                            table="stock_limit_list_ths",
                            field=f,
                            value=(v if isinstance(v, (int, float)) else str(v)),
                            trade_date=trade_date,
                            note=note,
                        )
                    )
                if info.is_mainline:
                    score += 0.5  # 主线内优先
    else:
        score = 0.0

    # 情绪周期：全员共享的市场环境证据。
    # 断板战法必须先看环境，但价值派也用得上（极端情绪日估值会被扭曲）。
    if ctx_base.get("cycle_evidence"):
        evidence.extend(ctx_base["cycle_evidence"])

    ctx = MarketContext(
        trade_date=trade_date,
        universe_size=ctx_base["universe_size"],
        db_evidence=tuple(evidence),
        filter_hits=tuple(hits),
    )
    return Candidate(security=sec, score=score, context=ctx)


def run_daily_signal(
    as_of: dt.date | None = None,
    *,
    top_n: int = 10,
    min_gain: float = 0.15,
    write: bool = True,
    use_llm: bool = True,
    max_llm_calls: int = 60,
    definitions=None,
    tools_factory=None,
) -> RunReport:
    """跑一次每日信号。

    ``use_llm=False`` 时全部走规则兜底（可复现、零成本，用于回归对比）。
    ``max_llm_calls`` 是硬闸门，超了就降级并如实标记。
    """
    pool_workers = all_investors()
    if definitions is not None:
        configured = {d.investor: d for d in definitions}
        if len(configured) != len(definitions) or set(configured) != {w.name for w in pool_workers}:
            raise ValueError("daily definitions must match registered workers")
        for worker in pool_workers:
            selected = configured[worker.name]
            if (selected.strategy_version, selected.mode) != (
                worker.strategy_version,
                worker.strategy_mode,
            ):
                raise ValueError(
                    f"daily definition does not match {worker.name} worker version/mode"
                )
    run_id = f"daily-{uuid.uuid4().hex[:12]}"
    started = dt.datetime.now().isoformat(timespec="seconds")

    budget = Budget(max_llm_calls=max_llm_calls if use_llm else 0)
    llm = None
    if use_llm:
        from qr.llm.client import LlmClient

        llm = LlmClient(budget=budget, cache_enabled=write)

    with sc.connect() as con:
        trade_date = sc.latest_trade_date(con, as_of)
        live_workers = all_investors(llm=llm, budget=budget, write_memory=write)
        for worker in live_workers:
            if tools_factory is not None:
                worker.bind_tools(tools_factory(worker, trade_date))
                if worker.tools.as_of != trade_date:
                    raise ValueError("tool binding date does not match daily trade date")
                # Historical live runs and previews may read tools, but cannot append events.
                worker.write_memory = write and trade_date == dt.datetime.now(dt.UTC).date()
        if not sc.data_is_ready(con, trade_date):
            raise RuntimeError(f"{trade_date} 行情未就绪，拒绝生成报告（避免用旧数据冒充当日）")
        universe = sc.tradable_universe(con, trade_date)
        ctx_base = {"universe_size": universe.height}

        # 市场情绪周期：一次算好，全员共用
        from qr.factors import sentiment_cycle as cyc

        cycle = cyc.assess(con, trade_date)
        if cycle is not None:
            ctx_base["cycle_evidence"] = [
                DbEvidence(
                    table="stock_limit_list_ths",
                    field=f,
                    value=(v if isinstance(v, (int, float)) else str(v)),
                    trade_date=trade_date,
                    note=note,
                )
                for f, v, note in cycle.as_evidence()
            ]
            ctx_base["cycle_phase"] = cycle.phase
        else:
            ctx_base["cycle_evidence"] = []
            ctx_base["cycle_phase"] = None

        # 题材主线：主线排行用**观察日**（此刻市场的主线），
        # 个股题材标签用 **T+0**（断板日不在涨停池，取不到 lu_desc）。
        from qr.factors import themes as th

        t0_day = sc.prev_trade_date(con, trade_date, 2)
        ctx_base["themes"] = {}
        ctx_base["mainline"] = th.market_mainline(con, trade_date)
        # 每个投资人用自己的池子——选股逻辑不同，池子不能共用一个
        pools_by_agent: dict[str, list[Candidate]] = {}
        for worker in pool_workers:
            try:
                df = pools.pool_for(worker.name, con, trade_date, top_n=top_n, min_gain=min_gain)
            except TypeError:  # 该池不接受 min_gain
                df = pools.pool_for(worker.name, con, trade_date, top_n=top_n)
            # 断板池：为每只候选算题材归属
            # tag_day=T+0（只有涨停那天才有题材标签）
            # rank_day=观察日（养家问的是"此刻"的主线）
            if worker.pool == "broken_limit_up" and not df.is_empty():
                for code in df["ts_code"].to_list():
                    info = th.assess(con, t0_day, code, rank_day=trade_date)
                    if info is not None:
                        ctx_base["themes"][code] = info
            pools_by_agent[worker.name] = [
                _build_candidate(dict(zip(df.columns, r)), trade_date, ctx_base, worker.pool)
                for r in df.iter_rows()
            ]

    decisions: list[Decision] = []
    errors: list[str] = []
    for worker in live_workers:
        for cand in pools_by_agent.get(worker.name, []):
            try:
                decision = worker.judge(cand)
                decisions.append(decision)
                if worker.tools is not None:
                    worker.remember_decision(decision)
            except Exception as e:  # noqa: BLE001 - isolate each worker failure with an explicit report error
                errors.append(f"{worker.name}/{cand.security.ts_code}: {e}")
        # worker 内部可能更新过预算（Budget 是 frozen，需回读 client 上的）
        if llm is not None:
            budget = llm.budget

    report = RunReport(
        run_id=run_id,
        trade_date=trade_date,
        kind=JobKind.DAILY_SIGNAL,
        started_at=started,
        finished_at=dt.datetime.now().isoformat(timespec="seconds"),
        status=JobStatus.DONE if not errors else JobStatus.DEGRADED,
        decisions=tuple(decisions),
        budget=budget,
        errors=tuple(errors),
    )

    if write:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORT_DIR / f"{trade_date}_{report.run_id}.json"
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md = out.with_suffix(".md")
        stats = llm.stats if llm is not None else None
        md.write_text(render_markdown(report, pools_by_agent, stats), encoding="utf-8")

    return report


def render_markdown(
    report: RunReport, pools_by_agent: dict[str, list[Candidate]], stats=None
) -> str:
    """落到本地 Markdown。不含任何交易指令，只陈述观察与依据。"""
    llm_line = f"- LLM 调用: {report.budget.used_llm_calls} / 上限 {report.budget.max_llm_calls}"
    if stats is not None:
        llm_line += (
            f"（实际请求 {stats.calls} 次，缓存命中 {stats.cache_hits} 次，"
            f"{stats.tokens} tokens，{stats.seconds:.1f}s）"
        )
    lines = [
        f"# 每日信号 {report.trade_date}",
        "",
        f"- 运行 ID: `{report.run_id}`",
        f"- 状态: **{report.status.value}**",
        f"- 生成时间: {report.finished_at}",
        llm_line,
        "",
        "## 候选池（SQL 筛出，未经人工判断）",
        "",
    ]
    for agent, cands in pools_by_agent.items():
        lines += [f"### {agent} 池（{len(cands)} 只）", ""]
        if not cands:
            lines += ["_本日无候选。_", ""]
            continue
        lines += ["| 代码 | 名称 | 行业 | 关键观测 |", "|---|---|---|---|"]
        for c in cands:
            ev = {e.field: e.value for e in c.context.db_evidence}
            g = ev.get("gain_20d")
            d5 = ev.get("dist_ma5_pct")
            if isinstance(g, (int, float)):
                obs = f"20日涨幅 {float(g):.2%}"
            elif isinstance(d5, (int, float)):
                obs = f"距5日线 {float(d5):+.2%}"
                if ev.get("t1_long_lower_shadow") is True:
                    obs += " / T+1长下影"
                if ev.get("t1_gap_up_recover") is True:
                    obs += " / T+1低开高走"
            else:
                obs = "-"
            lines.append(
                f"| {c.security.ts_code} | {c.security.name} | "
                f"{c.security.industry or '-'} | {obs} |"
            )
        lines.append("")

    by_agent: dict[str, list[Decision]] = {}
    for d in report.decisions:
        by_agent.setdefault(d.agent, []).append(d)

    lines += ["", "## 各投资人观点", ""]
    for agent, ds in by_agent.items():
        lines += [f"### {agent}", ""]
        for d in ds:
            tag = "（规则兜底，未调用 LLM）" if not d.llm_called else ""
            lines.append(
                f"- **{d.ts_code}** `{d.stance.value}` 信心 {d.conviction}{tag} — {d.thesis}"
            )
            if d.risks:
                lines.append(f"  - 风险：{'；'.join(d.risks)}")
            if d.kb_claims:
                for k in d.kb_claims:
                    lines.append(f"  - 〔知识非数据·{k.confidence}〕{k.claim} —— {k.basis}")
        lines.append("")

    if report.errors:
        lines += ["## 运行错误", ""] + [f"- {e}" for e in report.errors] + [""]

    lines += [
        "---",
        "",
        "> 本报告仅为量化筛选与研究记录，**不构成任何交易建议**。",
        "> 数据来源：stock-cache DuckDB（只读）。标〔知识非数据〕的条目为模型知识，非数据库事实。",
    ]
    return "\n".join(lines)
