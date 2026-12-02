"""Display skills consume a single typed report; they do not make strategy decisions."""

from __future__ import annotations

from abc import ABC, abstractmethod

from stock_desk.contracts import AnalysisBrief, Decision
from stock_desk.router.models import EvolutionReportSummary, RouterReport


def _provenance(item: AnalysisBrief | Decision) -> list[str]:
    lines = [f"  - LLM：{'已调用' if item.llm_called else '未调用'}"]
    if item.degraded_reason:
        lines.append(f"  - 降级：{item.degraded_reason}")
    for e in item.db_evidence:
        lines.append(
            f"  - 数据：`{e.table}.{e.field}` {e.trade_date} = {e.value}"
            + (f"（{e.note}）" if e.note else "")
        )
    for k in item.kb_claims:
        lines.append(f"  - 知识非数据（{k.confidence}）：{k.claim}；依据：{k.basis}")
    return lines


class DisplaySkill(ABC):
    @abstractmethod
    def render(self, report: RouterReport) -> str:
        """Render a validated aggregate for the reader."""


class JsonDisplaySkill(DisplaySkill):
    def render(self, report: RouterReport) -> str:
        return report.model_dump_json(indent=2)


class MarkdownDisplaySkill(DisplaySkill):
    def render(self, report: RouterReport) -> str:
        source = report.source_run
        lines = [
            f"# 投研汇总 {source.trade_date}",
            "",
            f"- 运行：`{source.run_id}` / 状态：{source.status.value}",
            f"- LLM：{source.budget.used_llm_calls}/{source.budget.max_llm_calls}",
            "",
            "## 投研信息摘要",
            "",
        ]
        if report.preview:
            lines.insert(2, "只读预览：本次状态及新追问未落盘。\n")
        if report.router_summary:
            lines[6:6] = ["## Router 回顾", "", report.router_summary, ""]
        if source.errors:
            lines[6:6] = ["## 运行异常", "", *[f"- {error}" for error in source.errors], ""]
        degraded = sum(bool(x.degraded_reason) for x in (*source.decisions, *source.briefs))
        if degraded:
            lines.insert(3, f"降级结果：{degraded} 条；具体原因见下方对应记录。\n")
        if not source.briefs:
            lines += ["尚无独立研究 worker 的摘要。", ""]
        for b in source.briefs:
            lines += [f"- {b.agent} / {b.ts_code}：{b.summary}"]
            lines += [f"  - {p}" for p in b.key_points]
            lines += _provenance(b)
        labels = {
            "insufficient_data": "样本不足",
            "healthy": "达到复盘阈值",
            "needs_review": "需要复盘",
            "paused": "已暂停",
        }
        for investor in report.investors:
            d, health = investor.definition, investor.status
            lines += [
                f"## {d.display_name}（{d.investor}）",
                "",
                f"- 策略版本：{d.strategy_version} / 模式：{d.mode}",
                f"- 状态：**{labels[health.state]}**；{health.reason}",
                f"- 独立账户：{d.account_id}",
            ]
            if investor.latest_snapshot:
                s = investor.latest_snapshot
                lines += [
                    (
                        f"- 模拟盘 {s.trade_date}：单位净值 {s.unit_nav:.4f}，"
                        f"现金 {s.cash:.2f}，总权益 {s.equity:.2f}；来源 `{s.source_ref}`"
                    )
                ]
            if health.window:
                w = health.window
                lines += [
                    (
                        f"- 收益窗口：{w.start_date} ~ {w.end_date} / "
                        f"{w.intervals} 个估值间隔 / {w.total_return:+.2%}"
                    )
                ]
            if not investor.tools_available:
                lines += ["- 投资人工具：未接入（只读旧版或缺少新表）"]
            else:
                lines += [
                    "- 投资人工具：已接入；关注：" + ("、".join(investor.watchlist) or "暂无")
                ]
                if investor.checker_unavailable:
                    lines += [f"- 策略检查器不可用：{investor.checker_unavailable}"]
                lines += ["", "### 动作意图与独立自查", ""]
                for audit in investor.actions:
                    action = audit.action
                    lines += [
                        f"- 动作 `{action.action_id}` {action.ts_code} / {action.action}：{action.reason}",
                        f"  - 来源：{'；'.join(action.source_refs)}；修订自：{audit.supersedes_action_id or '无'}",
                    ]
                    lines += _check(audit.check)
                for check in investor.research_audits:
                    lines += [f"- 原始研究独立审计 `{check.action_id}`"] + _check(check)
                lines += ["", "### 研究与假设变更", ""]
                for event in investor.research_events:
                    lines += [
                        f"- `{event.event_id}` {event.ts_code} / {event.kind}：{event.body}",
                        f"  - 来源：{'；'.join(event.source_refs) or '无'}；修订自：{event.supersedes_id or '无'}",
                    ]
            lines += ["", "### 每日条件预案", ""]
            if not investor.plans:
                lines += ["尚未提供条件预案。", ""]
            for p in investor.plans:
                lines += [
                    f"- {p.ts_code}：观察条件：{'；'.join(p.observation_conditions)}",
                    f"  - 失效条件：{'；'.join(p.invalidation_conditions)}；运行 `{p.run_id}`",
                ]
            lines += ["", "### 研究判断", ""]
            if not investor.decisions:
                lines += ["本日没有研究判断。", ""]
            for decision in investor.decisions:
                lines += [
                    (
                        f"- **{decision.ts_code}** `{decision.stance.value}` "
                        f"信心 {decision.conviction}：{decision.thesis}"
                    ),
                ]
                lines += _provenance(decision)
                lines += [f"  - 风险：{r}" for r in decision.risks]
            lines += ["", "### 策略优化追问", ""]
            if not investor.requests:
                lines += ["暂无待处理追问。", ""]
            for request in investor.requests:
                lines += [
                    (
                        f"- `{request.request_id}` / "
                        f"{'已回答' if request.proposal else '待投资人回答'} / "
                        f"来源运行 `{request.source_run_id}`"
                    )
                ]
                lines += [f"  - {q}" for q in request.questions]
                if request.proposal:
                    proposal = request.proposal
                    lines += [
                        f"  - 原因：{proposal.analysis}",
                        f"  - 改进候选：{'；'.join(proposal.changes)}",
                        f"  - 验证方案：{proposal.validation_plan}",
                    ]
            lines += [""]
        if evolution := report.evolution_summary:
            lines += _evolution(evolution)
        if source.errors:
            lines += ["## 运行错误", ""] + [f"- {e}" for e in source.errors] + [""]
        lines += ["复盘阈值是可配置的运维条件；收益来源为模拟盘净值记录。"]
        return "\n".join(lines) + "\n"


def _signed_return(value: float | None) -> str:
    return f"{value:+.2%}" if value is not None else "暂无"


def _evolution(summary: EvolutionReportSummary) -> list[str]:
    if not (summary.recent_advisories or summary.probations):
        return []
    lines = ["## 因子进化与考察期进展", ""]
    for advisory in summary.recent_advisories:
        stats = advisory.attempt_stats
        lines.append(
            f"- `{advisory.request_id}` {advisory.investor}@{advisory.strategy_version} "
            f"/ Val 通过 {stats['val_passed']}/{stats['total_experiments']} 次总尝试 "
            f"/ Holdout {advisory.holdout_verdict or '暂无'} "
            f"/ 建议 `{advisory.recommended_action}`：{advisory.summary}"
        )
        lines.append(f"  - 风格适配：{advisory.style_fit_note}")
        for factor in advisory.factor_explanations:
            invalidations = "、".join(factor["invalidation_conditions"])
            lines.append(
                f"  - `{factor['factor_id']}@{factor['factor_version']}` "
                f"{factor['economic_rationale']}。适用环境：{factor['suitable_regime']}。"
                f"失效条件：{invalidations}"
            )
        for metric in advisory.holdout_metrics:
            for horizon in metric["horizons"]:
                lines.append(
                    f"  - Holdout `{metric['factor_id']}@{metric['factor_version']}` "
                    f"{horizon['horizon_days']} 日，样本日期 {horizon['sample_dates']}，"
                    f"RankIC {horizon['out_of_sample_ic']}，ICIR {horizon['icir']}"
                )
    for item in summary.probations:
        lines.append(
            f"- `{item.probation_id}` {item.investor}@{item.strategy_version} "
            f"/ `{item.status}` / {item.progress} 交易日 / "
            f"would_block {item.would_block} / would_highlight {item.would_highlight} / "
            f"已结算累计收益差 {_signed_return(item.settled_return_delta)}"
        )
        if item.status == "observing":
            continue
        lines.append(f"  - 原方案同期模拟盘净值变化：{_signed_return(item.baseline_nav_change)}")
        if item.style_fit_note:
            lines.append(f"  - 风格适配：{item.style_fit_note}")
        for day in item.counterfactual_details:
            lines.append(
                f"  - {day['trade_date']} 候选反事实 / 原方案单位净值 {day['baseline_nav']}"
            )
            for diff in day["counterfactual_diffs"]:
                values = ", ".join(f"{key}={value}" for key, value in diff["factor_values"].items())
                settled = _signed_return(diff["realized_return_delta"])
                lines.append(
                    f"    - {diff['ts_code']} `{diff['baseline_action']}` → "
                    f"`{diff['candidate_effect']}`。{diff['reason']}。"
                    f"因子值 {values or '暂无'}，{diff['horizon_days']} 日收益差 {settled}"
                    + (f"（{diff['settled_on']} 结算）" if diff["settled_on"] else "")
                )
            lines.extend(f"    - {note}" for note in day["notes"])
        if item.decide_command:
            lines.append(f"  - 独立审阅命令：`{item.decide_command}`")
            lines.append("    - 选择一个 `--action`。批准时另填 `--new-strategy-version`。")
    lines.append("")
    return lines


def _check(check) -> list[str]:
    lines = [
        f"  - 检查：**{check.status}** / revision `{check.checker_revision}`",
        f"  - 输入哈希 `{check.input_hash}`；规则哈希 `{check.rules_hash}`",
        "  - 适用规则：" + "、".join(r.rule_id for r in check.results),
        "  - 不适用规则：" + ("、".join(check.not_applicable) or "无"),
    ]
    for result in check.results:
        lines += [f"  - `{result.rule_id}` {result.status}：{result.reason}"]
        if result.evidence_refs:
            lines += [f"    - 证据：{'；'.join(result.evidence_refs)}"]
        if result.remediation:
            lines += [f"    - 补证/修订：{result.remediation}"]
    return lines
