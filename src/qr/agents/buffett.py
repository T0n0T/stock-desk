"""巴菲特式投资人：规则兜底 + LLM 主判 + 投资记忆。

三层人格
--------
soul   → personas/buffett.soul.md     我是谁、怎么想、怎么说
skill  → personas/buffett.skill.md    分析流程与纪律
memory → data/memory/buffett/*.jsonl  我在这只票上的历史判断

工作方式
--------
1. 有 LLM：把证据 + 记忆喂给模型，要它按契约输出。
2. 无 LLM / 预算耗尽 / 校验失败：退回规则层，**并如实标记 degraded**。
   **绝不在降级时假装分析过。**
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from qr.agents.base import InvestorWorker, register
from qr.agents.memory import MemoryEntry, format_memory
from qr.contracts import Candidate, Decision, Frozen, KbClaim, Stance
from qr.data import fundamentals


class _LlmKbClaim(Frozen):
    claim: str = Field(max_length=200)
    confidence: Literal["high", "medium", "low"]
    basis: str = Field(max_length=200)


class _LlmDecision(Frozen):
    """给模型的输出契约。刻意比 Decision 窄——不让模型碰 agent/日期等字段。"""

    stance: Literal["bullish", "neutral", "bearish", "pass"]
    conviction: int = Field(ge=0, le=100)
    thesis: str = Field(
        min_length=2, max_length=400, description="核心逻辑，必须引用我给的证据数字"
    )
    risks: list[str] = Field(default_factory=list, max_length=4)
    kb_claims: list[_LlmKbClaim] = Field(default_factory=list, max_length=3)


@register
class BuffettInvestor(InvestorWorker):
    name = "buffett"
    pool = "momentum"
    display_name = "巴菲特式价值"
    focus = "护城河 / 现金流 / 长期质地"
    model = "opencode-go/deepseek-v4.1-flash"

    #: 缺乏财务证据时的信心上限（规则层与 LLM 层共用）
    CAP_WITHOUT_FUNDAMENTALS = 35

    # ───────────── 主入口 ─────────────
    def judge(self, candidate: Candidate) -> Decision:
        if self.budget.exhausted:
            return self._degraded(candidate, "LLM 预算耗尽")

        if self.llm is not None:
            try:
                return self._judge_with_llm(candidate)
            except Exception as e:  # noqa: BLE001 - preserve explicit LLM/data-source degradation
                # LLM 任何失败都不许静默吞掉，退规则层并写明原因
                return self._rule_based(candidate, degraded=f"LLM 失败: {str(e)[:160]}")
        return self._rule_based(candidate)

    # ───────────── LLM 路径 ─────────────
    def _judge_with_llm(self, candidate: Candidate) -> Decision:
        ctx = candidate.context
        if not ctx.db_evidence:
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis="本日无可用数据证据，按纪律不给出观点。",
                llm_called=False,
                degraded_reason="缺少 db_evidence",
            )

        mem = self.research_memory(candidate.security.ts_code, ctx.trade_date)
        user = self._build_user_prompt(candidate, mem)
        if self.tools is not None:
            user += "\n\n" + self.tool_context(candidate.security.ts_code)
        out = self.llm.complete_json(
            model=self.model,
            system=self.build_system_prompt(),
            user=user,
            schema=_LlmDecision,
        )

        # 财报缺失时才封顶。现在财报走 TSP API，通常有数据；
        # 若取不到（服务不可达 / 该股无财报），信心必须降下来，不许装作有依据。
        has_fund = bool(
            fundamentals.evidence_for_prompt(candidate.security.ts_code, ctx.trade_date)
        )
        conviction = out.conviction
        if not has_fund:
            conviction = min(conviction, self.CAP_WITHOUT_FUNDAMENTALS)

        d = Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=ctx.trade_date,
            stance=Stance(out.stance),
            conviction=conviction,
            thesis=out.thesis,
            risks=tuple(out.risks),
            db_evidence=ctx.db_evidence,
            kb_claims=tuple(
                KbClaim(claim=k.claim, confidence=k.confidence, basis=k.basis)
                for k in out.kb_claims
            ),
            llm_called=True,
            # degraded_reason 只表达"没做成"，不表达"做了但保守"。
            # 信心封顶是有意为之的纪律，不是降级，用 risks 表达就够了。
            degraded_reason=None,
        )
        if self.tools is None:
            self.remember_decision(d)
        return d

    def _build_user_prompt(self, candidate: Candidate, mem: list[MemoryEntry]) -> str:
        ctx = candidate.context
        sec = candidate.security
        lines = [
            f"# 今日标的：{sec.name}（{sec.ts_code}）",
            f"行业：{sec.industry or '未知'}",
            f"交易日：{ctx.trade_date}",
            f"当日全市场可交易 {ctx.universe_size} 只，本标的从筛选中进入候选池。",
            "",
            "# 数据库证据（这是你唯一可用的数字）",
        ]
        for e in ctx.db_evidence:
            lines.append(
                f"- {e.field} = {e.value}"
                + (f"（{e.note}）" if e.note else "")
                + f"  [来源 {e.table}]"
            )

        # 财报：走 tushare（TSP 只有 income，缺 balance_sheet/cash_flow）。
        # 七条门槛需要 ROE 5年序列、自由现金流、资产负债率、分红、PE分位，
        # 全部来自 fundamentals。
        fund_rows = fundamentals.evidence_for_prompt(sec.ts_code, ctx.trade_date)
        if fund_rows:
            lines += ["", "# 基本面证据（tushare，已按公告日过滤未来）"]
            for name, val, note in fund_rows:
                lines.append(f"- {name} = {val}（{note}）")
            lines += [
                (
                    "- 七条门槛请逐条对照上面字段："
                    "①fund_roe_5y_pass ②fund_fcf_yi "
                    "③护城河（用毛利率/净利率稳定性判断）"
                    "④fund_netprofit_margin_pct ⑤fund_debt_to_assets_pct "
                    "⑥fund_pe_quantile_5y ⑦fund_dividend_years"
                ),
                (
                    "- fund_pe_quantile_5y 为「不适用」时，说明当前亏损，"
                    "**不要据此说便宜或贵**，改用 PB 和现金流判断。"
                ),
                "- 缺的项写「缺」，不要用别的指标替代。",
            ]
        else:
            lines += ["", "# 基本面证据", "- 无（tushare 不可用或该股无数据）"]

        # 舆情：公告/研报/互动易。一手二手已标注，不许混为一谈
        senti = self._sentiment_block(sec.ts_code, ctx.trade_date)
        if senti:
            lines += ["", senti]

        # 宏观政策环境：只放标题命中的，弱命中单独降级标注
        macro = self._macro_block(ctx.trade_date)
        if macro:
            lines += ["", macro]

        if ctx.filter_hits:
            lines += ["", "# 筛选条件"]
            for h in ctx.filter_hits:
                obs = f"观测值 {h.observed}" if h.observed is not None else ""
                lines.append(f"- {'通过' if h.passed else '未通过'}：{h.condition} {obs}")
        m = format_memory(mem)
        if m:
            lines += ["", m]
        lines += ["", "请按你的方法论给出结论，只输出 JSON。"]
        return "\n".join(lines)

    def _macro_block(self, trade_date, keywords: list[str] | None = None) -> str:
        """宏观政策块。

        巴菲特看环境是为了判断"这个生意所处的季节"——利率、货币、
        产业政策是否在支持这条赛道。**但政策不等于业绩**，
        这一点必须在提示词里写死，否则模型会把《实施方案》
        当成订单已经落地。
        """
        try:
            from qr.data import macro
        except ImportError:
            return ""
        try:
            bundle = macro.collect(trade_date, keywords=keywords or [])
        except Exception as e:  # noqa: BLE001 - preserve explicit LLM/data-source degradation
            return f"# 宏观环境\n- 取数失败：{type(e).__name__}"

        rows = macro.evidence_for_prompt(bundle)
        if not rows:
            return ""
        lines = ["# 宏观环境（环境信息，不是个股证据）"]
        labels = {
            "macro_M1同比": "M1 同比(%)",
            "macro_M2同比": "M2 同比(%)",
            "macro_LPR_1Y": "LPR 1年(%)",
            "macro_LPR_5Y": "LPR 5年(%)",
        }
        for name, val, note in rows:
            if name in labels:
                lines.append(f"- {labels[name]}：{val}（{note}）")
            elif name.endswith("_weak"):
                lines.append(f"- [弱] {val}（{note}）")
            else:
                lines.append(f"- {val}（{note}）")
        lines.append(
            "- **纪律**：政策标题命中赛道，不等于这家公司受益。"
            "中间隔着产业链传导、订单落地、业绩体现，任何一环都可能断。"
            "引用政策时必须写明「证据链未验证」，不要写成因果。"
        )
        return "\n".join(lines)

    def _sentiment_block(self, ts_code: str, trade_date) -> str:
        """舆情块。取不到就明说，不许当成"没有消息"。"""
        try:
            from qr.data import sentiment as sent

            ok, _ = sent.available()
            if not ok:
                return "# 舆情\n- 不可用（tushare 未配置或无权限）"
            bundle = sent.collect(ts_code, trade_date, lookback_days=30)
            if not bundle.items and not bundle.failed_sources:
                return "# 舆情\n- 近 30 天无公告/研报/互动易记录"
            body = sent.format_for_prompt(bundle)
            return "# 舆情（务必区分一手披露与二手观点）\n" + body
        except Exception as e:  # noqa: BLE001 - preserve explicit LLM/data-source degradation
            return f"# 舆情\n- 取数失败：{type(e).__name__}"

    # ───────────── 规则兜底 ─────────────
    def _rule_based(self, candidate: Candidate, degraded: str | None = None) -> Decision:
        ctx = candidate.context
        ev = ctx.db_evidence
        if not ev:
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis="本日无可用数据证据，按纪律不给出观点。",
                llm_called=False,
                degraded_reason=degraded or "缺少 db_evidence",
            )

        close = next((e.value for e in ev if e.field == "close_qfq"), None)
        pe_ttm = next((e.value for e in ev if e.field == "pe_ttm"), None)
        pb = next((e.value for e in ev if e.field == "pb"), None)

        reasons: list[str] = []
        score = 50
        # 贵不贵看估值，不看涨幅。用 20 日涨幅判"过热"是动量逻辑，
        # 属于趋势派的口径，放进价值派里会得出方向错误的结论。
        if isinstance(pe_ttm, (int, float)):
            v = float(pe_ttm)
            if v <= 0:
                score -= 15
                reasons.append(f"PE(TTM) {v:.2f} ≤ 0（亏损），无估值锚")
            elif v < 15:
                score += 15
                reasons.append(f"PE(TTM) {v:.1f}，估值偏低")
            elif v < 30:
                score += 5
                reasons.append(f"PE(TTM) {v:.1f}，估值合理")
            elif v < 60:
                score -= 10
                reasons.append(f"PE(TTM) {v:.1f}，估值偏高")
            else:
                score -= 20
                reasons.append(f"PE(TTM) {v:.1f}，估值过高")
        if isinstance(pb, (int, float)):
            reasons.append(f"PB {float(pb):.2f}")
        if close is not None:
            reasons.append(f"收盘价 {close}")

        has_fundamentals = any(
            "roe" in e.field.lower() or "cashflow" in e.field.lower() for e in ev
        )
        if not has_fundamentals:
            score = min(score, self.CAP_WITHOUT_FUNDAMENTALS)
            reasons.append("库内无 ROE/现金流证据，信心按纪律封顶")

        score = max(0, min(100, round(score)))
        stance = (
            Stance.BULLISH if score >= 70 else Stance.NEUTRAL if score >= 40 else Stance.BEARISH
        )

        return Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=ctx.trade_date,
            stance=stance,
            conviction=score,
            thesis="；".join(reasons),
            risks=("未做基本面深挖，仅价格维度",) if not has_fundamentals else (),
            db_evidence=ev,
            # 不自动生成 kb_claim：没有数据依据的判断属于编造
            kb_claims=(),
            llm_called=False,
            degraded_reason=degraded or "未配置 LLM，走规则兜底",
        )
