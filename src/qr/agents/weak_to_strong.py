"""游资弱转强投资人：规则兜底 + LLM 主判 + 投资记忆。

战法纪律（与用户既定口径一致，不得擅自放宽）
-------------------------------------------
* 时间轴固定：T+0 涨停 → T+1 断板 → T+2 才是观察日。
* **绝不在 T+1 断板日选股。**
* 站在 5 日线附近优先；跌破 5 日线必须硬减分，跌破越深扣分越多。
* T+1 长下影、T+1 低开高走均减分。

硬前置（LLM 也不能绕过）
------------------------
时间轴不成立（T+0 未涨停 / T+1 仍涨停）时**直接 pass，不进 LLM**。
这是战法的门槛，不是可以商量的判断。
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from qr.agents.base import InvestorWorker, register
from qr.agents.memory import MemoryEntry, format_memory
from qr.contracts import Candidate, Decision, Frozen, KbClaim, Stance


class _LlmKbClaim(Frozen):
    claim: str = Field(max_length=200)
    confidence: Literal["high", "medium", "low"]
    basis: str = Field(max_length=200)


class _LlmDecision(Frozen):
    stance: Literal["bullish", "neutral", "bearish", "pass"]
    conviction: int = Field(ge=0, le=100)
    thesis: str = Field(min_length=2, max_length=400)
    risks: list[str] = Field(default_factory=list, max_length=4)
    kb_claims: list[_LlmKbClaim] = Field(default_factory=list, max_length=3)


@register
class WeakToStrongInvestor(InvestorWorker):
    name = "weak_to_strong"
    pool = "broken_limit_up"
    display_name = "游资弱转强"
    focus = "涨停断板 / 5 日线承接 / 弱转强确认"
    model = "opencode-go/deepseek-v4.1-flash"

    # ───────────── 主入口 ─────────────
    def judge(self, candidate: Candidate) -> Decision:
        if self.budget.exhausted:
            return self._degraded(candidate, "LLM 预算耗尽")

        # 情绪周期闸门必须最优先：环境不对，个股形态再好也不看
        cycle_gate = self._cycle_gate(candidate)
        if cycle_gate is not None:
            return cycle_gate

        # 题材主线闸门：养家"只做主线"，无合力不做
        theme_gate = self._theme_gate(candidate)
        if theme_gate is not None:
            return theme_gate

        gate = self._time_axis_gate(candidate)
        if gate is not None:
            return gate

        if self.llm is not None:
            try:
                return self._judge_with_llm(candidate)
            except Exception as e:  # noqa: BLE001 - preserve explicit LLM/data-source degradation
                return self._rule_based(candidate, degraded=f"LLM 失败: {str(e)[:160]}")
        return self._rule_based(candidate)

    def _cycle_gate(self, candidate: Candidate) -> Decision | None:
        """情绪周期硬闸门：退潮期直接 pass，不进 LLM。

        为什么必须在个股之前判
        --------------------
        同一个断板形态，在 422 家涨停的高潮日和 30 家涨停的退潮日，
        结论完全相反。先看个股再看环境，等于用形态给错误的环境找理由。

        数据缺失时不拦（返回 None），但会在 degraded_reason 里标注，
        避免因为取数失败就静默跳过所有标的。
        """
        ctx = candidate.context
        ev = {e.field: e.value for e in ctx.db_evidence}
        phase = ev.get("mkt_phase")
        if phase is None:
            return None  # 无周期数据，交给后续流程（证据里会体现缺失）

        if phase == "ebb":
            n = ev.get("mkt_limit_up_count")
            ma5 = ev.get("mkt_limit_up_ma5")
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis=(
                    f"情绪退潮期，不做。当日涨停 {n} 家、近5日均值 {ma5}，"
                    "亏钱效应扩散，断板后反包的概率被环境压掉。"
                    "形态再好也不在这种环境里接力。"
                ),
                db_evidence=ctx.db_evidence,
                llm_called=False,
                degraded_reason=None,
            )
        return None

    def _theme_gate(self, candidate: Candidate) -> Decision | None:
        """题材主线硬闸门：不在主线直接 pass，不进 LLM。

        为什么做成硬闸门
        -------------
        养家的"只做主线"不是建议，是前提。不在主线的票没有资金合力，
        形态再完美也接不住——这是战法的第一性，不是可调权重。
        早期版本只写在提示词里让模型自己权衡，结果模型会拿"5日线贴线"
        去抵消"不在主线"，等于用个股形态给错误环境找理由。

        三种情形必须区分
        -------------
        * 当天有主线，该股不在主线 → **硬 pass**
        * 当天完全没有主线（涨停稀少，市场无合力）→ **硬 pass**，
          理由不同：不是这只票不行，是市场没给出主线
        * 取不到该股题材标签（数据缺失）→ 不拦，交给后续流程，
          避免因为数据问题误杀

        误杀风险已经通过同义词归并解决（人形机器人/机器人/机器人概念
        合并成一类），否则同一题材不同写法会导致漏判。
        """
        ctx = candidate.context
        ev = {e.field: e.value for e in ctx.db_evidence}
        is_main = ev.get("theme_is_mainline")
        if is_main is None:
            return None  # 无题材数据，不拦

        top5 = ev.get("theme_top5")
        tags = ev.get("theme_tags")
        if is_main is True:
            return None

        if not top5:
            # 当天没有任何题材达到主线门槛 → 市场没给合力
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis=(
                    "当日市场没有形成主线题材（无题材达到涨停家数门槛），"
                    "没有资金合力，断板反包缺乏承接基础。养家的规矩："
                    "没主线就不做。"
                ),
                db_evidence=ctx.db_evidence,
                llm_called=False,
            )

        return Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=ctx.trade_date,
            stance=Stance.PASS,
            conviction=0,
            thesis=(
                f"不在主线，不做。该股题材标签为「{tags or '无有效题材'}」，"
                f"未命中当日主线（{top5}）。养家体系里不在主线就是没有合力，"
                "形态再好也接不住——这一条优先于 5 日线判断。"
            ),
            db_evidence=ctx.db_evidence,
            llm_called=False,
        )

    def _time_axis_gate(self, candidate: Candidate) -> Decision | None:
        """时间轴不成立就直接 pass。返回 None 表示通过。"""
        ctx = candidate.context
        ev = {e.field: e.value for e in ctx.db_evidence}
        lu_t0 = ev.get("limit_up_t0")
        broken_t1 = ev.get("broken_t1")

        if lu_t0 is None or broken_t1 is None:
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis="缺少 T+0 涨停 / T+1 断板证据，按战法纪律不参与（可能不是断板标的）。",
                llm_called=False,
                degraded_reason="无断板序列证据",
            )
        if not broken_t1:
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis="T+1 仍涨停，未断板，不属于弱转强观察对象。",
                llm_called=False,
            )
        return None

    # ───────────── LLM 路径 ─────────────
    def _judge_with_llm(self, candidate: Candidate) -> Decision:
        ctx = candidate.context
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

        d = Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=ctx.trade_date,
            stance=Stance(out.stance),
            conviction=out.conviction,
            thesis=out.thesis,
            risks=tuple(out.risks),
            db_evidence=ctx.db_evidence,
            kb_claims=tuple(
                KbClaim(claim=k.claim, confidence=k.confidence, basis=k.basis)
                for k in out.kb_claims
            ),
            llm_called=True,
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
            f"交易日：{ctx.trade_date}（这是 T+2 观察日）",
            "",
            "# 数据库证据（这是你唯一可用的数字）",
        ]
        for e in ctx.db_evidence:
            lines.append(
                f"- {e.field} = {e.value}"
                + (f"（{e.note}）" if e.note else "")
                + f"  [来源 {e.table}]"
            )
        if ctx.filter_hits:
            lines += ["", "# 筛选条件"]
            for h in ctx.filter_hits:
                lines.append(f"- {'通过' if h.passed else '未通过'}：{h.condition}")
        # 题材主线是养家的硬条件，单独提示，避免模型淹没在证据列表里
        ev_map = {e.field: e.value for e in ctx.db_evidence}
        main_line = ev_map.get("theme_is_mainline")
        if main_line is not None:
            lines += ["", "# 题材主线（养家体系硬条件）"]
            lines.append(f"- 是否属于当日主线：{main_line}")
            if ev_map.get("theme_matched"):
                lines.append(f"- 命中题材：{ev_map['theme_matched']}")
            if ev_map.get("theme_tags"):
                lines.append(f"- 该股题材标签：{ev_map['theme_tags']}")
            if ev_map.get("theme_top5"):
                lines.append(f"- 当日主线排行：{ev_map['theme_top5']}")
            if main_line is True:
                lines.append("- 主线内，可以按形态正常判断。")
            else:
                lines.append(
                    "- **不在主线上。** 养家的规矩：不在主线的票不做——"
                    "没有资金合力，形态再好也接不住。这一条优先于 5 日线。"
                )
        # 宏观政策：用该股题材标签作为检索词，只找跟它相关的政策
        macro_block = self._macro_block(ctx, ev_map)
        if macro_block:
            lines += ["", macro_block]

        m = format_memory(mem)
        if m:
            lines += ["", m]
        lines += ["", "请按你的战法纪律给出结论，只输出 JSON。"]
        return "\n".join(lines)

    def _macro_block(self, ctx, ev_map: dict) -> str:
        """政策环境块。检索词用该股自己的题材标签。

        为什么用题材标签而不是行业
        ------------------------
        政策是跟着题材走的，不是跟着申万行业走的。
        《新一代通信网建设实施方案》对"CPO"是直接催化，
        对"通信设备行业"才是统计口径。

        三件事必须写进提示词：
        1. 政策 ≠ 该公司受益（证据链未验证）
        2. 强命中（标题）与弱命中（正文提及）分开
        3. 取不到要明说，不能当成"没有政策"
        """
        try:
            from qr.data import macro
        except ImportError:
            return ""
        tags = str(ev_map.get("theme_tags") or "")
        kw = [t for t in tags.split("+") if t and t != "无"]
        try:
            bundle = macro.collect(ctx.trade_date, keywords=kw, policy_days=30, news_days=5)
        except Exception as e:  # noqa: BLE001 - preserve explicit LLM/data-source degradation
            return f"# 政策环境\n- 取数失败：{type(e).__name__}（不等于没有政策）"

        rows = macro.evidence_for_prompt(bundle)
        if not rows:
            return ""
        lines = ["# 政策环境（环境层，不是个股证据）"]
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
            "- **纪律**：政策提到该题材，不等于这家公司有订单。"
            "短线里政策是情绪催化，不是业绩。**不能用它提高 conviction**，"
            "只能用来理解今天的题材为什么热。"
        )
        return "\n".join(lines)

    # ───────────── 规则兜底 ─────────────
    def _rule_based(self, candidate: Candidate, degraded: str | None = None) -> Decision:
        ctx = candidate.context
        ev = {e.field: e.value for e in ctx.db_evidence}

        score = 60
        reasons: list[str] = ["T+0 涨停成立", "T+1 断板成立，进入 T+2 观察日"]
        score += 5

        # 距 5 日线：越近越好，跌破硬减分（dist 是小数，如 -0.0985 表示低 9.85%）
        dist = ev.get("dist_ma5_pct")
        if isinstance(dist, (int, float)):
            dist = float(dist)
            if dist < 0:
                depth_pct = abs(dist) * 100  # 转成百分点
                penalty = min(45.0, 10.0 + depth_pct * 3.0)
                score -= penalty
                reasons.append(f"收盘低于 5 日线 {depth_pct:.2f}%，硬减分 -{penalty:.0f}")
            elif dist < 0.03:
                score += 10
                reasons.append(f"贴近 5 日线（+{dist:.2%}），承接良好")
            else:
                score -= 5
                reasons.append(f"偏离 5 日线 {dist:.2%}，追高风险")

        if ev.get("t1_long_lower_shadow"):
            score -= 12
            reasons.append("T+1 长下影，抛压未消")
        if ev.get("t1_gap_up_recover"):
            score -= 8
            reasons.append("T+1 低开高走，形态偏弱")

        score = max(0, min(100, round(score)))
        stance = (
            Stance.BULLISH if score >= 70 else Stance.NEUTRAL if score >= 45 else Stance.BEARISH
        )

        return Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=ctx.trade_date,
            stance=stance,
            conviction=score,
            thesis="；".join(reasons),
            risks=("断板次日承接失败即失效，战法容错低",),
            db_evidence=ctx.db_evidence,
            kb_claims=(
                KbClaim(
                    claim="涨停断板后的次日是游资接力关键窗口",
                    confidence="medium",
                    basis="游资战法通行经验，非本库数据验证",
                ),
            ),
            llm_called=False,
            degraded_reason=degraded or "未配置 LLM，走规则兜底",
        )
