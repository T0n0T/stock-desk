"""游资弱转强投资人：关注涨停后断板、次日承接。

战法纪律（与用户既定口径一致，不得擅自放宽）
-------------------------------------------
* 时间轴固定：T+0 涨停 → T+1 断板 → T+2 才是观察日。
* **绝不在 T+1 断板日选股**。
* 站在 5 日线附近优先；跌破 5 日线必须硬减分，跌破越深扣分越多。
* T+1 长下影、T+1 低开高走均减分。

数据来源：stock_limit_list_ths（涨停/跌停明细）+ stock_stk_factor_pro（价格量能）。
"""

from __future__ import annotations

from qr.agents.base import InvestorWorker, register
from qr.contracts import Candidate, Decision, KbClaim, Stance


@register
class WeakToStrongInvestor(InvestorWorker):
    name = "weak_to_strong"
    pool = "broken_limit_up"
    display_name = "游资弱转强"
    focus = "涨停断板 / 5 日线承接 / 弱转强确认"

    def judge(self, candidate: Candidate) -> Decision:
        if self.budget.exhausted:
            return self._degraded(candidate, "LLM 预算耗尽")

        ctx = candidate.context
        ev = {e.field: e.value for e in ctx.db_evidence}

        # 关键前置：没有断板信号就直接 pass，绝不臆测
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

        score = 60
        reasons: list[str] = []

        if lu_t0:
            reasons.append("T+0 涨停成立")
        if broken_t1:
            reasons.append("T+1 断板成立，进入 T+2 观察日")
            score += 5
        else:
            # T+1 仍涨停 → 不是断板，本轮不选
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis="T+1 仍涨停，未断板，不属于弱转强观察对象。",
                llm_called=False,
            )

        # 距 5 日线：越近越好，跌破硬减分（dist 是小数，如 -0.0985 表示低 9.85%）
        dist = ev.get("dist_ma5_pct")
        if isinstance(dist, (int, float)):
            dist = float(dist)
            if dist < 0:
                depth_pct = abs(dist) * 100  # 转成百分点
                penalty = min(45.0, 10.0 + depth_pct * 3.0)
                score -= penalty
                reasons.append(
                    f"收盘低于 5 日线 {depth_pct:.2f}%，硬减分 -{penalty:.0f}"
                )
            elif dist < 0.03:
                score += 10
                reasons.append(f"贴近 5 日线（+{dist:.2%}），承接良好")
            else:
                score -= 5
                reasons.append(f"偏离 5 日线 {dist:.2%}，追高风险")

        # T+1 长下影 / 低开高走 减分
        if ev.get("t1_long_lower_shadow"):
            score -= 12
            reasons.append("T+1 长下影，抛压未消")
        if ev.get("t1_gap_up_recover"):
            score -= 8
            reasons.append("T+1 低开高走，形态偏弱")

        score = max(0, min(100, int(round(score))))
        stance = Stance.BULLISH if score >= 70 else Stance.NEUTRAL if score >= 45 else Stance.BEARISH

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
        )
