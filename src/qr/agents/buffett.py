"""巴菲特式投资人：重质地、重护城河、要求可验证的财务证据。

核心纪律
--------
* 只认可从数据库能查到的财务/价格证据（db_evidence）。
* "行业龙头""护城河"这类判断属于模型知识，必须标为 kb_claim 并给置信度。
* 拿不到足够证据就下调 conviction，绝不用知识冒充数据。
"""

from __future__ import annotations

from qr.agents.base import InvestorWorker, register
from qr.contracts import Candidate, Decision, EvidenceKind, KbClaim, Stance


@register
class BuffettInvestor(InvestorWorker):
    name = "buffett"
    pool = "momentum"
    display_name = "巴菲特式价值"
    focus = "护城河 / 现金流 / 长期质地"

    #: 缺乏财务证据时的信心上限
    CAP_WITHOUT_FUNDAMENTALS = 35

    def judge(self, candidate: Candidate) -> Decision:
        if self.budget.exhausted:
            return self._degraded(candidate, "LLM 预算耗尽")

        ctx = candidate.context
        ev = ctx.db_evidence
        if not ev:
            # 无数据证据时不硬凑观点
            return Decision(
                agent=self.name,
                ts_code=candidate.security.ts_code,
                trade_date=ctx.trade_date,
                stance=Stance.PASS,
                conviction=0,
                thesis="本日无可用数据证据，按纪律不给出观点。",
                llm_called=False,
                degraded_reason="缺少 db_evidence，拒绝用知识替代数据",
            )

        # 规则层：只做可复现的机械判断，判断理由逐条可追溯
        close = next((e.value for e in ev if e.field == "close_qfq"), None)
        gain = next((e.value for e in ev if e.field == "gain_20d"), None)

        reasons: list[str] = []
        score = 50
        if isinstance(gain, (int, float)):
            if gain > 0.5:
                score -= 25
                reasons.append(f"20日涨幅 {gain:.1%}，短期过热，不符合长期买入的价格要求")
            elif gain > 0.2:
                score -= 10
                reasons.append(f"20日涨幅 {gain:.1%}，估值已被推高")
            else:
                score += 10
                reasons.append(f"20日涨幅 {gain:.1%}，价格波动温和")
        if close is not None:
            reasons.append(f"收盘价 {close}")

        has_fundamentals = any("roe" in e.field.lower() or "cashflow" in e.field.lower()
                               for e in ev)
        if not has_fundamentals:
            score = min(score, self.CAP_WITHOUT_FUNDAMENTALS)
            reasons.append("库内无 ROE/现金流证据，信心按纪律封顶")

        score = max(0, min(100, score))
        stance = Stance.BULLISH if score >= 70 else Stance.NEUTRAL if score >= 40 else Stance.BEARISH

        return Decision(
            agent=self.name,
            ts_code=candidate.security.ts_code,
            trade_date=ctx.trade_date,
            stance=stance,
            conviction=score,
            thesis="；".join(reasons),
            risks=("未做基本面深挖，仅价格维度",) if not has_fundamentals else (),
            db_evidence=ev,
            # 不自动生成 kb_claim：没有数据依据的"规模优势"判断属于编造，
            # 违反"宁可不写，也不写没有数据来源的观点"。需要时由 LLM 层显式产出。
            kb_claims=(),
            llm_called=False,
            degraded_reason=None,
        )
