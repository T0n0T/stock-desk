"""反思层：把"我当时怎么想"变成"我错在哪"。

为什么必须有这一层
------------------
记忆只记结论等于流水账。只有当结果回填进来、并能解释"为什么错"，
记忆才变成经验。

归因的核心原则
--------------
**区分「判断错」和「运气差」。**

* 判断错：结论方向与实际走势相反，且当时的证据已经指向另一边
* 运气差：方向对了但幅度/时点不符，或证据本就不充分（低信心不应算错）

一个投资人如果对所有错误都"深刻反省"，反而学不到东西——
会把随机性当成自己的失误，下次在无关的维度上乱调。
因此低信心判断错了**不算错**，那本来就是"我不确定"。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from qr.agents.memory import MemoryEntry, recall, record_lesson
from qr.data import stock_cache as sc

#: 验证窗口：T+N 个交易日后的涨跌
DEFAULT_HORIZON = 5
#: 判定"方向对"的阈值（绝对涨跌幅）
MOVE_THRESHOLD = 0.03


@dataclass(frozen=True)
class Reflection:
    """""单条记忆的复盘结果。"""

    entry: MemoryEntry
    horizon_days: int
    actual_return: float | None  # None = 数据不足
    verdict: str  # correct / wrong / unlucky / insufficient
    lesson: str | None


def _forward_return(con, ts_code: str, from_day: dt.date,
                    horizon: int) -> float | None:
    """从 from_day 之后第 horizon 个交易日看涨跌（用前复权收盘）。"""
    try:
        start = con.execute(
            "SELECT close_qfq FROM stock_stk_factor_pro WHERE ts_code=? AND trade_date=?",
            [ts_code, from_day],
        ).fetchone()
        if not start or not start[0]:
            return None
        # 逐日推进 horizon 个交易日
        cur = from_day
        for _ in range(horizon):
            nxt = con.execute(
                "SELECT trade_date FROM stock_stk_factor_pro WHERE ts_code=? AND trade_date>?"
                " AND vol>0 ORDER BY trade_date LIMIT 1",
                [ts_code, cur],
            ).fetchone()
            if not nxt:
                return None
            cur = nxt[0]
        end = con.execute(
            "SELECT close_qfq FROM stock_stk_factor_pro WHERE ts_code=? AND trade_date=?",
            [ts_code, cur],
        ).fetchone()
        if not end or not end[0]:
            return None
        return float(end[0]) / float(start[0]) - 1
    except Exception:
        return None


def _judge(stance: str, conviction: int, ret: float | None) -> tuple[str, str | None]:
    """给出判定与教训。**低信心判断错不算错**。"""
    if ret is None:
        return "insufficient", None

    bullish = stance == "bullish"
    bearish = stance in ("bearish", "pass")

    if not bullish and not bearish:  # neutral
        # 中性判断：大幅波动说明"看不清"是有代价的
        if abs(ret) > MOVE_THRESHOLD * 2:
            return "wrong", (
                f"给了 neutral 结果 {ret:+.1%}，说明当时的'看不清'其实有信号被忽略"
            )
        return "correct", None

    direction_ok = (bullish and ret > 0) or (bearish and ret < 0)

    if direction_ok:
        if abs(ret) < MOVE_THRESHOLD:
            return "unlucky", None  # 方向对但幅度不足，不算错
        return "correct", None

    # 方向错
    if conviction < 50:
        return "unlucky", (
            f"方向错（{ret:+.1%}）但当时信心仅 {conviction}，属证据不足下的合理不确定，"
            "不算判断失误，不要因此收紧标准"
        )
    return "wrong", (
        f"信心 {conviction} 却方向错（{ret:+.1%}），"
        "需检查是哪条证据被误读，或哪条风险被低估"
    )


def reflect(ts_code: str, investor: str, as_of: dt.date,
            horizon: int = DEFAULT_HORIZON) -> list[Reflection]:
    """回看该投资人在这只票上的历史判断，判定对错并写回教训。"""
    entries = recall(investor, ts_code, before=as_of)
    out: list[Reflection] = []
    with sc.connect() as con:
        for e in entries:
            ret = _forward_return(con, ts_code, e.trade_date, horizon)
            verdict, lesson = _judge(e.stance, e.conviction, ret)
            out.append(Reflection(entry=e, horizon_days=horizon,
                                  actual_return=ret, verdict=verdict, lesson=lesson))
            # 只在有明确结论时回填，insufficient 不污染记忆
            if verdict in ("correct", "wrong", "unlucky") and ret is not None:
                outcome = f"T+{horizon} 实际 {ret:+.2%}（{verdict}）"
                record_lesson(investor, ts_code, e.trade_date, outcome,
                              lesson or "方向与幅度均符合预期")
    return out


def summary(reflections: list[Reflection]) -> dict:
    counts: dict[str, int] = {}
    for r in reflections:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1
    valid = [r for r in reflections if r.verdict in ("correct", "wrong")]
    hit = counts.get("correct", 0)
    total = len(valid)
    return {
        "judged": len(reflections),
        "correct": hit,
        "wrong": counts.get("wrong", 0),
        "unlucky": counts.get("unlucky", 0),
        "insufficient": counts.get("insufficient", 0),
        "hit_rate_excl_luck": round(hit / total, 4) if total else None,
    }
