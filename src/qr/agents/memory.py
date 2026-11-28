"""投资人记忆：经历、反思、教训。

这不是「把历史对话塞进 context」——那是聊天机器人的做法。
投资记忆要解决三个具体问题：

1. **别重复犯错**：上次在这只股票上判断错了，这次要看见。
2. **别自我矛盾**：同一只股票三天内从 bullish 翻成 bearish，得说明为什么。
3. **累积认知**：这个行业我踩过哪些坑。

存储设计
--------
按 (investor, ts_code) 存 JSONL，追加写。为什么不分库不分表：
* 单投资人单只股票的记忆量很小（几十条量级）
* 追加写天然幂等，回测可重放
* 读的时候整个文件读进来，不需要索引

检索策略
--------
**不做向量检索。** 候选池只有十几只股票，直接把该股票的历史记忆全读出来
（最多 N 条）就够了。向量检索是给「海量文档找相似」用的，
你这里是「少量结构化结论按 key 精确取」，用向量是杀鸡用牛刀且不可解释。
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

MEMORY_DIR = Path("/home/pi/Documents/agents/quant-research/data/memory")
MAX_RECALL = 8  # 单次注入 context 的最大记忆条数


@dataclass(frozen=True)
class MemoryEntry:
    """一条投资记忆。刻意做得小——记忆不是日志，是结论。"""

    investor: str
    ts_code: str
    trade_date: dt.date
    stance: str
    conviction: int
    thesis: str
    #: 后续验证结果，如 "T+2 实际 -3.2%"，未验证为 None
    outcome: str | None = None
    #: 事后反思，只在结果出来后由反思层填
    lesson: str | None = None

    def to_json(self) -> dict:
        return {
            "investor": self.investor,
            "ts_code": self.ts_code,
            "trade_date": self.trade_date.isoformat(),
            "stance": self.stance,
            "conviction": self.conviction,
            "thesis": self.thesis,
            "outcome": self.outcome,
            "lesson": self.lesson,
        }

    @classmethod
    def from_json(cls, d: dict) -> MemoryEntry:
        return cls(
            investor=d["investor"],
            ts_code=d["ts_code"],
            trade_date=dt.date.fromisoformat(d["trade_date"]),
            stance=d["stance"],
            conviction=int(d["conviction"]),
            thesis=d["thesis"],
            outcome=d.get("outcome"),
            lesson=d.get("lesson"),
        )


def _path(investor: str, ts_code: str) -> Path:
    return MEMORY_DIR / investor / f"{ts_code.replace('.', '_')}.jsonl"


def remember(entry: MemoryEntry) -> bool:
    """追加一条记忆。**同一天同一结论不重复写**，返回是否写入。

    为什么要去重：同一天多次运行（重跑、重试、多进程）会写入重复条目，
    导致 recall 返回一堆一样的东西，复盘时也会重复计数，
    "命中率"这类统计会被悄悄放大。
    """
    p = _path(entry.investor, entry.ts_code)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                old = MemoryEntry.from_json(json.loads(line))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
            if (old.trade_date == entry.trade_date
                    and old.stance == entry.stance
                    and old.thesis == entry.thesis):
                return False
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry.to_json(), ensure_ascii=False) + "\n")
    return True


def recall(investor: str, ts_code: str, *, before: dt.date | None = None,
           limit: int = MAX_RECALL) -> list[MemoryEntry]:
    """取该投资人在这只股票上的历史判断。

    ``before`` 用于回测防未来函数：**只返回早于该日的记忆**，
    否则回测会用"未来的反思"指导"过去的决策"。
    """
    p = _path(investor, ts_code)
    if not p.exists():
        return []
    out: list[MemoryEntry] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = MemoryEntry.from_json(json.loads(line))
        except (json.JSONDecodeError, KeyError, ValueError):
            continue
        if before is not None and e.trade_date >= before:
            continue
        out.append(e)
    out.sort(key=lambda e: e.trade_date)
    return out[-limit:]


def format_memory(entries: list[MemoryEntry]) -> str:
    """把记忆格式化成提示词片段。空记忆返回空串，不制造噪音。"""
    if not entries:
        return ""
    lines = ["# 我在这只票上的历史判断（按时间顺序）", ""]
    for e in entries:
        line = f"- {e.trade_date} 我给了 `{e.stance}`（信心 {e.conviction}）：{e.thesis}"
        if e.outcome:
            line += f"\n    实际结果：{e.outcome}"
        if e.lesson:
            line += f"\n    我学到的：{e.lesson}"
        lines.append(line)
    lines += ["", "**如果今天的看法和过去明显不同，请在 thesis 里说明为什么变了。**"]
    return "\n".join(lines)


def record_lesson(investor: str, ts_code: str, trade_date: dt.date,
                  outcome: str, lesson: str) -> None:
    """结果出来后补写反思（回填，不改历史条目）。"""
    p = _path(investor, ts_code)
    if not p.exists():
        return
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    changed = False
    for r in rows:
        if r.get("trade_date") == trade_date.isoformat() and r["investor"] == investor:
            r["outcome"] = outcome
            r["lesson"] = lesson
            changed = True
    if changed:
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
