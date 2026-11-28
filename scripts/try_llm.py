"""最小闭环验证：真实候选股 + 真实 LLM + 记忆 + 人格。

只跑 1 只票，先把质量看清楚，再决定是否全量接入。
"""
import sys
import time

sys.path.insert(0, "src")

from qr.agents.base import get_investor
from qr.backtest.engine import BROKER_PROFILE  # noqa: F401  确保依赖已装
from qr.contracts import Budget
from qr.data import stock_cache as sc
from qr.llm.client import LlmClient
from qr.router.daily import _build_candidate

with sc.connect() as con:
    day = sc.latest_trade_date(con)
    screen = sc.momentum_screen(con, day, lookback=20, min_gain=0.15, top_n=3)
    universe = sc.tradable_universe(con, day)

ctx_base = {"universe_size": universe.height}
rows = [dict(zip(screen.columns, r)) for r in screen.iter_rows()]
print(f"交易日 {day}  候选 {len(rows)} 只\n")

budget = Budget(max_llm_calls=10, max_cost_usd=1.0)
llm = LlmClient(budget=budget)
w = get_investor("buffett", llm=llm, budget=budget)

print("=" * 60)
print("SYSTEM PROMPT（人格三层）")
print("=" * 60)
sp = w.build_system_prompt()
print(sp[:900])
print(f"\n...（共 {len(sp)} 字符）\n")

for row in rows[:1]:
    cand = _build_candidate(row, day, ctx_base, "momentum")
    print("=" * 60)
    print(f"标的 {cand.security.name} {cand.security.ts_code}")
    print("=" * 60)
    t0 = time.time()
    d = w.judge(cand)
    el = time.time() - t0
    print(f"耗时 {el:.1f}s   LLM={d.llm_called}")
    print(f"stance     {d.stance.value}")
    print(f"conviction {d.conviction}")
    print(f"thesis     {d.thesis}")
    print(f"risks      {d.risks}")
    print(f"degraded   {d.degraded_reason}")
    for k in d.kb_claims:
        print(f"kb_claim   [{k.confidence}] {k.claim} —— {k.basis}")
    print()
    print(f"用量: {llm.stats.calls} 次调用, {llm.stats.tokens} tokens, "
          f"{llm.stats.seconds:.1f}s")
