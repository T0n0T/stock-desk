"""验证投资记忆是否真的累积并被注入。

用同一只股票连续 3 个交易日跑，第 2、3 天必须能看到自己以前的判断。
这是「投资人记得自己干过什么」的直接检验。
"""
import sys

sys.path.insert(0, "src")

from qr.agents.base import get_investor
from qr.agents.memory import recall
from qr.contracts import Budget, DbEvidence, MarketContext, Security, Candidate
from qr.data import stock_cache as sc
from qr.llm.client import LlmClient

with sc.connect() as con:
    dates = []
    d = sc.latest_trade_date(con)
    for i in range(3):
        dates.append(d)
        d = sc.prev_trade_date(con, d, 1)
    dates.reverse()  # 时间正序

budget = Budget(max_llm_calls=20, max_cost_usd=2.0)
llm = LlmClient(budget=budget)
w = get_investor("buffett", llm=llm, budget=budget)

TS = "002771.SZ"
print(f"标的 {TS}  交易日序列 {[str(x) for x in dates]}\n")

for i, day in enumerate(dates):
    with sc.connect() as con:
        row = con.execute("""
          with base as (
            select trade_date, close_qfq,
                   lag(close_qfq,20) over (order by trade_date) c20
            from stock_stk_factor_pro where ts_code=? and trade_date<=?
          )
          select close_qfq, close_qfq/c20-1 from base where trade_date=? and c20 is not null
        """, [TS, day, day]).fetchone()
    if not row:
        print(f"  第{i+1}天 {day}: 无数据，跳过")
        continue
    close, gain = row
    cand = Candidate(
        security=Security(ts_code=TS, name="真视通", industry="软件服务"),
        score=float(gain),
        context=MarketContext(
            trade_date=day, universe_size=5031,
            db_evidence=(
                DbEvidence(table="stock_stk_factor_pro", field="close_qfq",
                           value=float(close), trade_date=day, note="前复权收盘"),
                DbEvidence(table="stock_stk_factor_pro", field="gain_20d",
                           value=round(float(gain), 6), trade_date=day,
                           note="20交易日涨幅"),
            ),
        ),
    )
    mem_before = recall(w.name, TS, before=day)
    d = w.judge(cand)
    print(f"第{i+1}天 {day}  注入记忆 {len(mem_before)} 条")
    print(f"  → {d.stance.value} / 信心 {d.conviction}")
    print(f"  → {d.thesis[:150]}")
    print()

print("=" * 60)
final = recall(w.name, TS)
print(f"最终记忆库 {len(final)} 条：")
for e in final:
    print(f"  {e.trade_date} {e.stance:8s} 信心{e.conviction:3d}  {e.thesis[:60]}")
print(f"\n用量: {llm.stats.calls} 次, {llm.stats.tokens} tokens")
