"""稳健性检验：检验那个唯一为正的格子是真优势还是噪音。

三个测试
--------
1. **分年拆解**：如果收益全靠某一年，就不是稳定优势
2. **随机基准**：同样的日期、同样的持仓期，随机买股能拿多少？
   如果随机买入也有类似收益，信号没有 alpha
3. **尾部依赖**：剔除盈利最多的 5 笔后还剩多少？
   如果去掉几笔就崩，说明赚的是运气不是概率
"""

from __future__ import annotations

import datetime as dt
import random
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qr.backtest import portfolio as pf  # noqa: E402
from qr.data import stock_cache as sc  # noqa: E402

START = dt.date(2024, 11, 1)
CASH = 1_000_000.0
# 唯一为正的配置
BEST_STOP = -0.10
BEST_HOLD = 3


def main() -> int:
    with sc.connect() as con:
        end = sc.latest_trade_date(con)
        days = pf.calendar(con, START, end)
        sig = pf.signals_all_days(con, START, end)
        band = sig.filter(pl.col("dist_ma5_pct").is_between(-0.03, 0.03))
        codes = sorted(band["ts_code"].unique().to_list())
        px = pf.price_panel(con, codes, START, end)

    r = pf.run_portfolio(band, px, days, initial_cash=CASH, max_positions=5,
                         max_hold_days=BEST_HOLD, stop_ma5_buffer=BEST_STOP,
                         score_min=-0.03)
    s = r.summary()
    print("=" * 70)
    print(f"最优格子（止损 {BEST_STOP:+.0%} / 持有 {BEST_HOLD} 日）")
    print("=" * 70)
    print(f"  总收益 {s['total_return_pct']:+.2f}%  回撤 {s['max_drawdown_pct']:.2f}%  "
          f"胜率 {(s['win_rate'] or 0)*100:.1f}%  笔数 {s['trades_closed']}")

    # ── 1. 分年拆解 ──
    print("\n【测试1】分年拆解")
    print(f"  {'年份':>6} {'笔数':>6} {'平均收益':>10} {'胜率':>8} {'累计盈亏':>12}")
    by_year: dict[int, list[pf.Trade]] = {}
    for t in r.closed_trades:
        by_year.setdefault(t.entry_day.year, []).append(t)
    for y in sorted(by_year):
        ts = by_year[y]
        avg = sum(t.ret_pct for t in ts) / len(ts)
        win = sum(1 for t in ts if t.pnl > 0) / len(ts) * 100
        pnl = sum(t.pnl for t in ts)
        print(f"  {y:>6} {len(ts):>6} {avg:>9.2f}% {win:>7.1f}% {pnl:>11,.0f}")

    # ── 2. 随机基准 ──
    print("\n【测试2】随机基准：同日期随机买股，持有同样天数")
    random.seed(42)
    results = []
    for trial in range(20):
        # 构造假信号：每天从全体候选中随机抽，不按 dist_ma5 筛
        fake = band.with_columns(
            pl.Series("dist_ma5_pct", [random.uniform(-0.03, 0.03)
                                       for _ in range(band.height)])
        )
        # 随机打乱顺序，让"最优候选"变成随机候选
        fake = fake.with_columns(
            pl.Series("_rk", [random.random() for _ in range(fake.height)])
        ).sort("_rk").drop("_rk")
        rr = pf.run_portfolio(fake, px, days, initial_cash=CASH, max_positions=5,
                              max_hold_days=BEST_HOLD, stop_ma5_buffer=BEST_STOP,
                              score_min=-0.03)
        results.append(rr.total_return_pct)
    results.sort()
    mean = sum(results) / len(results)
    print(f"  20 次随机试验总收益：中位数 {results[len(results)//2]:+.2f}%  "
          f"均值 {mean:+.2f}%  区间 [{results[0]:+.1f}%, {results[-1]:+.1f}%]")
    print(f"  策略本身: {s['total_return_pct']:+.2f}%")

    # ── 3. 尾部依赖 ──
    print("\n【测试3】剔除最赚钱的 N 笔")
    ct = sorted(r.closed_trades, key=lambda t: -t.pnl)
    total_pnl = sum(t.pnl for t in ct)
    print(f"  全部 {len(ct)} 笔累计盈亏 {total_pnl:>12,.0f}")
    for n in (1, 3, 5, 10, 20):
        rest = sum(t.pnl for t in ct[n:])
        print(f"  剔除前 {n:>2} 笔后 {rest:>12,.0f}  "
              f"（占本金 {rest/CASH*100:+.2f}%）")

    # ── 4. 收益分布 ──
    print("\n【测试4】单笔收益分布")
    rets = sorted(t.ret_pct for t in ct)
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        idx = int(q * (len(rets) - 1))
        print(f"  p{int(q*100):>2}: {rets[idx]:>+7.2f}%")
    print(f"  均值 {sum(rets)/len(rets):+.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
