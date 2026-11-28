"""诊断：把止损线与持有天数做成网格，定位收益损失在哪。

一次取数，多组参数复用，避免重复读库。
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qr.backtest import portfolio as pf  # noqa: E402
from qr.data import stock_cache as sc  # noqa: E402

START = dt.date(2024, 11, 1)
CASH = 1_000_000.0


def main() -> int:
    with sc.connect() as con:
        end = sc.latest_trade_date(con)
        days = pf.calendar(con, START, end)
        sig = pf.signals_all_days(con, START, end)
        band = sig.filter(pl.col("dist_ma5_pct").is_between(-0.03, 0.03))
        codes = sorted(band["ts_code"].unique().to_list())
        print(f"区间 {days[0]} ~ {days[-1]}  {len(days)} 交易日")
        print(f"信号 {len(band)} 条 / {len(codes)} 只")
        px = pf.price_panel(con, codes, START, end)
        print(f"面板 {px.shape[0]:,} 行\n")

    # 网格：止损线 × 最长持有
    print(f"{'止损线':>8} {'持有':>5} {'总收益':>9} {'年化':>8} {'回撤':>8} "
          f"{'胜率':>7} {'笔数':>6} {'止损笔%':>8} {'止损均收':>9} {'到期均收':>9}")
    print("-" * 96)
    rows = []
    for stop in (None, -0.05, -0.07, -0.10, -0.15):
        for hold in (2, 3, 5, 8):
            r = pf.run_portfolio(
                band, px, days, initial_cash=CASH,
                max_positions=5, max_hold_days=hold,
                stop_ma5_buffer=stop if stop is not None else -99.0,
                score_min=-0.03,
            )
            s = r.summary()
            ct = r.closed_trades
            stop_trades = [t for t in ct if t.exit_reason.startswith("跌破")]
            hold_trades = [t for t in ct if t.exit_reason.startswith("持有")]
            sp = len(stop_trades) / len(ct) * 100 if ct else 0
            s_avg = sum(t.ret_pct for t in stop_trades) / len(stop_trades) if stop_trades else 0
            h_avg = sum(t.ret_pct for t in hold_trades) / len(hold_trades) if hold_trades else 0
            label = "不设" if stop is None else f"{stop:+.0%}"
            print(f"{label:>8} {hold:>5} {s['total_return_pct']:>8.1f}% "
                  f"{s['annualized_pct'] or 0:>7.1f}% {s['max_drawdown_pct']:>7.1f}% "
                  f"{(s['win_rate'] or 0)*100:>6.1f}% {s['trades_closed']:>6} "
                  f"{sp:>7.1f}% {s_avg:>8.2f}% {h_avg:>8.2f}%")
            rows.append({"stop": label, "hold": hold, **s,
                         "stop_share": round(sp, 2), "stop_avg": round(s_avg, 2),
                         "hold_avg": round(h_avg, 2)})

    out = Path(__file__).resolve().parents[1] / "data" / "backtests"
    out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_json(out / "grid_diagnosis.json")
    print(f"\n输出: {out/'grid_diagnosis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
