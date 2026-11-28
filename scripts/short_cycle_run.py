"""短周期组合回测：断板弱转强，统一起始资金。

用法
----
    PYTHONPATH=src .venv/bin/python scripts/short_cycle_run.py
    PYTHONPATH=src .venv/bin/python scripts/short_cycle_run.py --start 2024-11-01 --cash 1000000
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qr.backtest import portfolio as pf  # noqa: E402
from qr.data import stock_cache as sc  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "backtests"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-11-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--cash", type=float, default=1_000_000.0)
    ap.add_argument("--max-positions", type=int, default=5)
    ap.add_argument("--max-hold", type=int, default=5)
    ap.add_argument("--stop-buffer", type=float, default=-0.03,
                    help="收盘低于5日线该比例止损，默认 -3%%")
    ap.add_argument("--band-low", type=float, default=-0.03)
    ap.add_argument("--band-high", type=float, default=0.03,
                    help="贴线区间上界，超此视为追高")
    args = ap.parse_args()

    start = dt.date.fromisoformat(args.start)
    with sc.connect() as con:
        end = dt.date.fromisoformat(args.end) if args.end else sc.latest_trade_date(con)
        days = pf.calendar(con, start, end)
        print(f"区间 {days[0]} ~ {days[-1]}  交易日 {len(days)}")
        print(f"起始资金 {args.cash:,.0f}  最大持仓 {args.max_positions}  "
              f"最长持有 {args.max_hold} 日  止损线 {args.stop_buffer:+.1%}")

        sig = pf.signals_all_days(con, start, end)
        if sig.is_empty():
            print("无信号")
            return 1
        print(f"\n断板候选信号 {len(sig)} 条，覆盖 {sig['obs_day'].n_unique()} 个观察日")

        # 只保留贴线区间：低于下界＝深破位，高于上界＝追高
        band = sig.filter(
            pl.col("dist_ma5_pct").is_between(args.band_low, args.band_high)
        )
        print(f"贴线区间 [{args.band_low:+.1%}, {args.band_high:+.1%}] 内信号 "
              f"{len(band)} 条（日均 {len(band)/len(days):.1f}）")

        codes = sorted(band["ts_code"].unique().to_list())
        print(f"涉及标的 {len(codes)} 只，取价格面板…")
        px = pf.price_panel(con, codes, start, end)
        print(f"价格面板 {px.shape[0]:,} 行")

    r = pf.run_portfolio(
        band, px, days,
        initial_cash=args.cash,
        max_positions=args.max_positions,
        max_hold_days=args.max_hold,
        stop_ma5_buffer=args.stop_buffer,
        score_min=args.band_low,
    )

    s = r.summary()
    print("\n" + "=" * 56)
    print("组合结果")
    print("=" * 56)
    for k, v in s.items():
        print(f"  {k:22s} {v}")

    # 净值曲线
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"duanban_{days[0]}_{days[-1]}"
    curve = [{"date": str(d), "equity": round(v, 2)} for d, v in r.equity]
    (OUT_DIR / f"{tag}_curve.json").write_text(
        json.dumps(curve, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / f"{tag}_summary.json").write_text(
        json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")

    trades = [
        {"code": t.ts_code, "name": t.name, "entry": str(t.entry_day),
         "entry_px": round(t.entry_price, 3), "exit": str(t.exit_day),
         "exit_px": round(t.exit_price, 3) if t.exit_price else None,
         "reason": t.exit_reason, "pnl": round(t.pnl, 2),
         "ret_pct": round(t.ret_pct, 2), "hold": t.hold_days}
        for t in r.trades
    ]
    (OUT_DIR / f"{tag}_trades.json").write_text(
        json.dumps(trades, ensure_ascii=False), encoding="utf-8")

    print(f"\n输出: {OUT_DIR}/{tag}_*.json")

    # 退出原因分布
    if r.closed_trades:
        reasons: dict[str, int] = {}
        for t in r.closed_trades:
            key = t.exit_reason.split("(")[0]
            reasons[key] = reasons.get(key, 0) + 1
        print("\n退出原因:")
        for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
            sub = [t for t in r.closed_trades if t.exit_reason.startswith(k)]
            avg = sum(t.ret_pct for t in sub) / len(sub)
            win = sum(1 for t in sub if t.pnl > 0) / len(sub) * 100
            print(f"  {k:18s} {v:4d} 笔  平均 {avg:+6.2f}%  胜率 {win:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
