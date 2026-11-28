"""财报数据层：通过 TSP(扶摇) API 读取，不直接依赖其磁盘文件。

为什么走 API 而不是读 parquet
-----------------------------
tick-stock-panel 是独立项目，有自己的生命周期与 schema。
直接读它的 ``data/financials/*.parquet`` 会让本项目与其内部布局强耦合：
它改目录、换列名、清缓存，这边立刻崩且无感知。
**API 是它对外承诺的契约，文件布局不是。**

对齐 TSP 的缓存策略
-------------------
TSP 的 ``_sync_history_table_for_symbols`` 采用「历史累积同步」：
  * 保留已有各期，只拉最新期
  * 按 (symbol, period_end) 合并，逐列取 announce_date 最新的非空值
  * 其代码注释原话：「若改为 latest_only 全量覆盖，历史各期会在每次同步时
    被冲掉，财务因子将永远只有单期快照，任何回测都是未来函数。」

本层因此也做本地缓存，且**只追加不覆盖**，与 TSP 同一语义。
缓存目的是减少 API 往返并支持离线回测，不是另建一套数据源。

防未来函数（最关键的纪律）
--------------------------
财报有 ``announce_date``（公告日）与 ``period_end``（报告期末）。
回测必须用 ``announce_date <= as_of`` 过滤——用 period_end 会拿到"尚未公布"
的财报，属于典型未来函数。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

TSP_BASE = os.environ.get("QR_TSP_BASE", "http://127.0.0.1:3018")
CACHE_DIR = Path("/home/pi/Documents/agents/quant-research/data/fin_cache")
TIMEOUT = 20

#: TSP 的财报表名
TABLES = ("income", "balance_sheet", "cash_flow", "metrics")


class FinancialError(RuntimeError):
    pass


class Unavailable(FinancialError):
    """TSP 服务不可达或财报权限不足。必须显式失败，不许静默返回空。"""


class EndpointMissing(FinancialError):
    """TSP 的某个财报端点未实现（返回 HTML 而非 JSON）。"""


def _get(path: str, params: dict) -> list[dict]:
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    url = f"{TSP_BASE}{path}?{qs}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        # TSP 在本机，必须绕过代理
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=TIMEOUT) as r:
            raw = r.read()
            ctype = (r.headers.get("content-type") or "").lower()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise Unavailable(f"财报权限不足（HTTP {e.code}），TSP 需 FINANCIAL 套餐") from e
        raise FinancialError(f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'ignore')}") from e
    except Exception as e:
        raise Unavailable(f"TSP 不可达（{TSP_BASE}）: {type(e).__name__}") from e

    # 端点未实现时 TSP 会返回 SPA 的 HTML，content-type 仍是 text/html。
    # 必须显式识别，不能把 HTML 当 JSON 抛成"服务不可达"误导排查。
    if "html" in ctype or raw[:15].lstrip().lower().startswith(b"<!doctype html"):
        raise EndpointMissing(f"{path} 未实现（返回 HTML 页面，非 JSON）")
    try:
        d = json.loads(raw)
    except json.JSONDecodeError as e:
        raise FinancialError(f"{path} 返回非法 JSON") from e
    if isinstance(d, dict) and "data" in d:
        return d["data"] or []
    return d if isinstance(d, list) else []


def available() -> tuple[bool, str]:
    """探测 TSP 财报是否可用。返回 (可用, 说明)。"""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{TSP_BASE}/api/financials/status", timeout=8) as r:
            d = json.load(r)
    except Exception as e:
        return False, f"TSP 不可达: {type(e).__name__}"
    if not d.get("available"):
        return False, "TSP 财报权限不足"
    income = (d.get("tables") or {}).get("income") or {}
    if not income.get("rows"):
        return False, "TSP 财报表为空"
    return True, f"income {income.get('rows')} 行 / {income.get('symbols')} 只"


# ─────────────── 本地缓存（只追加，与 TSP 同语义）───────────────


def _cache_path(ts_code: str) -> Path:
    return CACHE_DIR / f"{ts_code.replace('.', '_')}.json"


def _load_cache(ts_code: str) -> dict[str, list[dict]]:
    p = _cache_path(ts_code)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _merge(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """按 period_end 合并，同期取 announce_date 更新的记录。

    与 TSP ``_merge_report_history`` 同一语义：不覆盖历史期，
    只有同期的更新公告才替换。
    """
    by_period: dict[str, dict] = {r["period_end"]: r for r in existing if r.get("period_end")}
    for r in incoming:
        pe = r.get("period_end")
        if not pe:
            continue
        old = by_period.get(pe)
        if old is None:
            by_period[pe] = r
        else:
            oa = old.get("announce_date") or ""
            na = r.get("announce_date") or ""
            if na >= oa:
                by_period[pe] = r
    return sorted(by_period.values(), key=lambda x: x["period_end"])


def fetch_reports(ts_code: str, *, refresh: bool = True) -> dict[str, list[dict]]:
    """取该股全部财报期（四张表）。带本地缓存，只追加不覆盖。"""
    cache = _load_cache(ts_code)
    if not refresh and cache:
        return cache

    out: dict[str, list[dict]] = dict(cache)
    skipped: list[str] = []
    for table in TABLES:
        try:
            rows = _get(f"/api/financials/{table}", {"symbol": ts_code})
        except Unavailable:
            raise
        except EndpointMissing:
            # TSP 尚未实现该端点：记为跳过，不许伪装成"该股没有这张表"
            skipped.append(table)
            continue
        except FinancialError:
            rows = []
        out[table] = _merge(out.get(table, []), rows)

    if skipped:
        out["_unavailable_tables"] = skipped  # type: ignore[assignment]

    if out:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(ts_code).write_text(
            json.dumps(out, ensure_ascii=False), encoding="utf-8"
        )
    return out


# ─────────────── 按 as_of 取已公告财报 ───────────────


def latest_announced(ts_code: str, as_of: dt.date, *, refresh: bool = True) -> dict | None:
    """取 as_of 当天**已公告**的最新一期（合并四张表）。

    过滤条件恒为 ``announce_date <= as_of``，不是 period_end。
    """
    data = fetch_reports(ts_code, refresh=refresh)
    inc = [r for r in data.get("income", []) if _announced_by(r, as_of)]
    if not inc:
        return None
    row = max(inc, key=lambda r: (r["period_end"], r.get("announce_date") or ""))
    period = row["period_end"]

    merged = dict(row)
    for table in ("balance_sheet", "cash_flow", "metrics"):
        same = next(
            (r for r in data.get(table, []) if r.get("period_end") == period), None
        )
        if same:
            for k, v in same.items():
                if k not in ("symbol", "period_end") and v is not None:
                    merged.setdefault(k, v)
    return merged


def _announced_by(row: dict, as_of: dt.date) -> bool:
    ad = row.get("announce_date")
    if not ad:
        return False  # 公告日未知 → 不敢当作已公布
    try:
        return dt.date.fromisoformat(str(ad)[:10]) <= as_of
    except ValueError:
        return False


def _year_before(pe: dt.date) -> dt.date:
    try:
        return pe.replace(year=pe.year - 1)
    except ValueError:
        return pe.replace(year=pe.year - 1, day=28)


def evidence_for_prompt(ts_code: str, as_of: dt.date, *, refresh: bool = True
                        ) -> list[tuple[str, object, str]]:
    """输出 (字段名, 值, 口径) 三元组，供 agent 组装 db_evidence。

    优先用 TSP 的 metrics 表（ROE 是加权平均净资产口径，比自算权威）；
    metrics 缺该期时退回自算。
    """
    cur = latest_announced(ts_code, as_of, refresh=refresh)
    if not cur:
        return []
    out: list[tuple[str, object, str]] = []

    def add(name: str, val, note: str) -> None:
        if val is not None:
            out.append((name, val, note))

    add("fin_period_end", cur.get("period_end"), "最新已公告财报的报告期末")
    add("fin_announce_date", cur.get("announce_date"), "公告日（回测只取 <= as_of）")

    rev, ni = cur.get("revenue"), cur.get("net_income")
    if rev is not None:
        add("fin_revenue_yi", round(rev / 1e8, 2), "营业收入（亿元，累计）")
    if ni is not None:
        add("fin_net_income_yi", round(ni / 1e8, 2), "净利润（亿元，累计）")

    # ROE：优先 TSP metrics，其次自算
    roe = cur.get("roe")
    if roe is not None:
        add("fin_roe_pct", round(float(roe), 2), "ROE（TSP metrics，加权平均净资产口径）")
    else:
        eq = cur.get("total_equity")
        if eq and eq > 0 and ni is not None:
            months = {3: 4.0, 6: 2.0, 9: 4 / 3, 12: 1.0}.get(
                dt.date.fromisoformat(cur["period_end"]).month, 1.0
            )
            add("fin_roe_pct", round(ni * months / eq * 100, 2), "ROE（自算：净利年化/期末权益）")

    gm = cur.get("gross_margin")
    if gm is not None:
        add("fin_gross_margin_pct", round(float(gm), 2), "毛利率（TSP metrics）")
    else:
        cost = cur.get("operating_cost")
        if rev and cost is not None and rev > 0:
            add("fin_gross_margin_pct", round((rev - cost) / rev * 100, 2), "毛利率（自算）")

    dra = cur.get("debt_to_asset_ratio")
    if dra is not None:
        add("fin_debt_to_asset_pct", round(float(dra), 2), "资产负债率（TSP metrics）")
    else:
        ta, tl = cur.get("total_assets"), cur.get("total_liabilities")
        if ta and tl is not None and ta > 0:
            add("fin_debt_to_asset_pct", round(tl / ta * 100, 2), "资产负债率（自算）")

    ocf, ni2 = cur.get("net_operating_cash_flow"), cur.get("net_income")
    if ocf is not None and ni2 not in (None, 0):
        add("fin_cash_quality", round(ocf / ni2, 3),
            "经营现金流/净利润（季度累计值，跨期不可直接比较）")

    for key, name, note in (
        ("revenue_yoy", "fin_revenue_yoy_pct", "营收同比（TSP metrics）"),
        ("net_income_yoy", "fin_net_income_yoy_pct", "净利同比（TSP metrics）"),
        ("net_profit_cash_content", "fin_net_profit_cash_content", "净利现金含量（TSP metrics）"),
    ):
        v = cur.get(key)
        if v is not None:
            add(name, round(float(v), 3), note)

    return out


def cache_stats() -> dict:
    n = len(list(CACHE_DIR.glob("*.json"))) if CACHE_DIR.exists() else 0
    return {"cached_symbols": n, "dir": str(CACHE_DIR)}
