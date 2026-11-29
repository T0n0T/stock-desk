"""Date-bound researcher tools. Facts are captured from host data sources."""

import json
from dataclasses import asdict
from datetime import date
from typing import Literal

from qr.contracts import AnalysisBrief, DbEvidence, FilterHit, KbClaim
from qr.research import fundamentals, macro, pools, sentiment, sentiment_cycle, stock_cache, themes

Pool = Literal["momentum", "broken_limit_up"]


def _fact(day, table, field, value, note=None):
    return DbEvidence(table=table, field=field, value=value, trade_date=day, note=note)


class ResearchData:
    """Host adapter for the read-only cache and publication-filtered feeds."""

    def __init__(self, as_of: date, top_n: int = 10):
        self.as_of, self.top_n = as_of, top_n
        self._environment = None
        self._candidates = {}

    def environment(self):
        if self._environment is not None:
            return self._environment
        with stock_cache.connect() as con:
            cycle = sentiment_cycle.assess(con, self.as_of)
            self._environment = {
                "cycle": asdict(cycle) if cycle else None,
                "mainline": themes.market_mainline(con, self.as_of),
                "limit_up_stats": sentiment_cycle.daily_stats(con, self.as_of),
            }
            return self._environment

    def candidates(self, pool):
        if pool in self._candidates:
            return self._candidates[pool]
        day = self.as_of
        with stock_cache.connect() as con:
            if not stock_cache.data_is_ready(con, day):
                raise ValueError(f"{day} 行情未就绪")
            cycle = sentiment_cycle.assess(con, day)
            tag_day = (
                stock_cache.prev_trade_date(con, day, 2) if pool == "broken_limit_up" else None
            )
            output = {}
            for row in pools.pool_for(pool, con, day, top_n=self.top_n).iter_rows(named=True):
                code = row["ts_code"]
                fields = (
                    ("close", "close_qfq", None),
                    ("gain", "gain_20d", None),
                    ("pe_ttm", "pe_ttm", None),
                    ("pb", "pb", None),
                    ("dv_ttm", "dv_ttm", "股息率（%）"),
                    ("total_mv", "total_mv", "总市值（万元）"),
                    ("turnover_rate", "turnover_rate", "换手率（%）"),
                    ("dist_ma5_pct", "dist_ma5_pct", "距5日线偏离比例（小数）"),
                    ("t1_long_lower_shadow", "t1_long_lower_shadow", None),
                    ("t1_gap_up_recover", "t1_gap_up_recover", None),
                )
                facts = [
                    _fact(day, "stock_stk_factor_pro", field, row[key], note)
                    for key, field, note in fields
                    if row.get(key) is not None
                ]
                flags = [
                    (key, row[key], "T+0/T+1")
                    for key in ("limit_up_t0", "broken_t1")
                    if row.get(key) is not None
                ]
                if tag_day:
                    previous = stock_cache.prev_trade_date(con, day)
                    dates = [tag_day.isoformat(), previous.isoformat(), day.isoformat()]
                    flags.extend(zip(("t0_date", "t1_date", "t2_date"), dates, ("交易日",) * 3))
                    flags.append(("trading_sessions", json.dumps(dates), "已核对缓存交易日历"))
                theme = themes.assess(con, tag_day, code, rank_day=day) if tag_day else None
                facts.extend(
                    _fact(day, "stock_limit_list_ths", field, value, note)
                    for field, value, note in (
                        *flags,
                        *(cycle.as_evidence() if cycle else ()),
                        *(theme.as_evidence() if theme else ()),
                    )
                )
                hit = FilterHit(
                    condition="T+0 涨停且 T+1 断板" if tag_day else "20 日动量超过候选阈值",
                    passed=True,
                    observed=row.get("gain"),
                )
                output[code] = (row.get("name") or code, tuple(facts), (hit,))
            self._candidates[pool] = output
            return output

    def quote(self, code):
        with stock_cache.connect() as con:
            row = con.execute(
                "SELECT close,close_qfq,pe_ttm,pb FROM stock_stk_factor_pro WHERE trade_date=? AND ts_code=?",
                (self.as_of, code),
            ).fetchone()
        return tuple(
            _fact(self.as_of, "stock_stk_factor_pro", field, value)
            for field, value in zip(("close", "close_qfq", "pe_ttm", "pb"), row or ())
            if value is not None
        )

    def financials(self, code):
        try:
            snapshot = fundamentals.fetch(code, self.as_of)
        except fundamentals.Unavailable as exc:
            raise ValueError("基本面数据源不可用") from exc
        day = self.as_of
        facts = [
            _fact(day, "tushare.fundamentals", field, value, note)
            for field, value, note in fundamentals.evidence_for_prompt(code, day, snapshot=snapshot)
        ]
        latest = snapshot.latest or {}
        annual_roe = [
            {
                "year": int(str(row["end_date"])[:4]),
                "value": fundamentals._num(row.get("roe")),
                "available_on": date.fromisoformat(str(row["ann_date"])).isoformat(),
            }
            for row in snapshot.annual[:5]
            if fundamentals._num(row.get("roe")) is not None
        ]
        values = {
            "operating_cash_flow": ("cashflow", snapshot.operating_cash_flow),
            "capital_expenditure": ("cashflow", snapshot.capital_expenditure),
            "fcf_value": ("cashflow", snapshot.fcf),
            "net_margin": ("fina_indicator", fundamentals._num(latest.get("netprofit_margin"))),
            "debt_to_assets": ("fina_indicator", fundamentals._num(latest.get("debt_to_assets"))),
            "current_pe": ("daily_basic", fundamentals._num(snapshot.pe_ttm)),
        }
        if latest.get("end_date"):
            values["net_margin_period"] = (
                "fina_indicator",
                date.fromisoformat(str(latest["end_date"])).isoformat(),
            )
            values["net_margin_basis"] = ("fina_indicator", "财报净利率（%）")
        if annual_roe:
            values["roe_5y"] = ("fina_indicator", json.dumps(annual_roe))
            values["roe_5y_pass_cnt"] = (
                "fina_indicator",
                sum(1 for row in annual_roe[:5] if (row.get("value") or 0) > 15),
            )
        if "dividend" not in snapshot.failed:
            values["dividend_years"] = ("dividend", json.dumps(snapshot.implemented_years))
            values["dividends_implemented"] = ("dividend", "true")
        if (history := fundamentals.pe_history(code, day)) is not None:
            quantile, years = history
            values.update(
                pe_quantile_5y=("daily_basic", quantile),
                pe_history_years=("daily_basic", years),
                pe_basis_consistent=("daily_basic", "true" if years >= 5 else "false"),
            )
        facts.extend(
            _fact(day, f"tushare.{table}", field, value)
            for field, (table, value) in values.items()
            if value is not None
        )
        return tuple(facts)

    def sentiment(self, code):
        bundle = sentiment.collect(code, self.as_of)
        return asdict(bundle), tuple(
            _fact(
                item.day,
                f"tushare.{item.kind}",
                f"sentiment_item_{index}",
                item.title,
                item.source or None,
            )
            for index, item in enumerate(bundle.items)
        )

    def macro(self):
        bundle = macro.collect(self.as_of, include_undated_monthly=False)
        return asdict(bundle)


def research_tools(data: ResearchData, allowed_pools: set[str], save, candidates):
    facts = {}
    cache = {}

    def market_environment() -> dict:
        """Read the bound day's limit-up counts, market cycle and leading themes."""
        if "environment" not in cache:
            cache["environment"] = data.environment()
        return cache["environment"]

    def candidate_pool(pool: Pool) -> dict:
        """Read an enabled candidate pool. Filter hits are screening results, separate from facts."""
        if pool not in allowed_pools:
            raise ValueError("pool unavailable in this run")
        key = ("pool", pool)
        if key not in cache:
            rows = data.candidates(pool)
            candidates[pool] = rows
            cache[key] = {
                code: {"name": name, "db_evidence": evidence, "filter_hits": hits}
                for code, (name, evidence, hits) in rows.items()
            }
        return cache[key]

    def stock_quote(ts_code: str) -> tuple[DbEvidence, ...]:
        """Read and capture the bound day's close and valuation fields for a stock."""
        key = ("quote", ts_code)
        if key not in cache:
            cache[key] = data.quote(ts_code)
            facts.setdefault(ts_code, {}).update(quote=cache[key])
        return cache[key]

    def stock_fundamentals(ts_code: str) -> tuple[DbEvidence, ...]:
        """Read and capture financial facts announced by the bound business date."""
        key = ("fundamentals", ts_code)
        if key not in cache:
            cache[key] = data.financials(ts_code)
            facts.setdefault(ts_code, {}).update(financials=cache[key])
        return cache[key]

    def stock_sentiment(ts_code: str) -> dict:
        """Read dated stock announcements, research and Q&A with fetch failures."""
        key = ("sentiment", ts_code)
        if key not in cache:
            cache[key] = data.sentiment(ts_code)
            facts.setdefault(ts_code, {}).update(sentiment=cache[key][1])
        return cache[key][0]

    def macro_news() -> dict:
        """Read published macro numbers, policies and news through the bound day."""
        if "macro" not in cache:
            cache["macro"] = data.macro()
        return cache["macro"]

    def save_analysis(
        ts_code: str,
        summary: str,
        key_points: list[str] | None = None,
        kb_claims: list[KbClaim] | None = None,
    ) -> dict:
        """Save a candidate brief and route captured evidence to its assigned investors."""
        if allowed_pools - candidates.keys():
            raise ValueError("query all enabled pools before saving analysis")
        matching = {pool: rows[ts_code] for pool, rows in candidates.items() if ts_code in rows}
        if not matching or not summary.strip():
            raise ValueError("analysis requires a screened candidate and a summary")
        pool_facts = [fact for _, evidence, _ in matching.values() for fact in evidence]
        stock_facts = [fact for batch in facts.get(ts_code, {}).values() for fact in batch]
        brief = AnalysisBrief(
            agent="researcher",
            ts_code=ts_code,
            trade_date=data.as_of,
            summary=summary,
            key_points=tuple(key_points or ()),
            db_evidence=tuple(dict.fromkeys((*pool_facts, *stock_facts))),
            kb_claims=tuple(kb_claims or ()),
            llm_called=True,
        )
        return save(brief, matching, tuple(stock_facts))

    return [
        market_environment,
        candidate_pool,
        stock_quote,
        stock_fundamentals,
        stock_sentiment,
        macro_news,
        save_analysis,
    ]
