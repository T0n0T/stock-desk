"""Date-bound researcher tools. Facts are captured from host data sources."""

import json
import sqlite3
from dataclasses import asdict
from datetime import date
from typing import Literal

from stock_desk.contracts import (
    AnalysisBrief,
    DbEvidence,
    EvidenceSource,
    EvidenceTier,
    FilterHit,
    Frozen,
    KbClaim,
    SourceObservation,
)
from stock_desk.research import (
    documents,
    fundamentals,
    macro,
    microstructure,
    pools,
    sentiment,
    sentiment_cycle,
    stock_cache,
    themes,
    web_search,
)

Pool = Literal["quality_screen", "yangjia_emotion_pool", "zuoshou_rebound_pool"]


class _AnalysisItem(Frozen):
    ts_code: str
    summary: str
    key_points: list[str] | None = None
    kb_claims: list[KbClaim] | None = None


def _fact(
    day,
    table,
    field,
    value,
    note=None,
    *,
    source_refs=(),
    published_at=None,
    source_tier=None,
):
    return DbEvidence(
        table=table,
        field=field,
        value=value,
        trade_date=day,
        note=note,
        source_refs=tuple(source_refs),
        published_at=published_at,
        source_tier=source_tier,
    )


class ResearchData:
    """Host adapter for the read-only cache and publication-filtered feeds."""

    def __init__(
        self,
        as_of: date,
        top_n: int = 10,
        *,
        doc_parser: documents.DocumentParser | None = None,
        search_service: web_search.WebSearchService | None = None,
    ):
        self.as_of, self.top_n = as_of, top_n
        self._environment = None
        self._candidates = {}
        self._doc_parser = doc_parser or documents.DocumentParser()
        self._search_service = search_service or web_search.WebSearchService()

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
            output = {}
            for row in pools.pool_for(pool, con, day, top_n=self.top_n).iter_rows(named=True):
                code = row["ts_code"]
                fields = (
                    ("close", "close_qfq", None),
                    ("open", "open_qfq", None),
                    ("pct_chg", "pct_chg", "当日涨跌幅（%）"),
                    ("amount", "amount", "当日成交额（千元）"),
                    ("pe_ttm", "pe_ttm", None),
                    ("pe_quantile_5y", "pe_quantile_5y", "近5年PE分位（%）"),
                    ("pe_history_years", "pe_history_years", "PE历史覆盖年数"),
                    ("pb", "pb", "市净率"),
                    ("pb_quantile_5y", "pb_quantile_5y", "近5年PB分位（%）"),
                    ("dv_ttm", "dv_ttm", "股息率（%）"),
                    ("total_mv", "total_mv", "总市值（万元）"),
                    ("turnover_rate", "turnover_rate", "换手率（%）"),
                    ("volume_ratio", "volume_ratio", "量比"),
                    ("dist_ma5_pct", "dist_ma5_pct", "距5日线偏离比例（小数）"),
                    ("share_expansion_5y_pct", "share_expansion_5y_pct", "5年总股本膨胀（%）"),
                    ("sector_archetype", "sector_archetype", "产业穿透原型"),
                    ("valuation_channel", "valuation_channel", "命中估值通道"),
                    ("valuation_score", "valuation_score", "多估值锚综合分"),
                    ("quality_screen_status", "quality_screen_status", "去劣筛选状态"),
                    ("quality_screen_passed", "quality_screen_passed", "去劣通过项数"),
                    ("roe_10y_avg", "roe_10y_avg", "10年平均ROE（%）"),
                    ("fcf_5y_sum", "fcf_5y_sum", "5年累计自由现金流（元）"),
                    ("fcf_yield_pct", "fcf_yield_pct", "自由现金流收益率（%）"),
                    ("ni_cagr_pct", "ni_cagr_pct", "3-5年归母净利润复合增速（%）"),
                    ("peg", "peg", "PEG"),
                    ("interest_coverage", "interest_coverage", "利息覆盖倍数"),
                    ("gross_margin_avg", "gross_margin_avg", "长期毛利率均值（%）"),
                    ("ocf_to_ni_5y", "ocf_to_ni_5y", "5年OCF/NI均值"),
                    ("net_margin_avg", "net_margin_avg", "长期净利率均值（%）"),
                    ("theme_is_mainline", "theme_is_mainline", "是否命中主线题材或高人气梯队"),
                    ("theme_matched", "theme_matched", "命中的主线题材/人气标签"),
                    ("board_height", "board_height", "连板高度"),
                    ("recent_lu_count", "recent_lu_count", "近期涨停次数"),
                    ("max_board", "max_board", "窗口最高连板数"),
                    ("limit_tag", "limit_tag", "同花顺涨停梯队标签"),
                    ("leader_role", "leader_role", "养家龙头角色分类"),
                    ("emotion_score", "emotion_score", "情绪人气综合分"),
                    ("break_date", "break_date", "前期分歧断板日（收阴或收跌）"),
                    (
                        "break_day_kind",
                        "break_day_kind",
                        "断板日形态（negative_body收阴/down_close_fake_yang假阳收跌）",
                    ),
                    ("break_open", "break_open", "前期分歧断板日开盘价锚点"),
                    (
                        "rebound_over_break_pct",
                        "rebound_over_break_pct",
                        "收盘反包断板日开盘价幅度（%）",
                    ),
                    ("rebound_confirmed", "rebound_confirmed", "多日弱转强反包确认"),
                    ("rebound_score", "rebound_score", "弱转强反包综合分"),
                )
                facts = [
                    _fact(day, "stock_stk_factor_pro", field, row[key], note)
                    for key, field, note in fields
                    if row.get(key) is not None
                ]
                if cycle is not None:
                    facts.extend(
                        _fact(day, "stock_limit_list_ths", field, value, note)
                        for field, value, note in cycle.as_evidence()
                    )
                if pool == "yangjia_emotion_pool":
                    hit = FilterHit(
                        condition="炒股养家情绪主线龙头池（非退潮期、近5日涨停主线/高辨识度连板、分歧承接或换手龙头）",
                        passed=True,
                        observed=row.get("emotion_score"),
                    )
                elif pool == "zuoshou_rebound_pool":
                    hit = FilterHit(
                        condition="作手新一多日弱转强反包池（高人气连板/涨停主线、收盘反包前期收阴或收跌断板日开盘价、站上5日线）",
                        passed=True,
                        observed=row.get("rebound_score"),
                    )
                else:
                    hit = FilterHit(
                        condition="巴菲特多估值锚+产业穿透去劣筛选（PE/PB/股息/FCF多通道 + 7去劣与金融豁免）",
                        passed=True,
                        observed=row.get("valuation_score"),
                    )
                output[code] = (row.get("name") or code, tuple(facts), (hit,))
            self._candidates[pool] = output
            return output

    def quote(self, code):
        cols = (
            ("open", "open", "当日开盘价（不复权）"),
            ("high", "high", "当日最高价（不复权）"),
            ("low", "low", "当日最低价（不复权）"),
            ("close", "close", "当日收盘价（不复权）"),
            ("open_qfq", "open_qfq", "当日开盘价（前复权）"),
            ("high_qfq", "high_qfq", "当日最高价（前复权）"),
            ("low_qfq", "low_qfq", "当日最低价（前复权）"),
            ("close_qfq", "close_qfq", "当日收盘价（前复权）"),
            ("pre_close", "pre_close", "前收盘价（不复权）"),
            ("pct_chg", "pct_chg", "当日涨跌幅（%）"),
            ("vol", "vol", "成交量（手）"),
            ("amount", "amount", "成交额（千元）"),
            ("turnover_rate", "turnover_rate", "换手率（%）"),
            ("volume_ratio", "volume_ratio", "量比"),
            ("pe_ttm", "pe_ttm", "市盈率TTM"),
            ("pb", "pb", "市净率"),
            ("dv_ttm", "dv_ttm", "股息率（%）"),
            ("total_mv", "total_mv_wan", "总市值（万元）"),
            ("circ_mv", "circ_mv_wan", "流通市值（万元）"),
        )
        select_sql = ",".join(col for col, _, _ in cols)
        with stock_cache.connect() as con:
            row = con.execute(
                f"SELECT {select_sql}, ma_qfq_5 FROM stock_stk_factor_pro WHERE trade_date=? AND ts_code=?",
                (self.as_of, code),
            ).fetchone()
        if not row:
            return ()
        facts = [
            _fact(
                self.as_of,
                "stock_stk_factor_pro",
                field,
                value,
                note,
                source_tier=EvidenceTier.PRIMARY,
            )
            for (_, field, note), value in zip(cols, row[:-1])
            if value is not None
        ]
        close_qfq = row[7]
        ma5 = row[-1]
        if close_qfq is not None and ma5 is not None and float(ma5) > 0:
            facts.append(
                _fact(
                    self.as_of,
                    "stock_stk_factor_pro",
                    "dist_ma5_pct",
                    round(float(close_qfq) / float(ma5) - 1.0, 4),
                    "距5日线偏离比例（小数）",
                    source_tier=EvidenceTier.PRIMARY,
                )
            )
        return tuple(facts)

    def follow_up_evidence(self, pool: str, code: str) -> tuple[DbEvidence, ...]:
        """Compute point-in-time market cycle and pool-side metrics for a non-pool follow-up target."""
        day = self.as_of
        if pool not in ("yangjia_emotion_pool", "zuoshou_rebound_pool"):
            return ()
        with stock_cache.connect() as con:
            if not stock_cache.data_is_ready(con, day):
                return ()
            cycle = sentiment_cycle.assess(con, day)
            metrics = pools.evaluate_follow_up_metrics(con, day, code, pool=pool)
        field_notes = {
            "dist_ma5_pct": "距5日线偏离比例（小数）",
            "pct_chg": "当日涨跌幅（%）",
            "turnover_rate": "换手率（%）",
            "volume_ratio": "量比",
            "theme_is_mainline": "是否命中主线题材或高人气梯队",
            "theme_matched": "命中的主线题材/人气标签",
            "board_height": "连板高度",
            "recent_lu_count": "近期涨停次数",
            "break_date": "前期分歧断板日（收阴或收跌）",
            "break_day_kind": "断板日形态（negative_body收阴/down_close_fake_yang假阳收跌）",
            "break_open": "前期分歧断板日开盘价锚点",
            "rebound_over_break_pct": "收盘反包断板日开盘价幅度（%）",
            "rebound_confirmed": "多日弱转强反包确认",
        }
        facts: list[DbEvidence] = [
            _fact(
                day,
                "stock_stk_factor_pro",
                field,
                value,
                field_notes.get(field),
                source_tier=EvidenceTier.PRIMARY,
            )
            for field, value in metrics.items()
            if value is not None
        ]
        if cycle is not None:
            facts.extend(
                _fact(
                    day,
                    "stock_limit_list_ths",
                    field,
                    value,
                    note,
                    source_tier=EvidenceTier.PRIMARY,
                )
                for field, value, note in cycle.as_evidence()
            )
        return tuple(facts)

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
            "operating_cash_flow": (
                "cashflow",
                snapshot.operating_cash_flow,
                "最新年报经营现金流（元）",
            ),
            "capital_expenditure": (
                "cashflow",
                snapshot.capital_expenditure,
                "最新年报资本开支（元）",
            ),
            "fcf_value": ("cashflow", snapshot.fcf, "最新年报自由现金流（元）"),
            "fcf_annual_latest": (
                "cashflow",
                snapshot.fcf_annual_latest,
                "最新年报自由现金流（元）",
            ),
            "fcf_5y_sum": ("cashflow", snapshot.fcf_5y_sum, "近5年年报累计自由现金流（元）"),
            "fcf_ttm": ("cashflow", snapshot.fcf_ttm, "滚动TTM自由现金流（元）"),
            "fcf_yield_pct": ("cashflow", snapshot.fcf_yield_pct, "最新年报FCF/总市值（%）"),
            "fcf_ttm_yield_pct": (
                "cashflow",
                snapshot.fcf_ttm_yield_pct,
                "滚动TTM_FCF/总市值（%）",
            ),
            "ni_cagr_pct": ("income", snapshot.ni_cagr_pct, "3-5年归母净利润复合增速（%）"),
            "peg": ("daily_basic", snapshot.peg, "PEG"),
            "net_margin": (
                "fina_indicator",
                fundamentals._num(latest.get("netprofit_margin")),
                "最新财报净利率（%）",
            ),
            "debt_to_assets": (
                "fina_indicator",
                fundamentals._num(latest.get("debt_to_assets")),
                "最新财报资产负债率（%）",
            ),
            "current_pe": ("daily_basic", fundamentals._num(snapshot.pe_ttm), "市盈率TTM"),
            "pb": ("daily_basic", fundamentals._num(snapshot.pb), "市净率"),
            "pb_quantile_5y": (
                "daily_basic",
                fundamentals._num(snapshot.pb_quantile_5y),
                "近5年PB分位（%）",
            ),
            "dv_ttm": ("daily_basic", fundamentals._num(snapshot.dv_ttm), "股息率TTM（%）"),
            "total_mv_wan": (
                "daily_basic",
                fundamentals._num(snapshot.total_mv_wan),
                "总市值（万元）",
            ),
        }
        if latest.get("end_date"):
            values["net_margin_period"] = (
                "fina_indicator",
                date.fromisoformat(str(latest["end_date"])).isoformat(),
                None,
            )
            values["net_margin_basis"] = ("fina_indicator", "财报净利率（%）", None)
        if annual_roe:
            values["roe_5y"] = ("fina_indicator", json.dumps(annual_roe), None)
            values["roe_5y_pass_cnt"] = (
                "fina_indicator",
                sum(1 for row in annual_roe[:5] if (row.get("value") or 0) > 15),
                None,
            )
        if "dividend" not in snapshot.failed:
            values["dividend_years"] = ("dividend", json.dumps(snapshot.implemented_years), None)
            values["dividends_implemented"] = ("dividend", "true", None)
        if (history := fundamentals.pe_history(code, day)) is not None:
            quantile, years = history
            values.update(
                pe_quantile_5y=("daily_basic", quantile, "近5年PE分位（%）"),
                pe_history_years=("daily_basic", years, "PE历史覆盖年数"),
                pe_basis_consistent=("daily_basic", "true" if years >= 5 else "false", None),
            )
        facts.extend(
            _fact(day, f"tushare.{table}", field, value, note, source_tier=EvidenceTier.PRIMARY)
            for field, (table, value, note) in values.items()
            if value is not None
        )
        return tuple(facts)

    def sentiment(self, code):
        bundle = sentiment.collect(code, self.as_of)
        tier_map = {1: EvidenceTier.PRIMARY, 2: EvidenceTier.SECONDARY, 3: EvidenceTier.TERTIARY}
        payload = asdict(bundle)
        payload["observations"] = [obs.model_dump(mode="json") for obs in bundle.observations]
        facts = tuple(
            _fact(
                item.day,
                f"tushare.{item.kind}",
                f"sentiment_item_{index}",
                item.title,
                item.source or None,
                source_refs=(item.source,) if item.source else (),
                published_at=item.day,
                source_tier=tier_map.get(item.weight, EvidenceTier.TERTIARY),
            )
            for index, item in enumerate(bundle.items)
        )
        return payload, facts, tuple(bundle.observations)

    def microstructure(self, code, *, lookback_days: int = 5):
        bundle = microstructure.collect(code, self.as_of, lookback_days=lookback_days)
        payload = asdict(bundle)
        payload["observations"] = [obs.model_dump(mode="json") for obs in bundle.observations]
        return payload, bundle.to_evidence(), tuple(bundle.observations)

    def parse_pdf(
        self,
        url: str,
        *,
        ts_code: str | None = None,
        title: str = "",
        published_at: date | None = None,
        tier: EvidenceTier = EvidenceTier.PRIMARY,
    ):
        parsed = self._doc_parser.parse_pdf(
            url,
            as_of=self.as_of,
            title=title,
            published_at=published_at,
            tier=tier,
        )
        obs = (parsed.observation,) if parsed.observation is not None else ()
        sources = (
            (parsed.to_evidence_source(),)
            if parsed.observation and parsed.observation.status == "success_nonempty"
            else ()
        )
        payload = {
            "doc_id": parsed.doc_id,
            "url": parsed.url,
            "title": parsed.title,
            "published_at": parsed.published_at.isoformat() if parsed.published_at else None,
            "page_count": parsed.page_count,
            "total_chars": parsed.total_chars,
            "total_chunks": len(parsed.chunks),
            "summary": parsed.summary,
            "status": parsed.observation.status if parsed.observation else "unknown",
            "error": parsed.error,
        }
        return payload, parsed, parsed.to_evidence(ts_code=ts_code), obs, sources

    def web_search(
        self,
        query: str,
        *,
        ts_code: str | None = None,
        count: int = 8,
        after: date | None = None,
        sites: tuple[str, ...] = (),
        need_content: bool = False,
        provider: web_search.ProviderName = "auto",
    ):
        bundle = self._search_service.search(
            query,
            self.as_of,
            count=count,
            after=after,
            sites=sites,
            need_content=need_content,
            provider=provider,
        )
        payload = {
            "query": bundle.query,
            "effective_query": bundle.effective_query,
            "as_of": bundle.as_of.isoformat(),
            "provider": bundle.provider,
            "raw_count": bundle.raw_count,
            "kept_count": len(bundle.hits),
            "dropped_future_or_undated": bundle.dropped_future_or_undated,
            "status": bundle.observation.status if bundle.observation else "unknown",
            "error": bundle.error,
            "hits": [
                {
                    "title": h.title,
                    "url": h.url,
                    "summary": (h.summary or h.snippet)[:500],
                    "site_name": h.site_name,
                    "published_at": h.published_at.isoformat() if h.published_at else None,
                    "authority": h.authority,
                    "score": h.score,
                }
                for h in bundle.hits
            ],
        }
        obs = (bundle.observation,) if bundle.observation is not None else ()
        sources = tuple(h.to_evidence_source() for h in bundle.hits)
        return payload, bundle.to_evidence(ts_code=ts_code), obs, sources

    def web_fetch(
        self,
        url: str,
        *,
        ts_code: str | None = None,
        published_at: date | None = None,
    ):
        result = self._search_service.fetch(url, self.as_of, published_at=published_at)
        payload = {
            "url": result.url,
            "provider": result.provider,
            "title": result.title,
            "published_at": result.published_at.isoformat() if result.published_at else None,
            "content": result.content[:4000],
            "total_chars": len(result.content),
            "status": result.observation.status if result.observation else "unknown",
            "error": result.error,
        }
        obs = (result.observation,) if result.observation is not None else ()
        sources = (
            (result.to_evidence_source(),)
            if result.observation and result.observation.status == "success_nonempty"
            else ()
        )
        return payload, result.to_evidence(ts_code=ts_code), obs, sources

    def macro(self):
        bundle = macro.collect(self.as_of, include_undated_monthly=False)
        return asdict(bundle)


def research_tools(
    data: ResearchData,
    allowed_pools: set[str],
    save,
    candidates,
    *,
    follow_up: dict[str, dict] | None = None,
):
    facts: dict[str, dict[str, tuple[DbEvidence, ...]]] = {}
    observations: dict[str, list[SourceObservation]] = {}
    sources: dict[str, list[EvidenceSource]] = {}
    parsed_docs: dict[str, documents.ParsedDocument] = {}
    cache = {}
    follow_up_map = dict(follow_up or {})

    def _add_obs(ts_code: str | None, items: tuple[SourceObservation, ...]) -> None:
        if not ts_code or not items:
            return
        observations.setdefault(ts_code, []).extend(items)

    def _add_sources(ts_code: str | None, items: tuple[EvidenceSource, ...]) -> None:
        if not ts_code or not items:
            return
        sources.setdefault(ts_code, []).extend(items)

    def market_environment() -> dict:
        """Read the bound day's limit-up counts, market cycle and leading themes."""
        if "environment" not in cache:
            cache["environment"] = data.environment()
        return cache["environment"]

    def follow_up_targets() -> dict:
        """Read host-assigned follow-up symbols (positions, working orders, watchlist, active plans)."""
        return dict(follow_up_map)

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
        """Read and capture the bound day's OHLCV, turnover, market cap and valuation fields."""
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
        """Read dated stock announcements, research and Q&A with per-source observations."""
        key = ("sentiment", ts_code)
        if key not in cache:
            res = data.sentiment(ts_code)
            if len(res) == 3:
                payload, sent_facts, sent_obs = res
            else:
                payload, sent_facts = res
                sent_obs = ()
            cache[key] = payload
            facts.setdefault(ts_code, {}).update(sentiment=sent_facts)
            _add_obs(ts_code, tuple(sent_obs))
        return cache[key]

    def stock_microstructure(ts_code: str, lookback_days: int = 5) -> dict:
        """Read Tushare limit-up microstructure (fd_amount, open_times) and dragon-tiger/hot-money flows."""
        key = ("microstructure", ts_code, lookback_days)
        if key not in cache:
            payload, micro_facts, micro_obs = data.microstructure(
                ts_code, lookback_days=lookback_days
            )
            cache[key] = payload
            facts.setdefault(ts_code, {}).update(microstructure=micro_facts)
            _add_obs(ts_code, tuple(micro_obs))
        return cache[key]

    def parse_announcement_pdf(
        url: str,
        ts_code: str,
        title: str = "",
        published_at: str | None = None,
        source_tier: Literal["primary", "secondary"] = "primary",
    ) -> dict:
        """Download and parse an announcement or research PDF URL into chunked text with as_of check."""
        pub_date = date.fromisoformat(published_at) if published_at else None
        tier = EvidenceTier.PRIMARY if source_tier == "primary" else EvidenceTier.SECONDARY
        payload, parsed, pdf_facts, pdf_obs, pdf_sources = data.parse_pdf(
            url, ts_code=ts_code, title=title, published_at=pub_date, tier=tier
        )
        parsed_docs[parsed.doc_id] = parsed
        if pdf_facts:
            existing = facts.setdefault(ts_code, {}).get("documents", ())
            facts[ts_code]["documents"] = (*existing, *pdf_facts)
        _add_obs(ts_code, tuple(pdf_obs))
        _add_sources(ts_code, tuple(pdf_sources))
        return payload

    def read_document(doc_id: str, chunk_id: int = 0) -> dict:
        """Read a specific text chunk of a previously parsed PDF document by doc_id."""
        doc = parsed_docs.get(doc_id)
        if doc is None:
            raise ValueError(f"document {doc_id} not parsed in this session")
        return data._doc_parser.read_chunk(doc, chunk_id=chunk_id)

    def web_search_tool(
        query: str,
        ts_code: str | None = None,
        count: int = 6,
        after: str | None = None,
        sites: list[str] | None = None,
        provider: web_search.ProviderName = "auto",
    ) -> dict:
        """Search live web via DeepSeek Search (primary) or Bocha, strictly filtered to published_at <= as_of."""
        after_date = date.fromisoformat(after) if after else None
        payload, search_facts, search_obs, search_sources = data.web_search(
            query,
            ts_code=ts_code,
            count=count,
            after=after_date,
            sites=tuple(sites or ()),
            provider=provider,
        )
        if ts_code:
            if search_facts:
                existing = facts.setdefault(ts_code, {}).get("web_search", ())
                facts[ts_code]["web_search"] = (*existing, *search_facts)
            _add_obs(ts_code, tuple(search_obs))
            _add_sources(ts_code, tuple(search_sources))
        return payload

    web_search_tool.__name__ = "web_search"

    def web_fetch_tool(
        url: str,
        ts_code: str | None = None,
        published_at: str | None = None,
    ) -> dict:
        """Fetch a single web page as Markdown via DeepSeek Fetch API with published_at <= as_of check."""
        pub_date = date.fromisoformat(published_at) if published_at else None
        payload, fetch_facts, fetch_obs, fetch_sources = data.web_fetch(
            url, ts_code=ts_code, published_at=pub_date
        )
        if ts_code:
            if fetch_facts:
                existing = facts.setdefault(ts_code, {}).get("web_fetch", ())
                facts[ts_code]["web_fetch"] = (*existing, *fetch_facts)
            _add_obs(ts_code, tuple(fetch_obs))
            _add_sources(ts_code, tuple(fetch_sources))
        return payload

    web_fetch_tool.__name__ = "web_fetch"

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
        """Save a candidate or follow-up brief and route captured evidence and diagnostics to investors."""
        if allowed_pools - candidates.keys():
            raise ValueError("query all enabled pools before saving analysis")
        matching = {pool: rows[ts_code] for pool, rows in candidates.items() if ts_code in rows}
        is_follow_up = ts_code in follow_up_map
        if (not matching and not is_follow_up) or not summary.strip():
            raise ValueError(
                "analysis requires a screened candidate or follow-up target and a summary"
            )
        pool_facts = [fact for _, evidence, _ in matching.values() for fact in evidence]
        stock_facts = [fact for batch in facts.get(ts_code, {}).values() for fact in batch]
        stock_obs = tuple(dict.fromkeys(observations.get(ts_code, ())))
        stock_sources = tuple(dict.fromkeys(sources.get(ts_code, ())))
        brief = AnalysisBrief(
            agent="researcher",
            ts_code=ts_code,
            trade_date=data.as_of,
            summary=summary,
            key_points=tuple(key_points or ()),
            db_evidence=tuple(dict.fromkeys((*pool_facts, *stock_facts))),
            kb_claims=tuple(kb_claims or ()),
            source_observations=stock_obs,
            evidence_sources=stock_sources,
            llm_called=True,
        )
        return save(brief, matching, tuple(stock_facts))

    def batch_save_analysis(items: list[dict]) -> dict:
        """Save several analysis briefs independently in input order."""
        if not isinstance(items, list):
            raise TypeError("items must be a list")
        results = []
        for index, item in enumerate(items):
            try:
                args = _AnalysisItem.model_validate(item)
                result = save_analysis(args.ts_code, args.summary, args.key_points, args.kb_claims)
            except (TypeError, ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
                results.append({"index": index, "error": str(exc)})
            else:
                results.append({"index": index, "result": result})
        succeeded = sum("result" in result for result in results)
        return {
            "results": results,
            "summary": {"succeeded": succeeded, "failed": len(results) - succeeded},
        }

    tools = [
        market_environment,
        candidate_pool,
        stock_quote,
        stock_fundamentals,
        stock_sentiment,
        stock_microstructure,
        parse_announcement_pdf,
        read_document,
        web_search_tool,
        web_fetch_tool,
        macro_news,
        save_analysis,
        batch_save_analysis,
    ]
    if follow_up_map:
        tools.insert(1, follow_up_targets)
    return tools
