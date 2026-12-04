"""盘前隔夜上下文收集：Yahoo Finance 外盘指数（支持本地代理）+ 财联社 cls.cn 隔夜电报。

设计边界
--------
1. **严格盘前防未来函数**：
   - 美股/外盘行情仅取 ``trade_date < as_of``（即 A 股 ``as_of`` 开盘前已经收盘的最近一个美股交易日），
     且若通过代理抓取历史日，使用 Yahoo Chart API ``period1/period2`` 截止到 ``as_of`` 当日 09:00 Asia/Shanghai
     之前，避免混入 ``as_of`` 当日晚间美股行情。
   - 财联社（``cls.cn``）隔夜电报通过 ``WebSearchService(sites=("cls.cn",))`` 检索，仅保留
     ``as_of - 1 day <= published_at <= as_of`` 的可核验日期条目；对于无法精确到小时的网页日期，
     标注 ``EvidenceTier.TERTIARY`` 并在盘前提示中声明仅作参考。
2. **代理配置灵活且无硬编码故障**：
   - 按优先级读取 ``proxy`` 参数 → 环境变量 ``STOCK_DESK_HTTP_PROXY`` → ``HTTPS_PROXY`` → ``HTTP_PROXY`` →
     可选默认代理 ``http://192.168.2.8:7890``（当 ``STOCK_DESK_DISABLE_DEFAULT_PROXY=1`` 或显式传 ``proxy=""`` 时直连）。
   - 网络失败时不抛未捕获异常阻塞整个盘前流程，而是通过 ``SourceObservation`` 显式记录 ``fetch_failed`` 与错误原因。
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from stock_desk.contracts import DbEvidence, EvidenceTier, SourceObservation
from stock_desk.research.web_search import ProviderName, SearchHit, WebSearchService

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
DEFAULT_YAHOO_PROXY = "http://192.168.2.8:7890"
DEFAULT_TIMEOUT_SEC = 15.0

# These two symbols were deferred for the 2026-12-04 run and become active on
# the following Monday. Keeping the date explicit also makes historical replay
# deterministic and prevents pre-activation requests.
ASIAN_INDEXES_ENABLED_FROM = dt.date(2026, 12, 7)
DEFERRED_ASIAN_INDICES: frozenset[str] = frozenset({"XIN9.FGI", "FXI"})

# 默认追踪的隔夜核心外盘标的（Yahoo Finance ticker -> 中文名）
DEFAULT_GLOBAL_INDICES: tuple[tuple[str, str], ...] = (
    ("^IXIC", "纳斯达克综合"),
    ("^GSPC", "标普500"),
    ("^DJI", "道琼斯工业"),
    ("^HSI", "恒生指数"),
    ("KWEB", "中概互联网ETF(KWEB)"),
    ("CNY=X", "美元/离岸在岸人民币"),
    ("GC=F", "COMEX黄金期货"),
    ("CL=F", "WTI原油期货"),
    ("XIN9.FGI", "富时中国A50指数"),
    ("FXI", "中国大盘股ETF(FXI)"),
)


@dataclass(frozen=True)
class GlobalIndexQuote:
    symbol: str
    name: str
    trade_date: dt.date
    close: float
    prev_close: float | None = None
    pct_chg: float | None = None
    high: float | None = None
    low: float | None = None


@dataclass
class OvernightBrief:
    as_of: dt.date
    global_indices: tuple[GlobalIndexQuote, ...] = ()
    cls_news: tuple[SearchHit, ...] = ()
    observations: tuple[SourceObservation, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "as_of": self.as_of.isoformat(),
            "global_indices": [
                {
                    "symbol": item.symbol,
                    "name": item.name,
                    "trade_date": item.trade_date.isoformat(),
                    "close": round(item.close, 4),
                    "prev_close": round(item.prev_close, 4)
                    if item.prev_close is not None
                    else None,
                    "pct_chg": round(item.pct_chg, 2) if item.pct_chg is not None else None,
                    "high": round(item.high, 4) if item.high is not None else None,
                    "low": round(item.low, 4) if item.low is not None else None,
                }
                for item in self.global_indices
            ],
            "cls_news": [
                {
                    "title": hit.title,
                    "url": hit.url,
                    "snippet": hit.summary or hit.snippet,
                    "published_at": hit.published_at.isoformat() if hit.published_at else None,
                    "site_name": hit.site_name or "cls.cn",
                    "provider": hit.provider,
                }
                for hit in self.cls_news
            ],
            "observations": [obs.model_dump(mode="json") for obs in self.observations],
            "warnings": list(self.warnings),
        }

    def to_evidence(self) -> tuple[DbEvidence, ...]:
        facts: list[DbEvidence] = []
        for item in self.global_indices:
            if item.pct_chg is not None:
                facts.append(
                    DbEvidence(
                        table="yahoo.chart",
                        field=f"overnight_{item.symbol}_pct_chg",
                        value=round(item.pct_chg, 2),
                        trade_date=item.trade_date,
                        note=f"{item.name} 收盘 {item.close:.2f}，涨跌幅 {item.pct_chg:+.2f}%",
                        source_refs=(f"yahoo:{item.symbol}:{item.trade_date.isoformat()}",),
                        published_at=item.trade_date,
                        source_tier=EvidenceTier.PRIMARY,
                    )
                )
        return tuple(facts)


def resolve_proxy(proxy: str | None = None) -> str | None:
    if proxy is not None:
        return proxy.strip() or None
    for env_key in (
        "STOCK_DESK_HTTP_PROXY",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    if os.environ.get("STOCK_DESK_DISABLE_DEFAULT_PROXY", "").strip() in {"1", "true", "TRUE"}:
        return None
    return DEFAULT_YAHOO_PROXY


class OvernightCollector:
    """盘前隔夜信息收集器：Yahoo Finance 外盘 + 财联社 cls.cn 夜盘电报。"""

    def __init__(
        self,
        *,
        proxy: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        indices: tuple[tuple[str, str], ...] = DEFAULT_GLOBAL_INDICES,
        http_client: httpx.Client | None = None,
        search_service: WebSearchService | None = None,
    ):
        self.proxy = resolve_proxy(proxy)
        self.timeout = timeout
        self.indices = indices
        self._http_client = http_client
        self._search_service = search_service

    def _enabled_indices(self, as_of: dt.date) -> tuple[tuple[str, str], ...]:
        """Return symbols that were active for the requested replay date."""

        if as_of >= ASIAN_INDEXES_ENABLED_FROM:
            return self.indices
        return tuple(
            (symbol, name) for symbol, name in self.indices if symbol not in DEFERRED_ASIAN_INDICES
        )

    def _fetch_yahoo_symbol(
        self, client: httpx.Client, symbol: str, name: str, as_of: dt.date
    ) -> tuple[GlobalIndexQuote | None, SourceObservation]:
        # 截止到 as_of 当日北京时间 09:00（美东前一交易日收盘后），严格防当日美股未来数据
        cutoff_sh = dt.datetime.combine(as_of, dt.time(9, 0), tzinfo=SHANGHAI_TZ)
        period2 = int(cutoff_sh.timestamp())
        period1 = int((cutoff_sh - dt.timedelta(days=12)).timestamp())
        url = YAHOO_CHART_URL.format(symbol=symbol)
        try:
            resp = client.get(
                url,
                params={"period1": period1, "period2": period2, "interval": "1d"},
            )
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
            return None, SourceObservation(
                source=f"yahoo.{symbol}",
                status="network_failed",
                item_count=0,
                raw_count=0,
                as_of=as_of,
                detail=f"{type(exc).__name__}: {exc}",
            )

        results = (payload.get("chart") or {}).get("result") or []
        if not results:
            err = (payload.get("chart") or {}).get("error")
            return None, SourceObservation(
                source=f"yahoo.{symbol}",
                status="success_empty",
                item_count=0,
                raw_count=0,
                as_of=as_of,
                detail=str(err) if err else None,
            )

        result = results[0]
        timestamps = result.get("timestamp") or []
        quote_block = ((result.get("indicators") or {}).get("quote") or [{}])[0]
        closes = quote_block.get("close") or []
        highs = quote_block.get("high") or []
        lows = quote_block.get("low") or []
        tz_name = (result.get("meta") or {}).get("exchangeTimezoneName") or "America/New_York"
        try:
            ex_tz = ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError):
            ex_tz = dt.UTC

        valid_bars: list[tuple[dt.date, float, float | None, float | None]] = []
        filtered_future = 0
        for idx, ts in enumerate(timestamps):
            if idx >= len(closes) or closes[idx] is None:
                continue
            bar_dt_sh = dt.datetime.fromtimestamp(ts, tz=SHANGHAI_TZ)
            if bar_dt_sh >= cutoff_sh:
                filtered_future += 1
                continue
            bar_date = dt.datetime.fromtimestamp(ts, tz=ex_tz).date()
            # 严格保证美股/外盘交易日 < A股开盘日 as_of
            if bar_date >= as_of:
                filtered_future += 1
                continue
            close_val = float(closes[idx])
            high_val = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else None
            low_val = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else None
            valid_bars.append((bar_date, close_val, high_val, low_val))

        raw_non_null = len(valid_bars) + filtered_future
        if not valid_bars:
            status = "date_filtered_empty" if filtered_future else "success_empty"
            return None, SourceObservation(
                source=f"yahoo.{symbol}",
                status=status,
                item_count=0,
                raw_count=raw_non_null,
                as_of=as_of,
                detail=f"dropped_future={filtered_future}" if filtered_future else None,
            )

        latest_date, latest_close, latest_high, latest_low = valid_bars[-1]
        prev_close = valid_bars[-2][1] if len(valid_bars) >= 2 else None
        pct_chg = (
            ((latest_close - prev_close) / prev_close * 100.0)
            if prev_close and prev_close > 0
            else None
        )
        quote = GlobalIndexQuote(
            symbol=symbol,
            name=name,
            trade_date=latest_date,
            close=latest_close,
            prev_close=prev_close,
            pct_chg=pct_chg,
            high=latest_high,
            low=latest_low,
        )
        return quote, SourceObservation(
            source=f"yahoo.{symbol}",
            status="success_nonempty",
            item_count=1,
            raw_count=raw_non_null,
            as_of=as_of,
            detail=f"dropped_future={filtered_future}" if filtered_future else None,
        )

    def fetch_global_indices(
        self, as_of: dt.date
    ) -> tuple[tuple[GlobalIndexQuote, ...], tuple[SourceObservation, ...]]:
        quotes: list[GlobalIndexQuote] = []
        observations: list[SourceObservation] = []
        headers = {"User-Agent": "Mozilla/5.0 (compatible; stock-desk/1.0)"}

        def _run(client: httpx.Client) -> None:
            for symbol, name in self._enabled_indices(as_of):
                quote, obs = self._fetch_yahoo_symbol(client, symbol, name, as_of)
                observations.append(obs)
                if quote is not None:
                    quotes.append(quote)

        if self._http_client is not None:
            _run(self._http_client)
        else:
            with httpx.Client(
                proxy=self.proxy,
                timeout=self.timeout,
                headers=headers,
            ) as client:
                _run(client)

        return tuple(quotes), tuple(observations)

    def fetch_cls_news(
        self,
        as_of: dt.date,
        *,
        queries: tuple[str, ...] | None = None,
        count: int = 8,
        provider: ProviderName = "auto",
    ) -> tuple[tuple[SearchHit, ...], tuple[SourceObservation, ...]]:
        service = self._search_service or WebSearchService(max_search_calls=4, max_fetch_calls=0)
        after_day = as_of - dt.timedelta(days=1)
        default_queries = (
            f"财联社 早报 隔夜 美股 政策 {as_of.isoformat()}",
            f"财联社 电报 盘前 利好 利空 公告 {after_day.isoformat()}",
        )
        active_queries = queries or default_queries
        seen_urls: set[str] = set()
        hits: list[SearchHit] = []
        observations: list[SourceObservation] = []

        for q in active_queries:
            bundle = service.search(
                q,
                as_of,
                count=count,
                after=after_day,
                sites=("cls.cn",),
                provider=provider,
            )
            if bundle.observation is not None:
                observations.append(
                    SourceObservation(
                        source=f"cls.{bundle.provider}",
                        status=bundle.observation.status,
                        item_count=bundle.observation.item_count,
                        raw_count=bundle.observation.raw_count,
                        as_of=as_of,
                        detail=bundle.observation.detail,
                    )
                )
            for hit in bundle.hits:
                if hit.url in seen_urls:
                    continue
                if "/detail/" not in hit.url and "/telegraph" not in hit.url:
                    continue
                if hit.published_at is None or hit.published_at > as_of:
                    continue
                if hit.published_at < after_day:
                    continue
                seen_urls.add(hit.url)
                hits.append(hit)

        return tuple(hits[:count]), tuple(observations)

    def collect(
        self,
        as_of: dt.date,
        *,
        extra_topics: tuple[str, ...] = (),
        news_count: int = 8,
        provider: ProviderName = "auto",
    ) -> OvernightBrief:
        quotes, yahoo_obs = self.fetch_global_indices(as_of)
        queries: list[str] = [
            f"财联社 早报 隔夜 美股 政策 {as_of.isoformat()}",
        ]
        if extra_topics:
            topic_str = " ".join(extra_topics[:4])
            queries.append(f"财联社 {topic_str} 公告 利好 利空")
        else:
            queries.append(
                f"财联社 盘前 题材 异动 监管 {(as_of - dt.timedelta(days=1)).isoformat()}"
            )

        news_hits, cls_obs = self.fetch_cls_news(
            as_of,
            queries=tuple(queries),
            count=news_count,
            provider=provider,
        )
        warnings: list[str] = []
        if not quotes:
            warnings.append("外盘行情获取为空，请检查代理或网络连通性")
        if not news_hits:
            warnings.append("财联社隔夜电报检索为空，盘前复核请谨慎对待消息面")
        return OvernightBrief(
            as_of=as_of,
            global_indices=quotes,
            cls_news=news_hits,
            observations=(*yahoo_obs, *cls_obs),
            warnings=tuple(warnings),
        )


def collect_overnight(
    as_of: dt.date,
    *,
    proxy: str | None = None,
    extra_topics: tuple[str, ...] = (),
) -> OvernightBrief:
    return OvernightCollector(proxy=proxy).collect(as_of, extra_topics=extra_topics)
