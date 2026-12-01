"""网络搜索与网页抓取适配器层：DeepSeek Search & Fetch 为主，兼容 Bocha Web Search。

设计原则
--------
1. **统一抽象**：``WebSearchProvider`` 接口归一化输出 ``SearchHit`` 与 ``WebSearchBundle``，
   默认优先使用 ``DeepSeekSearchProvider``（``POST https://api.deepseek.com/v1/tools/search`` 与
   ``/v1/tools/fetch``，读 ``DEEPSEEK_API_KEY``），同时兼容 ``BochaSearchProvider``
   （``POST https://api.bocha.cn/v1/web-search``，读 ``BOCHA_API_KEY``）。
2. **历史回放防未来函数（双保险）**：
   - DeepSeek 查询侧自动注入 ``before:<YYYY-MM-DD>``（并控制总查询长度不超过 128 个 Unicode 字符）；
   - Bocha 查询侧使用 ``freshness`` 范围截止到 ``as_of``；
   - 本地二次硬过滤：所有结果必须解析出 ``published_at`` 且 ``published_at <= as_of``，
     无可靠日期或未来日期的条目一律剔除并计入过滤统计（``dropped_future_or_undated``）。
3. **证据分级**：
   - 外部搜索结果统一标注为 ``EvidenceTier.TERTIARY``（三手媒体/检索），附带 ``source_refs=(url,)``
     与 ``published_at``，不替代公司公告或行情事实。
4. **成本与预算保护**：
   - ``WebSearchService`` 维护单次运行内的最大搜索/抓取预算以及 ``(provider, query, as_of)`` / URL 内存去重缓存。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import httpx

from stock_desk.contracts import (
    DbEvidence,
    EvidenceSource,
    EvidenceTier,
    SourceObservation,
    SourceStatus,
)

DEEPSEEK_SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
DEEPSEEK_FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"
BOCHA_SEARCH_URL = "https://api.bocha.cn/v1/web-search"

DEEPSEEK_MAX_QUERY_CHARS = 128
DEFAULT_TIMEOUT_SEC = 20.0
DEFAULT_MAX_SEARCH_CALLS = 8
DEFAULT_MAX_FETCH_CALLS = 4

ProviderName = Literal["auto", "deepseek", "bocha"]


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    content: str = ""
    site_name: str = ""
    published_at: dt.date | None = None
    authority: int | None = None
    score: float | None = None
    provider: str = ""

    def to_evidence_source(self) -> EvidenceSource:
        digest = hashlib.sha256(self.url.encode()).hexdigest()[:16]
        return EvidenceSource(
            source_id=f"web:{digest}",
            url=self.url,
            title=self.title or None,
            published_at=self.published_at,
            tier=EvidenceTier.TERTIARY,
        )


@dataclass
class WebSearchBundle:
    query: str
    effective_query: str
    as_of: dt.date
    provider: str
    hits: list[SearchHit] = field(default_factory=list)
    raw_count: int = 0
    dropped_future_or_undated: int = 0
    observation: SourceObservation | None = None
    error: str | None = None

    def to_evidence(self, *, ts_code: str | None = None, limit: int = 5) -> tuple[DbEvidence, ...]:
        """仅将通过 ``published_at <= as_of`` 核验的搜索结果投影为三手 ``DbEvidence``。"""
        out: list[DbEvidence] = []
        for idx, hit in enumerate(self.hits[:limit]):
            if hit.published_at is None or hit.published_at > self.as_of:
                continue
            digest = hashlib.sha256(hit.url.encode()).hexdigest()[:10]
            body = hit.summary or hit.snippet or hit.title
            note_parts = [hit.title]
            if hit.site_name:
                note_parts.append(f"来源:{hit.site_name}")
            if hit.authority is not None:
                note_parts.append(f"authority={hit.authority}")
            if ts_code:
                note_parts.insert(0, ts_code)
            out.append(
                DbEvidence(
                    table=f"web_search.{self.provider}",
                    field=f"search_hit_{idx}_{digest}",
                    value=body[:600],
                    trade_date=hit.published_at,
                    note=" | ".join(note_parts),
                    source_refs=(f"web:{digest}", hit.url),
                    published_at=hit.published_at,
                    source_tier=EvidenceTier.TERTIARY,
                )
            )
        return tuple(out)


@dataclass
class WebFetchResult:
    url: str
    as_of: dt.date
    provider: str
    title: str = ""
    content: str = ""
    published_at: dt.date | None = None
    observation: SourceObservation | None = None
    error: str | None = None

    def to_evidence_source(self) -> EvidenceSource:
        digest = hashlib.sha256(self.url.encode()).hexdigest()[:16]
        return EvidenceSource(
            source_id=f"web:{digest}",
            url=self.url,
            title=self.title or None,
            published_at=self.published_at,
            tier=EvidenceTier.TERTIARY,
            content_hash=hashlib.sha256(self.content.encode()).hexdigest()
            if self.content
            else None,
        )

    def to_evidence(self, *, ts_code: str | None = None) -> tuple[DbEvidence, ...]:
        if not self.content or self.published_at is None or self.published_at > self.as_of:
            return ()
        digest = hashlib.sha256(self.url.encode()).hexdigest()[:10]
        note = f"{ts_code} | {self.title or self.url}" if ts_code else (self.title or self.url)
        return (
            DbEvidence(
                table=f"web_fetch.{self.provider}",
                field=f"fetched_page_{digest}",
                value=self.content[:1200],
                trade_date=self.published_at,
                note=note,
                source_refs=(f"web:{digest}", self.url),
                published_at=self.published_at,
                source_tier=EvidenceTier.TERTIARY,
            ),
        )


def parse_published_date(raw: object) -> dt.date | None:
    """解析 RFC3339 / ISO / YYYY-MM-DD / YYYYMMDD 等发布日期；无法解析返回 None。"""
    if isinstance(raw, dt.datetime):
        return raw.date()
    if isinstance(raw, dt.date):
        return raw
    text = str(raw or "").strip()
    if not text:
        return None
    # RFC3339 / ISO timestamp
    iso_candidate = text.replace("Z", "+00:00")
    try:
        return dt.datetime.fromisoformat(iso_candidate).date()
    except ValueError:
        pass
    match = re.search(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})", text)
    if match:
        try:
            return dt.date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return None
    if len(text) == 8 and text.isdigit():
        try:
            return dt.datetime.strptime(text, "%Y%m%d").date()
        except ValueError:
            return None
    return None


def build_deepseek_query(
    query: str,
    as_of: dt.date,
    *,
    after: dt.date | None = None,
    sites: tuple[str, ...] = (),
    max_chars: int = DEEPSEEK_MAX_QUERY_CHARS,
) -> str:
    """构造满足 DeepSeek 128 字符上限与 ``before:<as_of+1d>`` 时点约束的查询串。

    注意：DeepSeek ``before:YYYY-MM-DD`` 语义为早于该日；为包含 ``as_of`` 当日文章，
    查询侧使用 ``before:(as_of + 1 day)``，再配合本地 ``published_at <= as_of`` 严格二次过滤。
    """
    base = " ".join(query.split())
    # 移除调用方手写的 before:/after: 避免冲突
    base = re.sub(r"(?:^|\s)(?:before|after):\S+", "", base).strip()
    operators: list[str] = [f"before:{(as_of + dt.timedelta(days=1)).isoformat()}"]
    if after is not None and after <= as_of:
        operators.append(f"after:{after.isoformat()}")
    for site in sites[:2]:
        cleaned = site.strip().lstrip(".").lower()
        if cleaned:
            operators.append(f"site:{cleaned}")
    suffix = " ".join(operators)
    budget = max_chars - len(suffix) - 1
    if budget <= 0:
        return suffix[:max_chars]
    if len(base) > budget:
        base = base[:budget].rstrip()
    return f"{base} {suffix}".strip()


class WebSearchProvider(ABC):
    """统一网络搜索后端接口。"""

    name: str

    @abstractmethod
    def is_configured(self) -> bool:
        """是否已具备运行所需的 API Key / 配置。"""

    @abstractmethod
    def search(
        self,
        query: str,
        as_of: dt.date,
        *,
        count: int = 8,
        after: dt.date | None = None,
        sites: tuple[str, ...] = (),
        need_content: bool = False,
    ) -> tuple[str, list[SearchHit]]:
        """执行搜索，返回 ``(effective_query, raw_hits)``。"""

    def fetch(self, url: str) -> tuple[str, str, dt.date | None]:
        """抓取单页正文，返回 ``(title, markdown_content, published_at)``。"""
        raise NotImplementedError(f"provider {self.name} does not support fetch")


class DeepSeekSearchProvider(WebSearchProvider):
    """DeepSeek Search & Fetch API 适配器（主后端）。"""

    name = "deepseek"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        search_url: str = DEEPSEEK_SEARCH_URL,
        fetch_url: str = DEEPSEEK_FETCH_URL,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        http_post=None,
    ):
        self._api_key = api_key
        self.search_url = search_url
        self.fetch_url = fetch_url
        self.timeout_sec = timeout_sec
        self._http_post = http_post

    @property
    def api_key(self) -> str:
        return (self._api_key or os.environ.get("DEEPSEEK_API_KEY") or "").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _post(self, url: str, payload: dict) -> dict:
        if not self.is_configured():
            raise PermissionError("DEEPSEEK_API_KEY 未设置")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self._http_post is not None:
            return self._http_post(url, headers, payload)
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in {401, 403}:
                raise PermissionError(f"DeepSeek API auth failed ({resp.status_code})")
            resp.raise_for_status()
            return resp.json()

    def search(
        self,
        query: str,
        as_of: dt.date,
        *,
        count: int = 8,
        after: dt.date | None = None,
        sites: tuple[str, ...] = (),
        need_content: bool = False,
    ) -> tuple[str, list[SearchHit]]:
        effective_query = build_deepseek_query(query, as_of, after=after, sites=sites)
        payload: dict = {
            "query": effective_query,
            "count": max(1, min(int(count), 20)),
        }
        if need_content:
            payload["need_content"] = True
        data = self._post(self.search_url, payload)
        items = data.get("results") or []
        hits: list[SearchHit] = []
        for row in items:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or "").strip()
            if not url:
                continue
            hits.append(
                SearchHit(
                    title=str(row.get("title") or "").strip(),
                    url=url,
                    snippet=str(row.get("snippet") or "").strip(),
                    summary=str(row.get("summary") or "").strip(),
                    content=str(row.get("content") or "").strip(),
                    site_name=str(row.get("site_name") or row.get("site") or "").strip(),
                    published_at=parse_published_date(
                        row.get("date") or row.get("published_at") or row.get("publish_time")
                    ),
                    authority=int(row["authority"])
                    if isinstance(row.get("authority"), (int, float))
                    else None,
                    score=float(row["rerank_score"])
                    if isinstance(row.get("rerank_score"), (int, float))
                    else None,
                    provider=self.name,
                )
            )
        return effective_query, hits

    def fetch(self, url: str) -> tuple[str, str, dt.date | None]:
        data = self._post(self.fetch_url, {"url": url})
        title = str(data.get("title") or "").strip()
        content = str(data.get("content") or data.get("markdown") or "").strip()
        pub = parse_published_date(
            data.get("date") or data.get("published_at") or data.get("publish_time")
        )
        return title, content, pub


class BochaSearchProvider(WebSearchProvider):
    """博查（Bocha）Web Search API 兼容适配器。"""

    name = "bocha"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        search_url: str = BOCHA_SEARCH_URL,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        http_post=None,
    ):
        self._api_key = api_key
        self.search_url = search_url
        self.timeout_sec = timeout_sec
        self._http_post = http_post

    @property
    def api_key(self) -> str:
        return (self._api_key or os.environ.get("BOCHA_API_KEY") or "").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _post(self, url: str, payload: dict) -> dict:
        if not self.is_configured():
            raise PermissionError("BOCHA_API_KEY 未设置")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self._http_post is not None:
            return self._http_post(url, headers, payload)
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in {401, 403}:
                raise PermissionError(f"Bocha API auth failed ({resp.status_code})")
            resp.raise_for_status()
            return resp.json()

    def search(
        self,
        query: str,
        as_of: dt.date,
        *,
        count: int = 8,
        after: dt.date | None = None,
        sites: tuple[str, ...] = (),
        need_content: bool = False,
    ) -> tuple[str, list[SearchHit]]:
        del need_content
        start = after if (after is not None and after <= as_of) else dt.date(2015, 1, 1)
        freshness = f"{start.isoformat()}..{as_of.isoformat()}"
        payload: dict = {
            "query": " ".join(query.split()),
            "freshness": freshness,
            "summary": True,
            "count": max(1, min(int(count), 20)),
        }
        if sites:
            payload["include"] = ",".join(s.strip().lstrip(".").lower() for s in sites if s.strip())
        data = self._post(self.search_url, payload)
        pages = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
        hits: list[SearchHit] = []
        for row in pages:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or "").strip()
            if not url:
                continue
            hits.append(
                SearchHit(
                    title=str(row.get("name") or row.get("title") or "").strip(),
                    url=url,
                    snippet=str(row.get("snippet") or "").strip(),
                    summary=str(row.get("summary") or "").strip(),
                    site_name=str(row.get("siteName") or "").strip(),
                    published_at=parse_published_date(
                        row.get("datePublished") or row.get("dateLastCrawled")
                    ),
                    provider=self.name,
                )
            )
        return f"{payload['query']} [freshness={freshness}]", hits


def _classify_search_error(exc: Exception) -> SourceStatus:
    if isinstance(exc, PermissionError):
        return "permission_denied"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    return "network_failed"


class WebSearchService:
    """带时点二次过滤、调用预算与内存去重缓存的网络搜索服务（仅面向 researcher）。"""

    def __init__(
        self,
        *,
        primary: WebSearchProvider | None = None,
        fallback: WebSearchProvider | None = None,
        max_search_calls: int = DEFAULT_MAX_SEARCH_CALLS,
        max_fetch_calls: int = DEFAULT_MAX_FETCH_CALLS,
    ):
        self.primary = primary or DeepSeekSearchProvider()
        self.fallback = fallback or BochaSearchProvider()
        self.max_search_calls = max_search_calls
        self.max_fetch_calls = max_fetch_calls
        self.used_search_calls = 0
        self.used_fetch_calls = 0
        self._search_cache: dict[tuple, WebSearchBundle] = {}
        self._fetch_cache: dict[tuple[str, str, str], WebFetchResult] = {}

    def _select_provider(self, preferred: ProviderName = "auto") -> WebSearchProvider | None:
        if preferred == "deepseek":
            return self.primary if self.primary.is_configured() else None
        if preferred == "bocha":
            return self.fallback if self.fallback.is_configured() else None
        if self.primary.is_configured():
            return self.primary
        if self.fallback.is_configured():
            return self.fallback
        return None

    def search(
        self,
        query: str,
        as_of: dt.date,
        *,
        count: int = 8,
        after: dt.date | None = None,
        sites: tuple[str, ...] = (),
        need_content: bool = False,
        provider: ProviderName = "auto",
    ) -> WebSearchBundle:
        cleaned = " ".join(query.split())
        if not cleaned:
            raise ValueError("search query cannot be empty")
        selected = self._select_provider(provider)
        if selected is None:
            return WebSearchBundle(
                query=cleaned,
                effective_query=cleaned,
                as_of=as_of,
                provider=provider,
                observation=SourceObservation(
                    source=f"web_search.{provider}",
                    status="unavailable",
                    as_of=as_of,
                    detail="未配置 DEEPSEEK_API_KEY 或 BOCHA_API_KEY",
                ),
                error="no web search provider configured",
            )

        cache_key = (
            selected.name,
            cleaned,
            as_of.isoformat(),
            after.isoformat() if after else "",
            tuple(sites),
            bool(need_content),
            int(count),
        )
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]

        if self.used_search_calls >= self.max_search_calls:
            return WebSearchBundle(
                query=cleaned,
                effective_query=cleaned,
                as_of=as_of,
                provider=selected.name,
                observation=SourceObservation(
                    source=f"web_search.{selected.name}",
                    status="permission_denied",
                    as_of=as_of,
                    detail=f"单次运行搜索预算已耗尽（{self.used_search_calls}/{self.max_search_calls}）",
                ),
                error="search budget exhausted",
            )

        self.used_search_calls += 1
        try:
            effective_query, raw_hits = selected.search(
                cleaned,
                as_of,
                count=count,
                after=after,
                sites=sites,
                need_content=need_content,
            )
        except (httpx.HTTPError, OSError, PermissionError, ValueError, RuntimeError) as exc:
            status = _classify_search_error(exc)
            return WebSearchBundle(
                query=cleaned,
                effective_query=cleaned,
                as_of=as_of,
                provider=selected.name,
                observation=SourceObservation(
                    source=f"web_search.{selected.name}",
                    status=status,
                    as_of=as_of,
                    detail=str(exc)[:180],
                ),
                error=str(exc),
            )

        # 本地二次硬过滤：仅保留有明确发布日期且 published_at <= as_of 的结果
        kept: list[SearchHit] = []
        dropped = 0
        for hit in raw_hits:
            if hit.published_at is None or hit.published_at > as_of:
                dropped += 1
                continue
            kept.append(hit)

        if kept:
            obs_status: SourceStatus = "success_nonempty"
        elif raw_hits:
            obs_status = "date_filtered_empty"
        else:
            obs_status = "success_empty"

        detail = (
            f"kept={len(kept)}/{len(raw_hits)}, dropped_future_or_undated={dropped}"
            if raw_hits
            else "no results"
        )
        bundle = WebSearchBundle(
            query=cleaned,
            effective_query=effective_query,
            as_of=as_of,
            provider=selected.name,
            hits=kept,
            raw_count=len(raw_hits),
            dropped_future_or_undated=dropped,
            observation=SourceObservation(
                source=f"web_search.{selected.name}",
                status=obs_status,
                item_count=len(kept),
                raw_count=len(raw_hits),
                as_of=as_of,
                detail=detail,
            ),
        )
        self._search_cache[cache_key] = bundle
        return bundle

    def fetch(
        self,
        url: str,
        as_of: dt.date,
        *,
        published_at: dt.date | None = None,
    ) -> WebFetchResult:
        cleaned = url.strip()
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("fetch requires an http(s) URL")
        if published_at is not None and published_at > as_of:
            return WebFetchResult(
                url=cleaned,
                as_of=as_of,
                provider="deepseek",
                published_at=published_at,
                observation=SourceObservation(
                    source="web_fetch.deepseek",
                    status="date_filtered_empty",
                    as_of=as_of,
                    detail=f"published_at {published_at.isoformat()} exceeds as_of {as_of.isoformat()}",
                ),
                error="published_at exceeds as_of",
            )

        cache_key = (
            cleaned,
            as_of.isoformat(),
            published_at.isoformat() if published_at else "",
        )
        if cache_key in self._fetch_cache:
            return self._fetch_cache[cache_key]

        if not self.primary.is_configured():
            return WebFetchResult(
                url=cleaned,
                as_of=as_of,
                provider=self.primary.name,
                observation=SourceObservation(
                    source=f"web_fetch.{self.primary.name}",
                    status="unavailable",
                    as_of=as_of,
                    detail="DeepSeek Fetch API 需要配置 DEEPSEEK_API_KEY",
                ),
                error="fetch provider unavailable",
            )

        if self.used_fetch_calls >= self.max_fetch_calls:
            return WebFetchResult(
                url=cleaned,
                as_of=as_of,
                provider=self.primary.name,
                observation=SourceObservation(
                    source=f"web_fetch.{self.primary.name}",
                    status="permission_denied",
                    as_of=as_of,
                    detail=f"单次运行抓页预算已耗尽（{self.used_fetch_calls}/{self.max_fetch_calls}）",
                ),
                error="fetch budget exhausted",
            )

        self.used_fetch_calls += 1
        try:
            title, content, fetched_date = self.primary.fetch(cleaned)
        except (httpx.HTTPError, OSError, PermissionError, ValueError, RuntimeError) as exc:
            status = _classify_search_error(exc)
            return WebFetchResult(
                url=cleaned,
                as_of=as_of,
                provider=self.primary.name,
                observation=SourceObservation(
                    source=f"web_fetch.{self.primary.name}",
                    status=status,
                    as_of=as_of,
                    detail=str(exc)[:180],
                ),
                error=str(exc),
            )

        effective_date = fetched_date or published_at
        if effective_date is None or effective_date > as_of:
            return WebFetchResult(
                url=cleaned,
                as_of=as_of,
                provider=self.primary.name,
                title=title,
                published_at=effective_date,
                observation=SourceObservation(
                    source=f"web_fetch.{self.primary.name}",
                    status="date_filtered_empty",
                    raw_count=1,
                    item_count=0,
                    as_of=as_of,
                    detail="抓取网页缺少可靠发布日期或晚于 as_of，已丢弃",
                ),
                error="missing or future published_at",
            )

        result = WebFetchResult(
            url=cleaned,
            as_of=as_of,
            provider=self.primary.name,
            title=title,
            content=content,
            published_at=effective_date,
            observation=SourceObservation(
                source=f"web_fetch.{self.primary.name}",
                status="success_nonempty" if content else "success_empty",
                raw_count=1,
                item_count=1 if content else 0,
                as_of=as_of,
                detail=f"chars={len(content)}",
            ),
        )
        self._fetch_cache[cache_key] = result
        return result
