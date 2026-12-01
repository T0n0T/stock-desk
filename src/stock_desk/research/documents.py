"""公告与研报 PDF 安全下载与解析层（基于 ``pdfinfo`` + ``pdftotext``）。

设计原则
--------
1. **安全下载**：
   - 仅允许 ``http`` / ``https``，默认限制在权威公告/研报/交易所白名单域名（可显式扩展），
     并解析 DNS 拦截环回/私网/链路本地/保留 IP，防范 SSRF；
   - 强制超时、重定向校验与最大体积上限（默认 15 MB），校验 ``%PDF-`` 魔数。
2. **本地内容哈希缓存**：
   - 缓存于可配置目录（默认 ``data/doc_cache/`` 或环境变量 ``STOCK_DESK_DOC_CACHE_DIR``），
     避免同一份公告/研报重复下载和解析。
3. **防上下文爆炸的分段读取**：
   - 先用 ``pdfinfo`` 预检页数，再用 ``pdftotext -layout`` 提取文本；
   - 按固定字符窗口切分为 ``DocumentChunk``，返回元信息、摘要与 ``chunk_id``，
     支持按页/按段分页读取；
   - 显式区分“扫描件/无文本层（``parse_failed``）”“超时（``timeout``）”“域名/IP 被拒绝（``permission_denied``）”
     与“正常提取（``success_nonempty``）”。
4. **时点边界**：
   - 若调用方传入 ``published_at`` 且 ``published_at > as_of``，直接拒绝并记录 ``date_filtered_empty``，
     防止未来公告/研报进入历史回放。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import os
import re
import socket
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlparse

import httpx

from stock_desk.contracts import (
    DbEvidence,
    EvidenceSource,
    EvidenceTier,
    SourceObservation,
    SourceStatus,
)

DEFAULT_MAX_BYTES = 15 * 1024 * 1024  # 15 MB
DEFAULT_TIMEOUT_SEC = 20.0
DEFAULT_MAX_PAGES = 120
DEFAULT_CHUNK_CHARS = 2400

DEFAULT_ALLOWED_HOST_SUFFIXES: tuple[str, ...] = (
    "cninfo.com.cn",
    "sse.com.cn",
    "szse.cn",
    "bse.cn",
    "eastmoney.com",
    "dfcfw.com",
    "10jqka.com.cn",
    "sina.com.cn",
    "sinaimg.cn",
    "csrc.gov.cn",
    "tushare.pro",
)


def _default_cache_dir() -> Path:
    env = os.environ.get("STOCK_DESK_DOC_CACHE_DIR")
    if env:
        return Path(env)
    return Path("data/doc_cache")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: int
    text: str
    char_start: int
    char_end: int


@dataclass
class ParsedDocument:
    url: str
    title: str
    tier: EvidenceTier
    as_of: dt.date
    published_at: dt.date | None = None
    doc_id: str = ""
    content_hash: str | None = None
    page_count: int = 0
    total_chars: int = 0
    chunks: list[DocumentChunk] = field(default_factory=list)
    summary: str = ""
    observation: SourceObservation | None = None
    error: str | None = None

    def to_evidence_source(self) -> EvidenceSource:
        return EvidenceSource(
            source_id=self.doc_id or f"doc:{hashlib.sha256(self.url.encode()).hexdigest()[:16]}",
            url=self.url,
            title=self.title or None,
            published_at=self.published_at,
            tier=self.tier,
            content_hash=self.content_hash,
        )

    def to_evidence(self, *, ts_code: str | None = None) -> tuple[DbEvidence, ...]:
        """仅在解析成功且满足时点边界时生成 ``DbEvidence``。"""
        if self.observation is None or self.observation.status != "success_nonempty":
            return ()
        if self.published_at is not None and self.published_at > self.as_of:
            return ()
        ref = self.doc_id or f"doc:{hashlib.sha256(self.url.encode()).hexdigest()[:16]}"
        prefix = "announcement_pdf" if self.tier == EvidenceTier.PRIMARY else "research_pdf"
        trade_day = self.published_at or self.as_of
        note = f"{self.title or self.url}（共 {self.page_count} 页，{self.total_chars} 字）"
        if ts_code:
            note = f"{ts_code} | {note}"
        return (
            DbEvidence(
                table=f"document.{prefix}",
                field=f"{prefix}_excerpt_{ref[-8:]}",
                value=self.summary[:1200],
                trade_date=trade_day,
                note=note,
                source_refs=(ref, self.url),
                published_at=self.published_at,
                source_tier=self.tier,
            ),
        )


def _host_allowed(hostname: str, allowed_suffixes: tuple[str, ...]) -> bool:
    host = hostname.lower().rstrip(".")
    for suffix in allowed_suffixes:
        suf = suffix.lower().lstrip(".")
        if host == suf or host.endswith(f".{suf}"):
            return True
    return False


def _validate_url(url: str, *, allowed_suffixes: tuple[str, ...], resolve_dns: bool = True) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise PermissionError(f"unsupported URL scheme: {parsed.scheme or 'empty'}")
    hostname = parsed.hostname
    if not hostname:
        raise PermissionError("URL missing hostname")
    if not _host_allowed(hostname, allowed_suffixes):
        raise PermissionError(f"host not in allowlist: {hostname}")
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(
                hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
            )
        except socket.gaierror as exc:
            raise OSError(f"DNS lookup failed for {hostname}: {exc}") from exc
        for info in infos:
            ip_str = info[4][0]
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise PermissionError(f"blocked non-public IP for {hostname}: {ip_str}")
    return url.strip()


def _run_pdfinfo(pdf_path: Path, *, timeout: float) -> int:
    proc = subprocess.run(
        ["pdfinfo", str(pdf_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdfinfo failed: {proc.stderr.strip()[:160]}")
    match = re.search(r"^Pages:\s+(\d+)", proc.stdout, flags=re.MULTILINE)
    return int(match.group(1)) if match else 0


def _run_pdftotext(pdf_path: Path, *, max_pages: int, timeout: float) -> str:
    cmd = ["pdftotext", "-layout", "-f", "1", "-l", str(max_pages), str(pdf_path), "-"]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext failed: {proc.stderr.strip()[:160]}")
    return proc.stdout


def _chunk_text(text: str, chunk_chars: int = DEFAULT_CHUNK_CHARS) -> list[DocumentChunk]:
    sep = chr(10)
    dbl = sep * 2
    cleaned = re.sub(rf"{sep}{{3,}}", dbl, text.replace("\x0c", dbl)).strip()
    if not cleaned:
        return []
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    total = len(cleaned)
    while start < total:
        end = min(start + chunk_chars, total)
        if end < total:
            split_at = cleaned.rfind(sep, start + chunk_chars // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(DocumentChunk(chunk_id=idx, text=piece, char_start=start, char_end=end))
            idx += 1
        start = max(end, start + 1)
    return chunks


class DocumentParser:
    """面向对象 PDF 安全下载、哈希缓存与分段解析服务。"""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        allowed_suffixes: tuple[str, ...] = DEFAULT_ALLOWED_HOST_SUFFIXES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_pages: int = DEFAULT_MAX_PAGES,
        chunk_chars: int = DEFAULT_CHUNK_CHARS,
        http_get=None,
        resolve_dns: bool = True,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
        self.allowed_suffixes = allowed_suffixes
        self.max_bytes = max_bytes
        self.timeout_sec = timeout_sec
        self.max_pages = max_pages
        self.chunk_chars = chunk_chars
        self._http_get = http_get
        self._resolve_dns = resolve_dns
        self._mem_cache: dict[str, ParsedDocument] = {}

    def _download(self, url: str) -> bytes:
        if self._http_get is not None:
            data = self._http_get(url)
            if len(data) > self.max_bytes:
                raise ValueError(f"document exceeds max_bytes ({self.max_bytes})")
            return data

        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) stock-desk/1.0",
            "Accept": "application/pdf,*/*",
        }
        with (
            httpx.Client(
                timeout=self.timeout_sec,
                follow_redirects=True,
                max_redirects=5,
                headers=headers,
            ) as client,
            client.stream("GET", url) as resp,
        ):
            resp.raise_for_status()
            # Re-validate final redirected URL against allowlist / SSRF
            final_url = str(resp.url)
            if final_url != url:
                _validate_url(
                    final_url,
                    allowed_suffixes=self.allowed_suffixes,
                    resolve_dns=self._resolve_dns,
                )
            buf = bytearray()
            for chunk in resp.iter_bytes():
                buf.extend(chunk)
                if len(buf) > self.max_bytes:
                    raise ValueError(f"document exceeds max_bytes ({self.max_bytes})")
            return bytes(buf)

    def _fail(
        self,
        url: str,
        title: str,
        tier: EvidenceTier,
        as_of: dt.date,
        published_at: dt.date | None,
        status: SourceStatus,
        detail: str,
    ) -> ParsedDocument:
        return ParsedDocument(
            url=url,
            title=title,
            tier=tier,
            as_of=as_of,
            published_at=published_at,
            doc_id=f"doc:{hashlib.sha256(url.encode()).hexdigest()[:16]}",
            observation=SourceObservation(
                source="document.pdf_parser",
                status=status,
                item_count=0,
                raw_count=0,
                as_of=as_of,
                detail=detail[:200],
            ),
            error=detail,
        )

    def parse_pdf(
        self,
        url: str,
        *,
        as_of: dt.date,
        title: str = "",
        published_at: dt.date | None = None,
        tier: EvidenceTier = EvidenceTier.PRIMARY,
    ) -> ParsedDocument:
        """下载（或命中缓存）并解析 PDF，返回结构化分段结果与诊断。"""
        if published_at is not None and published_at > as_of:
            return self._fail(
                url,
                title,
                tier,
                as_of,
                published_at,
                "date_filtered_empty",
                f"published_at {published_at.isoformat()} exceeds as_of {as_of.isoformat()}",
            )

        cache_key = f"{url}|{as_of.isoformat()}"
        if cache_key in self._mem_cache:
            cached = self._mem_cache[cache_key]
            return replace(cached, title=title, tier=tier, published_at=published_at)

        try:
            validated_url = _validate_url(
                url,
                allowed_suffixes=self.allowed_suffixes,
                resolve_dns=self._resolve_dns,
            )
        except PermissionError as exc:
            return self._fail(url, title, tier, as_of, published_at, "permission_denied", str(exc))
        except OSError as exc:
            return self._fail(url, title, tier, as_of, published_at, "network_failed", str(exc))

        try:
            raw = self._download(validated_url)
        except httpx.TimeoutException as exc:
            return self._fail(validated_url, title, tier, as_of, published_at, "timeout", str(exc))
        except (httpx.HTTPError, OSError) as exc:
            return self._fail(
                validated_url, title, tier, as_of, published_at, "network_failed", str(exc)
            )
        except ValueError as exc:
            return self._fail(
                validated_url, title, tier, as_of, published_at, "parse_failed", str(exc)
            )

        if not raw.startswith(b"%PDF-"):
            return self._fail(
                validated_url,
                title,
                tier,
                as_of,
                published_at,
                "parse_failed",
                "response is not a valid PDF (%PDF- header missing)",
            )

        content_hash = hashlib.sha256(raw).hexdigest()
        doc_id = f"doc:{content_hash[:16]}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = self.cache_dir / f"{content_hash}.pdf"
        txt_path = self.cache_dir / f"{content_hash}.txt"
        if not pdf_path.exists():
            pdf_path.write_bytes(raw)

        try:
            page_count = _run_pdfinfo(pdf_path, timeout=self.timeout_sec)
            if txt_path.exists():
                text = txt_path.read_text(encoding="utf-8")
            else:
                text = _run_pdftotext(
                    pdf_path,
                    max_pages=min(page_count or self.max_pages, self.max_pages),
                    timeout=self.timeout_sec,
                )
                txt_path.write_text(text, encoding="utf-8")
        except subprocess.TimeoutExpired as exc:
            return self._fail(validated_url, title, tier, as_of, published_at, "timeout", str(exc))
        except (RuntimeError, OSError) as exc:
            return self._fail(
                validated_url, title, tier, as_of, published_at, "parse_failed", str(exc)
            )

        chunks = _chunk_text(text, chunk_chars=self.chunk_chars)
        if not chunks:
            return self._fail(
                validated_url,
                title,
                tier,
                as_of,
                published_at,
                "parse_failed",
                f"PDF extracted empty text (likely scanned image, pages={page_count})",
            )

        summary = chunks[0].text[:800]
        parsed = ParsedDocument(
            url=validated_url,
            title=title,
            tier=tier,
            as_of=as_of,
            published_at=published_at,
            doc_id=doc_id,
            content_hash=content_hash,
            page_count=page_count,
            total_chars=sum(len(c.text) for c in chunks),
            chunks=chunks,
            summary=summary,
            observation=SourceObservation(
                source="document.pdf_parser",
                status="success_nonempty",
                item_count=len(chunks),
                raw_count=page_count or 1,
                as_of=as_of,
                detail=f"doc_id={doc_id}, pages={page_count}, chunks={len(chunks)}",
            ),
        )
        self._mem_cache[cache_key] = parsed
        return parsed

    def read_chunk(self, doc: ParsedDocument, chunk_id: int = 0) -> dict:
        if not doc.chunks:
            return {
                "doc_id": doc.doc_id,
                "url": doc.url,
                "chunk_id": chunk_id,
                "total_chunks": 0,
                "text": "",
                "error": doc.error,
            }
        if chunk_id < 0 or chunk_id >= len(doc.chunks):
            raise ValueError(f"chunk_id {chunk_id} out of range (0..{len(doc.chunks) - 1})")
        chunk = doc.chunks[chunk_id]
        return {
            "doc_id": doc.doc_id,
            "url": doc.url,
            "title": doc.title,
            "published_at": doc.published_at.isoformat() if doc.published_at else None,
            "page_count": doc.page_count,
            "chunk_id": chunk.chunk_id,
            "total_chunks": len(doc.chunks),
            "text": chunk.text,
        }
