"""短线微观结构与龙虎榜数据层：Tushare ``limit_list_d`` / ``hm_detail`` / ``top_list`` / ``top_inst``。

设计原则
--------
1. 严格 ``trade_date <= as_of`` 防未来函数；所有 Tushare 日期参数经 ``_d()`` 转为 ``YYYYMMDD``。
2. 面向对象模型（``LimitEvent`` / ``HotMoneyFlow`` / ``DragonTigerSummary`` / ``InstitutionFlow`` /
   ``MicrostructureBundle``），同时记录每个数据源的 ``SourceObservation``，明确区分
   “接口成功但当日未上榜（``success_empty``）”“接口无权限（``permission_denied``）”“网络/其他异常（``network_failed``）”。
3. 导出为带 ``EvidenceTier.PRIMARY`` 的 ``DbEvidence``，供 ``researcher`` 按需调用并落入 ``EvidencePackage``。
"""

from __future__ import annotations

import datetime as dt
import math
import os
import warnings
from dataclasses import dataclass, field

from stock_desk.contracts import DbEvidence, EvidenceTier, SourceObservation, SourceStatus

warnings.filterwarnings("ignore")

MAX_ROWS_PER_SOURCE = 20


class MicrostructureError(RuntimeError):
    pass


class Unavailable(MicrostructureError):
    """tushare 不可用（无 token / 无权限）。"""


def _d(day: dt.date) -> str:
    return day.strftime("%Y%m%d")


def _pro():
    try:
        import tushare as ts
    except ImportError as exc:
        raise Unavailable("tushare 未安装") from exc
    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise Unavailable("环境变量 TUSHARE_TOKEN 未设置")
    try:
        return ts.pro_api(token)
    except Exception as exc:
        raise Unavailable(f"tushare 初始化失败: {exc}") from exc


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value) -> int | None:
    number = _num(value)
    return int(number) if number is not None else None


def _parse_day(raw: object) -> dt.date | None:
    text = str(raw or "").strip()
    if len(text) == 8 and text.isdigit():
        try:
            return dt.datetime.strptime(text, "%Y%m%d").date()
        except ValueError:
            return None
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def _classify_error(exc: Exception) -> SourceStatus:
    text = str(exc).lower()
    if "权限" in text or "积分" in text or "permission" in text or "token" in text:
        return "permission_denied"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "network_failed"


def _records(df) -> list[dict]:
    if df is None or len(df) == 0:
        return []
    return df.to_dict("records")


@dataclass(frozen=True)
class LimitEvent:
    """每日涨跌停微观结构（``limit_list_d``）。"""

    trade_date: dt.date
    ts_code: str
    name: str | None = None
    industry: str | None = None
    limit: str | None = None  # U=涨停 D=跌停 Z=炸板
    close: float | None = None
    pct_chg: float | None = None
    amount: float | None = None  # 成交额（元）
    limit_amount: float | None = None  # 板上成交额（元）
    fd_amount: float | None = None  # 封单金额（元）
    float_mv: float | None = None
    total_mv: float | None = None
    turnover_ratio: float | None = None
    first_time: str | None = None
    last_time: str | None = None
    open_times: int | None = None
    up_stat: str | None = None
    limit_times: int | None = None


@dataclass(frozen=True)
class HotMoneyFlow:
    """游资营业部买卖明细（``hm_detail``）。"""

    trade_date: dt.date
    ts_code: str
    hm_name: str
    hm_orgs: str | None = None
    buy_amount: float | None = None
    sell_amount: float | None = None
    net_amount: float | None = None


@dataclass(frozen=True)
class DragonTigerSummary:
    """龙虎榜每日明细汇总（``top_list``）。"""

    trade_date: dt.date
    ts_code: str
    name: str | None = None
    close: float | None = None
    pct_change: float | None = None
    turnover_rate: float | None = None
    amount: float | None = None
    l_buy: float | None = None
    l_sell: float | None = None
    l_amount: float | None = None
    net_amount: float | None = None
    net_rate: float | None = None
    amount_rate: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class InstitutionFlow:
    """龙虎榜机构/营业部席位明细（``top_inst``）。"""

    trade_date: dt.date
    ts_code: str
    exalter: str
    side: str | None = None  # 0=买入 1=卖出
    buy: float | None = None
    buy_rate: float | None = None
    sell: float | None = None
    sell_rate: float | None = None
    net_buy: float | None = None
    reason: str | None = None


@dataclass
class MicrostructureBundle:
    """单只股票在 ``as_of``（含近 ``lookback_days`` 窗口）的短线微观结构与龙虎榜聚合。"""

    ts_code: str
    as_of: dt.date
    limit_events: list[LimitEvent] = field(default_factory=list)
    hot_money: list[HotMoneyFlow] = field(default_factory=list)
    dragon_tiger: list[DragonTigerSummary] = field(default_factory=list)
    institutions: list[InstitutionFlow] = field(default_factory=list)
    observations: list[SourceObservation] = field(default_factory=list)
    failed_sources: list[str] = field(default_factory=list)

    def to_evidence(self) -> tuple[DbEvidence, ...]:
        """投影为带 ``EvidenceTier.PRIMARY`` 的结构化 ``DbEvidence``。"""
        out: list[DbEvidence] = []

        if self.limit_events:
            latest = self.limit_events[0]
            pairs = (
                ("limit_type", latest.limit, "涨跌停/炸板类型（U涨停/D跌停/Z炸板）"),
                ("fd_amount", latest.fd_amount, "封单金额（元，limit_list_d）"),
                ("open_times", latest.open_times, "盘中开板/炸板次数（limit_list_d）"),
                ("first_time", latest.first_time, "首次封板时间（limit_list_d）"),
                ("last_time", latest.last_time, "最后封板时间（limit_list_d）"),
                ("up_stat", latest.up_stat, "涨停统计（如 6/6，limit_list_d）"),
                ("limit_times", latest.limit_times, "连板数（limit_list_d）"),
            )
            for field_name, value, note in pairs:
                if value is not None and value != "":
                    out.append(
                        DbEvidence(
                            table="tushare.limit_list_d",
                            field=field_name,
                            value=value,
                            trade_date=latest.trade_date,
                            note=note,
                            source_tier=EvidenceTier.PRIMARY,
                        )
                    )

        if self.dragon_tiger:
            latest_dt = self.dragon_tiger[0]
            dt_pairs = (
                ("lhb_net_amount", latest_dt.net_amount, "龙虎榜净买入额（元，top_list）"),
                ("lhb_buy", latest_dt.l_buy, "龙虎榜买入额（元，top_list）"),
                ("lhb_sell", latest_dt.l_sell, "龙虎榜卖出额（元，top_list）"),
                ("lhb_net_rate", latest_dt.net_rate, "龙虎榜净买额占比（%，top_list）"),
                ("lhb_reason", latest_dt.reason, "上榜理由（top_list）"),
            )
            for field_name, value, note in dt_pairs:
                if value is not None and value != "":
                    out.append(
                        DbEvidence(
                            table="tushare.top_list",
                            field=field_name,
                            value=value,
                            trade_date=latest_dt.trade_date,
                            note=note,
                            source_tier=EvidenceTier.PRIMARY,
                        )
                    )

        if self.hot_money:
            latest_day = self.hot_money[0].trade_date
            same_day = [item for item in self.hot_money if item.trade_date == latest_day]
            net_sum = sum(item.net_amount or 0.0 for item in same_day)
            names = ", ".join(dict.fromkeys(item.hm_name for item in same_day[:6]))
            out.append(
                DbEvidence(
                    table="tushare.hm_detail",
                    field="hm_names",
                    value=names,
                    trade_date=latest_day,
                    note="上榜知名游资席位（hm_detail）",
                    source_tier=EvidenceTier.PRIMARY,
                )
            )
            out.append(
                DbEvidence(
                    table="tushare.hm_detail",
                    field="hm_net_amount",
                    value=round(net_sum, 2),
                    trade_date=latest_day,
                    note="游资净买入汇总（元，hm_detail）",
                    source_tier=EvidenceTier.PRIMARY,
                )
            )

        if self.institutions:
            latest_day = self.institutions[0].trade_date
            same_day = [item for item in self.institutions if item.trade_date == latest_day]
            inst_rows = [item for item in same_day if "机构专用" in item.exalter]
            if inst_rows:
                inst_net = sum(item.net_buy or 0.0 for item in inst_rows)
                out.append(
                    DbEvidence(
                        table="tushare.top_inst",
                        field="inst_seat_count",
                        value=len(inst_rows),
                        trade_date=latest_day,
                        note="机构专用席位出现次数（top_inst）",
                        source_tier=EvidenceTier.PRIMARY,
                    )
                )
                out.append(
                    DbEvidence(
                        table="tushare.top_inst",
                        field="inst_net_buy",
                        value=round(inst_net, 2),
                        trade_date=latest_day,
                        note="机构专用席位净买入汇总（元，top_inst）",
                        source_tier=EvidenceTier.PRIMARY,
                    )
                )

        return tuple(out)


def _record_obs(
    bundle: MicrostructureBundle,
    source: str,
    *,
    raw_count: int,
    item_count: int,
    detail: str | None = None,
) -> None:
    if item_count > 0:
        status: SourceStatus = "success_nonempty"
    elif raw_count > 0:
        status = "date_filtered_empty"
    else:
        status = "success_empty"
    bundle.observations.append(
        SourceObservation(
            source=source,
            status=status,
            item_count=item_count,
            raw_count=raw_count,
            as_of=bundle.as_of,
            detail=detail,
        )
    )


def collect(
    ts_code: str,
    as_of: dt.date,
    *,
    lookback_days: int = 5,
    pro=None,
) -> MicrostructureBundle:
    """抓取单只股票截至 ``as_of``（含近 ``lookback_days`` 日）的涨停微观结构与龙虎榜。

    严格遵守 ``trade_date <= as_of``，绝不返回未来交易日数据。
    """
    bundle = MicrostructureBundle(ts_code=ts_code, as_of=as_of)
    if pro is None:
        try:
            pro = _pro()
        except Unavailable as exc:
            for source in (
                "tushare.limit_list_d",
                "tushare.hm_detail",
                "tushare.top_list",
                "tushare.top_inst",
            ):
                bundle.failed_sources.append(source)
                bundle.observations.append(
                    SourceObservation(
                        source=source,
                        status="unavailable",
                        as_of=as_of,
                        detail=str(exc),
                    )
                )
            return bundle

    start = as_of - dt.timedelta(days=max(1, lookback_days))
    start_s, end_s = _d(start), _d(as_of)

    # 1. limit_list_d（封单/开板/首次封板时间/连板统计）
    try:
        rows = _records(pro.limit_list_d(ts_code=ts_code, start_date=start_s, end_date=end_s))
        kept: list[LimitEvent] = []
        for r in rows[:MAX_ROWS_PER_SOURCE]:
            day = _parse_day(r.get("trade_date"))
            if day is None or day > as_of:
                continue
            kept.append(
                LimitEvent(
                    trade_date=day,
                    ts_code=str(r.get("ts_code") or ts_code),
                    name=r.get("name") or None,
                    industry=r.get("industry") or None,
                    limit=r.get("limit") or None,
                    close=_num(r.get("close")),
                    pct_chg=_num(r.get("pct_chg")),
                    amount=_num(r.get("amount")),
                    limit_amount=_num(r.get("limit_amount")),
                    fd_amount=_num(r.get("fd_amount")),
                    float_mv=_num(r.get("float_mv")),
                    total_mv=_num(r.get("total_mv")),
                    turnover_ratio=_num(r.get("turnover_ratio")),
                    first_time=str(r.get("first_time") or "") or None,
                    last_time=str(r.get("last_time") or "") or None,
                    open_times=_int(r.get("open_times")),
                    up_stat=str(r.get("up_stat") or "") or None,
                    limit_times=_int(r.get("limit_times")),
                )
            )
        kept.sort(key=lambda item: item.trade_date, reverse=True)
        bundle.limit_events = kept
        _record_obs(bundle, "tushare.limit_list_d", raw_count=len(rows), item_count=len(kept))
    except Exception as exc:  # noqa: BLE001 — tushare SDK raises heterogeneous exceptions
        bundle.failed_sources.append("tushare.limit_list_d")
        bundle.observations.append(
            SourceObservation(
                source="tushare.limit_list_d",
                status=_classify_error(exc),
                as_of=as_of,
                detail=str(exc)[:180],
            )
        )

    # 2. hm_detail（游资每日明细）
    try:
        rows = _records(pro.hm_detail(ts_code=ts_code, start_date=start_s, end_date=end_s))
        kept_hm: list[HotMoneyFlow] = []
        for r in rows[:MAX_ROWS_PER_SOURCE]:
            day = _parse_day(r.get("trade_date"))
            if day is None or day > as_of:
                continue
            hm_name = str(r.get("hm_name") or "").strip()
            if not hm_name:
                continue
            kept_hm.append(
                HotMoneyFlow(
                    trade_date=day,
                    ts_code=str(r.get("ts_code") or ts_code),
                    hm_name=hm_name,
                    hm_orgs=str(r.get("hm_orgs") or "") or None,
                    buy_amount=_num(r.get("buy_amount")),
                    sell_amount=_num(r.get("sell_amount")),
                    net_amount=_num(r.get("net_amount")),
                )
            )
        kept_hm.sort(key=lambda item: (item.trade_date, abs(item.net_amount or 0.0)), reverse=True)
        bundle.hot_money = kept_hm
        _record_obs(bundle, "tushare.hm_detail", raw_count=len(rows), item_count=len(kept_hm))
    except Exception as exc:  # noqa: BLE001 — tushare SDK raises heterogeneous exceptions
        bundle.failed_sources.append("tushare.hm_detail")
        bundle.observations.append(
            SourceObservation(
                source="tushare.hm_detail",
                status=_classify_error(exc),
                as_of=as_of,
                detail=str(exc)[:180],
            )
        )

    # 3. top_list（龙虎榜每日明细；按 as_of 单日查询）
    try:
        rows = _records(pro.top_list(trade_date=end_s, ts_code=ts_code))
        kept_dt: list[DragonTigerSummary] = []
        for r in rows[:MAX_ROWS_PER_SOURCE]:
            day = _parse_day(r.get("trade_date"))
            if day is None or day > as_of:
                continue
            kept_dt.append(
                DragonTigerSummary(
                    trade_date=day,
                    ts_code=str(r.get("ts_code") or ts_code),
                    name=r.get("name") or None,
                    close=_num(r.get("close")),
                    pct_change=_num(r.get("pct_change")),
                    turnover_rate=_num(r.get("turnover_rate")),
                    amount=_num(r.get("amount")),
                    l_buy=_num(r.get("l_buy")),
                    l_sell=_num(r.get("l_sell")),
                    l_amount=_num(r.get("l_amount")),
                    net_amount=_num(r.get("net_amount")),
                    net_rate=_num(r.get("net_rate")),
                    amount_rate=_num(r.get("amount_rate")),
                    reason=str(r.get("reason") or "") or None,
                )
            )
        kept_dt.sort(key=lambda item: item.trade_date, reverse=True)
        bundle.dragon_tiger = kept_dt
        _record_obs(bundle, "tushare.top_list", raw_count=len(rows), item_count=len(kept_dt))
    except Exception as exc:  # noqa: BLE001 — tushare SDK raises heterogeneous exceptions
        bundle.failed_sources.append("tushare.top_list")
        bundle.observations.append(
            SourceObservation(
                source="tushare.top_list",
                status=_classify_error(exc),
                as_of=as_of,
                detail=str(exc)[:180],
            )
        )

    # 4. top_inst（龙虎榜机构/席位明细；按 as_of 单日查询）
    try:
        rows = _records(pro.top_inst(trade_date=end_s, ts_code=ts_code))
        kept_inst: list[InstitutionFlow] = []
        for r in rows[:MAX_ROWS_PER_SOURCE]:
            day = _parse_day(r.get("trade_date"))
            if day is None or day > as_of:
                continue
            exalter = str(r.get("exalter") or "").strip()
            if not exalter:
                continue
            kept_inst.append(
                InstitutionFlow(
                    trade_date=day,
                    ts_code=str(r.get("ts_code") or ts_code),
                    exalter=exalter,
                    side=str(r.get("side") or "") or None,
                    buy=_num(r.get("buy")),
                    buy_rate=_num(r.get("buy_rate")),
                    sell=_num(r.get("sell")),
                    sell_rate=_num(r.get("sell_rate")),
                    net_buy=_num(r.get("net_buy")),
                    reason=str(r.get("reason") or "") or None,
                )
            )
        kept_inst.sort(key=lambda item: (item.trade_date, abs(item.net_buy or 0.0)), reverse=True)
        bundle.institutions = kept_inst
        _record_obs(bundle, "tushare.top_inst", raw_count=len(rows), item_count=len(kept_inst))
    except Exception as exc:  # noqa: BLE001 — tushare SDK raises heterogeneous exceptions
        bundle.failed_sources.append("tushare.top_inst")
        bundle.observations.append(
            SourceObservation(
                source="tushare.top_inst",
                status=_classify_error(exc),
                as_of=as_of,
                detail=str(exc)[:180],
            )
        )

    return bundle
