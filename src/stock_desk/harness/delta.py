"""Deterministic, point-in-time investor review classification."""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from stock_desk.contracts import DbEvidence

_FAST_ALIASES = {
    "close_qfq": "close",
    "current_pe": "pe_ttm",
    "fund_pe_ttm": "pe_ttm",
    "fund_pb": "pb",
    "fund_dv_ttm_pct": "dv_ttm",
    "fund_pe_quantile_5y": "pe_quantile_5y",
    "fund_pb_quantile_5y": "pb_quantile_5y",
    "fund_fcf_yield_pct": "fcf_yield_pct",
    "fund_fcf_ttm_yield_pct": "fcf_ttm_yield_pct",
    "fund_peg": "peg",
    "fund_total_mv_wan": "total_mv_wan",
}
_MARKET_STRUCTURE = (
    "max_board",
    "board_height",
    "mkt_limit_up_count",
    "mkt_max_board",
    "recent_lu_count",
)
_VALUATION_FIELDS = (
    "pe_ttm",
    "pb",
    "pe_quantile_5y",
    "pb_quantile_5y",
    "dv_ttm",
    "fcf_yield_pct",
    "fcf_ttm_yield_pct",
    "peg",
)
_FAST_FIELDS = frozenset(
    {
        "close",
        "pct_chg",
        "turnover_rate",
        "volume_ratio",
        "pe_ttm",
        "pe_quantile_5y",
        "pb",
        "pb_quantile_5y",
        "dv_ttm",
        "mkt_phase",
        *_MARKET_STRUCTURE,
        *_FAST_ALIASES,
        *_FAST_ALIASES.values(),
    }
)
_ANNOUNCEMENT_PREFIXES = ("sentiment_item_", "search_hit_", "fetched_page_")
REVIEW_FACT = "harness_investor_review"
_SLOW_FIELDS = frozenset(
    {
        "end_date",
        "ann_date",
        "fund_period",
        "fund_announce",
        "roe",
        "netprofit",
        "net_profit",
        "revenue",
        "gross_margin",
        "debt_to_assets",
        "fcf",
        "fcf_ttm",
        "fcf_annual_latest",
        "fcf_5y_sum",
        "dividend_years",
        "net_margin",
        "sector_archetype",
        "quality_screen_status",
        "valuation_channel",
        "quality_screen_passed",
        "theme_is_mainline",
        "theme_matched",
        "rebound_confirmed",
        "roe_10y_avg",
        "fcf_value",
        "operating_cash_flow",
        "capital_expenditure",
        "roe_5y",
        "roe_5y_pass_cnt",
        "dividends_implemented",
        "ni_cagr_pct",
        "interest_coverage",
        "gross_margin_avg",
        "ocf_to_ni_5y",
        "net_margin_avg",
        "share_expansion_5y_pct",
    }
)


@dataclass(frozen=True)
class PriorReview:
    as_of: dt.date
    event_id: str
    stance: str
    conviction: int
    thesis: str
    evidence: tuple[DbEvidence, ...]
    pool_member: bool | None = None
    review_mode: Literal["full", "incremental"] = "full"


@dataclass(frozen=True)
class DeltaResult:
    review_mode: Literal["full", "incremental", "carry_forward"]
    reasons: tuple[str, ...]
    slow_fingerprint: str
    prior_review: dict[str, Any] | None
    fast_deltas: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "review_mode": self.review_mode,
            "reasons": list(self.reasons),
            "slow_fingerprint": self.slow_fingerprint,
            "prior_review": self.prior_review,
            "fast_deltas": self.fast_deltas,
        }


class DeltaEvaluator:
    """Compare assigned evidence against the latest prior full investor review."""

    def __init__(
        self,
        *,
        stale_after: int = 14,
        price_threshold: float = 0.03,
        valuation_threshold: float = 0.05,
    ):
        self.stale_after = stale_after
        self.price_threshold = price_threshold
        self.valuation_threshold = valuation_threshold

    @staticmethod
    def _visible(evidence: tuple[DbEvidence, ...], as_of: dt.date) -> tuple[DbEvidence, ...]:
        return tuple(
            fact
            for fact in evidence
            if fact.trade_date <= as_of
            and (fact.published_at is None or fact.published_at <= as_of)
        )

    @staticmethod
    def _is_announcement(field: str) -> bool:
        return (
            field.startswith(_ANNOUNCEMENT_PREFIXES) or "announcement" in field or "news" in field
        )

    @staticmethod
    def _is_slow_field(field: str) -> bool:
        return (
            field in _SLOW_FIELDS
            or (field.startswith("fund_") and field not in _FAST_FIELDS)
            or DeltaEvaluator._is_announcement(field)
        )

    @staticmethod
    def _slow_values(evidence: tuple[DbEvidence, ...]) -> list[tuple[str, Any]]:
        rows = []
        for fact in evidence:
            field = fact.field.lower()
            if DeltaEvaluator._is_slow_field(field):
                rows.append(
                    (
                        field,
                        {
                            "table": fact.table,
                            "value": fact.value,
                            "published_at": fact.published_at.isoformat()
                            if fact.published_at
                            else None,
                            "source_refs": sorted(fact.source_refs)
                            if DeltaEvaluator._is_announcement(field)
                            else (),
                        },
                    )
                )
        return sorted(
            rows,
            key=lambda item: (
                item[0],
                json.dumps(item[1], sort_keys=True, separators=(",", ":"), default=str),
            ),
        )

    @classmethod
    def fingerprint(cls, evidence: tuple[DbEvidence, ...], *, pool_member: bool = False) -> str:
        canonical = json.dumps(
            {"facts": cls._slow_values(evidence), "pool_member": pool_member},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return sha256(canonical.encode()).hexdigest()

    @staticmethod
    def _fast(evidence: tuple[DbEvidence, ...]) -> dict[str, Any]:
        selected = {}
        for fact in evidence:
            field = fact.field.lower()
            if field in _FAST_FIELDS or field.startswith("overnight_"):
                key = _FAST_ALIASES.get(field, field)
                rank = (
                    fact.trade_date,
                    2 if field == "close_qfq" else int(field == key),
                    fact.published_at or dt.date.min,
                    fact.table,
                    json.dumps(fact.value, sort_keys=True, default=str),
                )
                previous = selected.get(key)
                if previous is None or rank > previous[0]:
                    selected[key] = (rank, fact.value)
        return {key: value for key, (_, value) in selected.items()}

    @staticmethod
    def _number(value: Any) -> float | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None

    def evaluate(
        self,
        ts_code: str,
        as_of: dt.date,
        current: tuple[DbEvidence, ...],
        *,
        prior: PriorReview | None,
        latest_review: PriorReview | None = None,
        exposed: bool = False,
        prior_actionable: bool = False,
        enabled: bool = True,
        pool_member: bool = False,
    ) -> DeltaResult:
        current = self._visible(current, as_of)
        fingerprint = self.fingerprint(current, pool_member=pool_member)
        if prior is not None and prior.as_of >= as_of:
            return DeltaResult("full", ("prior_review_in_future",), fingerprint, None, {})
        prior_evidence = self._visible(prior.evidence, prior.as_of) if prior is not None else ()
        previous_fast = self._fast(prior_evidence)
        prior_meta = None
        if prior is not None:
            prior_meta = {
                "as_of": prior.as_of.isoformat(),
                "event_id": prior.event_id,
                "stance": prior.stance,
                "conviction": prior.conviction,
                "summary_excerpt": prior.thesis[:240],
                "close": previous_fast.get("close"),
                "pe_ttm": previous_fast.get("pe_ttm"),
                "pb": previous_fast.get("pb"),
            }
        if not enabled:
            return DeltaResult("full", ("delta_disabled",), fingerprint, prior_meta, {})
        if prior is None:
            return DeltaResult("full", ("new",), fingerprint, None, {})

        fast = self._fast(current)
        deltas: dict[str, Any] = {}
        reasons = []
        for field, threshold, trigger in (
            ("close", self.price_threshold, "price_move_exceeded"),
            *(
                (field, self.valuation_threshold, "valuation_move_exceeded")
                for field in _VALUATION_FIELDS
            ),
            ("turnover_rate", 0.20, "microstructure_move_exceeded"),
            ("volume_ratio", 0.20, "microstructure_move_exceeded"),
        ):
            value = self._number(fast.get(field))
            old_value = self._number(previous_fast.get(field))
            delta = (
                ((value - old_value) / abs(old_value))
                if value is not None and old_value not in (None, 0)
                else None
            )
            deltas[f"{field}_pct_delta"] = delta
            threshold_reached = delta is not None and (
                abs(delta) >= threshold or math.isclose(abs(delta), threshold)
            )
            if threshold_reached or (old_value == 0 and value not in (0, None)):
                reasons.append(trigger)
            elif value is not None and old_value is None:
                reasons.append("fast_variable_added")
            elif value is None and old_value is not None:
                reasons.append("fast_variable_missing")
        daily_change = self._number(fast.get("pct_chg"))
        deltas["pct_chg"] = daily_change
        if daily_change is not None and abs(daily_change) >= self.price_threshold * 100:
            reasons.append("price_move_exceeded")
        phase_changed = (
            "mkt_phase" in fast
            and "mkt_phase" in previous_fast
            and fast["mkt_phase"] != previous_fast["mkt_phase"]
        )
        deltas["mkt_phase_changed"] = phase_changed
        if phase_changed:
            reasons.append("market_phase_changed")
        if ("mkt_phase" in fast) != ("mkt_phase" in previous_fast):
            reasons.append(
                "fast_variable_added" if "mkt_phase" in fast else "fast_variable_missing"
            )
        overnight_changes = {
            field
            for field in fast.keys() & previous_fast.keys()
            if field.startswith("overnight_") and fast[field] != previous_fast[field]
        }
        if overnight_changes:
            reasons.append("overnight_market_changed")
        if any(fast.get(field) != previous_fast.get(field) for field in _MARKET_STRUCTURE):
            reasons.append("market_structure_changed")

        # Pool membership is a slow variable, while market and valuation fields
        # are deliberately excluded from the fingerprint and compared below.
        prior_slow = self.fingerprint(
            prior_evidence,
            pool_member=pool_member if prior.pool_member is None else prior.pool_member,
        )
        if fingerprint != prior_slow:
            reasons.append("slow_fingerprint_changed")
            if any(
                self._is_announcement(fact.field.lower())
                and (fact.published_at or fact.trade_date) > prior.as_of
                for fact in current
            ):
                reasons.append("new_announcements")

        latest_full = latest_review or prior
        age = (as_of - latest_full.as_of).days
        if age < 0:
            return DeltaResult("full", ("prior_review_in_future",), fingerprint, prior_meta, deltas)
        if age > self.stale_after or latest_full.review_mode != "full":
            return DeltaResult("full", ("stale",), fingerprint, prior_meta, deltas)
        if exposed:
            return DeltaResult("full", ("has_exposure",), fingerprint, prior_meta, deltas)
        if prior.stance == "bullish":
            return DeltaResult("full", ("prior_bullish",), fingerprint, prior_meta, deltas)
        if prior_actionable:
            return DeltaResult("full", ("prior_actionable",), fingerprint, prior_meta, deltas)
        if reasons:
            return DeltaResult(
                "incremental", tuple(dict.fromkeys(reasons)), fingerprint, prior_meta, deltas
            )
        if prior.stance in {"neutral", "bearish"}:
            return DeltaResult("carry_forward", (), fingerprint, prior_meta, deltas)
        return DeltaResult("full", ("prior_stance_not_carryable",), fingerprint, prior_meta, deltas)
