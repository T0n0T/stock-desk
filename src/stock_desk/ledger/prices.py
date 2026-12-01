"""Read unadjusted closes for the valuation day from stock-cache."""

from datetime import date
from pathlib import Path

import duckdb

from stock_desk.ledger.models import PRICES
from stock_desk.research import stock_cache


def closing_prices(path: Path, day: date, symbols: list[str]):
    if not symbols:
        return {}
    try:
        with stock_cache.connect(path) as con:
            rows = con.execute(
                "SELECT ts_code, close FROM stock_stk_factor_pro "
                "WHERE trade_date=? AND ts_code IN (SELECT unnest(?))",
                [day, symbols],
            ).fetchall()
    except (duckdb.Error, stock_cache.DataLayerError) as error:
        raise ValueError(f"cannot read stock-cache closes: {error}") from error
    if len(dict(rows)) != len(rows):
        raise ValueError("duplicate stock-cache closes for valuation date")
    return PRICES.validate_python(dict(rows))
