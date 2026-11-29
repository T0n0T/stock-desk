import datetime as dt
import json
import sqlite3
from decimal import Decimal

import pytest

from qr.cli import main
from qr.investor.models import InvestorScope
from qr.investor.schema import upgrade
from qr.investor.tools import InvestorTools
from qr.ledger.models import CashFlow, PaperFill
from qr.ledger.service import PaperLedger
from qr.router.models import InvestorDefinition, PerformanceSnapshot
from qr.router.state import SCHEMA, StateStore

DAY = dt.date(2026, 11, 24)
NEXT = DAY + dt.timedelta(days=1)
CODE = "600519.SH"
SCOPE = InvestorScope(investor="buffett", account_id="paper", strategy_version="1")


def flow(day=DAY, amount=1000, **kwargs):
    return CashFlow(trade_date=day, amount=amount, **kwargs)


def fill(day=DAY, action="buy", quantity=10, price=20, **kwargs):
    return PaperFill(
        trade_date=day, ts_code=CODE, action=action, quantity=quantity, price=price, **kwargs
    )


def test_v2_read_only_and_upgrade(tmp_path):
    path = tmp_path / "v2.db"
    with sqlite3.connect(path) as con:
        con.executescript(SCHEMA)
        upgrade(con)
    before = path.read_bytes()
    with StateStore(path, read_only=True) as store:
        assert PaperLedger(store).state(SCOPE, DAY) is None
        assert store.con.execute("SELECT version FROM metadata").fetchone() == (2,)
    assert path.read_bytes() == before
    with StateStore(path) as store:
        assert store.con.execute("SELECT version FROM metadata").fetchone() == (3,)
        PaperLedger(store).cash(SCOPE, flow(), key="init")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            store.con.execute("DELETE FROM paper_events")


def test_share_accounting_and_historical_isolation(tmp_path):
    with StateStore(tmp_path / "state.db") as store:
        ledger = PaperLedger(store)
        ledger.cash(SCOPE, flow(), key="init")
        ledger.fill(SCOPE, fill(), key="buy")
        assert ledger.state(SCOPE, DAY).equity is None
        assert ledger.mark_to_market(SCOPE, DAY, {CODE: 20}).unit_nav == 1
        ledger.cash(SCOPE, flow(NEXT, 510), key="deposit", prices={CODE: 22})
        ledger.cash(SCOPE, flow(NEXT, -255), key="withdraw", prices={CODE: 22})
        assert ledger.mark_to_market(SCOPE, NEXT, {CODE: 22}).unit_nav == 1.02
        assert ledger.state(SCOPE, NEXT).shares == 1250
        assert ledger.state(SCOPE, DAY).cash == 800
        assert ledger.state(SCOPE, DAY).positions[0].sellable_quantity == 0
        assert ledger.state(SCOPE, NEXT).positions[0].sellable_quantity == 10
        assert ledger.state(SCOPE, DAY - dt.timedelta(days=1)) is None
        for field in ("investor", "account_id", "strategy_version"):
            assert ledger.state(SCOPE.model_copy(update={field: "other"}), NEXT) is None


def test_fill_constraints_and_atomic_idempotency(tmp_path):
    with StateStore(tmp_path / "state.db") as store:
        ledger = PaperLedger(store)
        ledger.cash(SCOPE, flow(), key="init")
        with pytest.raises(ValueError, match="cash"):
            ledger.fill(SCOPE, fill(quantity=51), key="buy")
        recorded = ledger.fill(SCOPE, fill(fee="0.10"), key="buy")
        assert ledger.fill(SCOPE, fill(fee="0.10"), key="buy") == recorded
        with pytest.raises(ValueError, match="conflict"):
            ledger.fill(SCOPE, fill(), key="buy")
        with pytest.raises(ValueError, match=r"T\+1"):
            ledger.fill(SCOPE, fill(action="exit"), key="sell")
        with pytest.raises(ValueError, match="holdings"):
            ledger.fill(SCOPE, fill(NEXT, action="reduce", quantity=11), key="sell")
        ledger.fill(SCOPE, fill(NEXT, action="exit", stamp_tax="0.05"), key="sell")
        assert ledger.state(SCOPE, NEXT).cash == Decimal("999.85")
        assert ledger.state(SCOPE, DAY).positions[0].quantity == 10
        mark = ledger.mark_to_market(SCOPE, NEXT, {})
        assert ledger.mark_to_market(SCOPE, NEXT, {}) == mark
        with pytest.raises(ValueError, match="conflict"):
            ledger.mark_to_market(SCOPE, NEXT, {CODE: 21})
        with pytest.raises(ValueError, match="closed|chronological"):
            ledger.cash(SCOPE, flow(DAY), key="backdated")
        assert ledger.mark_to_market(SCOPE, DAY, {CODE: 20}, dry_run=True).unit_nav == 0.9999
        assert ledger.state(SCOPE, DAY).unit_nav is None


def test_paper_mark_keeps_legacy_snapshot_and_backtest_isolated(tmp_path):
    definition = InvestorDefinition(**SCOPE.model_dump(), display_name="Buffett")
    with StateStore(tmp_path / "state.db") as store:
        ledger = PaperLedger(store)
        ledger.cash(SCOPE, flow(), key="init")
        existing = PerformanceSnapshot(
            **SCOPE.model_dump(),
            trade_date=DAY,
            unit_nav=2,
            cash=2000,
            equity=2000,
            source="backtest",
            source_ref="fixture",
        )
        store.import_snapshots([existing])
        assert store.snapshots(definition, DAY) == []
        paper = ledger.mark_to_market(SCOPE, DAY, {})
        legacy = existing.model_copy(update={"source": "paper", "trade_date": NEXT})
        store.import_snapshots([legacy])
        for dry_run in (False, True):
            with pytest.raises(ValueError, match="snapshot conflict"):
                ledger.mark_to_market(SCOPE, NEXT, {}, dry_run=dry_run)
        assert store.snapshots(definition, NEXT) == [paper, legacy]
        assert store.con.execute("SELECT count(*) FROM paper_marks").fetchone() == (1,)
        ledger.cash(SCOPE, flow(NEXT, 200), key="deposit-after-failed-mark")


def test_investor_reads_own_ledger_and_archives_symbol_position(tmp_path):
    definition = InvestorDefinition(**SCOPE.model_dump(), display_name="Buffett")
    now = dt.datetime.combine(NEXT, dt.time(16), dt.UTC)
    other_code = "000001.SZ"
    with StateStore(tmp_path / "state.db") as store:
        tools = InvestorTools(definition, NEXT, store, clock=lambda: now)
        assert tools.state().account.position_known is False
        ledger = PaperLedger(store)
        ledger.cash(SCOPE, flow(), key="init")
        ledger.fill(SCOPE, fill(), key="buy")
        ledger.mark_to_market(SCOPE, NEXT, {CODE: 19})
        account = tools.state().account
        assert account.cash == 800 and account.equity == 990 and account.nav_known
        assert account.positions[0].sellable_quantity == 10
        reduce = tools.record_action(CODE, "reduce", "减仓", idempotency_key="reduce")
        blocked = tools.check_action(other_code, "exit", "无仓", idempotency_key="exit")
        assert (
            next(rule for rule in reduce.check.results if rule.rule_id == "common.position").status
            == "pass"
        )
        assert (
            next(rule for rule in blocked.results if rule.rule_id == "common.position").status
            == "fail"
        )
        assert blocked.status == "blocked"


def test_cli_dry_run_and_exact_unadjusted_cache_close(tmp_path, capsys):
    import duckdb

    path = tmp_path / "ledger" / "state.db"
    cache = tmp_path / "cache.duckdb"
    with duckdb.connect(str(cache)) as con:
        con.execute(
            "CREATE TABLE stock_stk_factor_pro (ts_code VARCHAR, trade_date DATE, "
            "close DOUBLE, close_qfq DOUBLE)"
        )
        con.executemany(
            "INSERT INTO stock_stk_factor_pro VALUES (?,?,?,?)",
            [
                (CODE, DAY, 20.0, 5.0),
                (CODE, NEXT, 22.0, 6.0),
            ],
        )

    def invoke(operation, *args, day=DAY):
        assert (
            main(
                [
                    "ledger",
                    operation,
                    "--state-db",
                    str(path),
                    "--investor",
                    SCOPE.investor,
                    "--account-id",
                    SCOPE.account_id,
                    "--date",
                    str(day),
                    *args,
                ]
            )
            == 0
        )
        return json.loads(capsys.readouterr().out)

    invoke("init", "--key", "init", "--amount", "1000", "--dry-run")
    assert not path.parent.exists()
    assert invoke("state") is None
    invoke("init", "--key", "init", "--amount", "1000")
    invoke(
        "fill",
        "--key",
        "buy",
        "--code",
        CODE,
        "--action",
        "buy",
        "--quantity",
        "10",
        "--price",
        "20",
    )
    assert invoke("mark-to-market", "--stock-cache", str(cache), "--dry-run")["unit_nav"] == 1
    assert invoke("state")["equity"] is None
    assert invoke("mark-to-market", "--stock-cache", str(cache))["unit_nav"] == 1
    assert invoke("mark-to-market", "--stock-cache", str(cache), day=NEXT)["unit_nav"] == 1.02
    assert Decimal(invoke("state")["unit_nav"]) == 1
