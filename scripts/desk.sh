#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${ROOT_DIR}/.venv/bin/python"

# 自动加载仓库根目录 .env（仅补全未设置的变量，不覆盖外部已显式传入的环境变量）
load_dotenv_file() {
  local env_file="${ROOT_DIR}/.env"
  case "${STOCK_DESK_NO_DOTENV:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
  esac
  [[ -f "${env_file}" ]] || return 0
  local line key val
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$''}"
    [[ "${line}" =~ ^[[:space:]]*$ ]] && continue
    [[ "${line}" =~ ^[[:space:]]*# ]] && continue
    line="${line#export }"
    [[ "${line}" == *=* ]] || continue
    key="${line%%=*}"
    val="${line#*=}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    if [[ ${#val} -ge 2 ]]; then
      if [[ "${val:0:1}" == '"' && "${val: -1}" == '"' ]]; then
        val="${val:1:${#val}-2}"
      elif [[ "${val:0:1}" == "'" && "${val: -1}" == "'" ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi
    if [[ -z "${!key:-}" ]]; then
      export "${key}=${val}"
    fi
  done < "${env_file}"
}
load_dotenv_file

STATE_DB="${STOCK_DESK_STATE_DB:-${ROOT_DIR}/data/router_state.sqlite3}"
BROKER_DB="${STOCK_DESK_BROKER_DB:-${ROOT_DIR}/data/broker_state.sqlite3}"
EVOLUTION_DB="${STOCK_DESK_EVOLUTION_DB:-${ROOT_DIR}/data/evolution_state.sqlite3}"
STOCK_CACHE="${STOCK_DESK_CACHE_DB:-/home/pi/Documents/agents/stock-cache/runtime/stock-cache.duckdb}"
INVESTORS=(buffett yangjia zuoshou)

usage() {
  cat <<'EOF'
Stock-Desk 日常运维快捷脚本

用法:
  ./scripts/desk.sh premarket [YYYY-MM-DD] [额外 run-harness 参数...]
  ./scripts/desk.sh daily     [YYYY-MM-DD] [额外 run-harness 参数...]
  ./scripts/desk.sh mark      [YYYY-MM-DD] [额外 ledger 参数...]
  ./scripts/desk.sh status    [YYYY-MM-DD]
  ./scripts/desk.sh cancel    <investor> <order_id> [YYYY-MM-DD] [reason]
  ./scripts/desk.sh review    [YYYY-MM-DD] [额外 run-harness 参数...]
  ./scripts/desk.sh test

说明:
  - 日期省略时默认取今天 (YYYY-MM-DD)；历史日期会自动附加 --temporary-replay。
  - daily 会自动:
      1) 从 stock-cache 导出当日挂单标的的不复权行情 JSON（如有挂单）
      2) 执行 run-harness（默认开启 --submit-broker-orders --tacit-review-approval --pause-on-review-required）
      3) 遇到 review_required 交易审计时以退出码 2 暂停等待复核；可传 --no-pause 跳过暂停
  - run-harness 默认并行执行每日投资人并启用 delta review；可附加 --no-parallel-investors 或 --disable-delta-cache
  - 环境变量覆盖库路径:
      STOCK_DESK_STATE_DB / STOCK_DESK_BROKER_DB / STOCK_DESK_EVOLUTION_DB / STOCK_DESK_CACHE_DB

示例:
  ./scripts/desk.sh premarket 2026-12-02
  ./scripts/desk.sh daily 2026-12-02
  ./scripts/desk.sh daily 2026-12-02 --dry-run
  ./scripts/desk.sh mark 2026-12-02
  ./scripts/desk.sh status 2026-12-02
  ./scripts/desk.sh cancel buffett order-xxx 2026-12-02 "人工复核否决"
EOF
}

run_cli() {
  PYTHONPATH="${ROOT_DIR}/src" "${PYTHON}" -m stock_desk.cli "$@"
}

is_date() {
  [[ "${1:-}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]
}

replay_flag_for() {
  local day="$1"
  local today
  today="$(date +%F)"
  if [[ "${day}" < "${today}" ]]; then
    echo "--temporary-replay"
  fi
}

export_working_bars() {
  local day="$1"
  local out_file="$2"
  PYTHONPATH="${ROOT_DIR}/src" "${PYTHON}" - "${day}" "${BROKER_DB}" "${STOCK_CACHE}" "${out_file}" <<'PY'
import datetime as dt
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb
from stock_desk.broker.store import BrokerStore

day = dt.date.fromisoformat(sys.argv[1])
broker_db = Path(sys.argv[2])
cache_db = Path(sys.argv[3])
out_file = Path(sys.argv[4])

symbols = set()
if broker_db.exists():
    with BrokerStore(broker_db, read_only=True) as store:
        symbols = {o.ts_code for o in store.orders(day) if o.is_working}

if not symbols:
    sys.exit(0)

if not cache_db.exists():
    print(f"[desk.sh] 警告: stock-cache 不存在 ({cache_db})，跳过自动导出行情", file=sys.stderr)
    sys.exit(0)

def _limit_ratio(ts_code: str, name: str | None) -> Decimal:
    if name and "ST" in name.upper():
        return Decimal("0.05")
    if ts_code.startswith(("300", "301", "688", "689")):
        return Decimal("0.20")
    if ts_code.endswith(".BJ"):
        return Decimal("0.30")
    return Decimal("0.10")

bars = {}
with duckdb.connect(str(cache_db), read_only=True) as con:
    names = {}
    has_basic = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'stock_basic'"
    ).fetchone()[0]
    if has_basic:
        for ts_code, name in con.execute(
            "SELECT ts_code, name FROM stock_basic WHERE ts_code IN (SELECT unnest(?))",
            [sorted(symbols)],
        ).fetchall():
            names[ts_code] = name
    rows = con.execute(
        """
        SELECT ts_code, open, high, low, close, pre_close, vol
        FROM stock_stk_factor_pro
        WHERE trade_date = ? AND ts_code IN (SELECT unnest(?))
        """,
        [day, sorted(symbols)],
    ).fetchall()
    cent = Decimal("0.01")
    for ts_code, op, hi, lo, cl, pre_cl, vol in rows:
        if None in (op, hi, lo, cl, vol):
            continue
        item = {
            "open": str(op),
            "high": str(hi),
            "low": str(lo),
            "close": str(cl),
            "volume": str(vol),
        }
        if pre_cl is not None and pre_cl > 0:
            ratio = _limit_ratio(ts_code, names.get(ts_code))
            base = Decimal(str(pre_cl))
            item["limit_up"] = str((base * (Decimal(1) + ratio)).quantize(cent, rounding=ROUND_HALF_UP))
            item["limit_down"] = str((base * (Decimal(1) - ratio)).quantize(cent, rounding=ROUND_HALF_UP))
        bars[ts_code] = item

if bars:
    out_file.write_text(json.dumps(bars, ensure_ascii=False), encoding="utf-8")
    print(f"[desk.sh] 已导出 {len(bars)} 只挂单标的的 {day} 行情 -> {out_file}", file=sys.stderr)
PY
}

cmd="${1:-help}"
shift || true

case "${cmd}" in
  help|-h|--help)
    usage
    ;;

  premarket)
    if is_date "${1:-}"; then
      DAY="$1"; shift
    else
      DAY="$(date +%F)"
    fi
    EXTRA=()
    [[ -n "$(replay_flag_for "${DAY}")" ]] && EXTRA+=("--temporary-replay")
    run_cli run-harness \
      --date "${DAY}" \
      --mode premarket \
      --state-db "${STATE_DB}" \
      --broker-db "${BROKER_DB}" \
      "${EXTRA[@]}" "$@"
    ;;

  daily)
    if is_date "${1:-}"; then
      DAY="$1"; shift
    else
      DAY="$(date +%F)"
    fi
    EXTRA=()
    PAUSE_FLAG=("--pause-on-review-required")
    PASS_ARGS=()
    for arg in "$@"; do
      if [[ "${arg}" == "--no-pause" ]]; then
        PAUSE_FLAG=()
      else
        PASS_ARGS+=("${arg}")
      fi
    done
    [[ -n "$(replay_flag_for "${DAY}")" ]] && EXTRA+=("--temporary-replay")

    TMP_BARS="$(mktemp /tmp/opencode/stock-desk-bars-XXXXXX.json 2>/dev/null || mktemp /tmp/stock-desk-bars-XXXXXX.json)"
    trap 'rm -f "${TMP_BARS}"' EXIT
    rm -f "${TMP_BARS}"
    export_working_bars "${DAY}" "${TMP_BARS}"
    if [[ -s "${TMP_BARS}" ]]; then
      EXTRA+=("--market-bars-file" "${TMP_BARS}")
    fi

    run_cli run-harness \
      --date "${DAY}" \
      --mode daily \
      --state-db "${STATE_DB}" \
      --broker-db "${BROKER_DB}" \
      --evolution-db "${EVOLUTION_DB}" \
      --submit-broker-orders \
      --tacit-review-approval \
      "${PAUSE_FLAG[@]}" \
      "${EXTRA[@]}" "${PASS_ARGS[@]}"
    ;;

  review)
    if is_date "${1:-}"; then
      DAY="$1"; shift
    else
      DAY="$(date +%F)"
    fi
    EXTRA=()
    [[ -n "$(replay_flag_for "${DAY}")" ]] && EXTRA+=("--temporary-replay")
    run_cli run-harness \
      --date "${DAY}" \
      --mode review \
      --state-db "${STATE_DB}" \
      --broker-db "${BROKER_DB}" \
      --evolution-db "${EVOLUTION_DB}" \
      "${EXTRA[@]}" "$@"
    ;;

  mark)
    if is_date "${1:-}"; then
      DAY="$1"; shift
    else
      DAY="$(date +%F)"
    fi
    for inv in "${INVESTORS[@]}"; do
      echo "=== mark-to-market: ${inv} (${DAY}) ==="
      run_cli ledger mark-to-market \
        --investor "${inv}" \
        --date "${DAY}" \
        --state-db "${STATE_DB}" \
        --stock-cache "${STOCK_CACHE}" "$@"
    done
    ;;

  status)
    if is_date "${1:-}"; then
      DAY="$1"; shift
    else
      DAY="$(date +%F)"
    fi
    for inv in "${INVESTORS[@]}"; do
      echo "=== broker status: ${inv} (${DAY}) ==="
      run_cli broker status \
        --investor "${inv}" \
        --date "${DAY}" \
        --state-db "${STATE_DB}" \
        --broker-db "${BROKER_DB}"
    done
    ;;

  cancel)
    INVESTOR="${1:-}"
    ORDER_ID="${2:-}"
    if [[ -z "${INVESTOR}" || -z "${ORDER_ID}" ]]; then
      echo "用法: ./scripts/desk.sh cancel <investor> <order_id> [YYYY-MM-DD] [reason]" >&2
      exit 1
    fi
    shift 2
    if is_date "${1:-}"; then
      DAY="$1"; shift
    else
      DAY="$(date +%F)"
    fi
    REASON="${1:-人工复核否决}"
    run_cli broker cancel \
      --investor "${INVESTOR}" \
      --order-id "${ORDER_ID}" \
      --date "${DAY}" \
      --state-db "${STATE_DB}" \
      --broker-db "${BROKER_DB}" \
      --reason "${REASON}"
    ;;

  test)
    "${ROOT_DIR}/.venv/bin/ruff" check "${ROOT_DIR}/src" "${ROOT_DIR}/tests"
    "${ROOT_DIR}/.venv/bin/ruff" format --check "${ROOT_DIR}/src" "${ROOT_DIR}/tests"
    STOCK_DESK_NO_DOTENV=1 "${PYTHON}" -m pytest "${ROOT_DIR}/tests" -q
    ;;

  *)
    echo "未知子命令: ${cmd}" >&2
    usage >&2
    exit 1
    ;;
esac
