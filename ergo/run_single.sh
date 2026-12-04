#!/bin/bash
# Run Amazon Ergo 1.1T (TensorFold/Ergo-TFQ-Balanced, 3.0 bpw TFQ5, 426.4 GiB) on a SINGLE 512 GB M5 Ultra Mac Studio.
# Zero second Mac, zero Thunderbolt RDMA, zero expert pruning (100% stock top-8 routing), ~413 GiB wired RAM (~98 GiB free).
#
#   ergo/run_single.sh <tag> [KEY=VALUE ...]
#
# Examples:
#   ergo/run_single.sh bench ERGO_BENCH_PACK=1 ERGO_MAX=256
#   ergo/run_single.sh sweep ERGO_CTX_SWEEP=1 ERGO_CONTEXT=132000 ERGO_SWEEP_DEC=64
#   ergo/run_single.sh smoke ERGO_LAYERS=4
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONF="${ERGO_SINGLE_CONF:-$HERE/single.conf}"
if [ -f "$CONF" ]; then
  # shellcheck disable=SC1090
  source "$CONF"
fi
MODEL="${MODEL:-$HOME/models/Ergo-TFQ-Balanced}"
DSPARK="${DSPARK:-$HOME/models/Amazon-FMR-Ergo-dspark}"
GUARD_GB="${GUARD_GB:-45}"
CHUNK="${CHUNK:-4096}"
DSPARK_Q="${DSPARK_Q:-4}"

TAG="${1:?usage: ergo/run_single.sh <tag> [KEY=VALUE ...]}"
shift
BIN="$ROOT/zig-out/bin/tf-ergo-tp"
[ -x "$BIN" ] || { echo "missing $BIN (run ergo/oneshot-ergo.sh --single or zig build tf-ergo-tp -Doptimize=ReleaseFast)"; exit 2; }
[ -f "$MODEL/pw_v5_tables.bin" ] || { echo "single 512 GB Mac requires TensorFold/Ergo-TFQ-Balanced (426 GiB) at $MODEL"; exit 2; }

RUN="$ROOT/run"; mkdir -p "$RUN"
PNAME="${PROMPT:-code_chat.ids}"
PFILE="$HERE/prompts/$PNAME"
[ -f "$PFILE" ] || PFILE="$PNAME"

ENV_ARGS=("ERGO_CHUNK=$CHUNK" "ERGO_DSPARK_Q=$DSPARK_Q")
HAS_DS=0
for kv in "$@"; do
  case "$kv" in
    ERGO_DSPARK=*|NO_DSPARK=1) HAS_DS=1 ;;
  esac
  ENV_ARGS+=("$kv")
done
if [ "$HAS_DS" -eq 0 ] && [ -f "$DSPARK/config.json" ] && [ "${NO_DSPARK:-0}" -eq 0 ]; then
  ENV_ARGS+=("ERGO_DSPARK=$DSPARK")
fi

LOG="$RUN/${TAG}-single.log"
MGLOG="$RUN/${TAG}-mg.log"
set +e
env "${ENV_ARGS[@]}" "$BIN" "$MODEL" "$PFILE" 0 "$CHUNK" > "$LOG" 2>&1 &
Q=$!
python3 "$HERE/memguard.py" --pid "$Q" --min-gb "$GUARD_GB" > "$MGLOG" 2>&1 &
G=$!
wait "$Q"
RC=$?
kill "$G" 2>/dev/null || true
wait "$G" 2>/dev/null || true
set -e

echo "== $TAG (single 512 GB Mac): exit $RC  (log: $LOG)"
grep -E "loaded in|kept wired|\[BENCH\]|parity\(|\[SWEEP|\[CONC|step bench|dspark bench" "$LOG" || tail -n 15 "$LOG"
tail -n 1 "$MGLOG" 2>/dev/null || true
exit "$RC"
