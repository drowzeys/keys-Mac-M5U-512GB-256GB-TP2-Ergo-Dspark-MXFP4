#!/bin/bash
# Serve Amazon Ergo 1.1T (TensorFold/Ergo-TFQ-Balanced, 3.0 bpw TFQ5) behind TensorFold's native OpenAI API server
# on a SINGLE 512 GB M5 Ultra Mac Studio — no second Mac, no Thunderbolt RDMA, 100% stock top-8 routing.
#
#   ergo/serve_single.sh [--model DIR] [--dspark DIR] [--context N] [--port N] [--no-dspark] [--stop] [KEY=VALUE ...]
#
# API: http://127.0.0.1:8040/v1  (logs: run/serve-single.log). Never uses sudo; runs under ergo/memguard.py.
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
DSPARK_Q="${DSPARK_Q:-4}"

CTX=32768; PORT=8040; STOP=0; DRAFT=1
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift ;;
    --dspark) DSPARK="$2"; shift ;;
    --context) CTX="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --stop) STOP=1 ;;
    --no-dspark) DRAFT=0 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *=*) EXTRA+=("$1") ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done

BIN="$ROOT/zig-out/native/bin/tensorfold-native"
if [ "$STOP" -eq 1 ]; then
  pkill -f "$BIN serve" || true
  exit 0
fi
[ -x "$BIN" ] || { echo "missing $BIN (run ergo/oneshot-ergo.sh --single or zig build native -Doptimize=ReleaseFast)"; exit 2; }
[ -f "$MODEL/pw_v5_tables.bin" ] || { echo "single 512 GB Mac requires TensorFold/Ergo-TFQ-Balanced (426 GiB) at $MODEL"; exit 2; }
if pgrep -f "[t]ensorfold-native serve" >/dev/null; then
  echo "a server is already running; run ergo/serve_single.sh --stop first"; exit 2
fi

RUN="$ROOT/run"; mkdir -p "$RUN"
ENV_ARGS=("ERGO_DSPARK_Q=$DSPARK_Q")
if [ "$DRAFT" -eq 1 ] && [ -f "$DSPARK/config.json" ]; then
  ENV_ARGS+=("ERGO_DSPARK=$DSPARK")
fi
if [ "${#EXTRA[@]}" -gt 0 ]; then
  ENV_ARGS+=("${EXTRA[@]}")
fi

echo "starting single-Mac 512 GB Ergo-TFQ-Balanced server (~45-55 s load). API: http://127.0.0.1:$PORT/v1  (log: $RUN/serve-single.log)"
set +e
env "${ENV_ARGS[@]}" "$BIN" serve "$MODEL" --name ergo --host 127.0.0.1 --port "$PORT" --context "$CTX" --parallel 1 --prompt-cache-gib 0 --no-update-check > "$RUN/serve-single.log" 2>&1 &
Q=$!
python3 "$HERE/memguard.py" --pid "$Q" --min-gb "$GUARD_GB" > "$RUN/serve-single-mg.log" 2>&1 &
G=$!
trap 'kill "$Q" "$G" 2>/dev/null || true' INT TERM
wait "$Q"
RC=$?
kill "$G" 2>/dev/null || true
wait "$G" 2>/dev/null || true
echo "server ended: exit $RC"
tail -n 8 "$RUN/serve-single.log" | cut -c1-300
exit "$RC"
