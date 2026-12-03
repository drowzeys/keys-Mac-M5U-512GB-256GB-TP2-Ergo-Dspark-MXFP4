#!/bin/bash
# Amazon Ergo (MXFP4) on a 512 GB + 256 GB M5 Ultra pair behind TensorFold's native server (OpenAI API).
#
#   ergo/serve_pair.sh [--context N] [--port N] [--no-dspark] [--stop] [NAME=VALUE ...]
#
# Run on the 512 GB Mac from the repository root, with ergo/pair.conf filled in and the server binary in place
# (ergo/oneshot-ergo.sh does both from the prebuilt bundle; or `zig build native -Doptimize=ReleaseFast`). The server answers on http://127.0.0.1:PORT/v1 (default 8040)
# of the 512 GB Mac and runs until Ctrl-C or --stop. One request is served at a time; a follow-up turn reuses the
# rows its prompt shares with the last request.
#
# Routing is stock (all 8 routed experts). Sampling defaults come from the model's generation_config.json
# (temperature 1.0, top_p 0.99); a sampled request that names no top_k draws among the 1,024 likeliest tokens
# (ERGO_TOP_K=0: the whole vocabulary, about 13 ms a token slower). The output head runs as two 8-bit halves, one on
# each Mac, and the 256 GB Mac sends its half's scores over the link (ERGO_NO_TP_HEAD=1: the head as stored, on the
# 512 GB Mac alone, 4 to 8 tok/s slower; ERGO_HEAD_CHECK=1: both, with their difference logged per request). The
# Ergo-dspark drafter (DSPARK in pair.conf, the same folder on both Macs or PEER_DSPARK) proposes up to eight tokens
# a round across both Macs and the target verifies them; --no-dspark serves without it. ERGO_DSPARK_FLOOR=0.5
# (default) is the drafter confidence below which a draft is not sent to be verified.
# Logs: run/serve-r0.log, run/serve-r1.log. Nothing here uses sudo. Each rank runs under ergo/memguard.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONF="${ERGO_PAIR_CONF:-$HERE/pair.conf}"
[ -f "$CONF" ] || { echo "missing $CONF (copy ergo/pair.conf.example, or run ergo/oneshot-ergo.sh)"; exit 2; }
# shellcheck disable=SC1090
source "$CONF"
CTX=32768; PORT=8040; STOP=0; EXTRA=""; DRAFT=1
while [ $# -gt 0 ]; do
  case "$1" in
    --context) CTX="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --stop) STOP=1 ;;
    --no-dspark) DRAFT=0 ;;
    -h|--help) sed -n 2,19p "$0"; exit 0 ;;
    *=*) EXTRA="$EXTRA $1" ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
SSH="ssh -n -o BatchMode=yes"
BIN="$ROOT/zig-out/native/bin/tensorfold-native"
if [ "$STOP" -eq 1 ]; then
  pkill -f "$BIN serve" || true
  $SSH "$PEER" "pkill -f $PEER_DIR/tensorfold-native" || true
  exit 0
fi
[ -x "$BIN" ] || { echo "no server binary: run ergo/oneshot-ergo.sh (prebuilt) or zig build native -Doptimize=ReleaseFast"; exit 2; }
if pgrep -f "[t]ensorfold-native serve" >/dev/null || [ "$(pgrep -f "[e]rgo/serve_pair.sh" | grep -v "^$$\$" | wc -l | tr -d ' ')" -gt 1 ]; then
  echo "a server or another serve_pair.sh is still running here; run ergo/serve_pair.sh --stop and wait for it to exit"; exit 2
fi
RUN="$ROOT/run"; mkdir -p "$RUN"
LINK_PORT="${TP_PORT:-$(( 7900 + RANDOM % 2000 ))}"
SHARD_PORT="${SHARD_PORT:-7496}"

SPEC="$(python3 - "$RUN" "$LINK_PORT" "$SHARD_PORT" "$LIB" "${LINKS[@]}" <<'PY'
import json, sys
run, port, sport, lib, links = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], [l.split() for l in sys.argv[5:]]
assert links and all(len(l) == 6 for l in links), "each LINKS line needs six fields"
def side(rank, dev, via_if, via_ip):
    return {"rank": rank, "library": lib, "links": [{"peer": 1 - rank, "devices": [l[dev] for l in links],
            "vias": [f"{l[via_if]}/{l[via_ip]}" for l in links], "port": port, "name": "ergo"}]}
json.dump(side(0, 0, 1, 5), open(f"{run}/serve-tp0.json", "w"))
json.dump(side(1, 3, 4, 2), open(f"{run}/serve-tp1.json", "w"))
print(",".join(f"{l[5]}@{l[2]}:{sport}" for l in links), " ".join(l[2] for l in links), sep="\n")
PY
)"
REMOTE_SPEC="$(echo "$SPEC" | sed -n 1p)"
A_IPS="$(echo "$SPEC" | sed -n 2p)"
if ! pgrep -f "ergo_shard_srv $MODEL $SHARD_PORT " >/dev/null; then
  pkill -f "ergo_shard_srv .* $SHARD_PORT " 2>/dev/null || true
  [ -x "$RUN/ergo_shard_srv" ] || cc -O2 -o "$RUN/ergo_shard_srv" "$HERE/shard_srv.c" -lpthread
  # shellcheck disable=SC2086
  nohup "$RUN/ergo_shard_srv" "$MODEL" "$SHARD_PORT" $A_IPS > "$RUN/shard_srv.log" 2>&1 &
  sleep 1
fi
$SSH "$PEER" "mkdir -p $PEER_DIR/meta"
scp -q -o BatchMode=yes "$BIN" "$PEER:$PEER_DIR/tensorfold-native.new" < /dev/null
$SSH "$PEER" "mv -f $PEER_DIR/tensorfold-native.new $PEER_DIR/tensorfold-native"
scp -q -o BatchMode=yes "$RUN/serve-tp1.json" "$HERE/memguard.py" "$PEER:$PEER_DIR/" < /dev/null
scp -q -o BatchMode=yes "$MODEL/config.json" "$MODEL/generation_config.json" "$MODEL/model.safetensors.index.json" \
  "$MODEL/tokenizer.json" "$MODEL/tokenizer_config.json" "$MODEL/chat_template.jinja" "$PEER:$PEER_DIR/meta/" < /dev/null
[ -f "$MODEL/pw_v5_tables.bin" ] && scp -q -o BatchMode=yes "$MODEL/pw_v5_tables.bin" "$PEER:$PEER_DIR/meta/" < /dev/null

ARGS="--name ergo --host 127.0.0.1 --context $CTX --parallel 1 --prompt-cache-gib 0 --no-update-check"
COMMON="${EXPERTS:+ERGO_TP_EXPERTS=$EXPERTS }ERGO_DSPARK_Q=${DSPARK_Q:-4}$EXTRA"
# the drafter runs on both Macs: the 256 GB Mac reads it from PEER_DSPARK (default: the same path as DSPARK)
[ "$DRAFT" -eq 1 ] && R1="ERGO_DSPARK=${PEER_DSPARK:-$DSPARK} " || R1=""
$SSH "$PEER" "script -q /dev/null bash -c 'env ERGO_REMOTE_SHARDS=$REMOTE_SPEC ERGO_TP_SETTINGS=$PEER_DIR/serve-tp1.json ERGO_TP_RANK=1 $R1$COMMON $PEER_DIR/tensorfold-native serve $PEER_DIR/meta $ARGS --port $((PORT + 1)) & Q=\$!; python3 $PEER_DIR/memguard.py --pid \$Q --min-gb ${GUARD_B:-42} >$PEER_DIR/memguard.log 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC' < /dev/null" \
  > "$RUN/serve-r1.log" 2>&1 &
P1=$!
trap '$SSH "$PEER" "pkill -f $PEER_DIR/tensorfold-native" 2>/dev/null || true' EXIT
sleep 1
echo "starting; the model loads in about a minute. API: http://127.0.0.1:$PORT/v1  (log: $RUN/serve-r0.log)"
set +e
R0="$COMMON"
[ "$DRAFT" -eq 1 ] && R0="$R0 ERGO_DSPARK=$DSPARK"
script -q /dev/null bash -c "env ERGO_TP_SETTINGS=$RUN/serve-tp0.json ERGO_TP_RANK=0 $R0 '$BIN' serve '$MODEL' $ARGS --port $PORT & Q=\$!; python3 '$HERE/memguard.py' --pid \$Q --min-gb ${GUARD_A:-45} >'$RUN/serve-mg0.log' 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC" < /dev/null > "$RUN/serve-r0.log" 2>&1
RC0=$?
wait $P1
echo "server ended: rank 0 exit $RC0"
tail -5 "$RUN/serve-r0.log" | cut -c1-300
$SSH "$PEER" "grep -a killing $PEER_DIR/memguard.log" 2>/dev/null | sed "s/^/second Mac: /" || true
exit $RC0
