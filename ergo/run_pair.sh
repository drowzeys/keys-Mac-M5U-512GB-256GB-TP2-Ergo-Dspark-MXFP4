#!/bin/bash
# Amazon Ergo (MXFP4) on a 512 GB + 256 GB M5 Ultra pair: one run of the two-rank Champion v2.0 driver.
#
#   ergo/run_pair.sh TAG [NAME=VALUE ...]
#
# Run on the 512 GB Mac from the repository root, after ergo/oneshot-ergo.sh (which downloads the prebuilt ARM64
# binaries and writes ergo/pair.conf). NAME=VALUE pairs go to both ranks' environment:
#
#   Benchmark pack, stock top-8 routing (30.0 plain / 32.8-35.0 prose and reasoning / 48 code / 1,044 tok/s prefill):
#     ERGO_BENCH_PACK=1 ERGO_MAX=256 ERGO_DSPARK=$DSPARK
#   One prompt of your own (token ids in ergo/prompts/NAME.ids):
#     PROMPT=NAME.ids ... ERGO_MAX=4000 ERGO_DSPARK=$DSPARK
#   Experimental, changes the output (stock top-8 against three pruned-routing settings in one load):
#     ERGO_PRUNE_SWEEP=1 ERGO_MAX=256 ERGO_DSPARK=$DSPARK
#   8K -> 250K Context Sweep (1,044 tok/s prefill, flat 8-9ms DSpark):
#     PROMPT=prose_chat.ids ERGO_TP_EXPERTS=183 ERGO_CTX_SWEEP=1 ERGO_CONTEXT=251000 ERGO_SWEEP_DEC=64 ERGO_DSPARK=$DSPARK
#   Concurrency Benchmark (C=1..8, Keys-Concurrency-Patch + DFlash2 taper, up to 71.9 tok/s):
#     ERGO_CONC_BENCH=1 ERGO_CONC_SLOTS=8 ERGO_DSPARK_SLOTS=8 ERGO_DSPARK=$DSPARK
#
# PROMPT names a file in ergo/prompts (token ids). Logs: run/TAG-r0.log, run/TAG-r1.log, run/TAG-mg0.log.
# Nothing here uses sudo. Each rank runs under ergo/memguard.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CONF="${ERGO_PAIR_CONF:-$HERE/pair.conf}"
[ -f "$CONF" ] || { echo "missing $CONF (copy ergo/pair.conf.example or run ergo/oneshot-ergo.sh)"; exit 2; }
# shellcheck disable=SC1090
source "$CONF"
[ $# -ge 1 ] || { sed -n 2,21p "$0"; exit 2; }
TAG="$1"; shift
EXTRA="$*"
BIN="$ROOT/zig-out/bin/tf-ergo-tp"
[ -x "$BIN" ] || { echo "missing $BIN (run ergo/oneshot-ergo.sh to fetch prebuilt binaries, or zig build tf-ergo-tp -Doptimize=ReleaseFast)"; exit 2; }
RUN="$ROOT/run"; mkdir -p "$RUN"
PROMPT="${PROMPT:-code_chat.ids}"
PORT="${TP_PORT:-$(( 7900 + RANDOM % 2000 ))}"
SHARD_PORT="${SHARD_PORT:-7496}"
SSH="ssh -n -o BatchMode=yes"

# 1. the pair's settings (a new port each run) and the list rank 1 reads its weights through
SPEC="$(python3 - "$RUN" "$PORT" "$SHARD_PORT" "$LIB" "${LINKS[@]}" <<'PY'
import json, sys
run, port, sport, lib, links = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], [l.split() for l in sys.argv[5:]]
assert links and all(len(l) == 6 for l in links), "each LINKS line needs six fields"
def side(rank, dev, via_if, via_ip):
    return {"rank": rank, "library": lib, "links": [{"peer": 1 - rank, "devices": [l[dev] for l in links],
            "vias": [f"{l[via_if]}/{l[via_ip]}" for l in links], "port": port, "name": "ergo"}]}
json.dump(side(0, 0, 1, 5), open(f"{run}/tp0.json", "w"))
json.dump(side(1, 3, 4, 2), open(f"{run}/tp1.json", "w"))
print(",".join(f"{l[5]}@{l[2]}:{sport}" for l in links), " ".join(l[2] for l in links), sep="\n")
PY
)"
REMOTE_SPEC="$(echo "$SPEC" | sed -n 1p)"
A_IPS="$(echo "$SPEC" | sed -n 2p)"

# 2. the weight server for rank 1 (uses prebuilt run/ergo_shard_srv if present; compiles only as fallback)
if ! pgrep -f "ergo_shard_srv $MODEL $SHARD_PORT " >/dev/null; then
  pkill -f "ergo_shard_srv .* $SHARD_PORT " 2>/dev/null || true
  [ -x "$RUN/ergo_shard_srv" ] || cc -O2 -o "$RUN/ergo_shard_srv" "$HERE/shard_srv.c" -lpthread
  # shellcheck disable=SC2086
  nohup "$RUN/ergo_shard_srv" "$MODEL" "$SHARD_PORT" $A_IPS > "$RUN/shard_srv.log" 2>&1 &
  sleep 1
fi

# 3. rank 1's folder: the binary (never written over in place), its settings, the small model files, the prompts
$SSH "$PEER" "mkdir -p $PEER_DIR/meta"
scp -q -o BatchMode=yes "$BIN" "$PEER:$PEER_DIR/tf-ergo-tp.new" < /dev/null
$SSH "$PEER" "mv -f $PEER_DIR/tf-ergo-tp.new $PEER_DIR/tf-ergo-tp"
scp -q -o BatchMode=yes "$RUN/tp1.json" "$HERE/memguard.py" "$PEER:$PEER_DIR/" < /dev/null
scp -q -o BatchMode=yes "$MODEL/config.json" "$MODEL/generation_config.json" "$MODEL/model.safetensors.index.json" \
  "$MODEL/tokenizer.json" "$HERE"/prompts/*.ids "$PEER:$PEER_DIR/meta/" < /dev/null
[ -f "$MODEL/pw_v5_tables.bin" ] && scp -q -o BatchMode=yes "$MODEL/pw_v5_tables.bin" "$PEER:$PEER_DIR/meta/" < /dev/null

if [ -n "${EXPERTS:-}" ]; then
  EXTRA="ERGO_TP_EXPERTS=$EXPERTS ERGO_CHUNK=${CHUNK:-4096} ERGO_DSPARK_Q=${DSPARK_Q:-4} $EXTRA"
else
  EXTRA="ERGO_CHUNK=${CHUNK:-4096} ERGO_DSPARK_Q=${DSPARK_Q:-4} $EXTRA"
fi
# 4. rank 1 over ssh, rank 0 here, each under its memory guard
$SSH "$PEER" "script -q /dev/null bash -c 'env ERGO_REMOTE_SHARDS=$REMOTE_SPEC ERGO_TP_SETTINGS=$PEER_DIR/tp1.json ERGO_TP_RANK=1 $EXTRA $PEER_DIR/tf-ergo-tp $PEER_DIR/meta $PEER_DIR/meta/$PROMPT & Q=\$!; python3 $PEER_DIR/memguard.py --pid \$Q --min-gb ${GUARD_B:-42} >$PEER_DIR/memguard.log 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC' < /dev/null" \
  > "$RUN/${TAG}-r1.log" 2>&1 &
P1=$!
sleep 1
set +e
script -q /dev/null bash -c "env ERGO_TP_SETTINGS=$RUN/tp0.json ERGO_TP_RANK=0 $EXTRA $BIN \"$MODEL\" \"$HERE/prompts/$PROMPT\" & Q=\$!; python3 $HERE/memguard.py --pid \$Q --min-gb ${GUARD_A:-45} >\"$RUN/${TAG}-mg0.log\" 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC" < /dev/null > "$RUN/${TAG}-r0.log" 2>&1
RC0=$?
if [ $RC0 -ne 0 ]; then $SSH "$PEER" "pkill -f $PEER_DIR/tf-ergo-tp" 2>/dev/null; fi   # a rank alone would wait for ever
wait $P1
RC1=$?
set -e
echo "== $TAG: rank 0 exit $RC0, rank 1 exit $RC1"
grep -a "BENCH\|SWEEP\|CONC\|PRUNE_SWEEP\|prefill:\|decode:\|dspark stats\|^text:\|loaded in\|kept wired\|memguard\|rror\|Killed" "$RUN/${TAG}-r0.log" "$RUN/${TAG}-mg0.log" | cut -c1-400 || true
grep -a "loaded in\|kept wired\|rror\|Killed" "$RUN/${TAG}-r1.log" | cut -c1-300 || true
$SSH "$PEER" "grep -a killing $PEER_DIR/memguard.log" 2>/dev/null | sed "s/^/second Mac: /" || true
exit $((RC0 | RC1))
