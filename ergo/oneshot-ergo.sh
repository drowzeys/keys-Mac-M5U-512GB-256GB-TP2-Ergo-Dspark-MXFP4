#!/bin/bash
# Amazon Ergo 1.1T (TFQ5 Balanced / MXFP4) + Ergo-dspark on two M5 Ultra Mac Studios (512 GB + 256 GB), TensorFold.
# v3.2-tfq-30plus: prebuilt zero-build macOS ARM64 bundle (auto-detects BOTH TensorFold/Ergo-TFQ-Balanced 3.0 bpw TFQ5
# and Amazon-FMR/Ergo MXFP4 in one binary), even/balanced TP=2 (132/124 on TFQ5, 174/82 on MXFP4), 100% stock top-8
# routing (zero pruning), zero-barrier split-K FP16-LUT TFQ5 verify kernel + fused up->down FWHT + fused down->RMSNorm
# + comptime-unrolled 1-pass Q8 matvecs + Q8 DSpark fc (+37.5% verify, >30 tok/s prose!), 2-bucket calibrated DSpark,
# M5 Ultra NAX TFQ5 + Q8 dense kernels, TP-sharded Q8 lm_head, TP-sharded Q4/Q8 Ergo-dspark, Group-32 INT8 prefill RDMA,
# NAX ring attention, and Keys-Concurrency-Patch.
#
#   ergo/oneshot-ergo.sh --single [options]              # single 512 GB M5 Ultra Mac Studio (Ergo-TFQ-Balanced, no second Mac!)
#   ergo/oneshot-ergo.sh --peer USER@SECOND_MAC [options] # two M5 Ultra Mac Studios (512 GB + 256 GB, TP=2 over 4x TB5 RDMA)
#
# Run it on the 512 GB Mac from a clone of this repository. Pass --single to run entirely on one 512 GB M5 Ultra Mac
# Studio (~413 GiB wired, ~98 GiB free, no RDMA needed), or --peer USER@SECOND_MAC for TP=2 across two Macs.
# By default this downloads the prebuilt macOS ARM64 binaries (no Zig or Xcode build needed).
#
#   --single             run entirely on this single 512 GB M5 Ultra Mac Studio (requires TensorFold/Ergo-TFQ-Balanced, no RDMA!)
#   --peer USER@MAC      second 256 GB M5 Ultra Mac for TP=2 over 4x Thunderbolt 5 RDMA
#
#   --model DIR          existing download of TensorFold/Ergo-TFQ-Balanced (426 GB) or Amazon-FMR/Ergo (583 GB)
#   --model-format FMT   tfq5 (default: TensorFold/Ergo-TFQ-Balanced, 426 GB, even TP=2) or mxfp4 (Amazon-FMR/Ergo, 583 GB)
#   --dspark DIR         an existing download of huggingface.co/Amazon-FMR/Ergo-dspark (default: fetch, ~6 GB)
#   --models-dir DIR     where to download (default ~/models)
#   --run WHAT           serve (start the OpenAI API server on http://127.0.0.1:8040/v1: stock routing, sampling, DSpark),
#                        champion (default: full 64L stock top-8 benchmark pack — zero expert pruning),
#                        pack (same as champion),
#                        sweep (8K -> 250K prefill & decode sweep),
#                        conc (C=1..8 concurrency scaling benchmark),
#                        smoke (fast 4-layer link & kernel check), none (setup only)
#   --experts N          routed experts on the 512 GB Mac (TFQ5 default 132, sweep 144; MXFP4 default 174, sweep 183)
#   --dspark-q BITS      in-memory Ergo-dspark quantization: 4 (default, dr=7.7ms) or 8 (dr=8.2ms)
#   --build              compile from source with Zig 0.17.0 instead of downloading the prebuilt ARM64 release bundle
#   --dry-run            print what would be done
#
# What it needs and will NOT do for you (it never uses sudo):
#   * macOS 27.2.1 or later on both Macs, RDMA over Thunderbolt enabled (rdma_ctl enable, from Recovery)
#   * GPU wired limits of 500000 MB (512 GB Mac) and 249000 MB (256 GB Mac): sudo sysctl iogpu.wired_limit_mb=...
#   * No Zig or Xcode needed when using the default prebuilt bundle (`hf` CLI only if downloading models).
# The 256 GB Mac holds NO 426 GB main weights on disk (streamed over TB5 at start in ~43 s); only the 6 GB drafter is
# mirrored over Thunderbolt 5 (~3 s) so TP=2 sharded Ergo-dspark runs across both GPUs.
# Each rank runs under ergo/memguard.py; quit other large programs on both Macs first.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"
MIN_MACOS="27.2.1"; MIN_RAM0_GB=500; MIN_RAM1_GB=250; WIRED0_MB=500000; WIRED1_MB=249000
GUARD0_GB=45; GUARD1_GB=42; SHARD_PORT=7496

# Prebuilt macOS ARM64 bundle v3.2-tfq-30plus (tensorfold-native + tf-ergo-tp + ergo_shard_srv + libmcdma-fabric.dylib; SHA-256 pinned)
BUNDLE_URL="https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4/releases/download/v3.4-single-512gb-fast/ergo-tfq-even-macos-arm64-v3.4.tar.gz"
BUNDLE_SHA256="186420aa0c5b880d85446eb07599bdcaae8dd1e86b8b8d3b630e790cb9caf085"
LIB_DIR=".local/opt/ergo-pair"   # under each Mac's home folder

SINGLE=0; PEER=""; MODEL=""; FMT="tfq5"; DSPARK=""; MODELS="$HOME/models"; WHAT=champion; MODE=stock; EXPERTS=""; DSPARK_Q=4; BUILD=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --single) SINGLE=1 ;;
    --peer) PEER="$2"; shift ;;
    --model) MODEL="$2"; shift ;;
    --model-format) FMT="$2"; shift ;;
    --dspark) DSPARK="$2"; shift ;;
    --models-dir) MODELS="$2"; shift ;;
    --run) WHAT="$2"; shift ;;
    --mode) MODE="$2"; shift ;;
    --experts) EXPERTS="$2"; shift ;;
    --dspark-q) DSPARK_Q="$2"; shift ;;
    --build) BUILD=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,35p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
if [ "$SINGLE" -eq 0 ]; then
  [ -n "$PEER" ] || { echo "pass --single (for one 512 GB M5 Ultra Mac) or --peer USER@SECOND_MAC (for two Macs)"; exit 2; }
else
  FMT="tfq5"
fi
case "$WHAT" in serve|champion|pack|prune-sweep|sweep|conc|smoke|none) ;; *) echo "--run must be serve, champion, pack, prune-sweep, sweep, conc, smoke or none"; exit 2 ;; esac
case "$FMT" in tfq5|mxfp4) ;; *) echo "--model-format must be tfq5 or mxfp4"; exit 2 ;; esac
case "$MODE" in stock|pruned) ;; *) echo "--mode must be stock or pruned"; exit 2 ;; esac
if [ -n "$MODEL" ] && [ -f "$MODEL/model-00001-of-00065.safetensors" ] && [ ! -f "$MODEL/pw_v5_tables.bin" ]; then
  FMT="mxfp4"
fi
if [ -z "$EXPERTS" ]; then
  if [ "$FMT" = "tfq5" ]; then
    case "$WHAT" in
      sweep) EXPERTS=144 ;;
      conc)  EXPERTS=136 ;;
      *)     EXPERTS=132 ;;
    esac
  else
    [ "$WHAT" = sweep ] && EXPERTS=183 || EXPERTS=174
  fi
fi

say() { printf '\n== %s\n' "$*"; }
info() { printf '   %s\n' "$*"; }
fail() { printf '   FAILED: %s\n' "$*"; exit 1; }
run() { printf '   $ %s\n' "$*"; [ "$DRY" -eq 1 ] && return 0; eval "$@" || fail "this command failed (exit $?): $*"; }
peer() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$PEER" "$@" < /dev/null; }
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"

vercmp_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }
check_mac() {  # check_mac LABEL RUNNER MIN_GB WIRED_MB
  local label="$1" r="$2" ver mem gpu rdma wired
  ver="$($r sw_vers -productVersion)"; mem="$($r sysctl -n hw.memsize)"; gpu="$($r sysctl -n machdep.cpu.brand_string)"
  rdma="$($r rdma_ctl status 2>&1 | head -1)"; wired="$($r sysctl -n iogpu.wired_limit_mb)"
  info "$label: macOS $ver, $((mem / 1024 / 1024 / 1024)) GB, $gpu, RDMA: $rdma, GPU wired limit ${wired} MB"
  vercmp_ge "$ver" "$MIN_MACOS" || fail "$label runs macOS $ver; this build was made and measured on macOS $MIN_MACOS"
  [ $((mem / 1024 / 1024 / 1024)) -ge "$3" ] || fail "$label: at least $3 GB of memory is needed"
  case "$gpu" in *"Apple M5"*) ;; *) fail "$label: an M5-generation GPU (tensor units) is needed; found '$gpu'";; esac
  if [ "$SINGLE" -eq 0 ] && [ "$rdma" != "enabled" ]; then
    cat <<EOF
   $label: RDMA over Thunderbolt is not enabled. It can only be switched on from macOS Recovery:
     1. shut down, then hold the power button until "Loading startup options" appears; choose Options;
     2. in Recovery open Utilities > Terminal and run:   rdma_ctl enable
     3. restart. (This script never uses sudo and cannot do this for you.)
EOF
    fail "$label: RDMA disabled"
  fi
  if [ "$wired" -lt "$4" ]; then
    cat <<EOF
   $label: the GPU wired limit is ${wired} MB; the measured runs used $4 MB. Raise it yourself on that Mac
   (at your own risk: with other large programs running, macOS can stall or restart; it resets at reboot):
       sudo sysctl iogpu.wired_limit_mb=$4
   This script never runs sudo. Run that, then start this script again.
EOF
    fail "$label: GPU wired limit too low"
  fi
}

normmac() { echo "$1" | tr 'A-F' 'a-f' | awk -F: '{for (k=1;k<=NF;k++) printf "%s%02s", (k>1?":":""), $k}' | tr ' ' 0; }
# links: for every active Thunderbolt RDMA port here, find the port it is cabled to on the second Mac
links() {
  say "2. Thunderbolt 5 RDMA links"
  local devs pinfo d i s ip mac pd own neigh m attempt a b c e f n
  devs=$(ibv_devices | awk '/rdma_/ {print $1}')
  LINKF=$(mktemp -t ergolinks)
  pinfo=$(peer 'for d in $(ibv_devices | awk "/rdma_/ {print \$1}"); do i=${d#rdma_}; s=$(ibv_devinfo -d $d | awk "/state:/ {print \$2}"); ip=$(ifconfig $i 2>/dev/null | awk "/inet 169.254/ {print \$2}"); mac=$(ifconfig $i 2>/dev/null | awk "/ether/ {print \$2}"); echo "$d $i $s $ip $mac"; done')
  for d in $devs; do
    i=${d#rdma_}
    s=$(ibv_devinfo -d "$d" | awk '/state:/ {print $2}')
    ip=$(ifconfig "$i" 2>/dev/null | awk '/inet 169.254/ {print $2}')
    [ "$s" = PORT_ACTIVE ] && [ -n "$ip" ] || continue
    own=$(normmac "$(ifconfig "$i" | awk '/ether/ {print $2}')")
    pd=""
    for attempt in 1 2 3; do
      ping6 -c 2 -i 0.2 "ff02::1%$i" >/dev/null 2>&1 || true
      neigh=$(ndp -an -i "$i" 2>/dev/null | awk -v i="$i" '$3==i {print $2}')
      for m in $neigh; do
        m=$(normmac "$m"); [ "$m" = "$own" ] && continue
        while read -r a b c e f; do
          [ -n "$f" ] && [ "$(normmac "$f")" = "$m" ] && [ "$c" = PORT_ACTIVE ] && [ -n "$e" ] && [ -z "$pd" ] && pd="$a $e"
        done <<< "$pinfo"
        [ -n "$pd" ] && break
      done
      [ -n "$pd" ] && break
      sleep 1
    done
    [ -n "$pd" ] || continue
    echo "$d $ip $pd" >> "$LINKF"
    info "link: here $d ($ip)  <->  second Mac ${pd% *} (${pd#* })"
  done
  n=$(wc -l < "$LINKF" | tr -d ' ')
  [ "$n" -ge 1 ] || fail "no Thunderbolt RDMA link found between the Macs (cables in, both ports active?)"
  [ "$n" -le 8 ] || fail "more than eight links found"
  info "$n link(s), used as one bonded link (measured numbers use four cables)"
}

if [ "$SINGLE" -eq 1 ]; then
  say "1. Checking this 512 GB Mac (single-Mac mode, no RDMA needed)"
  check_mac "this Mac" "" "$MIN_RAM0_GB" "$WIRED0_MB"
  command -v python3 >/dev/null || fail "python3 not found"
  if [ "$BUILD" -eq 1 ]; then
    command -v zig >/dev/null || fail "--build requested, but zig not found: install Zig 0.17.0 (ziglang.org/download)"
    [ "$(zig version)" = "0.17.0" ] || fail "Zig $(zig version) found; this tree builds with 0.17.0"
  fi
  if pgrep -f "[t]f-ergo-tp" >/dev/null; then fail "an Ergo run is already going on this Mac"; fi
  info "Memory (single 512 GB Mac, TFQ5): wires ~413 GiB (leaves ~98 GiB free). Quit other large apps first."
else
  say "1. Checking both Macs"
  peer true || fail "cannot ssh to $PEER without a password (set up an ssh key first)"
  check_mac "first Mac" "" "$MIN_RAM0_GB" "$WIRED0_MB"
  check_mac "second Mac" "peer" "$MIN_RAM1_GB" "$WIRED1_MB"
  command -v python3 >/dev/null || fail "python3 not found"
  peer "command -v python3 >/dev/null" || fail "python3 not found on the second Mac"
  if [ "$BUILD" -eq 1 ]; then
    command -v zig >/dev/null || fail "--build requested, but zig not found: install Zig 0.17.0 (ziglang.org/download)"
    [ "$(zig version)" = "0.17.0" ] || fail "Zig $(zig version) found; this tree builds with 0.17.0"
  fi
  if pgrep -f "[t]f-ergo-tp" >/dev/null || peer 'pgrep -f "[t]f-ergo-tp" >/dev/null'; then fail "an Ergo run is already going on one of the Macs"; fi
  if [ "$FMT" = "tfq5" ]; then
    info "Memory (TFQ5 even TP=2): 512 GB Mac wires ~223 GiB and 256 GB Mac ~195 GiB ($EXPERTS/$((256 - EXPERTS)) split). Quit other large apps on both."
  else
    info "Memory (MXFP4 uneven TP=2): 512 GB Mac wires ~383 GiB and 256 GB Mac ~191 GiB ($EXPERTS/$((256 - EXPERTS)) split). Quit other large apps on both."
  fi

  links
  PEER_TB="$(head -1 "$LINKF" | awk '{print $4}')"
  case "$PEER" in *@*) PEER_TB="${PEER%@*}@$PEER_TB" ;; esac
fi

say "3. Prebuilt v3.4-single-512gb-fast runtime (tensorfold-native + tf-ergo-tp + ergo_shard_srv + libmcdma-fabric.dylib)"
LIB="$HOME/$LIB_DIR/libmcdma-fabric.dylib"
BIN="$ROOT/zig-out/bin/tf-ergo-tp"
NATIVE="$ROOT/zig-out/native/bin/tensorfold-native"
SRV="$ROOT/run/ergo_shard_srv"
if [ "$BUILD" -eq 0 ]; then
  if [ ! -x "$BIN" ] || [ ! -x "$NATIVE" ] || [ ! -x "$SRV" ] || [ ! -f "$LIB" ]; then
    if [ "$DRY" -eq 0 ]; then
      T="$(mktemp -d -t ergobundle)"
      run "curl -fL --retry 3 -o '$T/bundle.tar.gz' '$BUNDLE_URL'"
      GOT_SHA="$(shasum -a 256 "$T/bundle.tar.gz" | awk '{print $1}')"
      [ "$GOT_SHA" = "$BUNDLE_SHA256" ] || fail "prebuilt bundle SHA-256 mismatch (got $GOT_SHA)"
      run "mkdir -p '$HOME/$LIB_DIR' '$ROOT/zig-out/bin' '$ROOT/zig-out/native/bin' '$ROOT/run' && tar -xzf '$T/bundle.tar.gz' -C '$T'"
      run "cp '$T/bin/tf-ergo-tp' '$BIN.new' && chmod +x '$BIN.new' && mv -f '$BIN.new' '$BIN'"
      run "cp '$T/bin/tensorfold-native' '$NATIVE.new' && chmod +x '$NATIVE.new' && mv -f '$NATIVE.new' '$NATIVE'"
      run "cp '$T/bin/ergo_shard_srv' '$SRV.new' && chmod +x '$SRV.new' && mv -f '$SRV.new' '$SRV'"
      run "cp '$T/bin/libmcdma-fabric.dylib' '$LIB.new' && mv -f '$LIB.new' '$LIB'"
      rm -rf "$T"
    else
      info "would download & verify $BUNDLE_URL (no Zig/Xcode build needed)"
    fi
  else
    info "using existing prebuilt binaries ($BIN, $SRV, $LIB)"
  fi
else
  [ -d /Applications/Xcode.app ] && export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  run "cd '$ROOT' && zig build tf-ergo-tp -Doptimize=ReleaseFast && zig build native -Doptimize=ReleaseFast"
  if [ ! -f "$LIB" ] && [ "$DRY" -eq 0 ]; then
    T="$(mktemp -d -t ergobundle)"
    run "curl -fL --retry 3 -o '$T/bundle.tar.gz' '$BUNDLE_URL'"
    [ "$(shasum -a 256 "$T/bundle.tar.gz" | awk '{print $1}')" = "$BUNDLE_SHA256" ] || fail "bundle SHA-256 mismatch"
    run "mkdir -p '$HOME/$LIB_DIR' && tar -xzf '$T/bundle.tar.gz' -C '$T' && cp '$T/bin/libmcdma-fabric.dylib' '$LIB.new' && mv -f '$LIB.new' '$LIB'"
    rm -rf "$T"
  fi
fi
info "first Mac: $BIN + $LIB"
if [ "$SINGLE" -eq 0 ]; then
  if ! peer "test -f $LIB_DIR/libmcdma-fabric.dylib"; then
    run "peer 'mkdir -p $LIB_DIR' && scp -q -o BatchMode=yes '$LIB' '$PEER_TB:$LIB_DIR/libmcdma-fabric.dylib.new' < /dev/null && peer 'mv -f $LIB_DIR/libmcdma-fabric.dylib.new $LIB_DIR/libmcdma-fabric.dylib'"
  fi
  PEER_HOME="$(peer 'echo $HOME')"
  [ "$PEER_HOME" = "$HOME" ] || fail "the two Macs' home folders differ ($HOME, $PEER_HOME): LIB and DSPARK must sit at the same path on both; edit ergo/pair.conf by hand"
fi

say "4. The models"
fetch() {  # fetch REPO DIR NEED_GB
  if [ -f "$2/config.json" ]; then info "$1: using $2"; return 0; fi
  command -v hf >/dev/null || fail "$1 is not at $2 and the hf tool is missing (pip install -U huggingface_hub), or pass --model / --dspark"
  local free; free=$(df -g "$(dirname "$2")" 2>/dev/null | awk 'NR==2 {print $4}')
  [ "${free:-0}" -ge "$3" ] || fail "$1 needs about $3 GB free under $(dirname "$2"); ${free:-0} GB are free"
  run "mkdir -p '$2' && hf download '$1' --local-dir '$2'"
}
[ -n "$DSPARK" ] || DSPARK="$MODELS/Amazon-FMR-Ergo-dspark"
fetch Amazon-FMR/Ergo-dspark "$DSPARK" 10
if [ "$FMT" = "tfq5" ]; then
  [ -n "$MODEL" ] || MODEL="$MODELS/Ergo-TFQ-Balanced"
  fetch TensorFold/Ergo-TFQ-Balanced "$MODEL" 445
  if [ "$DRY" -eq 0 ]; then
    nt=$(ls "$MODEL"/moe_L*.tffp5 2>/dev/null | wc -l | tr -d ' ')
    nn=$(ls "$MODEL"/nonmoe-*-of-00011.safetensors 2>/dev/null | wc -l | tr -d ' ')
    [ "$nt" = 63 ] || fail "$MODEL holds $nt of 63 moe_L*.tffp5 shards"
    [ "$nn" = 11 ] || fail "$MODEL holds $nn of 11 nonmoe-*.safetensors shards"
    [ -f "$MODEL/pw_v5_tables.bin" ] || fail "$MODEL is missing pw_v5_tables.bin"
  fi
else
  [ -n "$MODEL" ] || MODEL="$MODELS/Amazon-FMR-Ergo"
  fetch Amazon-FMR/Ergo "$MODEL" 620
  if [ "$DRY" -eq 0 ]; then
    n=$(ls "$MODEL"/model-*-of-00065.safetensors 2>/dev/null | wc -l | tr -d ' ')
    [ "$n" = 65 ] || fail "$MODEL holds $n of the 65 weight shards"
  fi
fi

if [ "$SINGLE" -eq 1 ]; then
  say "5. Writing ergo/single.conf (single 512 GB Mac, TFQ5, chunk=4096, Q$DSPARK_Q DSpark)"
  if [ "$DRY" -eq 0 ]; then
    {
      echo "# written by ergo/oneshot-ergo.sh --single on $(date '+%Y-%m-%d %H:%M')"
      echo "MODEL=\"$MODEL\""
      echo "DSPARK=\"$DSPARK\""
      echo "CHUNK=4096"
      echo "DSPARK_Q=$DSPARK_Q"
      echo "GUARD_GB=$GUARD0_GB"
    } > "$HERE/single.conf"
    sed 's/^/   /' "$HERE/single.conf"
  fi

  CHAMP_FLAGS=""
  if [ "$MODE" = pruned ]; then
    CHAMP_FLAGS="ERGO_ROUTE_MIN_K=4 ERGO_ROUTE_MAX_K=6 ERGO_ROUTE_TAU=0.60 ERGO_ROUTE_P=0.78"
  fi

  say "6. Running on single 512 GB Mac: $WHAT (mode=$MODE, chunk=4096, dspark=Q$DSPARK_Q)"
  [ "$DRY" -eq 1 ] && { info "(dry run: nothing started)"; exit 0; }
  cd "$ROOT" || exit 1
  case "$WHAT" in
    serve)
      [ "$MODE" = stock ] || fail "the server uses stock routing only"
      exec bash ergo/serve_single.sh --context 100000
      ;;
    none)
      info "ready! Start the single-Mac OpenAI API server with:  ergo/serve_single.sh --context 100000"
      info "or run the benchmark pack anytime with:"
      info "  ergo/run_single.sh champ ERGO_BENCH_PACK=1 ERGO_MAX=256"
      ;;
    smoke)
      PROMPT=p4096.ids bash ergo/run_single.sh smoke ERGO_LAYERS=4 ERGO_CHUNK=4096 \
        && info "4-layer check passed on single 512 GB Mac (use --run champion for the full 64-layer model)"
      ;;
    champion|pack)
      # shellcheck disable=SC2086
      bash ergo/run_single.sh champion ERGO_BENCH_PACK=1 ERGO_MAX=256 ERGO_CHUNK=4096 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q" $CHAMP_FLAGS
      ;;
    prune-sweep)
      bash ergo/run_single.sh prune_sweep ERGO_PRUNE_SWEEP=1 ERGO_MAX=256 ERGO_CHUNK=4096 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q"
      ;;
    sweep)
      # shellcheck disable=SC2086
      PROMPT=prose_chat.ids bash ergo/run_single.sh sweep ERGO_CTX_SWEEP=1 ERGO_CONTEXT=132000 ERGO_CHUNK=4096 ERGO_SWEEP_DEC=64 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q" $CHAMP_FLAGS
      ;;
    conc)
      # shellcheck disable=SC2086
      bash ergo/run_single.sh conc ERGO_CHUNK=64 ERGO_CONC_BENCH=1 ERGO_CONC_SLOTS=8 ERGO_DSPARK_SLOTS=8 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q" $CHAMP_FLAGS
      ;;
  esac
  exit $?
fi

# Mirror the 6 GB Ergo-dspark drafter to the 256 GB Mac over TB5 so TP=2 sharded DSpark runs across both GPUs!
if ! peer "test -f '$DSPARK/model.safetensors'"; then
  info "Mirroring 6 GB Ergo-dspark to second Mac over Thunderbolt 5 ($PEER_TB) for TP=2 drafting (~3 s)..."
  run "peer \"mkdir -p '$DSPARK'\" && scp -q -o BatchMode=yes '$DSPARK/config.json' '$DSPARK/model.safetensors' '$PEER_TB:$DSPARK/' < /dev/null"
else
  info "second Mac: Ergo-dspark already present at $DSPARK (TP=2 drafting enabled)"
fi

say "5. Writing ergo/pair.conf ($FMT, $EXPERTS/$((256 - EXPERTS)), chunk=4096, Q$DSPARK_Q TP-DSpark)"
if [ "$DRY" -eq 0 ]; then
  {
    echo "# written by ergo/oneshot-ergo.sh (v3.2-tfq-30plus, $FMT) on $(date '+%Y-%m-%d %H:%M')"
    echo "PEER=$PEER_TB"
    echo "MODEL=\"$MODEL\""
    echo "DSPARK=\"$DSPARK\""
    echo "LIB=\"$LIB\""
    echo "PEER_DIR=ergo-rank1"
    echo "LINKS=("
    awk '{a=$1; sub(/^rdma_/,"",a); b=$3; sub(/^rdma_/,"",b); printf "  \"%s %s %s %s %s %s\"\n", $1, a, $2, $3, b, $4}' "$LINKF"
    echo ")"
    echo "EXPERTS=$EXPERTS"
    echo "CHUNK=4096"
    echo "DSPARK_Q=$DSPARK_Q"
    echo "GUARD_A=$GUARD0_GB"
    echo "GUARD_B=$GUARD1_GB"
    echo "SHARD_PORT=$SHARD_PORT"
  } > "$HERE/pair.conf"
  sed 's/^/   /' "$HERE/pair.conf"
fi

CHAMP_FLAGS=""
if [ "$MODE" = pruned ]; then
  CHAMP_FLAGS="ERGO_ROUTE_MIN_K=4 ERGO_ROUTE_MAX_K=6 ERGO_ROUTE_TAU=0.60 ERGO_ROUTE_P=0.78"
fi

say "6. Running: $WHAT (mode=$MODE, experts=$EXPERTS/$((256 - EXPERTS)), chunk=4096, dspark=Q$DSPARK_Q)"
[ "$DRY" -eq 1 ] && { info "(dry run: nothing started)"; exit 0; }
cd "$ROOT" || exit 1
case "$WHAT" in
  serve)
    [ "$MODE" = stock ] || fail "the server uses stock routing only"
    exec bash ergo/serve_pair.sh --context 100000
    ;;
  none)
    info "ready! Start the OpenAI API server with:  ergo/serve_pair.sh --context 100000"
    info "or run the benchmark pack anytime with:"
    info "  ergo/run_pair.sh champ ERGO_BENCH_PACK=1 ERGO_MAX=256 ERGO_DSPARK=$DSPARK $CHAMP_FLAGS"
    ;;
  smoke)
    PROMPT=p4096.ids bash ergo/run_pair.sh smoke ERGO_LAYERS=4 ERGO_CHUNK=4096 \
      && info "4-layer check passed on both Macs (use --run champion for the full 64-layer model)"
    ;;
  champion|pack)
    # shellcheck disable=SC2086
    bash ergo/run_pair.sh champion ERGO_BENCH_PACK=1 ERGO_MAX=256 ERGO_CHUNK=4096 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q" $CHAMP_FLAGS
    ;;
  prune-sweep)
    bash ergo/run_pair.sh prune_sweep ERGO_PRUNE_SWEEP=1 ERGO_MAX=256 ERGO_CHUNK=4096 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q"
    ;;
  sweep)
    # shellcheck disable=SC2086
    PROMPT=prose_chat.ids bash ergo/run_pair.sh sweep ERGO_TP_EXPERTS=$EXPERTS ERGO_CTX_SWEEP=1 ERGO_CONTEXT=251000 ERGO_CHUNK=4096 ERGO_SWEEP_DEC=64 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q" $CHAMP_FLAGS
    ;;
  conc)
    # shellcheck disable=SC2086
    bash ergo/run_pair.sh conc ERGO_TP_EXPERTS=$EXPERTS ERGO_CHUNK=64 ERGO_CONC_BENCH=1 ERGO_CONC_SLOTS=8 ERGO_DSPARK_SLOTS=8 "ERGO_DSPARK=$DSPARK" "ERGO_DSPARK_Q=$DSPARK_Q" $CHAMP_FLAGS
    ;;
esac
