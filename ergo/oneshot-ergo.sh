#!/bin/bash
# Amazon Ergo 1.1T (MXFP4) + Ergo-dspark on two M5 Ultra Mac Studios (512 GB + 256 GB), TensorFold, uneven TP=2.
# One shot: checks both Macs, finds the Thunderbolt links, fetches what is missing, builds, and runs a benchmark.
#
#   ergo/oneshot-ergo.sh --peer USER@SECOND_MAC [options]
#
# Run it on the 512 GB Mac from a clone of this repository. USER@SECOND_MAC is the 256 GB Mac, reachable over ssh
# without a password.
#
#   --model DIR      an existing download of huggingface.co/Amazon-FMR/Ergo (default: fetch into --models-dir, 583 GB)
#   --dspark DIR     an existing download of huggingface.co/Amazon-FMR/Ergo-dspark (default: fetch, about 6 GB)
#   --models-dir DIR where to download (default ~/models)
#   --run WHAT       smoke (a 4-layer check, the default), pack (plain and drafted decode on three prompts, ~4 min),
#                    sweep (first token, prompt speed and decode from 8K to 250K, ~12 min), none
#   --experts N      routed experts on the 512 GB Mac (default 176; sweep uses 180 for the 250K context)
#   --dry-run        print what would be done
#
# What it needs and will NOT do for you (it never uses sudo):
#   * macOS 27.2.1 or later on both Macs, RDMA over Thunderbolt enabled (rdma_ctl enable, from Recovery)
#   * GPU wired limits of 500000 MB (512 GB Mac) and 249000 MB (256 GB Mac): sudo sysctl iogpu.wired_limit_mb=...
#   * Zig 0.17.0 on the 512 GB Mac, and the `hf` tool if the models are to be downloaded
# The 256 GB Mac needs no copy of the weights: it reads its share over the Thunderbolt links at each start.
# Each rank runs under ergo/memguard.py; quit other large programs on both Macs first.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(dirname "$HERE")"
MIN_MACOS="27.2.1"; MIN_RAM0_GB=500; MIN_RAM1_GB=250; WIRED0_MB=500000; WIRED1_MB=249000
GUARD0_GB=45; GUARD1_GB=42; SHARD_PORT=7496
# the link library (github.com/ashhart/MCDMA, Apache-2.0), as built for this pair's GLM-5.3 release
LIB_URL="https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit/releases/download/tp2-tf-v0.1.0/keys-glm53-tp2-tf-macos-arm64-0.1.0.tar.gz"
LIB_SHA256="d3dc1643082fccf16f4c68fe6c02101ca4782a2ff090e4174a4dc969aa0f337a"
LIB_DIR=".local/opt/ergo-pair"   # under each Mac's home folder

PEER=""; MODEL=""; DSPARK=""; MODELS="$HOME/models"; WHAT=smoke; EXPERTS=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --peer) PEER="$2"; shift ;;
    --model) MODEL="$2"; shift ;;
    --dspark) DSPARK="$2"; shift ;;
    --models-dir) MODELS="$2"; shift ;;
    --run) WHAT="$2"; shift ;;
    --experts) EXPERTS="$2"; shift ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -n "$PEER" ] || { echo "--peer USER@SECOND_MAC is required (the 256 GB Mac, reachable over ssh without a password)"; exit 2; }
case "$WHAT" in smoke|pack|sweep|none) ;; *) echo "--run must be smoke, pack, sweep or none"; exit 2 ;; esac
[ -n "$EXPERTS" ] || { [ "$WHAT" = sweep ] && EXPERTS=180 || EXPERTS=176; }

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
  if [ "$rdma" != "enabled" ]; then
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
    # the cable's far end: ask the link's IPv6 all-nodes group, then read this port's own neighbour table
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
    echo "$d $ip $pd" >> "$LINKF"       # here-device here-address there-device there-address
    info "link: here $d ($ip)  <->  second Mac ${pd% *} (${pd#* })"
  done
  n=$(wc -l < "$LINKF" | tr -d ' ')
  [ "$n" -ge 1 ] || fail "no Thunderbolt RDMA link found between the Macs (cables in, both ports active?)"
  [ "$n" -le 8 ] || fail "more than eight links found"
  info "$n link(s), used as one bonded link (the measured numbers are with four cables)"
}

say "1. Checking both Macs"
peer true || fail "cannot ssh to $PEER without a password (set up an ssh key first)"
check_mac "first Mac" "" "$MIN_RAM0_GB" "$WIRED0_MB"
check_mac "second Mac" "peer" "$MIN_RAM1_GB" "$WIRED1_MB"
command -v python3 >/dev/null || fail "python3 not found (xcode-select --install)"
peer "command -v python3 >/dev/null" || fail "python3 not found on the second Mac (xcode-select --install)"
command -v zig >/dev/null || fail "zig not found: install Zig 0.17.0 (ziglang.org/download) and put it on PATH"
[ "$(zig version)" = "0.17.0" ] || fail "Zig $(zig version) found; this tree builds with 0.17.0"
if pgrep -f "[t]f-ergo-tp" >/dev/null || peer 'pgrep -f "[t]f-ergo-tp" >/dev/null'; then fail "an Ergo run is already going on one of the Macs"; fi
info "Memory: the 512 GB Mac wires about 398 GiB and the 256 GB Mac about 194 GiB. Quit other large programs on both."

links
PEER_TB="$(head -1 "$LINKF" | awk '{print $4}')"
case "$PEER" in *@*) PEER_TB="${PEER%@*}@$PEER_TB" ;; esac

say "3. The link library"
LIB="$HOME/$LIB_DIR/libmcdma-fabric.dylib"
if [ ! -f "$LIB" ] && [ "$DRY" -eq 0 ]; then
  T="$(mktemp -d -t ergolib)"
  run "curl -fL --retry 3 -o '$T/bundle.tar.gz' '$LIB_URL'"
  [ "$(shasum -a 256 "$T/bundle.tar.gz" | awk '{print $1}')" = "$LIB_SHA256" ] || fail "the downloaded bundle's SHA-256 does not match"
  run "mkdir -p '$HOME/$LIB_DIR' && tar -xzf '$T/bundle.tar.gz' -C '$T' && cp \"\$(find '$T' -name libmcdma-fabric.dylib | head -1)\" '$LIB.new' && mv -f '$LIB.new' '$LIB'"
  rm -rf "$T"
fi
info "first Mac: $LIB"
if ! peer "test -f $LIB_DIR/libmcdma-fabric.dylib"; then
  run "peer 'mkdir -p $LIB_DIR' && scp -q -o BatchMode=yes '$LIB' '$PEER:$LIB_DIR/libmcdma-fabric.dylib.new' < /dev/null && peer 'mv -f $LIB_DIR/libmcdma-fabric.dylib.new $LIB_DIR/libmcdma-fabric.dylib'"
fi
PEER_HOME="$(peer 'echo $HOME')"
[ "$PEER_HOME" = "$HOME" ] || fail "the two Macs' home folders differ ($HOME, $PEER_HOME): the library must sit at the same path on both; edit LIB in ergo/pair.conf by hand"

say "4. The models"
fetch() {  # fetch REPO DIR NEED_GB
  if [ -f "$2/config.json" ]; then info "$1: using $2"; return 0; fi
  command -v hf >/dev/null || fail "$1 is not at $2 and the hf tool is missing (pip install -U huggingface_hub), or pass --model / --dspark"
  local free; free=$(df -g "$(dirname "$2")" 2>/dev/null | awk 'NR==2 {print $4}')
  [ "${free:-0}" -ge "$3" ] || fail "$1 needs about $3 GB free under $(dirname "$2"); ${free:-0} GB are free"
  run "mkdir -p '$2' && hf download '$1' --local-dir '$2'"
}
[ -n "$MODEL" ] || MODEL="$MODELS/Amazon-FMR-Ergo"
[ -n "$DSPARK" ] || DSPARK="$MODELS/Amazon-FMR-Ergo-dspark"
fetch Amazon-FMR/Ergo-dspark "$DSPARK" 10
fetch Amazon-FMR/Ergo "$MODEL" 620
if [ "$DRY" -eq 0 ]; then
  n=$(ls "$MODEL"/model-*-of-00065.safetensors 2>/dev/null | wc -l | tr -d ' ')
  [ "$n" = 65 ] || fail "$MODEL holds $n of the 65 weight shards"
fi

say "5. Building the driver"
[ -d /Applications/Xcode.app ] && export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
run "cd '$ROOT' && zig build tf-ergo-tp -Doptimize=ReleaseFast"

say "6. Writing ergo/pair.conf"
if [ "$DRY" -eq 0 ]; then
  {
    echo "# written by ergo/oneshot-ergo.sh on $(date '+%Y-%m-%d %H:%M')"
    echo "PEER=$PEER_TB"
    echo "MODEL=\"$MODEL\""
    echo "DSPARK=\"$DSPARK\""
    echo "LIB=\"$LIB\""
    echo "PEER_DIR=ergo-rank1"
    echo "LINKS=("
    awk '{a=$1; sub(/^rdma_/,"",a); b=$3; sub(/^rdma_/,"",b); printf "  \"%s %s %s %s %s %s\"\n", $1, a, $2, $3, b, $4}' "$LINKF"
    echo ")"
    echo "EXPERTS=$EXPERTS"
    echo "GUARD_A=$GUARD0_GB"
    echo "GUARD_B=$GUARD1_GB"
    echo "SHARD_PORT=$SHARD_PORT"
  } > "$HERE/pair.conf"
  sed 's/^/   /' "$HERE/pair.conf"
fi

say "7. Running: $WHAT"
[ "$DRY" -eq 1 ] && { info "(dry run: nothing started)"; exit 0; }
cd "$ROOT" || exit 1
case "$WHAT" in
  none) info "ready: ergo/run_pair.sh TAG NAME=VALUE ... (see its header)" ;;
  smoke) PROMPT=p1024.ids bash ergo/run_pair.sh smoke ERGO_LAYERS=4 ERGO_CHUNK=1024 && info "the 4-layer check ran on both Macs (a slice cannot generate text; use --run pack for the full model)" ;;
  pack) bash ergo/run_pair.sh pack ERGO_BENCH_PACK=1 ERGO_MAX=256 "ERGO_DSPARK=$DSPARK" ;;
  sweep) PROMPT=prose_chat.ids bash ergo/run_pair.sh sweep ERGO_CTX_SWEEP=1 ERGO_CONTEXT=256000 ERGO_CHUNK=1024 ERGO_SWEEP_DEC=64 "ERGO_DSPARK=$DSPARK" ;;
esac
