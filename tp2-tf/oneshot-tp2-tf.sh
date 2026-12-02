#!/bin/bash
# oneshot-tp2-tf.sh: full GLM-5.3 (MLX 4-bit + MTP head) on TensorFold's glm_ax engine, tensor parallel (TP=2) over
# two Apple M5 Ultra Macs: a 512 GB Mac (rank 0, serves HTTP) and a 256 GB Mac (rank 1), Thunderbolt 5 RDMA.
#
# Run it on the 512 GB Mac; it drives the 256 GB Mac over ssh and stays in the foreground while the server runs.
#
#   ./oneshot-tp2-tf.sh --peer USER@SECOND_MAC --dry-run            # print every step and command, change nothing
#   ./oneshot-tp2-tf.sh --peer USER@SECOND_MAC --preset mtp         # fastest prose, code and several streams
#   ./oneshot-tp2-tf.sh --peer USER@SECOND_MAC --preset dspark      # DSpark + MTP: fastest for one stream of edits
#   ./oneshot-tp2-tf.sh --peer USER@SECOND_MAC --status             # / --stop   (from a second terminal)
#
# Presets (measured numbers are in README.md):
#   mtp      MTP head, one draft a step. The default.
#   dspark   the DSpark drafter beside the MTP head; the engine picks per stream (opt-in, see its limits)
#
# Options:
#   --dir DIR        install and data folder, the same absolute path on both Macs (default /Users/Shared/glm53-tp2-tf)
#   --bundle FILE    use a local release bundle instead of downloading it
#   --model DIR      a GLM-5.3 4-bit folder that already holds the MTP head (skips the download and the merge)
#   --dspark DIR     a RedHatAI/GLM-5.3-speculator.dspark folder (skips that download)
#   --context N      context in tokens (default 65536)
#   --parallel N     streams at once (default 4)
#   --port N         HTTP port on the first Mac, bound to 127.0.0.1 (default 8030)
#   --env K=V        one more engine setting for both ranks (repeatable)
#   --yes            do not ask before starting the server
#
# What it does (no sudo anywhere):
#   1. checks both Macs: macOS, memory (512 GB and 256 GB), RDMA enabled, the GPU wired limit, ssh, disk;
#   2. finds the Thunderbolt 5 RDMA links and writes each rank's link settings;
#   3. installs the release bundle on both Macs (the server, the MCDMA link library, the shard server, a memory guard);
#   4. downloads the pinned weights on the first Mac and links the MTP head in (the DSpark drafter for --preset dspark);
#   5. writes the second Mac's small model folder (config and tokenizer; it reads its share of the weights from
#      the first Mac over Thunderbolt at each start, so it needs no copy of the 395 GB pack);
#   6. starts rank 1, then rank 0, each under a memory guard, and waits for a "Canberra" answer.
set -u
set -o pipefail

RELEASE="tp2-tf-v0.1.0"
REPO="drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit"
BUNDLE_NAME="keys-glm53-tp2-tf-macos-arm64-0.1.0.tar.gz"
BUNDLE_SHA256="d3dc1643082fccf16f4c68fe6c02101ca4782a2ff090e4174a4dc969aa0f337a"
PACK_REPO="mlx-community/GLM-5.3-4bit"
PACK_REV="81ad9b73c6188f808737dbb52458f082d249dcbe"
HEAD_REPO="inferencerlabs/GLM-5.3-MTP-MLX"
HEAD_REV="f1187efee8cf60319a7d782c3488cfd96017c5ce"
DSPARK_REPO="RedHatAI/GLM-5.3-speculator.dspark"
DSPARK_REV="2c78becf7a5fd2128fb74284c850dc0ef2ce46ef"
DSPARK_SHA256="d255a70191470d60a23c794852a29a64590f974fc759168d263068ebe5bfc36a"
MIN_MACOS="27.2.1"
MIN_RAM0_GB=500; MIN_RAM1_GB=250
WIRED0_MB=500000; WIRED1_MB=249000     # GPU wired limits the measured runs used
LOAD0_GB=470; LOAD1_GB=214             # each rank's load limit
GUARD0_GB=45; GUARD1_GB=42             # the memory guards stop a rank under this much reclaimable memory
CHANNELS=1152                          # rank 0's share of each expert's 2048 channels (rank 1 takes 896)
CACHE_GB=15

PEER=""; DIR="/Users/Shared/glm53-tp2-tf"; BUNDLE=""; MODEL=""; DSPARK=""; PRESET="mtp"
CTX=65536; PAR=4; PORT=8030; EXTRA=""; DRY=0; YES=0; ACTION=run
while [ $# -gt 0 ]; do
  case "$1" in
    --peer) PEER="$2"; shift ;;
    --preset) PRESET="$2"; shift ;;
    --dir) DIR="$2"; shift ;;
    --bundle) BUNDLE="$2"; shift ;;
    --model) MODEL="$2"; shift ;;
    --dspark) DSPARK="$2"; shift ;;
    --context) CTX="$2"; shift ;;
    --parallel) PAR="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --env) EXTRA="$EXTRA $2"; shift ;;
    --dry-run) DRY=1 ;;
    --yes|-y) YES=1 ;;
    --status) ACTION=status ;;
    --stop) ACTION=stop ;;
    -h|--help) sed -n '2,34p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -n "$PEER" ] || { echo "--peer USER@SECOND_MAC is required (the 256 GB Mac, reachable over ssh without a password)"; exit 2; }
case "$PRESET" in mtp|dspark) ;; *) echo "--preset must be mtp or dspark"; exit 2 ;; esac

say() { printf '\n== %s\n' "$*"; }
info() { printf '   %s\n' "$*"; }
fail() { printf '   FAILED: %s\n' "$*"; exit 1; }
run() { printf '   $ %s\n' "$*"; [ "$DRY" -eq 1 ] && return 0; eval "$@" || fail "this command failed (exit $?): $*"; }
peer() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$PEER" "$@" < /dev/null; }
LOG="$DIR/logs"; APP="$DIR/app"; HF="$DIR/hf"; R1="$DIR/rank1-meta"
BIN="$APP/bin/tensorfold-native"; LIB="$APP/lib/libmcdma-fabric.dylib"
LINK_PORT=$((7800 + $(date +%s) % 200)); SHARD_PORT=7495   # a fresh link port each start

# ---------------------------------------------------------------------------------------------------------------
status() {
  say "Status"
  if curl -fsS -m 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then info "server answers on port ${PORT}"; else info "server not answering on port ${PORT}"; fi
  pgrep -fl "[t]ensorfold-native serve" | cut -c1-80 | sed 's/^/   first Mac: /'
  peer 'pgrep -fl "[t]ensorfold-native serve" | cut -c1-80' | sed 's/^/   second Mac: /'
}
stop() {
  say "Stopping the server on both Macs"
  run "pkill -f '[t]ensorfold-native serve' ; pkill -f '$APP/bin/[s]hard_srv' ; true"
  run "peer \"pkill -f '[t]ensorfold-native serve' ; true\""
}
[ "$ACTION" = status ] && { status; exit 0; }
[ "$ACTION" = stop ] && { stop; exit 0; }

# ---------------------------------------------------------------------------------------------------------------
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
checks() {
  say "1. Checking both Macs"
  peer true || fail "cannot ssh to $PEER without a password (set up an ssh key first)"
  check_mac "first Mac" "" "$MIN_RAM0_GB" "$WIRED0_MB"
  check_mac "second Mac" "peer" "$MIN_RAM1_GB" "$WIRED1_MB"
  command -v python3 >/dev/null || fail "python3 not found (install the Xcode Command Line Tools: xcode-select --install)"
  peer "command -v python3 >/dev/null" || fail "python3 not found on the second Mac (xcode-select --install)"
  if pgrep -f "[t]ensorfold-native serve" >/dev/null || peer 'pgrep -f "[t]ensorfold-native serve" >/dev/null'; then
    fail "a TensorFold server is already running on one of the Macs: stop it first (--stop)"
  fi
  cat <<EOF
   Memory: rank 0 wires about 225 GiB of weights plus caches on the first Mac, rank 1 about 175 GiB on the second.
   Quit other GPU and memory-heavy apps on BOTH Macs first. Each rank runs under a memory guard that stops it when
   reclaimable memory falls under ${GUARD0_GB} GiB (first Mac) or ${GUARD1_GB} GiB (second Mac).
EOF
}

# ---------------------------------------------------------------------------------------------------------------
normmac() { echo "$1" | tr 'A-F' 'a-f' | awk -F: '{for (k=1;k<=NF;k++) printf "%s%02s", (k>1?":":""), $k}' | tr ' ' 0; }
# links: for every active Thunderbolt RDMA port here, find the port it is cabled to on the second Mac
links() {
  say "2. Thunderbolt 5 RDMA links"
  local devs pinfo d i s ip mac pd own neigh m attempt a b c e f n
  devs=$(ibv_devices | awk '/rdma_/ {print $1}')
  LINKS=$(mktemp -t tp2links)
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
    echo "$d $ip $pd" >> "$LINKS"       # here-device here-address there-device there-address
    info "link: here $d ($ip)  <->  second Mac ${pd% *} (${pd#* })"
  done
  n=$(wc -l < "$LINKS" | tr -d ' ')
  [ "$n" -ge 1 ] || fail "no Thunderbolt RDMA link found between the Macs (cables in, both ports active?)"
  [ "$n" -le 8 ] || fail "more than eight links found"
  info "$n link(s), used as one bonded link (the measured numbers are with four cables)"
  local p0; p0=$(head -1 "$LINKS" | awk '{print $4}')
  PEER_TB="${PEER%@*}@$p0"; [ "${PEER#*@}" = "$PEER" ] && PEER_TB="$p0"
  # rank 0 opens its devices and meets rank 1 at rank 1's address on each cable; rank 1 the mirror image
  DEV0=$(awk '{printf "%s\"%s\"", (NR>1?",":""), $1}' "$LINKS")
  VIA0=$(awk '{d=$1; sub(/^rdma_/,"",d); printf "%s\"%s/%s\"", (NR>1?",":""), d, $4}' "$LINKS")
  DEV1=$(awk '{printf "%s\"%s\"", (NR>1?",":""), $3}' "$LINKS")
  VIA1=$(awk '{d=$3; sub(/^rdma_/,"",d); printf "%s\"%s/%s\"", (NR>1?",":""), d, $2}' "$LINKS")
  SHARD_IPS=$(awk '{printf "%s%s", (NR>1?" ":""), $2}' "$LINKS")
  REMOTE=$(awk -v p="$SHARD_PORT" '{printf "%s%s@%s:%s", (NR>1?",":""), $4, $2, p}' "$LINKS")
  [ "$DRY" -eq 1 ] && return
  ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$PEER_TB" true < /dev/null || fail "cannot ssh to the second Mac over Thunderbolt ($PEER_TB)"
}

# ---------------------------------------------------------------------------------------------------------------
install_bundle() {
  say "3. Install the release bundle on both Macs"
  run "mkdir -p '$DIR' '$LOG'"
  run "peer \"mkdir -p '$DIR' '$LOG'\""
  if [ -z "$BUNDLE" ]; then
    BUNDLE="$DIR/$BUNDLE_NAME"
    [ -f "$BUNDLE" ] || run "curl -fL --retry 3 -o '$BUNDLE' 'https://github.com/${REPO}/releases/download/${RELEASE}/${BUNDLE_NAME}'"
  fi
  if [ "$DRY" -eq 0 ]; then
    local got; got=$(shasum -a 256 "$BUNDLE" | awk '{print $1}')
    if [ "$BUNDLE_SHA256" != "__BUNDLE_SHA256__" ] && [ "$got" != "$BUNDLE_SHA256" ]; then
      fail "bundle SHA-256 $got does not match the pinned $BUNDLE_SHA256"
    fi
    info "bundle SHA-256 $got"
  fi
  # unpack beside the old copy and swap the folder in: a binary that is in use is never written over
  local inst="rm -rf '$APP.new' && mkdir -p '$APP.new' && tar -xzf '$DIR/bundle.tar.gz' -C '$APP.new' --strip-components 1 && xattr -dr com.apple.quarantine '$APP.new' 2>/dev/null; rm -rf '$APP.old'; { [ ! -d '$APP' ] || mv '$APP' '$APP.old'; } && mv '$APP.new' '$APP' && rm -rf '$APP.old'"
  run "[ '$BUNDLE' -ef '$DIR/bundle.tar.gz' ] || cp '$BUNDLE' '$DIR/bundle.tar.gz'"
  run "$inst"
  run "scp -q -o BatchMode=yes '$DIR/bundle.tar.gz' '$PEER_TB:$DIR/bundle.tar.gz' < /dev/null"
  run "ssh -o BatchMode=yes '$PEER_TB' \"$inst\" < /dev/null"
  info "the binaries are ad-hoc signed, not notarized; the download quarantine flag was cleared on $APP only"
}

# ---------------------------------------------------------------------------------------------------------------
hf_cli() {
  local d ub
  if command -v hf >/dev/null; then echo hf; return; fi
  if command -v huggingface-cli >/dev/null; then echo huggingface-cli; return; fi
  ub="$(python3 -m site --user-base 2>/dev/null || true)"
  for d in "${HOME}/.local/bin" "${ub:+${ub}/bin}"; do
    [ -n "$d" ] && [ -x "${d}/hf" ] && { echo "${d}/hf"; return; }
  done
  echo ""
}
# snapshot REPO REV: print the snapshot folder, from your Hugging Face cache when it is whole, else downloaded
snapshot() {
  local repo="$1" rev="$2" name hub cli
  name="models--$(echo "$repo" | sed 's#/#--#')"
  cli="$(hf_cli)"
  for hub in "${HF_HOME:-$HOME/.cache/huggingface}/hub" "$HF/hub"; do
    if [ -f "$hub/$name/snapshots/$rev/config.json" ] && [ -n "$cli" ] && \
       HF_HUB_OFFLINE=1 HF_HOME="${hub%/hub}" $cli download "$repo" --revision "$rev" --quiet >/dev/null 2>&1; then
      echo "$hub/$name/snapshots/$rev"; return
    fi
  done
  if [ -z "$cli" ]; then
    [ "$DRY" -eq 1 ] || fail "no Hugging Face CLI found; install it with: python3 -m pip install --user -U huggingface_hub"
    cli=hf
  fi
  run "HF_HOME='$HF' $cli download $repo --revision $rev" >&2
  echo "$HF/hub/$name/snapshots/$rev"
}

weights() {
  say "4. Weights (first Mac only)"
  if [ -n "$MODEL" ]; then
    [ "$DRY" -eq 1 ] || [ -f "$MODEL/config.json" ] || fail "--model $MODEL has no config.json"
    info "model folder: $MODEL"
  else
    local pack head free
    free=$(df -g "$DIR" 2>/dev/null | awk 'NR==2{print $4}')
    info "free disk under $DIR: ${free:-?} GB (the 4-bit pack is about 395 GB unless it is in your Hugging Face cache)"
    pack="$(snapshot "$PACK_REPO" "$PACK_REV")"; info "4-bit pack: $pack"
    head="$(snapshot "$HEAD_REPO" "$HEAD_REV")"; info "MTP head: $head"
    MODEL="$DIR/GLM-5.3-4bit-MTP"
    if [ -f "$MODEL/config.json" ] && grep -q '"num_nextn_predict_layers": 1' "$MODEL/config.json"; then
      info "merged folder already there: $MODEL"
    else
      run "python3 -I '$APP/tools/merge_mtp_head.py' merge --base '$pack' --head '$head' --out '$MODEL'"
    fi
  fi
  if [ "$PRESET" = dspark ]; then
    [ -n "$DSPARK" ] || DSPARK="$(snapshot "$DSPARK_REPO" "$DSPARK_REV")"
    info "DSpark drafter: $DSPARK (GLM-5.3 License; read on the first Mac only)"
    if [ "$DRY" -eq 0 ]; then
      local sha; sha="$(shasum -a 256 "$DSPARK/model.safetensors" | awk '{print $1}')"
      [ "$sha" = "$DSPARK_SHA256" ] || fail "DSpark drafter SHA-256 $sha is not the pinned $DSPARK_SHA256"
    fi
  fi
}

# The second Mac gets the model folder's small files and an empty file per shard: the engine there asks the first
# Mac's shard server for the bytes of its share (GLM_AX_REMOTE_SHARDS), so no weights are stored on it.
rank1_meta() {
  say "5. The second Mac's model folder (config and tokenizer only)"
  local stage="$DIR/rank1-stage"
  run "rm -rf '$stage' && mkdir -p '$stage'"
  if [ "$DRY" -eq 0 ]; then
    local f
    for f in "$MODEL"/*; do
      case "$f" in
        *.safetensors) : > "$stage/$(basename "$f")" ;;
        *) [ -f "$f" ] && cp -L "$f" "$stage/" ;;
      esac
    done
  fi
  run "peer \"rm -rf '$R1.new'\" && scp -q -r -o BatchMode=yes '$stage' '$PEER_TB:$R1.new' < /dev/null"
  run "peer \"rm -rf '$R1' && mv '$R1.new' '$R1'\""
}

# ---------------------------------------------------------------------------------------------------------------
STOPPED=0
cleanup() {
  [ "$STOPPED" -eq 1 ] && return; STOPPED=1
  printf '\n   stopping both ranks\n'
  pkill -f "[t]ensorfold-native serve" 2>/dev/null
  pkill -f "$APP/bin/[s]hard_srv" 2>/dev/null
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$PEER_TB" 'pkill -f "[t]ensorfold-native serve"; true' < /dev/null 2>/dev/null
}
serve() {
  say "6. Start (rank 1 on the second Mac, rank 0 here)"
  local common drafts="" args guard
  [ "$PRESET" = dspark ] && drafts="GLM_AX_DSPARK=$DSPARK GLM_AX_DUAL=1 GLM_AX_DSPARK_FLOOR=0.6"
  common="GLM_AX_TP_RANKS=2 GLM_AX_TP_KV=replicated GLM_AX_TP_CHANNELS=$CHANNELS GLM_AX_TP_HEADS=1 GLM_AX_DRAFT_DEPTH=1 GLM_AX_MTP_FLOOR=off GLM_AX_BATCH=1 GLM_AX_TP_CACHE_GB=$CACHE_GB $drafts$EXTRA"
  args="--name glm53 --host 127.0.0.1 --context $CTX --parallel $PAR --reasoning-effort low --prompt-cache-gib 0 --no-update-check"
  guard="$APP/tools/memguard.py"
  info "settings on both ranks: $common"
  cat <<EOF
   macOS may ask on each Mac whether the server may "find devices on your local network": allow it, or the two
   ranks cannot connect. Keep this terminal open: the server stops when this script ends (Ctrl-C stops both ranks).
EOF
  if [ "$YES" -eq 0 ] && [ "$DRY" -eq 0 ] && [ -t 0 ]; then
    local ans; read -r -p "   Start the server now? [Y/n] " ans; case "$ans" in n|N|no) exit 0 ;; esac
  fi
  if [ "$DRY" -eq 1 ]; then
    info "(dry run) would write $DIR/tp0.json and tp1.json, start shard_srv on: $SHARD_IPS,"
    info "          rank 1 with GLM_AX_REMOTE_SHARDS=$REMOTE, then rank 0 on port $PORT"
    return
  fi
  cat > "$DIR/tp0.json" <<EOF
{"rank":0,"library":"$LIB","links":[{"peer":1,"devices":[$DEV0],"vias":[$VIA0],"port":$LINK_PORT,"name":"glmax"}]}
EOF
  cat > "$DIR/tp1.json" <<EOF
{"rank":1,"library":"$LIB","links":[{"peer":0,"devices":[$DEV1],"vias":[$VIA1],"port":$LINK_PORT,"name":"glmax"}]}
EOF
  scp -q -o BatchMode=yes "$DIR/tp1.json" "$PEER_TB:$DIR/tp1.json" < /dev/null || fail "could not copy the link settings"
  trap cleanup EXIT INT TERM
  # the shard server answers on the Thunderbolt link-local addresses only; it serves the (public) weight files
  # shellcheck disable=SC2086
  "$APP/bin/shard_srv" "$MODEL" "$SHARD_PORT" $SHARD_IPS > "$LOG/shard_srv.log" 2>&1 < /dev/null &
  # each rank: the server, and a guard that stops it when the Mac runs short of memory
  ssh -o BatchMode=yes "$PEER_TB" "script -q /dev/null bash -c 'env GLM_AX_REMOTE_SHARDS=$REMOTE GLM_AX_TP_SETTINGS=$DIR/tp1.json GLM_AX_TP_RANK=1 GLM_AX_LOAD_LIMIT_GB=$LOAD1_GB $common $BIN serve $R1 $args --port $((PORT + 1)) & Q=\$!; python3 $guard --pid \$Q --min-gb $GUARD1_GB > $LOG/memguard-r1.log 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC'" < /dev/null > "$LOG/rank1.log" 2>&1 &
  sleep 2
  script -q /dev/null bash -c "env GLM_AX_TP_SETTINGS=$DIR/tp0.json GLM_AX_TP_RANK=0 GLM_AX_LOAD_LIMIT_GB=$LOAD0_GB $common '$BIN' serve '$MODEL' $args --port $PORT & Q=\$!; python3 '$guard' --pid \$Q --min-gb $GUARD0_GB > '$LOG/memguard-r0.log' 2>&1 & G=\$!; wait \$Q; RC=\$?; kill \$G 2>/dev/null; exit \$RC" < /dev/null > "$LOG/rank0.log" 2>&1 &
  R0=$!
  info "waiting for the server (rank 1 reads its share over Thunderbolt: about three to five minutes)"
  local i up=0
  for i in $(seq 1 300); do
    curl -fsS -m 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && { up=1; break; }
    kill -0 "$R0" 2>/dev/null || break
    sleep 3
  done
  if [ "$up" -ne 1 ]; then
    tr '\r' '\n' < "$LOG/rank0.log" | grep -v '^$' | tail -8; tr '\r' '\n' < "$LOG/rank1.log" | grep -v '^$' | tail -8
    cat "$LOG/memguard-r0.log" 2>/dev/null
    fail "the server did not start (logs: $LOG)"
  fi
  local ans
  ans=$(curl -fsS -m 300 "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"glm53","messages":[{"role":"user","content":"What is the capital of Australia? Answer in one word."}],"max_tokens":200,"temperature":0}')
  echo "$ans" | grep -q "Canberra" && info "smoke test: Canberra" || { echo "$ans"; fail "smoke test did not answer Canberra"; }
  info "serving http://127.0.0.1:${PORT}/v1 (OpenAI-compatible, model name glm53; logs in $LOG)"
  info "preset $PRESET, context $CTX, $PAR streams. Ctrl-C here, or --stop from another terminal, stops both ranks."
  wait "$R0"
  info "rank 0 exited (code $?)"
}

checks
[ "$DRY" -eq 1 ] || mkdir -p "$DIR" "$LOG"
links
install_bundle
weights
rank1_meta
serve
