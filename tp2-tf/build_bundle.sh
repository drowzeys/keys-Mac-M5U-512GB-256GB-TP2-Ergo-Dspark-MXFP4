#!/bin/bash
# build_bundle.sh VERSION MCDMA_DIR [OUT_DIR]: the two-Mac release bundle, from this source tree on an M5 Mac.
# Needs Zig 0.17.0, full Xcode with the Metal toolchain, and a built checkout of https://github.com/ashhart/MCDMA
# (its build/rpc/libmcdma-fabric.dylib). Prints the bundle's SHA-256.
set -euo pipefail
VER="$1"; MCDMA="$2"; OUT="${3:-$PWD/dist}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="keys-glm53-tp2-tf-macos-arm64-$VER"
cd "$ROOT"
DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}" zig build native -Doptimize=ReleaseFast
S="$OUT/$NAME"; rm -rf "$S"; mkdir -p "$S/bin" "$S/lib" "$S/tools" "$S/bench" "$S/LICENSES"
cp zig-out/native/bin/tensorfold-native "$S/bin/"
cc -O2 -o "$S/bin/shard_srv" tp2-tf/shard_srv.c -lpthread
cp "$MCDMA/build/rpc/libmcdma-fabric.dylib" "$S/lib/"
cp "$MCDMA/LICENSE" "$S/LICENSES/MCDMA-Apache-2.0.txt"
echo "MCDMA $(git -C "$MCDMA" rev-parse HEAD) https://github.com/ashhart/MCDMA" > "$S/lib/MCDMA-VERSION.txt"
cp tp2-tf/memguard.py glm53/tools/merge_mtp_head.py "$S/tools/"
cp glm53/bench/*.py "$S/bench/"
cp LICENSE NOTICE THIRD_PARTY_NOTICES.md MODIFICATIONS.md "$S/"
cp -R LICENSES/. "$S/LICENSES/"
echo "$VER" > "$S/VERSION"
codesign -f -s - "$S/bin/tensorfold-native" "$S/bin/shard_srv" "$S/lib/libmcdma-fabric.dylib"
tar -czf "$OUT/$NAME.tar.gz" -C "$OUT" "$NAME"
(cd "$OUT" && shasum -a 256 "$NAME.tar.gz" | tee "$NAME.tar.gz.sha256")
