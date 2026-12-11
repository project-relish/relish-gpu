#!/bin/sh
# M4: the Metal frontend (metal/, Rust) for arm64e + relish_gallium.c, linked with gallium freedreno into
# out/relish-metalbench-release, and the test kernels (tools/m3/kernels.metal) as out/m4/kernels.air.
#   sh build-m4.sh 2>&1 | tee out/build-m4.log
# Rust for arm64e (UniXNU's recipe): no prebuilt std, so cargo +1.98.0 -Z build-std from rust-src (RUSTC_BOOTSTRAP).
#   DEBUG=1   the debugoptimized Mesa build (asserts on) instead of the release one
set -e
here=$(cd "$(dirname "$0")" && pwd)
top=$(dirname "$here")
B=$top/build/relish-gpu; OUT=$here/out
mkdir -p "$OUT/m4" "$B"

echo "== kernels.air"
xcrun -sdk macosx metal -c "$here/tools/m3/kernels.metal" -o "$OUT/m4/kernels.air"

# cargo 1.98.0: rustup's cargo proxy (PATH or ~/.cargo/bin) with +1.98.0, else Homebrew's rustup (no proxies linked)
# through `rustup run 1.98.0 cargo`. sh does not read the shell profile, so PATH may lack ~/.cargo/bin.
PATH="$PATH:${CARGO_HOME:-$HOME/.cargo}/bin:/opt/homebrew/bin"
if command -v cargo >/dev/null 2>&1; then CARGO_CMD="cargo +1.98.0"
elif command -v rustup >/dev/null 2>&1; then
	# the toolchain's own cargo and rustc, by path (rustup run leaves rustc off PATH here)
	TC_BIN=$(dirname "$(rustup which --toolchain 1.98.0 rustc)")
	export PATH="$TC_BIN:$PATH" RUSTC="$TC_BIN/rustc"
	CARGO_CMD="$TC_BIN/cargo"
else echo "build-m4.sh: neither cargo nor rustup found"; exit 1; fi
echo "== cargo (relish-metal, arm64e-apple-darwin) with: $CARGO_CMD"
RUSTC_BOOTSTRAP=1 MACOSX_DEPLOYMENT_TARGET=27.0 $CARGO_CMD -Z build-std=std,panic_unwind build --release \
	--manifest-path "$here/metal/Cargo.toml" --target arm64e-apple-darwin --target-dir "$B/metal-target"
cp "$B/metal-target/arm64e-apple-darwin/release/librelish_metal.a" "$OUT/librelish_metal.a"
ls -la "$OUT/librelish_metal.a"

echo "== mesa + relish-metalbench"
if [ -n "$DEBUG" ]; then TARGETS=relish-metalbench sh "$here/build-m2.sh"
else RELEASE=1 TARGETS=relish-metalbench sh "$here/build-m2.sh"; fi
echo "build-m4.sh: done"
