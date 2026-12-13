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
# for librelish_nmb.dylib (tools/m5/relish_pac.c): the imports that take a Rust callback, renamed to the wrappers that
# sign it, so the callbacks work in the plugin's arm64e platform processes
OBJCOPY=$(ls /opt/homebrew/opt/llvm/bin/llvm-objcopy 2>/dev/null || command -v llvm-objcopy || true)
[ -n "$OBJCOPY" ] || { echo "build-m4.sh: no llvm-objcopy (brew install llvm)"; exit 1; }
"$OBJCOPY" --redefine-sym=_pthread_create=_rl_pac_pthread_create --redefine-sym=__tlv_atexit=_rl_pac_tlv_atexit \
	--redefine-sym=_atexit=_rl_pac_atexit --redefine-sym=___cxa_atexit=_rl_pac_cxa_atexit \
	--redefine-sym=__dyld_register_func_for_add_image=_rl_pac_dyld_register_func_for_add_image \
	--redefine-sym=__Unwind_Backtrace=_rl_pac_Unwind_Backtrace "$OUT/librelish_metal.a" "$OUT/librelish_metal_pac.a.new"
cmp -s "$OUT/librelish_metal_pac.a.new" "$OUT/librelish_metal_pac.a" 2>/dev/null && rm "$OUT/librelish_metal_pac.a.new" \
	|| mv "$OUT/librelish_metal_pac.a.new" "$OUT/librelish_metal_pac.a"

echo "== mesa + relish-metalbench"
# librelish_nmb.dylib: the same library behind the nmb_* interface, for the Metal plugin (build-m5-plugin.sh)
if [ -n "$DEBUG" ]; then TARGETS="relish-metalbench librelish_nmb.dylib" sh "$here/build-m2.sh"
else RELEASE=1 TARGETS="relish-metalbench librelish_nmb.dylib" sh "$here/build-m2.sh"; fi
# the dylib's Rust calls function pointers through the PAC trampolines (tools/m5/relish_pac.c), then it is signed again
if [ -n "$DEBUG" ]; then NB=$B/build-macos; else NB=$B/build-macos-release; fi
python3 "$here/tools/m5/pac-rewrite.py" "$OUT/librelish_nmb.dylib" "$NB/src/gallium/targets/relish/relish_nmb.map" librelish_metal_pac.a
codesign -f -s - "$OUT/librelish_nmb.dylib"
# the phone's Kryo 485 has no pointer authentication: each arm64e PAC branch/return (braa, blraaz, retab, ...) traps into
# the kernel's emulation (~0.4-0.8 us each; relish-ubench 2026-12-11). Lower them on disk as the system's own code was
# (relish-shim tools/pac/lower-macho.py; ProjectRelish docs/arm64e-lowering.md). It refreshes the page hashes itself.
LOWER=${LOWER_MACHO:-$here/../relish-shim/tools/pac/lower-macho.py}
[ -f "$LOWER" ] || { echo "build-m4.sh: no $LOWER (set LOWER_MACHO)"; exit 1; }
python3 "$LOWER" "$OUT/librelish_nmb.dylib" "$here/out/relish-metalbench-release"
codesign --verify --strict "$OUT/librelish_nmb.dylib"
nm -gU "$OUT/librelish_nmb.dylib" | grep -c " _nmb_" | sed 's/^/librelish_nmb.dylib: exported nmb_ entry points: /'
echo "build-m4.sh: done"
