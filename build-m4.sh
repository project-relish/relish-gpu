#!/bin/sh
# M4: the Metal frontend (metal/, Rust) for arm64e + relish_gallium.c, linked with gallium freedreno into
# out/relish-metalbench-release, and the test kernels (tools/m3/kernels.metal) as out/m4/kernels.air.
#   sh build-m4.sh 2>&1 | tee out/build-m4.log
# Rust for arm64e (UniXNU's recipe): no prebuilt std, so cargo +1.98.0 -Z build-std from rust-src (RUSTC_BOOTSTRAP).
#   DEBUG=1   the debugoptimized Mesa build (asserts on) instead of the release one
#   TARGET=ios27   the iOS 27 build (arm64e-apple-ios): librelish_nmb.dylib alone, in out/ios27 (build-m5-plugin.sh
#                  TARGET=ios27 puts it in the iOS bundle); macos27, the default, as before
# metal2vulkan: ../../metal-work/metal2vulkan (metal/Cargo.toml) at 720ef1c (Oct 14) with local patches beside it in
# metal-work/: m2v-local-2026-12-13.patch (constant folding, compile caching), m2v-specialized-name.patch (linked
# functions by MTLFunctionDescriptor.specializedName) and m2v-linked-specialize.patch (linked functions from modules with
# function constants or static initializers) and m2v-core-image-library.patch (Core Image kernel libraries, file
# type 1) and m2v-air-bitcode.patch (Function::air_bitcode, for the AIR shadow mode) and m2v-opengl.patch (OpenGL ES's shaders). Newer metal2vulkan dropped the binding plans relish uses.
# relish_gallium.c lowers narrow storage-buffer loads to 32-bit ones itself (offsets back in bytes first); no switch.
set -e
here=$(cd "$(dirname "$0")" && pwd)
top=$(dirname "$here")
TARGET=${TARGET:-macos27}
case "$TARGET" in
	macos27) B=$top/build/relish-gpu; OUT=$here/out; RTARGET=arm64e-apple-darwin
		DEPLOY="MACOSX_DEPLOYMENT_TARGET=27.0"; M2TARGETS="relish-metalbench librelish_nmb.dylib" ;;
	ios27) B=$top/build/relish-gpu-ios27; OUT=$here/out/ios27; RTARGET=arm64e-apple-ios
		DEPLOY="IPHONEOS_DEPLOYMENT_TARGET=27.0"; M2TARGETS="librelish_nmb.dylib" ;;
	*) echo "build-m4.sh: TARGET is macos27 or ios27"; exit 1 ;;
esac
export TARGET
mkdir -p "$OUT/m4" "$B"

if [ "$TARGET" = macos27 ]; then
	echo "== kernels.air"
	xcrun -sdk macosx metal -c "$here/tools/m3/kernels.metal" -o "$OUT/m4/kernels.air"
fi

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
echo "== cargo (relish-metal, $RTARGET) with: $CARGO_CMD"
env RUSTC_BOOTSTRAP=1 $DEPLOY $CARGO_CMD -Z build-std=std,panic_unwind build --release \
	--manifest-path "$here/metal/Cargo.toml" --target $RTARGET --target-dir "$B/metal-target"
cp "$B/metal-target/$RTARGET/release/librelish_metal.a" "$OUT/librelish_metal.a"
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
if [ -n "$DEBUG" ]; then TARGETS="$M2TARGETS" sh "$here/build-m2.sh"
else RELEASE=1 TARGETS="$M2TARGETS" sh "$here/build-m2.sh"; fi
# the dylib's Rust calls function pointers through the PAC trampolines (tools/m5/relish_pac.c), then it is signed again
if [ -n "$DEBUG" ]; then NB=$B/build-macos; else NB=$B/build-macos-release; fi
python3 "$here/tools/m5/pac-rewrite.py" "$OUT/librelish_nmb.dylib" "$NB/src/gallium/targets/relish/relish_nmb.map" librelish_metal_pac.a
codesign -f -s - "$OUT/librelish_nmb.dylib"
# the phone's Kryo 485 has no pointer authentication: each arm64e PAC branch/return (braa, blraaz, retab, ...) traps into
# the kernel's emulation (~0.4-0.8 us each; relish-ubench 2026-12-11). Lower them on disk as the system's own code was
# (relish-shim tools/pac/lower-macho.py; ProjectRelish docs/arm64e-lowering.md). It refreshes the page hashes itself.
LOWER=${LOWER_MACHO:-$here/../relish-shim/tools/pac/lower-macho.py}
[ -f "$LOWER" ] || { echo "build-m4.sh: no $LOWER (set LOWER_MACHO)"; exit 1; }
if [ "$TARGET" = macos27 ]; then python3 "$LOWER" "$OUT/librelish_nmb.dylib" "$here/out/relish-metalbench-release"
else python3 "$LOWER" "$OUT/librelish_nmb.dylib"; fi
codesign --verify --strict "$OUT/librelish_nmb.dylib"
nm -gU "$OUT/librelish_nmb.dylib" | grep -c " _nmb_" | sed 's/^/librelish_nmb.dylib: exported nmb_ entry points: /'
echo "build-m4.sh: done"
