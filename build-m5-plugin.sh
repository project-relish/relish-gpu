#!/bin/sh
# M5: NativeAdrenoMetal.bundle (UniXNU's macOS Metal plugin) with relish-metal inside, for macOS 27 on the phone.
#
#   sh build-m5-plugin.sh          -> out/m5/NativeAdrenoMetal.bundle
#
# The plugin is UniXNU's own (drivers/AdrenoMetal: NativeAdrenoMetalPlugin.mm + NativeBridgeMetalFrontend.mm), relinked:
# its metal2vulkan bridge keeps working for every process, renamed to m2v_nmb_* (llvm-objcopy), and every nmb_* call
# goes through tools/nmbdispatch.py's dispatch, which sends a process to relish-metal (librelish_nmb.dylib beside the
# executable, from build-m4.sh) when /var/local/relish-metal-clients names it ("*" all, "-NAME" never) or it runs with
# RELISH_METAL=1. Nothing else changes, so an empty or missing list is the stock plugin.
#
# Needs a current build of the stock plugin first (its bridge archive, PAC boundary and PM4 objects, Turnip):
#   cd UNIXNU && python3 scripts/build-adreno-metal-plugin.py --target macos27
# UNIXNU (default ../../ios-sweet-latest/work/UniXNU) and UNIXNU_BUILD (its build/adreno-metal-plugin-macos27) override.
set -e
here=$(cd "$(dirname "$0")" && pwd)
U=${UNIXNU:-$(cd "$here/../../ios-sweet-latest/work/UniXNU" && pwd)}
UB=${UNIXNU_BUILD:-$U/build/adreno-metal-plugin-macos27}
# the frontend sources: the checkout's, or (ADRENOMETAL=, from tools/m5/find-frontend.sh) the commit the stock build was
# made from, so the frontend and the stock build's bridge archive agree
AM=${ADRENOMETAL:-$U/drivers/AdrenoMetal}
OUT=$here/out/m5
NMB=$here/out/librelish_nmb.dylib
[ -f "$NMB" ] || { echo "build-m5-plugin.sh: no $NMB (run build-m4.sh)"; exit 1; }
for f in libadreno_metal_bridge_pac.a RustPacBoundary.o AdrenoPM4.o NativeAdrenoMetal.bundle/Contents/MacOS/libvulkan_freedreno.dylib; do
	[ -f "$UB/$f" ] || { echo "build-m5-plugin.sh: no $UB/$f (build the stock plugin first, see the top)"; exit 1; }
done
# the stock build must be of these sources: its bridge archive and the frontend have to agree
SRC=$(cd "$AM" && python3 -c '
import hashlib; from pathlib import Path
h = hashlib.sha256(); R = Path(".")
for p in sorted(R.rglob("*")):
    if p.is_file() and ".git" not in p.parts and p.relative_to(R).parts[0] != "tools" and p.suffix in (".h",".mm",".cpp",".rs",".patch"):
        h.update(str(p.relative_to(R)).encode()); h.update(p.read_bytes())
print(h.hexdigest())')
BUILT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["metal_source_sha256"])' \
	"$UB/NativeAdrenoMetal.bundle/Contents/Resources/gpu-build.json")
if [ "$SRC" != "$BUILT" ]; then
	echo "build-m5-plugin.sh: the stock plugin in $UB was built from other sources ($BUILT, now $SRC):"
	echo "  ADRENOMETAL=\$(sh tools/m5/find-frontend.sh) sh build-m5-plugin.sh   (that build's own frontend), or"
	echo "  cd $U && python3 scripts/build-adreno-metal-plugin.py --target macos27   (a new stock build)"
	exit 1
fi
OBJCOPY=$(ls /opt/homebrew/opt/llvm/bin/llvm-objcopy 2>/dev/null || command -v llvm-objcopy || true)
[ -n "$OBJCOPY" ] || { echo "build-m5-plugin.sh: no llvm-objcopy (brew install llvm)"; exit 1; }

rm -rf "$OUT"
B=$OUT/NativeAdrenoMetal.bundle
mkdir -p "$B/Contents/MacOS" "$B/Contents/Resources"
SDK=$(xcrun --sdk macosx --show-sdk-path)
BASE="-target arm64e-apple-macos27.0 -isysroot $SDK -O2 -g -Wall -Wextra -Werror -fstack-protector-strong"

echo "== dispatch (tools/nmbdispatch.py)"
python3 "$here/tools/nmbdispatch.py" "$AM/bridge/NativeMetalObjects.h" "$OUT/nmb_dispatch.c" "$OUT/m2v.syms"
xcrun clang $BASE -std=c11 -I "$AM" -c "$OUT/nmb_dispatch.c" -o "$OUT/nmb_dispatch.o"
echo "== bridge archive, nmb_* renamed m2v_nmb_*"
# the same file name: scripts/rust-pac-rewrite.py finds the bridge's code in the link map by it
mkdir -p "$OUT/bridge"
"$OBJCOPY" --redefine-syms="$OUT/m2v.syms" "$UB/libadreno_metal_bridge_pac.a" "$OUT/bridge/libadreno_metal_bridge_pac.a"

echo "== NativeAdrenoMetal (UniXNU frontend + plugin, relinked)"
EXE=$B/Contents/MacOS/NativeAdrenoMetal
xcrun clang++ $BASE -DNATIVE_METAL_BUILD_ID="\"$SRC\"" -std=c++17 -fobjc-arc -Wno-deprecated-declarations -bundle \
	-I "$U/drivers/Adreno740" -I "$U/kits/AdrenoPM4" -I "$U/.cache/mesa-work/include" -I "$U/build/turnip-smoke" \
	-I "$AM" -x objective-c++ "$AM/NativeAdrenoMetalPlugin.mm" "$AM/NativeBridgeMetalFrontend.mm" \
	-x none "$UB/AdrenoPM4.o" "$OUT/nmb_dispatch.o" "$OUT/bridge/libadreno_metal_bridge_pac.a" "$UB/RustPacBoundary.o" \
	-Wl,-map,"$OUT/NativeAdrenoMetal.map" -Wl,-dead_strip -lobjc -framework Foundation -framework Metal -framework IOSurface \
	-F "$SDK/System/Library/PrivateFrameworks" -framework IOGPU -framework IOKit -o "$EXE"
python3 "$U/scripts/rust-pac-rewrite.py" "$EXE" "$OUT/NativeAdrenoMetal.map" libadreno_metal_bridge_pac.a
strip -x "$EXE"
rm -rf "$OUT/NativeAdrenoMetal.dSYM"
[ -d "$B/Contents/MacOS/NativeAdrenoMetal.dSYM" ] && mv "$B/Contents/MacOS/NativeAdrenoMetal.dSYM" "$OUT/"

echo "== Turnip and librelish_nmb.dylib beside it"
# the stock bundle's Turnip as it is (already self-bound and signed by the stock build)
cp "$UB/NativeAdrenoMetal.bundle/Contents/MacOS/libvulkan_freedreno.dylib" "$B/Contents/MacOS/"
cp "$NMB" "$B/Contents/MacOS/librelish_nmb.dylib"
strip -x "$B/Contents/MacOS/librelish_nmb.dylib"
codesign --force --sign - --pagesize 4096 --identifier org.project-relish.relish-nmb "$B/Contents/MacOS/librelish_nmb.dylib"
python3 - "$UB/NativeAdrenoMetal.bundle/Contents/Resources/gpu-build.json" "$B/Contents/Resources/gpu-build.json" <<'PY'
import json, sys, subprocess
m = json.load(open(sys.argv[1]))
m["relish_nmb"] = True
open(sys.argv[2], "w").write(json.dumps(m, indent=2) + "\n")
PY
cp "$UB/NativeAdrenoMetal.bundle/Contents/Info.plist" "$B/Contents/Info.plist"
codesign --force --sign - --pagesize 4096 --identifier org.blu-sharky.NativeAdrenoMetal "$B"
codesign --verify --strict "$B"
ls -la "$B/Contents/MacOS"
echo "build-m5-plugin.sh: done ($B)"

echo "== relish-mtltest (system Metal API, either driver) and kernels.metallib"
xcrun -sdk macosx metal -c "$here/tools/m3/kernels.metal" -o "$OUT/kernels.air"
xcrun -sdk macosx metallib "$OUT/kernels.air" -o "$OUT/kernels.metallib"
xcrun clang -target arm64e-apple-macos27.0 -isysroot "$SDK" -O2 -fobjc-arc -Wall -o "$OUT/relish-mtltest" \
	"$here/tools/m5/relish_mtltest.m" -framework Foundation -framework Metal -framework IOSurface
codesign -f -s - "$OUT/relish-mtltest"
echo "build-m5-plugin.sh: relish-mtltest done"
