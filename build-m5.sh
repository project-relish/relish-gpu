#!/bin/sh
# M5 test programs: Metal through the real API on both drivers (tools/m5/relish_mtltest.m).
#   sh build-m5.sh   (after build-m4.sh) -> out/m5/relish-mtltest, relish-mtlnative, relish-replay, librelish_nmb.dylib, kernels.metallib
# relish-mtlnative links UniXNU's frontend (UNIXNU, default ../../ios-sweet-latest/work/UniXNU) straight to
# librelish_nmb.dylib: nothing on the phone changes, the installed plugin stays as it is.
set -e
here=$(cd "$(dirname "$0")" && pwd)
U=${UNIXNU:-$(cd "$here/../../ios-sweet-latest/work/UniXNU" && pwd)}
AM=${ADRENOMETAL:-$U/drivers/AdrenoMetal}
OUT=$here/out/m5
[ -f "$here/out/librelish_nmb.dylib" ] || { echo "build-m5.sh: run build-m4.sh first"; exit 1; }
mkdir -p "$OUT"
SDK=$(xcrun --sdk macosx --show-sdk-path)
CC="xcrun clang -target arm64e-apple-macos27.0 -isysroot $SDK -O2 -g -fobjc-arc -Wall"

echo "== kernels.metallib"
xcrun -sdk macosx metal -c "$here/tools/m3/kernels.metal" -o "$OUT/kernels.air"
xcrun -sdk macosx metallib "$OUT/kernels.air" -o "$OUT/kernels.metallib"

echo "== relish-mtltest (system Metal)"
$CC -x objective-c++ -std=c++17 -o "$OUT/relish-mtltest" "$here/tools/m5/relish_mtltest.m" \
	-framework Foundation -framework Metal -framework IOSurface -framework IOKit -lc++
codesign -f -s - "$OUT/relish-mtltest"

echo "== relish-ubench (libsystem primitive costs)"
$CC -o "$OUT/relish-ubench" "$here/tools/m5/relish_ubench.c"
codesign -f -s - "$OUT/relish-ubench"

echo "== relish-addrsym (shared-cache addresses in a profile, named on the phone)"
$CC -o "$OUT/relish-addrsym" "$here/tools/m5/relish_addrsym.c"
codesign -f -s - "$OUT/relish-addrsym"

echo "== relish-plugdiag (why the installed plugin gives no device)"
$CC -o "$OUT/relish-plugdiag" "$here/tools/m5/relish_plugdiag.m" -framework Foundation -framework IOKit
codesign -f -s - "$OUT/relish-plugdiag"

echo "== relish-replay (one captured draw, again, on either driver)"
$CC -o "$OUT/relish-replay" "$here/tools/m5/relish_replay.m" -framework Foundation -framework Metal
codesign -f -s - "$OUT/relish-replay"

echo "== relish-devinfo (what the default Metal device answers, for stock vs relish-metal)"
$CC -o "$OUT/relish-devinfo" "$here/tools/m5/relish_devinfo.m" -framework Foundation -framework Metal
codesign -f -s - "$OUT/relish-devinfo"

echo "== relish-mtlnative (UniXNU frontend from $AM on librelish_nmb.dylib)"
cp "$here/out/librelish_nmb.dylib" "$OUT/librelish_nmb.dylib"
codesign -f -s - "$OUT/librelish_nmb.dylib"
codesign --verify --strict "$OUT/librelish_nmb.dylib"
rm -f "$OUT/relish-mtlnative"
$CC -x objective-c++ -std=c++17 -Wno-deprecated-declarations -DRELISH_NATIVE -DNATIVE_METAL_BUILD_ID='"relish-mtlnative"' \
	-I "$AM" -I "$U/drivers/Adreno740" -I "$U/kits/AdrenoPM4" -I "$U/.cache/mesa-work/include" -I "$U/build/turnip-smoke" \
	-o "$OUT/relish-mtlnative" "$here/tools/m5/relish_mtltest.m" "$AM/NativeBridgeMetalFrontend.mm" \
	-x none "$OUT/librelish_nmb.dylib" -Wl,-rpath,@executable_path \
	-F "$SDK/System/Library/PrivateFrameworks" -framework IOGPU \
	-framework Foundation -framework Metal -framework IOSurface -framework IOKit -framework QuartzCore -lc++ 2>&1 |
	grep -E "error|undefined|Undefined|referenced from|^  \"_" | head -40 || true
[ -f "$OUT/relish-mtlnative" ] || { echo "build-m5.sh: relish-mtlnative did not link"; exit 1; }
codesign -f -s - "$OUT/relish-mtlnative"
codesign --verify --strict "$OUT/relish-mtlnative"
# no pointer authentication on the phone's CPU: lower the PAC instructions on disk (build-m4.sh says why)
LOWER=${LOWER_MACHO:-$here/../relish-shim/tools/pac/lower-macho.py}
[ -f "$LOWER" ] || { echo "build-m5.sh: no $LOWER (set LOWER_MACHO)"; exit 1; }
python3 "$LOWER" "$OUT/relish-mtltest" "$OUT/relish-mtlnative" "$OUT/librelish_nmb.dylib" "$OUT/relish-ubench" "$OUT/relish-plugdiag" "$OUT/relish-addrsym" "$OUT/relish-replay" "$OUT/relish-devinfo"
for f in relish-mtltest relish-mtlnative librelish_nmb.dylib relish-ubench relish-plugdiag relish-addrsym relish-replay relish-devinfo; do codesign --verify --strict "$OUT/$f"; done
ls -la "$OUT"
echo "build-m5.sh: done"
