#!/bin/sh
# M5: NativeAdrenoMetal.bundle (UniXNU's macOS Metal plugin) with relish-metal inside, for macOS 27 on the phone.
#
#   sh build-m5-plugin.sh          -> out/m5-plugin/NativeAdrenoMetal.bundle (tools/m5/install-plugin.sh puts it on the phone)
#
# The plugin is UniXNU's frontend (drivers/AdrenoMetal: NativeAdrenoMetalPlugin.mm + NativeBridgeMetalFrontend.mm, compiled here with
# -DRELISH_NATIVE=1), tools/m5/relish_plugin.c, and librelish_nmb.dylib (build-m4.sh) beside it, which it is linked to: every nmb_* call
# is a call into relish-metal. Until 404 there were also UniXNU's metal2vulkan bridge, Turnip and a dispatch that chose between them for
# each process; nothing of UniXNU's own build is needed any more. UNIXNU (default ../../ios-sweet-latest/work/UniXNU) overrides where it is.
#
# TARGET=ios27: the iOS 27 bundle (flat layout, iPhoneOS SDK, no IOGPU; librelish_nmb.dylib from TARGET=ios27 sh build-m4.sh)
# -> out/m5-plugin-ios27, installed by tools/m5/install-plugin-ios.sh. On iOS the compositor is backboardd.
set -e
here=$(cd "$(dirname "$0")" && pwd)
. "$here/flags.sh"
U=${UNIXNU:-$(cd "$here/../../ios-sweet-latest/work/UniXNU" && pwd)}
TARGET=${TARGET:-macos27}
case "$TARGET" in
	macos27) OUT=$here/out/m5-plugin; NMB=$here/out/librelish_nmb.dylib; SDKNAME=macosx; TRIPLE=arm64e-apple-macos27.0
		INSIDE=/Contents/MacOS; MINKEY=LSMinimumSystemVersion ;;
	ios27) OUT=$here/out/m5-plugin-ios27; NMB=$here/out/ios27/librelish_nmb.dylib; SDKNAME=iphoneos; TRIPLE=arm64e-apple-ios27.0
		INSIDE=; MINKEY=MinimumOSVersion ;;
	*) echo "build-m5-plugin.sh: TARGET is macos27 or ios27"; exit 1 ;;
esac
AM=${ADRENOMETAL:-$U/drivers/AdrenoMetal}
[ -f "$NMB" ] || { echo "build-m5-plugin.sh: no $NMB (run TARGET=$TARGET sh build-m4.sh)"; exit 1; }
grep -q RELISH_NATIVE "$AM/NativeAdrenoMetalPlugin.mm" || { echo "build-m5-plugin.sh: $AM lacks relish's changes (patches/frontend)"; exit 1; }
LOWER=${LOWER_MACHO:-$here/../relish-shim/tools/pac/lower-macho.py}
[ -f "$LOWER" ] || { echo "build-m5-plugin.sh: no $LOWER (set LOWER_MACHO)"; exit 1; }
SRC=$(cd "$AM" && cat NativeAdrenoMetalPlugin.mm NativeBridgeMetalFrontend.mm *.h bridge/*.h "$here/tools/m5/relish_plugin.c" | shasum -a 256 | cut -c1-64)

rm -rf "$OUT"
B=$OUT/NativeAdrenoMetal.bundle
if [ "$TARGET" = macos27 ]; then BC=$B/Contents/MacOS; BR=$B/Contents/Resources; BI=$B/Contents
else BC=$B; BR=$B; BI=$B; fi
mkdir -p "$BC" "$BR"
SDK=$(xcrun --sdk $SDKNAME --show-sdk-path)
BASE="-target $TRIPLE -isysroot $SDK -O2 -g -Wall -Wextra -Werror -fstack-protector-strong"
# macOS: the device class subclasses IOGPU's IOGPUMetalDevice; iOS: the list of the OS image's .metallibs in __DATA,__primelist
if [ "$TARGET" = macos27 ]; then FRAMEWORKS="-F $SDK/System/Library/PrivateFrameworks -framework IOGPU -framework IOKit"
elif [ -f "$U/build/prime-list.txt" ]; then FRAMEWORKS="-Wl,-sectcreate,__DATA,__primelist,$U/build/prime-list.txt"
else FRAMEWORKS=; fi

echo "== librelish_nmb.dylib"
cp "$NMB" "$BC/librelish_nmb.dylib"
strip -x "$BC/librelish_nmb.dylib"
# named by where it is installed, not by @loader_path: whether dyld takes that in every process of the phone is not known
install_name_tool -id "/System/Library/Extensions/NativeAdrenoMetal.bundle$INSIDE/librelish_nmb.dylib" "$BC/librelish_nmb.dylib"

echo "== NativeAdrenoMetal (UniXNU's frontend, linked to it)"
EXE=$BC/NativeAdrenoMetal
xcrun clang $BASE -std=c11 -c "$here/tools/m5/relish_plugin.c" -o "$OUT/relish_plugin.o"
if [ "$TARGET" = macos27 ]; then MT=$here/../build/relish-gpu/mesa; else MT=$here/../build/relish-gpu-ios27/mesa; fi
FLAGS_H=$OUT/relish_flags.h; relish_flags "$FLAGS_H" # (the same flags as the driver's: give both scripts the same RELISH_OFF)
xcrun clang $BASE -fobjc-arc -Wno-objc-method-access -I "$MT/src/compiler/air" -c "$here/tools/m5/relish_argbuf.m" -o "$OUT/relish_argbuf.o"
xcrun clang++ $BASE -DRELISH_NATIVE=1 -include "$FLAGS_H" -DNATIVE_METAL_BUILD_ID="\"$SRC\"" -std=c++17 -fobjc-arc -Wno-deprecated-declarations -Wno-unused-function -bundle \
	-I "$U/drivers/Adreno740" -I "$U/kits/AdrenoPM4" -I "$U/.cache/mesa-work/include" -I "$U/build/turnip-smoke" \
	-I "$AM" -x objective-c++ "$AM/NativeAdrenoMetalPlugin.mm" "$AM/NativeBridgeMetalFrontend.mm" \
	-x none "$OUT/relish_plugin.o" "$OUT/relish_argbuf.o" "$BC/librelish_nmb.dylib" \
	-Wl,-map,"$OUT/NativeAdrenoMetal.map" -Wl,-dead_strip -lobjc -framework Foundation -framework Metal -framework IOSurface \
	$FRAMEWORKS -o "$EXE"
strip -x "$EXE"
[ -d "$BC/NativeAdrenoMetal.dSYM" ] && mv "$BC/NativeAdrenoMetal.dSYM" "$OUT/"
if nm -u "$EXE" | grep -q ' _*vk[A-Z]'; then echo "build-m5-plugin.sh: Vulkan calls in the plugin"; exit 1; fi

echo "== relish-air-warm (precompile: tools/m5/relish_air_warm.c)"
xcrun clang $BASE -std=c11 -o "$BC/relish-air-warm" "$here/tools/m5/relish_air_warm.c"
strip -x "$BC/relish-air-warm"
rm -rf "$BC/relish-air-warm.dSYM"
# no pointer authentication on the phone's CPU: every PAC branch/return would trap into the kernel's emulation (build-m4.sh)
codesign --force --sign - --pagesize 4096 --identifier org.project-relish.relish-nmb "$BC/librelish_nmb.dylib"
python3 "$LOWER" "$EXE" "$BC/librelish_nmb.dylib" "$BC/relish-air-warm"
codesign --force --sign - --pagesize 4096 --identifier org.project-relish.relish-nmb "$BC/librelish_nmb.dylib"
codesign --force --sign - --pagesize 4096 --identifier org.project-relish.relish-air-warm "$BC/relish-air-warm"
printf '{\n  "target": "%s",\n  "metal_source_sha256": "%s",\n  "relish_nmb": true\n}\n' "$TARGET" "$SRC" > "$BR/gpu-build.json"
cat > "$BI/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key><string>NativeAdrenoMetal</string>
	<key>CFBundleIdentifier</key><string>org.blu-sharky.NativeAdrenoMetal</string>
	<key>CFBundlePackageType</key><string>BNDL</string>
	<key>CFBundleShortVersionString</key><string>1</string>
	<key>CFBundleVersion</key><string>1</string>
	<key>$MINKEY</key><string>27.0</string>
	<key>NSPrincipalClass</key><string>NativeAdrenoMetalDevice</string>
</dict>
</plist>
EOF
codesign --force --sign - --pagesize 4096 --identifier org.blu-sharky.NativeAdrenoMetal "$B"
codesign --verify --strict "$B"
ls -la "$BC"
echo "build-m5-plugin.sh: done ($B)"
