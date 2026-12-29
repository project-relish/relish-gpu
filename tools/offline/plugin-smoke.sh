#!/bin/sh
# sh tools/offline/plugin-smoke.sh DIR: builds and runs plugin_smoke.mm (UniXNU's frontend on relish, on the fake device) with the
# metallibs tests/run.sh left in DIR (default: where it leaves them). After build-offline.sh, whose objects it links.
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
. "$here/flags.sh"
B=$here/../build/relish-gpu-offline; U=${UNIXNU:-$(cd "$here/../../ios-sweet-latest/work/UniXNU" && pwd)}; AM=$U/drivers/AdrenoMetal
W=${1:-$B/tests}; O=$B/plugin-smoke; mkdir -p "$O"
SDK=$(xcrun --sdk macosx --show-sdk-path)
BASE="-target arm64-apple-macos27.0 -isysroot $SDK -O1 -g -Wno-deprecated-declarations -Wno-unused-function"
xcrun clang $BASE -std=c11 -c "$here/tools/m5/relish_plugin.c" -o "$O/relish_plugin.o"
F=$B/mesa/src/compiler/air; FLAGS_H=$F/relish_flags.h
xcrun clang $BASE -fobjc-arc -Wno-objc-method-access -I "$F" -c "$here/tools/m5/relish_argbuf.m" -o "$O/relish_argbuf.o"
for f in "$AM/NativeBridgeMetalFrontend.mm" "$here/tools/offline/plugin_smoke.mm"; do
	xcrun clang++ $BASE -DRELISH_NATIVE=1 -include "$FLAGS_H" -DNATIVE_METAL_BUILD_ID='"offline"' -std=c++17 -fobjc-arc -I "$U/drivers/Adreno740" -I "$U/kits/AdrenoPM4" \
		-I "$AM" -I "$F" -c "$f" -o "$O/$(basename "$f" .mm).o"
done
# relish-smoke's own link line, with these for its main
cd "$B/build"
PATH="$U/.cache/mesa-tools/bin:$PATH"
LINK=$(ninja -t commands src/gallium/targets/relish-offline/relish-smoke | tail -1 | sed "s# -o [^ ]*relish-smoke # -o $O/relish-plugin-smoke #; s#[^ ]*smoke_main.c.o#$O/plugin_smoke.o $O/NativeBridgeMetalFrontend.o $O/relish_plugin.o $O/relish_argbuf.o#")
export SDKROOT=$SDK
eval "$LINK -lobjc -framework Foundation -framework Metal -framework IOSurface"
"$O/relish-plugin-smoke" "$W"
