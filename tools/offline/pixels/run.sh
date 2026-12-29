#!/bin/bash
# bash tools/offline/pixels/run.sh WORK RECIPES: recorded fragment functions, this Mac's GPU against ours (pixels.py). WORK is outside every
# repository: it holds Apple's code. After build-offline.sh.
set -e
H=$(cd "$(dirname "$0")" && pwd); O=$H/../../../../build/relish-gpu-offline/relish-offline; W=$1; R=$2; mkdir -p "$W"
P() { python3 -I "$H/pixels.py" "$@"; }
if [ ! -f "$W/names.txt" ] || [ -n "$FRESH" ]; then
	"$O" recipes "$R"/*.rcp > "$W/recipes.txt"; P modules "$W" "$R"/bc/*.bc; P jobs "$W" "$W/recipes.txt"
	SDKROOT=$(xcrun --sdk macosx --show-sdk-path) xcrun clang -fobjc-arc -w "$H/pixels.m" -framework Metal -framework Foundation -framework CoreGraphics -o "$W/pixels"
	"$W/pixels" "$W"/job/????????????????
fi
"$O" -j 8 pixels "$W"/job/???????????????? 2>/dev/null
PIXELS_WIDE=1 "$O" -j 8 pixels "$W"/job/???????????????? 2>/dev/null
for n in 5e-4 -5e-4; do PIXELS_NUDGE=$n "$O" -j 8 pixels "$W"/job/???????????????? 2>/dev/null; done
P compare "$W" $3

# the vertex functions: a kernel around each
if ! ls "$W"/vjob/???????????????? > /dev/null 2>&1 || [ -n "$FRESH" ]; then P vertices "$W" "$W/recipes.txt"; "$W/pixels" "$W"/vjob/????????????????; fi
"$O" -j 8 vertices "$W"/vjob/???????????????? 2>/dev/null; PIXELS_WIDE=1 "$O" -j 8 vertices "$W"/vjob/???????????????? 2>/dev/null
P vcompare "$W"
