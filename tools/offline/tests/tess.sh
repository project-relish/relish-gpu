#!/bin/sh
# 416: patch draws through our shaders (their NIR, run on the CPU) against Metal on this Mac's GPU: sh tools/offline/tests/tess.sh
set -e
H=$(cd "$(dirname "$0")" && pwd); B=$H/../../../../build/relish-gpu-offline; W=$B/tess; mkdir -p "$W"
xcrun -sdk macosx metal -std=metal3.1 -w "$H/tess.metal" -o "$W/tess.metallib"
SDKROOT=$(xcrun --sdk macosx --show-sdk-path) xcrun clang -fobjc-arc -w "$H/tess.m" -framework Metal -framework Foundation -framework CoreGraphics -o "$W/tess"
"$W/tess" "$W/tess.metallib" "$W/metal.bin"
"$B/relish-offline" tess "$W/tess.metallib" "$W/ours.bin" 2> "$W/ours.err" > "$W/quads" || { grep '^tess:' "$W/ours.err"; echo FAIL; exit 1; }
python3 "$H/tess.py" "$W/metal.bin" "$W/ours.bin" "$(cat "$W/quads")"
