#!/bin/sh
# Metal's own answers, on this Mac's GPU, for the SIMD-group functions the AIR frontend translates by measurement
# (air_intrinsics.c simd_shuffle_and_fill_*): each lane's value is its number, the filling's 100 + its number.
set -e
H=$(cd "$(dirname "$0")" && pwd); W=$H/../../../../build/relish-gpu-offline/tests; mkdir -p "$W"
xcrun -sdk macosx metal -std=metal3.1 "$H/simd.metal" -o "$W/simd.metallib"
SDKROOT=$(xcrun --sdk macosx --show-sdk-path) xcrun clang -fobjc-arc "$H/simd.m" -framework Metal -framework Foundation -framework CoreGraphics -o "$W/simd"
"$W/simd" "$W/simd.metallib"
