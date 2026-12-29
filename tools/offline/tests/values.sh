#!/bin/sh
# What our kernels compute through the AIR frontend (its NIR, run on the CPU) against Metal on this Mac's GPU:
# sh tools/offline/tests/values.sh (build-offline.sh first)
set -e
H=$(cd "$(dirname "$0")" && pwd); B=$H/../../../../build/relish-gpu-offline; W=$B/values; mkdir -p "$W"
for m in values linked; do xcrun -sdk macosx metal -std=metal3.1 "$H/$m.metal" -o "$W/$m.metallib"; done
SDKROOT=$(xcrun --sdk macosx --show-sdk-path) xcrun clang -fobjc-arc "$H/values.m" -framework Metal -framework Foundation -framework CoreGraphics -o "$W/values"
: > "$W/runs.txt"
t() {
	n=$1; shift; printf '%s\n' "$@" > "$W/$n.test"; a=0; b=0
	"$W/values" "$W/$n.test" "$W/$n.metal.bin" || a=$?
	"$B/relish-offline" run "$W/$n.test" "$W/$n.nir.bin" 2>"$W/$n.err" || { b=$?; tail -2 "$W/$n.err"; }
	echo "$n $a $b" >> "$W/runs.txt"
}
L="link cs effect linked.metallib"
for k in ${VALUES:-hyperbolic hyperbolic_half three nulls far_buffer groups3 cas grid_indirect convert_small small_ops returned}; do t $k "cs values.metallib $k"; done
for k in linked linked_loop pointer; do
	BL="link cs blend linked.metallib blend_over"
	t $k-tint "cs values.metallib $k" "$BL" "$L effect_tint"
	for m in 1 2 3; do t $k-mode$m "cs values.metallib $k" "$BL" "$L effect_mode" "constl cs 0 $m" "constl cs 1 3f000000"; done
	t $k-nested "cs values.metallib $k" "$BL" "$L effect_nested"
done
BL="link cs blendf linked.metallib blendf_over"; L="link cs effectf linked.metallib"
t loop_f-tint "cs values.metallib loop_f" "$BL" "$L effectf_tint"
for m in 1 2 3; do t loop_f-mode$m "cs values.metallib loop_f" "$BL" "$L effectf_mode" "constl cs 0 $m" "constl cs 1 3f000000"; done
t loop_f-nested "cs values.metallib loop_f" "$BL" "$L effectf_nested"
python3 "$H/values.py" "$W"
