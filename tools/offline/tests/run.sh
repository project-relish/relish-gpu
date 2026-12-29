#!/bin/sh
# Our own shaders through relish-offline (build-offline.sh first): sh tools/offline/tests/run.sh. Every line must say "built", but
# for the ones in expect-refused, which Metal does not make a pipeline of either.
set -e
H=$(cd "$(dirname "$0")" && pwd); B=$H/../../../../build/relish-gpu-offline; W=$B/tests; mkdir -p "$W"
for m in tests linked argbuf bench tess; do
	xcrun -sdk macosx metal -std=metal3.1 -c "$H/$m.metal" -o "$W/$m.air" && xcrun -sdk macosx metallib "$W/$m.air" -o "$W/$m.metallib"
done
t() { n=$1; shift; printf '%s\n' "$@" > "$W/$n.test"; }
A="attr 0 29
attr 1 13
attr 2 3"
t attr-uint-as-float "vs tests.metallib v_floats" "fs tests.metallib f_plain" "$A"
t attr-int-as-float "vs tests.metallib v_floats" "fs tests.metallib f_plain" "attr 0 16" "attr 1 5" "attr 2 35"
t attr-ints "vs tests.metallib v_ints" "fs tests.metallib f_plain" "attr 0 29" "attr 1 13" "attr 2 6"
t attr-floats "vs tests.metallib v_floats" "fs tests.metallib f_plain" "attr 0 29" "attr 1 19" "attr 2 9"
t depth-only "vs tests.metallib v_depth"
t depth-only-attrs "vs tests.metallib v_floats" "$A"
t link-tint "vs tests.metallib v_floats" "fs tests.metallib f_effect" "link fs effect linked.metallib effect_tint" "$A"
t link-mode1 "vs tests.metallib v_floats" "fs tests.metallib f_effect" "link fs effect linked.metallib effect_mode" "constl fs 0 1" "constl fs 1 3f000000" "$A"
t link-mode2 "vs tests.metallib v_floats" "fs tests.metallib f_effect" "link fs effect linked.metallib effect_mode" "constl fs 0 2" "constl fs 1 3f000000" "$A"
t link-mode3 "vs tests.metallib v_floats" "fs tests.metallib f_effect" "link fs effect linked.metallib effect_mode" "constl fs 0 3" "constl fs 1 3f000000" "$A"
t link-loop "vs tests.metallib v_floats" "fs tests.metallib f_effect2" "link fs effect linked.metallib effect_nested" "link fs blend linked.metallib blend_over" "$A"
t link-kernel "cs tests.metallib k_effect" "link cs effect linked.metallib effect_tint"
t simd-fill "cs tests.metallib k_fill"
t null-kernel "cs tests.metallib k_null"
t far-buffers "vs tests.metallib v_far" "fs tests.metallib f_plain"
t void-vertex "vs tests.metallib v_void"
t no-raster "vs tests.metallib v_floats" "fs tests.metallib f_plain" "$A" "noraster 1"
t compare "vs tests.metallib v_floats" "fs tests.metallib f_compare" "$A"
t args-draw "vs argbuf.metallib v_args" "fs argbuf.metallib f_args"
t args-kernel "cs argbuf.metallib k_args"
t args-nested "cs argbuf.metallib k_nested"
t clip "vs argbuf.metallib v_clip" "fs argbuf.metallib f_viewport"
t grid "cs argbuf.metallib k_grid"
t more "cs argbuf.metallib k_more"
P="attr 0 31
attr 1 39
attr 2 35
attr 3 31
attr 4 25"
t tess-tri "vs tess.metallib v_tri" "fs tess.metallib f_patch" "$P" "tess 0 0"
t tess-quad "vs tess.metallib v_quad" "fs tess.metallib f_patch" "$P" "tess 2 4"
t tess-plain "vs tess.metallib v_plain" "fs tess.metallib f_patch" "tess 1 0"
t tess-depth "vs tess.metallib v_plain" "tess 3 0"
t faces "cs argbuf.metallib k_faces"
t primitive "vs tests.metallib v_depth" "fs argbuf.metallib f_primitive"
t args-plain "cs argbuf.metallib k_plain"
t link-missing "vs tests.metallib v_floats" "fs tests.metallib f_effect" "$A"
"$B/relish-offline" -j 8 -o "$W/result.tsv" "$W"/*.test 2>/dev/null; sort "$W/result.tsv" | cut -f1,4-
bad=$(awk -F'\t' '$4 != "built"' "$W/result.tsv" | cut -f1 | grep -v '^link-missing.test$' | grep -Ev "${EXPECT_REFUSED:-^$}" || true)
[ -z "$bad" ] || { echo "FAIL: $bad"; exit 1; }
grep -q '^link-missing.test.*refused' "$W/result.tsv" || { echo "FAIL: link-missing was made"; exit 1; }
"$B/relish-smoke" "$W" > "$W/smoke.txt" 2>"$W/smoke.err" || { cat "$W/smoke.txt"; tail -5 "$W/smoke.err"; echo "FAIL: relish-smoke"; exit 1; }
echo "PASS, relish-smoke: $(grep -c ^ok "$W/smoke.txt") steps"
