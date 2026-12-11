#!/bin/sh
# M3 on the Mac: the test kernels (tools/m3/kernels.metal) -> AIR (Xcode's metal compiler) -> relish-m3prep (metal2vulkan:
# SPIR-V + binding plan + dispatch for a device profile) -> bundles in out/m3; then relish-m3run (build-m2.sh's Mesa build).
#   sh build-m3.sh                 PROFILE=... picks the metal2vulkan device profile (default vk12-floor: a bare Vulkan 1.2
#                                  device, so the SPIR-V asks for little)
set -e
here=$(cd "$(dirname "$0")" && pwd)
top=$(dirname "$here"); work=$(dirname "$top")
M2V=${M2V:-$work/metal-work/metal2vulkan}
PROFILE=${PROFILE:-$M2V/crates/metal2vulkan-validation/profiles/vk12-floor.json}
TOOLS=${TOOLS:-$work/ios-sweet-latest/work/UniXNU/.cache/mesa-tools/bin}
export PATH="$TOOLS:$HOME/.cargo/bin:$PATH"
OUT=$here/out/m3; mkdir -p "$OUT"

echo "== metal -> AIR"
xcrun -sdk macosx metal -c "$here/tools/m3/kernels.metal" -o "$OUT/kernels.air"

echo "== relish-m3prep (metal2vulkan from $M2V)"
(cd "$here/m3prep" && cargo build --release --offline 2>&1 | tail -20)
PREP=$here/m3prep/target/release/relish-m3prep
for k in fill saxpy reverse64; do
	"$PREP" "$OUT/kernels.air" "$PROFILE" "$OUT" "$k" 4096 | tail -1
done

echo "== relish-m3run"
TARGETS=relish-m3run sh "$here/build-m2.sh" > "$here/out/build-m3run.log" 2>&1 || { grep -E "error:|FAILED" "$here/out/build-m3run.log" | head -30; exit 1; }
tail -1 "$here/out/build-m3run.log"
ls -la "$OUT"
