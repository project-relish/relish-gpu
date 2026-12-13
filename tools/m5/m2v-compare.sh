#!/bin/sh
# Compiles one render pipeline with two metal2vulkan trees (the stock plugin's, UniXNU's gpu-reference copy, and
# relish-gpu's, metal-work) and keeps each one's SPIR-V and --emit-meta JSON, to see where their output differs.
# Runs on the Mac (cargo). Re-runnable; writes only OUT.
#   [PROFILE=profile.json TAG=-x] sh tools/m5/m2v-compare.sh METALLIB OUT VERTEX FRAGMENT [--constant NAME:TYPE:VALUE ...]
# METALLIB: a plain one (a fat file's AIR64 slice)
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
work=$(cd "$here/../.." && pwd)
LIB=$1; OUT=$2; VS=$3; FS=$4; shift 4
mkdir -p "$OUT"
PROFILE=${PROFILE:-$work/metal-work/metal2vulkan/crates/metal2vulkan-validation/profiles/vk12-floor.json}
TAG=${TAG:-}
# CONSTANTS=FILE: more options (the --constant list), whitespace-separated, read from a file
EXTRA=; [ -z "$CONSTANTS" ] || EXTRA=$(cat "$CONSTANTS")
for t in stock:$work/ios-sweet-latest/work/UniXNU/.cache/gpu-reference/metal2vulkan relish:$work/metal-work/metal2vulkan; do
	name=${t%%:*}; tree=${t#*:}
	echo "== $name ($tree)"
	(cd "$tree" && cargo run -q --release -p metal2vulkan --features cli --bin metal2vulkan -- "$LIB" "$OUT/$name$TAG.spv" \
		--profile "$PROFILE" --function "$VS" --fragment "$FS" \
		--color-format 0:RGBA16Float --no-spirv-val --emit-meta "$OUT/$name$TAG.meta.json" $EXTRA "$@" 2>&1 | tail -3) || true
	ls -la "$OUT" | grep "$name" || true
done
