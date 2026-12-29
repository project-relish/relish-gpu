#!/bin/sh
# M2: gallium freedreno on the Darwin backend, built by Mesa's own meson for macOS arm64e, plus relish-m2test.
#   sh build-m2.sh              -> out/relish-m2test (ad-hoc signed)
#   FRESH=1 sh build-m2.sh      remake the private Mesa copy (after a change in patches/mesa) and reconfigure
# The Mesa tree is only read: a private copy is made under ../build/relish-gpu/mesa (HEAD + its local changes + our
# patches), and our darwin backend and tools are copied into it on every run.
#   MESA_SRC   Mesa git tree (default ../../metal-work/turnip/mesa, Turnip's; it has the gallium sources)
#   MESON      meson (default UniXNU's venv one, which has mako); ninja must be in PATH
#   CROSS      meson cross file (default UniXNU's mesa-tu-macos27.cross: arm64e, macOS 27 SDK)
#   ABI_DIR    the folder holding NativeAdrenoABI.h (default ../relish-userland/macos/turnip)
#   TOOLS      a folder with bison >= 3 (default UniXNU's .cache/mesa-tools/bin)
#   TARGET     macos27 (default) or ios27: iOS 27 (arm64e, iPhoneOS SDK) gets its own Mesa copy and build under
#              ../build/relish-gpu-ios27 and its products in out/ios27, so the two never share objects
set -e
here=$(cd "$(dirname "$0")" && pwd)
top=$(dirname "$here"); work=$(dirname "$top")
. "$here/flags.sh"
MESA_SRC=${MESA_SRC:-$work/metal-work/turnip/mesa}
MESON=${MESON:-$work/ios-sweet-latest/work/UniXNU/.cache/mesa-venv/bin/meson}
TARGET=${TARGET:-macos27}
case "$TARGET" in
	macos27) CROSS=${CROSS:-$work/ios-sweet-latest/work/UniXNU/build/mesa-tu-macos27.cross}
		ABI_DIR=${ABI_DIR:-$top/relish-userland/macos/turnip}
		B=$top/build/relish-gpu; OUT=$here/out ;;
	ios27) CROSS=${CROSS:-$work/ios-sweet-latest/work/UniXNU/build/mesa-tu-ios27.cross}
		ABI_DIR=${ABI_DIR:-$top/relish-userland/ios/turnip}
		B=$top/build/relish-gpu-ios27; OUT=$here/out/ios27 ;;
	*) echo "build-m2.sh: TARGET is macos27 or ios27"; exit 1 ;;
esac
TREE=$B/mesa
# RELEASE=1: a separate optimized build without assertions (build-macos-release), for timing
if [ -n "$RELEASE" ]; then BUILD=$B/build-macos-release; BTYPE="-Dbuildtype=release -Db_ndebug=true"; SUFFIX=-release
else BUILD=$B/build-macos; BTYPE="-Dbuildtype=debugoptimized -Db_ndebug=false"; SUFFIX=; fi
for f in "$MESA_SRC/meson.build" "$MESON" "$CROSS" "$ABI_DIR/NativeAdrenoABI.h"; do
	[ -e "$f" ] || { echo "build-m2.sh: missing $f (see the variables at the top)"; exit 1; }
done
# Mesa wants python3 >= 3.10 with mako: the venv that holds meson has both, so it goes first in PATH
# ...and bison >= 3 (Apple's is 2.3): UniXNU keeps one in .cache/mesa-tools
TOOLS=${TOOLS:-$work/ios-sweet-latest/work/UniXNU/.cache/mesa-tools/bin}
export PATH="$(dirname "$MESON"):$TOOLS:$PATH"
command -v ninja >/dev/null || { echo "build-m2.sh: ninja not in PATH"; exit 1; }
mkdir -p "$B" "$OUT"

if [ -n "$FRESH" ] || [ ! -f "$TREE/.relish-stamp" ]; then
	echo "== private Mesa copy from $MESA_SRC ($(git -C "$MESA_SRC" rev-parse --short HEAD) + local changes)"
	rm -rf "$TREE" "$BUILD"; mkdir -p "$TREE"
	git -C "$MESA_SRC" archive HEAD | tar -x -C "$TREE"
	git -C "$MESA_SRC" diff HEAD > "$B/mesa-local.diff"
	[ -s "$B/mesa-local.diff" ] && patch -s -p1 -d "$TREE" < "$B/mesa-local.diff"
	git -C "$MESA_SRC" ls-files --others --exclude-standard | grep -v '\.DS_Store$' | while read -r f; do
		mkdir -p "$TREE/$(dirname "$f")"; cp "$MESA_SRC/$f" "$TREE/$f"
	done
	: > "$TREE/.relish-patches"
	touch "$TREE/.relish-stamp"
fi
# a copy made before the patch list existed had 0001 and 0002 applied
if [ -f "$TREE/.relish-stamp" ] && [ ! -f "$TREE/.relish-patches" ]; then
	printf '%s\n' 0001-freedreno-drm-darwin-device.patch 0002-relish-meson-darwin-gallium-freedreno.patch > "$TREE/.relish-patches"
fi
# patches not applied to this copy yet (a new one is applied without remaking the copy; a CHANGED one needs FRESH=1)
for p in "$here"/patches/mesa/*.patch; do
	grep -qx "$(basename "$p")" "$TREE/.relish-patches" 2>/dev/null && continue
	echo "   patch $(basename "$p")"; patch -s -p1 -d "$TREE" < "$p"
	basename "$p" >> "$TREE/.relish-patches"
done

# our code, every run
mkdir -p "$TREE/src/freedreno/drm/darwin/compat" "$TREE/src/gallium/targets/relish"
# shader cache identities (2026-12-13), written only when they change so ninja rebuilds nothing otherwise:
#   ir3's disk cache (patches/mesa/0027): Mesa's commit, its local changes and our patches, in place of the binary's
#     LC_UUID, which every Rust frontend change renewed (each install recompiled every shader from scratch)
#   relish's linked-NIR cache (relish_gallium.c): that, plus relish_gallium.c itself, whose passes shape the NIR
#     and (385) the AIR frontend, whose fixes the phone would not see otherwise: its shaders are kept as NIR in the same cache
setid() {
	printf '#define %s "%s"\n' "$2" "$3" > "$1.new"
	if cmp -s "$1.new" "$1"; then rm -f "$1.new"; else mv -f "$1.new" "$1"; fi
}
#   a patch with the line "X-Relish-Cache-Id: same" leaves it as it is (it changes no compiled shader: 0028's logging)
IR3ID=$( { git -C "$MESA_SRC" rev-parse HEAD; cat "$B/mesa-local.diff" 2>/dev/null; cat $(grep -L '^X-Relish-Cache-Id: same' "$here"/patches/mesa/*.patch); echo "$TARGET $BTYPE$([ -z "$RELISH_OFF_FBREAD" ] || echo " no-fbread")"; } | shasum -a 256 | cut -c1-32)
mkdir -p "$TREE/src/compiler/air"; relish_flags "$TREE/src/compiler/air/relish_flags.h"
NIRID=$( { echo "$IR3ID"; cat "$TREE/src/compiler/air/relish_flags.h"; cat "$here/src/gallium/relish_gallium.c" "$here/src/gallium/relish_gallium.h" "$here"/src/compiler/air/*.[ch]; } | shasum -a 256 | cut -c1-32)
setid "$TREE/src/freedreno/ir3/relish_ir3_cache_id.h" RELISH_IR3_CACHE_ID "$IR3ID"
setid "$TREE/src/gallium/targets/relish/relish_nir_cache_id.h" RELISH_NIR_CACHE_ID "$NIRID"
echo "   shader cache ids: ir3 $IR3ID, linked NIR $NIRID"
cp "$here"/src/freedreno/drm/darwin/*.c "$here"/src/freedreno/drm/darwin/*.h "$TREE/src/freedreno/drm/darwin/"
cp "$here"/src/freedreno/drm/darwin/compat/*.h "$TREE/src/freedreno/drm/darwin/compat/"
# the AIR frontend (src/compiler/air: Darwin on redwood's, MIT, ported to this Mesa; patch 0030 builds it): copied only
# when changed, so its 19k lines are not recompiled every run
mkdir -p "$TREE/src/compiler/air"
for f in "$here"/src/compiler/air/*.c "$here"/src/compiler/air/*.h "$here"/src/compiler/air/meson.build; do
	cmp -s "$f" "$TREE/src/compiler/air/$(basename "$f")" || cp "$f" "$TREE/src/compiler/air/"
done
cp "$here/tools/m2test.c" "$here/tools/m3run.c" "$here/tools/m4/galliumbench.c" "$here/tools/relish_renderonly.c" "$TREE/src/gallium/targets/relish/"
cp "$here/src/gallium/relish_gallium.c" "$here/src/gallium/relish_gallium.h" "$here/tools/m4/relish_metalbench.c" \
	"$here/tools/m4/relish_surface.c" "$here/tools/m5/relish_pac.c" "$TREE/src/gallium/targets/relish/"
# the Rust Metal frontend (build-m4.sh puts it in out/): copied only when changed, so ninja relinks only then
for a in librelish_metal.a librelish_metal_pac.a; do
	if [ -f "$OUT/$a" ] && ! cmp -s "$OUT/$a" "$TREE/src/gallium/targets/relish/$a"; then
		cp "$OUT/$a" "$TREE/src/gallium/targets/relish/"
	fi
done

# a configured build that found Apple's old bison (before TOOLS was in PATH) is set up again
if [ -f "$BUILD/build.ninja" ] && grep -q "/usr/bin/bison " "$BUILD/build.ninja"; then
	rm -f "$BUILD/build.ninja"
fi
if [ -f "$BUILD/build.ninja" ] && [ -f "$TREE/src/gallium/targets/relish/librelish_metal.a" ] && ! grep -q relish-metalbench "$BUILD/build.ninja"; then
	echo "== meson reconfigure (relish-metal library is new)"
	"$MESON" setup --reconfigure "$BUILD" "$TREE" >/dev/null
fi
# ir3's disk shader cache (relish_gallium.c rg_device_create): a build configured before it was on is switched over
if [ -f "$BUILD/build.ninja" ] && ! grep -q ENABLE_SHADER_CACHE "$BUILD/build.ninja"; then
	echo "== meson configure: shader cache on"
	"$MESON" configure "$BUILD" -Dshader-cache=enabled >/dev/null
fi
if [ ! -f "$BUILD/build.ninja" ]; then
	echo "== meson setup $BUILD"
	rm -rf "$BUILD"          # a failed setup leaves a half-configured dir behind
	"$MESON" setup "$BUILD" "$TREE" --cross-file "$CROSS" \
		-Dgallium-drivers=freedreno -Dvulkan-drivers= -Dfreedreno-kmds=darwin -Dtu-darwin-abi-dir="$ABI_DIR" \
		-Dplatforms=macos -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
		-Dllvm=disabled -Dxmlconfig=disabled -Dtools= -Dbuild-tests=false -Dvideo-codecs= \
		-Dvulkan-layers= -Dlibunwind=disabled -Dlmsensors=disabled -Dvalgrind=disabled -Dexpat=disabled -Dzstd=disabled \
		-Dshader-cache=enabled -Dperfetto=false $BTYPE -Dwrap_mode=nodownload
fi
TARGETS=${TARGETS:-relish-m2test relish-m3run relish-galliumbench}
for t in $TARGETS; do
	echo "== ninja $t"
	ninja -C "$BUILD" "src/gallium/targets/relish/$t"
	case "$t" in *.dylib) S= ;; *) S=$SUFFIX ;; esac
	cp "$BUILD/src/gallium/targets/relish/$t" "$OUT/$t$S"
	codesign -f -s - "$OUT/$t$S" 2>/dev/null
	ls -la "$OUT/$t$S"
done
