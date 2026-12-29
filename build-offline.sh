#!/bin/sh
# The offline test (tools/offline/relish_offline.c): the driver's shader path for this Mac's own arm64, no GPU, no phone.
#   sh build-offline.sh   -> ../build/relish-gpu-offline/relish-offline
# Its Mesa tree is an APFS clone of the iOS build's (sh build-m2.sh with TARGET=ios27 makes that one), so it has the
# same patches; new ones are applied and ours (AIR frontend, relish_gallium.c) copied in on every run.
set -e
here=$(cd "$(dirname "$0")" && pwd)
top=$(dirname "$here"); work=$(dirname "$top")
. "$here/flags.sh"
FROM=$top/build/relish-gpu-ios27/mesa
B=$top/build/relish-gpu-offline; TREE=$B/mesa; BUILD=$B/build
MESON=${MESON:-$work/ios-sweet-latest/work/UniXNU/.cache/mesa-venv/bin/meson}
TOOLS=${TOOLS:-$work/ios-sweet-latest/work/UniXNU/.cache/mesa-tools/bin}
export PATH="$(dirname "$MESON"):$TOOLS:$PATH"
mkdir -p "$B"
SDKROOT=$(xcrun --sdk macosx --show-sdk-path); export SDKROOT
[ -d "$TREE" ] || cp -Rc "$FROM" "$TREE"
# patches this copy has not had yet (a CHANGED one needs a new copy)
for p in "$here"/patches/mesa/*.patch; do
	grep -qx "$(basename "$p")" "$TREE/.relish-patches" && continue
	echo "   patch $(basename "$p")"; patch -s -p1 -d "$TREE" < "$p"; basename "$p" >> "$TREE/.relish-patches"
done
O=$TREE/src/gallium/targets/relish-offline
mkdir -p "$O"
relish_flags "$TREE/src/compiler/air/relish_flags.h"
put() { cmp -s "$1" "$2" || cp "$1" "$2"; }
for f in "$here"/src/compiler/air/*.c "$here"/src/compiler/air/*.h "$here"/src/compiler/air/meson.build; do
	put "$f" "$TREE/src/compiler/air/$(basename "$f")"
done
for f in "$here"/src/freedreno/drm/darwin/*.[ch]; do put "$f" "$TREE/src/freedreno/drm/darwin/$(basename "$f")"; done
for f in "$here"/tools/offline/*.[ch] "$here/tools/offline/tests/tess-cases.h" "$here"/tools/offline/meson.build "$here"/src/gallium/relish_gallium.[ch] "$here/tools/relish_renderonly.c" "$here/tools/m4/relish_surface.c"; do
	put "$f" "$O/$(basename "$f")"
done
grep -q relish-offline "$TREE/src/gallium/meson.build" || printf "\nsubdir('targets/relish-offline')\n" >> "$TREE/src/gallium/meson.build"
# the Metal frontend for this Mac, with its smoke test (metal/src/smoke.rs)
PATH="$PATH:${CARGO_HOME:-$HOME/.cargo}/bin:/opt/homebrew/bin"
TC=$(dirname "$(rustup which --toolchain 1.98.0 rustc)")
PATH="$TC:$PATH" cargo build --release --features offline --config profile.release.lto=false --manifest-path "$here/metal/Cargo.toml" --target-dir "$B/metal-target"
put "$B/metal-target/release/librelish_metal.a" "$O/librelish_metal.a"
if [ ! -f "$BUILD/build.ninja" ]; then
	X=$(xcode-select -p)/Toolchains/XcodeDefault.xctoolchain/usr/bin
	cat > "$B/native.ini" <<EOF
[binaries]
c = '$X/clang'
cpp = '$X/clang++'
objc = '$X/clang'
ar = '$X/ar'
strip = '$X/strip'
pkg-config = '/usr/bin/false'
EOF
	"$MESON" setup "$BUILD" "$TREE" --native-file "$B/native.ini" \
		-Dgallium-drivers=freedreno -Dvulkan-drivers= -Dfreedreno-kmds=darwin -Dtu-darwin-abi-dir="$top/relish-userland/ios/turnip" \
		-Dplatforms=macos -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
		-Dllvm=disabled -Dxmlconfig=disabled -Dtools= -Dbuild-tests=false -Dvideo-codecs= \
		-Dvulkan-layers= -Dlibunwind=disabled -Dlmsensors=disabled -Dvalgrind=disabled -Dexpat=disabled -Dzstd=disabled \
		-Dshader-cache=enabled -Dperfetto=false -Dbuildtype=debugoptimized -Db_ndebug=${NDEBUG:-true} -Dwrap_mode=nodownload
fi
ninja -C "$BUILD" src/gallium/targets/relish-offline/relish-offline src/gallium/targets/relish-offline/relish-smoke
# a new file each time: macOS kills a program whose file was overwritten in place (its checked signature is of the old one)
for t in relish-offline relish-smoke; do cp "$BUILD/src/gallium/targets/relish-offline/$t" "$B/$t.new" && mv -f "$B/$t.new" "$B/$t"; done
echo "build-offline.sh: $B/relish-offline"
