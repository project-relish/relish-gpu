#!/bin/sh
# M1: freedreno's drm layer on the darwin backend, plus tools/m1test, built for macOS arm64 on the Mac.
#   sh build-m1.sh            -> out/m1test (ad-hoc signed)
# Uses an existing Mesa macOS build for generated headers, flags and libmesa_util/libfreedreno_common (no meson changes
# yet; M2 moves this into Mesa's own build). Mesa's tree is only read: the one patched file is copied into out/.
#   MESA_BUILD  a configured Mesa macOS build dir (default: UniXNU's mesa-tu-macos27, Turnip's macOS build)
#   ABI_DIR     the folder holding NativeAdrenoABI.h (default: ../relish-userland/macos/turnip)
set -e
here=$(cd "$(dirname "$0")" && pwd)
top=$(dirname "$here"); work=$(dirname "$top")
MESA_BUILD=${MESA_BUILD:-$work/ios-sweet-latest/work/UniXNU/build/mesa-tu-macos27}
ABI_DIR=${ABI_DIR:-$top/relish-userland/macos/turnip}
[ -f "$MESA_BUILD/compile_commands.json" ] || { echo "build-m1.sh: no Mesa build at $MESA_BUILD (set MESA_BUILD)"; exit 1; }
[ -f "$ABI_DIR/NativeAdrenoABI.h" ] || { echo "build-m1.sh: no NativeAdrenoABI.h in $ABI_DIR (set ABI_DIR)"; exit 1; }
OUT=$here/out; mkdir -p "$OUT/obj" "$OUT/drm"

# the compiler and flags Mesa used for libfreedreno_common, with every -I made absolute; and the Mesa source it built
eval "$(python3 - "$MESA_BUILD" <<'PY'
import json, os, shlex, sys
b = sys.argv[1]
for e in json.load(open(os.path.join(b, 'compile_commands.json'))):
    if e['file'].endswith('freedreno/common/freedreno_dev_info.c'):
        args = shlex.split(e['command']); cc = args[0]; flags = []
        skip = False
        for a in args[1:]:
            if skip: skip = False; continue
            if a in ('-o', '-c', '-MF', '-MQ'): skip = True; continue
            if a.endswith('.c') or a in ('-MD',): continue
            if a.startswith('-I'): a = '-I' + os.path.normpath(os.path.join(e['directory'], a[2:]))
            flags.append(a)
        src = os.path.normpath(os.path.join(e['directory'], e['file']))
        src = src[:src.index('/src/freedreno/common/')]
        print('CC=%s' % shlex.quote(cc)); print('MFLAGS=%s' % shlex.quote(' '.join(shlex.quote(f) for f in flags)))
        print('MESA_SRC=%s' % shlex.quote(src))
        break
PY
)"
[ -n "$CC" ] || { echo "build-m1.sh: freedreno_dev_info.c not in $MESA_BUILD/compile_commands.json"; exit 1; }
echo "Mesa source $MESA_SRC, build $MESA_BUILD"

DRM=$MESA_SRC/src/freedreno/drm
cp "$DRM/freedreno_device.c" "$OUT/drm/freedreno_device.c"
patch -s -p4 -d "$OUT/drm" < "$here/patches/mesa/0001-freedreno-drm-darwin-device.patch"

EXTRA="-I$here/src/freedreno/drm/darwin/compat -I$DRM -I$here/src/freedreno/drm/darwin -I$ABI_DIR -I$MESA_SRC/src/freedreno/drm \
 -DHAVE_FREEDRENO_DARWIN=1 -DFD_BO_NO_HARDPIN=1 -Wno-error=missing-prototypes"
objs=
for f in "$DRM/freedreno_bo.c" "$DRM/freedreno_bo_cache.c" "$DRM/freedreno_bo_heap.c" "$OUT/drm/freedreno_device.c" \
         "$DRM/freedreno_pipe.c" "$DRM/freedreno_ringbuffer.c" "$DRM/freedreno_ringbuffer_sp.c" \
         "$here/src/freedreno/drm/darwin/darwin_device.c" "$here/src/freedreno/drm/darwin/darwin_bo.c" \
         "$here/src/freedreno/drm/darwin/darwin_pipe.c" "$here/tools/m1test.c"; do
	o=$OUT/obj/$(basename "$f" .c).o
	echo "  CC $(basename "$f")"
	eval "$CC $MFLAGS $EXTRA -c \"$f\" -o \"$o\""
	objs="$objs $o"
done
SDK=$(xcrun --sdk macosx --show-sdk-path)
# link with Mesa's own flags too: they carry the target (-arch arm64e, the minimum macOS) the objects were built for
eval "$CC $MFLAGS -isysroot \"$SDK\" -o \"$OUT/m1test\" $objs \"$MESA_BUILD/src/freedreno/common/libfreedreno_common.a\" \
	\"$MESA_BUILD/src/util/libmesa_util.a\" \"$MESA_BUILD/src/util/libmesa_util_simd.a\" \"$MESA_BUILD/src/c11/impl/libmesa_util_c11.a\" \"$MESA_BUILD/src/util/blake3/libblake3.a\" \
	-framework IOKit -framework CoreFoundation -lz -lc++"
codesign -f -s - "$OUT/m1test" 2>/dev/null
ls -la "$OUT/m1test"
