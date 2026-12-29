# Build flags (from 406 on): each change can be left out of a build. All are on unless named in RELISH_OFF:
#   RELISH_OFF="ARGBUF TGBUFS" TARGET=ios27 sh build-m4.sh      the driver without these two
# Sourced by build-m4.sh, build-m2.sh and build-offline.sh. C: relish_flags.h (RELISH_NAME is 0 or 1), written beside the AIR frontend's
# sources in the Mesa tree, part of the shader cache's identity. Rust: metal/src/flags.rs (option_env RELISH_OFF_NAME).
RELISH_FLAGS="ARGBUF TGBUFS INDIRECT SHADERS CHEAP INTERP GLASSMEMO MERGE RETIRE MORE TESS SPARE TIGHT FBREAD SLOTS GAPS CLAMP SMALL NESTED"
#   ARGBUF   406: argument buffers: the shaders' members are bound from what the buffer holds when the draw is recorded
#   TGBUFS   407: more than one threadgroup buffer a kernel
#   INDIRECT 408: dispatches whose size the GPU reads (dispatchThreadgroupsWithIndirectBuffer:)
#   SHADERS  409: clip distances, compare-exchange, the viewport and layer in a fragment function, the amplification id
#   CHEAP    410: fewer clock reads, switch lookups and list growth for every command; no spinning on the completion thread
#   INTERP   411: a program's interpolation state is made once, not for every draw
#   GLASSMEMO 412: the frontend clears its 10 KB of glass bindings only when something is in them
#   MERGE    413: the buffer lists of several batches sent together are not copied into one (the kernel never sees them)
#   RETIRE   414: the frontend counts a resource's command buffers in the resource, not in a locked table
#   MORE     415: render passes without attachments, writes to a cube, a depth texture's size, reads of a multisampled texture through a sampler
#   TESS     416: tessellation (post-tessellation vertex functions, drawPatches: and drawIndexedPatches:)
#   SPARE    417: 384 KB kept back a process, so that work under way ends well when GPU memory is refused, and new work is refused cleanly
#   TIGHT    418: shaders made for constant buffers bound at multiples of 16 bytes (others when a draw needs them): a fifth of the setup a draw
#   FBREAD   419: a shader that reads the target does it with fewer instructions (patches/mesa/0052)
#   SLOTS    420: what is bound in a pass kept in short lists, not in trees and hash tables
#   GAPS     421: a kernel that reads single texels of a cube, [[primitive_id]] in a fragment function
#   CLAMP    422: a float too large (or below zero) for an 8 or 16 bit integer becomes the nearest one, as in Metal; it wrapped around
#   NESTED   424: a function of the shader that returns a struct with arrays or structs in it: those members came back undefined
#   SMALL    423: atomic subtraction, llvm.bswap, llvm.fshl and fshr
for f in $RELISH_OFF; do
	case " $RELISH_FLAGS " in *" $f "*) ;; *) echo "RELISH_OFF: no flag $f (there are: $RELISH_FLAGS)"; exit 1 ;; esac
done
for f in $RELISH_FLAGS; do
	case " $RELISH_OFF " in *" $f "*) export "RELISH_OFF_$f=1" ;; *) unset "RELISH_OFF_$f" ;; esac
done
[ -z "$RELISH_OFF" ] || echo "== left out: $RELISH_OFF"
# a file that asks for a flag without including the header would silently be built without the change
for f in $(grep -l '^ *# *if RELISH_[A-Z]' "$here"/src/gallium/*.[ch] "$here"/src/compiler/air/*.[ch] "$here"/src/freedreno/drm/darwin/*.[ch] "$here"/tools/m5/*.m 2>/dev/null); do
	grep -q 'relish_flags.h"' "$f" || { echo "flags.sh: $f uses a flag and does not include relish_flags.h"; exit 1; }
done
# relish_flags FILE: the header, written only when it changes
relish_flags() {
	{ echo "/* written by relish-gpu flags.sh */"; echo "#pragma once"
	for f in $RELISH_FLAGS; do case " $RELISH_OFF " in *" $f "*) echo "#define RELISH_$f 0" ;; *) echo "#define RELISH_$f 1" ;; esac; done; } > "$1.new"
	if cmp -s "$1.new" "$1"; then rm -f "$1.new"; else mv -f "$1.new" "$1"; fi
}
# our YCbCr kernels, compiled: made here when missing or old, never in the repository (metal/src/lib.rs includes it)
if [ ! -f "$here/metal/src/ycbcr.metallib" ] || [ "$here/metal/src/ycbcr.metal" -nt "$here/metal/src/ycbcr.metallib" ]; then
	xcrun -sdk iphoneos metal -mios-version-min=17.0 "$here/metal/src/ycbcr.metal" -o "$here/metal/src/ycbcr.metallib" || exit 1
fi
