#!/bin/sh
# Put build-m5-plugin.sh's NativeAdrenoMetal.bundle (UniXNU's plugin with relish-metal beside it) on the running macOS 27
# phone over SSH, as macos27-extras.sh lays it into the root image: root:wheel, 0644 files, 0755 binaries, the
# .publish marker. The bundle that was there is moved to /var/local/NativeAdrenoMetal.bundle.before-relish-<time>
# (moved, not deleted: a running WindowServer keeps the files it mapped). Processes that create a Metal device from
# now on load the new one; WindowServer keeps its own until it restarts.
# Also makes /var/local/relish-metal-clients (empty: every process stays on the stock metal2vulkan + Turnip path) and
# /var/local/relish-metal.log (0666: the dispatch's one line a process says which driver it took).
#   sh tools/m5/install-plugin.sh [PHONE_IP]      (asks for the phone's sudo password once)
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
B=$here/out/m5-plugin/NativeAdrenoMetal.bundle
[ -f "$B/Contents/MacOS/NativeAdrenoMetal" ] && [ -f "$B/Contents/MacOS/librelish_nmb.dylib" ] ||
	{ echo "install-plugin.sh: no $B (run build-m5-plugin.sh)"; exit 1; }
codesign --verify --strict "$B"
IP=${1:-${PHONE_IP:-}}
H=${IP:+-o HostName=$IP}
T=$(mktemp -d /tmp/relish-plugin.XXXXXX)
COPYFILE_DISABLE=1 tar -C "$(dirname "$B")" -cf "$T/plugin.tar" NativeAdrenoMetal.bundle
echo "install-plugin.sh: bundle $(shasum -a 256 "$B/Contents/MacOS/NativeAdrenoMetal" | cut -c1-16), relish $(shasum -a 256 "$B/Contents/MacOS/librelish_nmb.dylib" | cut -c1-16)"
scp $H "$T/plugin.tar" guacmac:/tmp/relish-plugin.tar
rm -rf "$T"
stamp=$(date +%Y%m%d-%H%M%S)
ssh -t $H guacmac "sudo sh -c 'set -e; E=/System/Library/Extensions; \
	touch \$E/.relish-write-test && rm \$E/.relish-write-test; \
	find /var/local -maxdepth 1 -name \"NativeAdrenoMetal.bundle.before-*\" -exec rm -rf {} + ; \
	if [ -d \$E/NativeAdrenoMetal.bundle ]; then mv \$E/NativeAdrenoMetal.bundle /var/local/NativeAdrenoMetal.bundle.before-relish-$stamp; fi; \
	tar -C \$E -xf /tmp/relish-plugin.tar; rm /tmp/relish-plugin.tar; \
	chown -R 0:0 \$E/NativeAdrenoMetal.bundle; \
	find \$E/NativeAdrenoMetal.bundle -type d -exec chmod 0755 {} +; find \$E/NativeAdrenoMetal.bundle -type f -exec chmod 0644 {} +; \
	chmod 0755 \$E/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal \$E/NativeAdrenoMetal.bundle/Contents/MacOS/libvulkan_freedreno.dylib \$E/NativeAdrenoMetal.bundle/Contents/MacOS/librelish_nmb.dylib; \
	[ -f \$E/NativeAdrenoMetal.publish ] || install -o 0 -g 0 -m 0644 /dev/null \$E/NativeAdrenoMetal.publish; \
	[ -f /var/local/relish-metal-clients ] || install -o 0 -g 0 -m 0644 /dev/null /var/local/relish-metal-clients; \
	install -d -o 0 -g 0 -m 1777 /var/local/relish-shader-cache /var/local/relish-shader-cache/m2v /var/local/relish-shader-cache/nir; C=/var/local/relish-shader-cache/mesa_shader_cache; \
	mkdir -p \$C; chmod 1777 \$C; [ -f \$C/index ] || : > \$C/index; chmod 0666 \$C/index; \
	for a in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do for b in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do mkdir -p \$C/\$a\$b; chmod 1777 \$C/\$a\$b; done; done; \
	[ -f /var/local/relish-metal.log ] || install -o 0 -g 0 -m 0666 /dev/null /var/local/relish-metal.log; \
	ls -la \$E/NativeAdrenoMetal.bundle/Contents/MacOS; cat \$E/NativeAdrenoMetal.bundle/Contents/Resources/gpu-build.json | head -5; \
	echo clients: \$(cat /var/local/relish-metal-clients | tr \"\\n\" \" \"); \
	echo previous bundle: /var/local/NativeAdrenoMetal.bundle.before-relish-$stamp'"
echo "install-plugin.sh: done"
