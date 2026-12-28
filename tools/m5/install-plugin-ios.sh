#!/bin/sh
# Put build-m5-plugin.sh's iOS 27 NativeAdrenoMetal.bundle (TARGET=ios27: UniXNU's plugin with relish-metal inside) on
# the running iOS root over SSH, as ProjectRelish scripts/ios/mkios27root-mac.sh lays it in: root:wheel, 0644 files,
# 0755 binaries, the .publish marker. The flat iOS bundle (no Contents/). The bundle that was there is moved to
# /var/local/NativeAdrenoMetal.bundle.before-relish-<time> (moved, not deleted: running processes keep what they mapped).
# The ones before it are deleted (2026-12-24: 53 MB an install, they had filled the root).
# Processes that create a Metal device from now on load the new one; backboardd keeps its own until a reboot.
# Also makes /var/local/relish-metal-clients if missing (empty: every process stays on the stock metal2vulkan + Turnip
# path until it names processes, "*" for all), the shared shader cache, /var/local/relish-metal.log and the crash-guard
# counters for backboardd and SpringBoard (a "?NAME" client entry: tools/nmbdispatch.py).
#   sh tools/m5/install-plugin-ios.sh [PHONE_IP]      (the guac SSH alias: iOS, root)
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
B=$here/out/m5-plugin-ios27/NativeAdrenoMetal.bundle
[ -f "$B/NativeAdrenoMetal" ] && [ -f "$B/librelish_nmb.dylib" ] ||
	{ echo "install-plugin-ios.sh: no $B (run TARGET=ios27 sh build-m5-plugin.sh)"; exit 1; }
# a bundle older than the driver library it should hold: build-m5-plugin.sh stopped and left the last build's bundle there
# (2026-12-26: 388 went onto the phone as 389)
[ "$here/out/ios27/librelish_nmb.dylib" -nt "$B/librelish_nmb.dylib" ] &&
	{ echo "install-plugin-ios.sh: NOT installed: $B is older than out/ios27/librelish_nmb.dylib (build-m5-plugin.sh did not finish; see what it printed)"; exit 1; }
codesign --verify --strict "$B"
IP=${1:-${PHONE_IP:-}}
H=${IP:+-o HostName=$IP}
T=$(mktemp -d /tmp/relish-plugin-ios.XXXXXX)
COPYFILE_DISABLE=1 tar -C "$(dirname "$B")" -cf "$T/plugin.tar" NativeAdrenoMetal.bundle
echo "install-plugin-ios.sh: bundle $(shasum -a 256 "$B/NativeAdrenoMetal" | cut -c1-16), relish $(shasum -a 256 "$B/librelish_nmb.dylib" | cut -c1-16)"
scp $H "$T/plugin.tar" guac:/tmp/relish-plugin.tar
rm -rf "$T"
stamp=$(date +%Y%m%d-%H%M%S)
ssh $H guac "set -e; E=/System/Library/Extensions; \
	find /var/local -maxdepth 1 -name \"NativeAdrenoMetal.bundle.before-*\" -exec rm -rf {} + ; \
	if [ -d \$E/NativeAdrenoMetal.bundle ]; then mv \$E/NativeAdrenoMetal.bundle /var/local/NativeAdrenoMetal.bundle.before-relish-$stamp; fi; \
	tar -C \$E -xf /tmp/relish-plugin.tar; rm /tmp/relish-plugin.tar; \
	chown -R 0:0 \$E/NativeAdrenoMetal.bundle; \
	find \$E/NativeAdrenoMetal.bundle -type d -exec chmod 0755 {} \\; ; find \$E/NativeAdrenoMetal.bundle -type f -exec chmod 0644 {} \\; ; \
	chmod 0755 \$E/NativeAdrenoMetal.bundle/NativeAdrenoMetal \$E/NativeAdrenoMetal.bundle/libvulkan_freedreno.dylib \$E/NativeAdrenoMetal.bundle/librelish_nmb.dylib; \
	[ -f \$E/NativeAdrenoMetal.bundle/relish-air-warm ] && chmod 0755 \$E/NativeAdrenoMetal.bundle/relish-air-warm; \
	[ -f \$E/NativeAdrenoMetal.publish ] || install -o 0 -g 0 -m 0644 /dev/null \$E/NativeAdrenoMetal.publish; \
	mkdir -p /var/local; [ -f /var/local/relish-metal-clients ] || install -o 0 -g 0 -m 0644 /dev/null /var/local/relish-metal-clients; \
	install -d -o 0 -g 0 -m 1777 /var/local/relish-shader-cache /var/local/relish-shader-cache/m2v /var/local/relish-shader-cache/nir /var/local/relish-shader-cache/air-recipes /var/local/relish-shader-cache/air-recipes/bc; C=/var/local/relish-shader-cache/mesa_shader_cache; \
	mkdir -p \$C; chmod 1777 \$C; [ -f \$C/index ] || : > \$C/index; chmod 0666 \$C/index; \
	G=/var/local/relish-nmb-gmem-for; grep -qx MercuryPosterExtension \$G 2>/dev/null || echo MercuryPosterExtension >> \$G; chmod 0644 \$G; \
	R=/var/local/relish-nmb-replay-thread-for; grep -qx backboardd \$R 2>/dev/null || echo backboardd >> \$R; chmod 0644 \$R; \
	for a in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do for b in 0 1 2 3 4 5 6 7 8 9 a b c d e f; do mkdir -p \$C/\$a\$b; chmod 1777 \$C/\$a\$b; done; done; \
	[ -f /var/local/relish-metal.log ] || install -o 0 -g 0 -m 0666 /dev/null /var/local/relish-metal.log; \
	for g in backboardd SpringBoard; do [ -f /var/local/relish-metal-guard-\$g ] || install -o 0 -g 0 -m 0666 /dev/null /var/local/relish-metal-guard-\$g; done; \
	ls -la \$E/NativeAdrenoMetal.bundle; head -5 \$E/NativeAdrenoMetal.bundle/gpu-build.json; \
	echo clients: \$(cat /var/local/relish-metal-clients | tr '\\n' ' '); \
	echo previous bundle: /var/local/NativeAdrenoMetal.bundle.before-relish-$stamp"
# the precompile, every install (337): a build whose shader cache ids changed recompiled every shader at its first draw
# in backboardd, under the driver lock (nmb_encoder_end up to 976 ms, compiles336.txt); with the caches warm this takes
# about a second. RELISH_NO_WARM=1: skip it (then run relish-air-warm by hand before the respring).
if [ -z "$RELISH_NO_WARM" ]; then
	echo "install-plugin-ios.sh: precompile (relish-air-warm)"
	ssh $H guac /System/Library/Extensions/NativeAdrenoMetal.bundle/relish-air-warm 2>&1 | grep -a "^relish-air-warm:" || true
	echo "install-plugin-ios.sh: done (precompiled; respring to use it)"
else
	echo "install-plugin-ios.sh: done (precompile before the respring: ssh guac /System/Library/Extensions/NativeAdrenoMetal.bundle/relish-air-warm)"
fi
