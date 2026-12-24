/*
 * relish-air-warm: precompile (327). Every Metal pipeline a relish process has drawn with leaves a recipe in
 * /var/local/relish-shader-cache/air-recipes (AIR pipelines and metal2vulkan's linked ones); this builds all of them
 * into the installed build's shader caches (relish's linked-NIR cache, ir3's disk cache of compiled variants), so the
 * processes that start after it -- backboardd after a respring, iconservicesagent each time iOS starts it again --
 * load their shaders instead of compiling them. Run it after tools/m5/install-plugin-ios.sh and before the respring:
 *   ssh guac /System/Library/Extensions/NativeAdrenoMetal.bundle/relish-air-warm [THREADS]   (default 4)
 * It loads librelish_nmb.dylib from beside itself and calls nmb_air_warm (relish_gallium.c). Exit 0 done, 1 the
 * library or its entry point missing, 2 no GPU device. The recipes hold Apple's shader code: they stay on the phone.
 */
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int
main(int argc, char **argv)
{
	int threads = argc > 1 ? atoi(argv[1]) : 4;
	char exe[PATH_MAX], lib[PATH_MAX + 32];
	uint32_t size = sizeof(exe);
	const char *env = getenv("RELISH_NMB_DYLIB");
	if (env)
		snprintf(lib, sizeof(lib), "%s", env);
	else if (_NSGetExecutablePath(exe, &size) == 0)
		snprintf(lib, sizeof(lib), "%s/librelish_nmb.dylib", dirname(exe));
	else
		snprintf(lib, sizeof(lib), "/System/Library/Extensions/NativeAdrenoMetal.bundle/librelish_nmb.dylib");
	void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
	if (!h) {
		fprintf(stderr, "relish-air-warm: %s\n", dlerror());
		return 1;
	}
	int (*warm)(int) = (int (*)(int))dlsym(h, "nmb_air_warm");
	if (!warm) {
		fprintf(stderr, "relish-air-warm: %s has no nmb_air_warm (an older build?)\n", lib);
		return 1;
	}
	printf("relish-air-warm: %s, %d threads\n", lib, threads);
	fflush(stdout);
	return warm(threads);
}
