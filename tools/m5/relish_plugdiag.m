// relish-plugdiag: why the installed NativeAdrenoMetal plugin gives a process no Metal device. Opens the plugin the way its client path does
// (native_bridge_metal_open with a writable cache directory and the accelerator's registry ID) and prints the device or nmb_last_error().
// Re-runnable; its cache directory is /tmp/relish-plugdiag-cache.
//   relish-plugdiag [PLUGIN_EXECUTABLE]
#import <Foundation/Foundation.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <stdio.h>
#include <sys/stat.h>

int main(int argc, char **argv) {
	@autoreleasepool {
		const char *plugin = argc > 1 ? argv[1] : "/System/Library/Extensions/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal";
		printf("relish-plugdiag: plugin %s\n", plugin);
		void *h = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
		if (!h) {
			printf("relish-plugdiag: dlopen: %s: FAIL\n", dlerror());
			return 1;
		}
		id (*open)(const char *, const char *, uint64_t, void (*)(const char *, const char *)) =
			(id (*)(const char *, const char *, uint64_t, void (*)(const char *, const char *)))dlsym(h, "native_bridge_metal_open");
		const char *(*last)(void) = (const char *(*)(void))dlsym(h, "nmb_last_error"); // (of librelish_nmb.dylib, which it links)
		printf("relish-plugdiag: native_bridge_metal_open %s, nmb_last_error %s\n", open ? "found" : "MISSING", last ? "found" : "MISSING");
		if (!open) return 1;
		uint64_t registry = 0;
		io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
		if (service) {
			IORegistryEntryGetRegistryEntryID(service, &registry);
			IOObjectRelease(service);
		}
		printf("relish-plugdiag: AGXAccelerator registry ID 0x%llx\n", (unsigned long long)registry);
		const char *cache = "/tmp/relish-plugdiag-cache";
		mkdir(cache, 0700);
		id device = nil;
		@try {
			device = open(NULL, cache, registry, NULL);
		} @catch (NSException *e) {
			printf("relish-plugdiag: exception %s: %s\n", e.name.UTF8String, e.reason.UTF8String ?: "");
		}
		if (device) {
			printf("relish-plugdiag: device %s: PASS\n", [[device description] UTF8String]);
			return 0;
		}
		printf("relish-plugdiag: no device; nmb_last_error: %s\n", last && last() ? last() : "(none)");
		printf("relish-plugdiag: FAIL\n");
		return 1;
	}
}
