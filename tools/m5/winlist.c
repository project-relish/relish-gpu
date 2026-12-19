/*
 * winlist: the on-screen windows (CGWindowListCopyWindowInfo) with their owning process, pid, layer and size, so a
 * window can be traced to the process that draws and moves it (2026-12-14: About This Mac's owner, for a drag lag).
 *   clang -O2 -framework ApplicationServices tools/m5/winlist.c -o out/winlist
 *   scp out/winlist guacmac:/var/local/bin/winlist
 *   ssh guacmac 'launchctl asuser $(stat -f %u /dev/console) /var/local/bin/winlist'
 */
#include <ApplicationServices/ApplicationServices.h>
#include <stdio.h>

static void
str(CFDictionaryRef d, CFStringRef key, char *out, size_t n)
{
	CFStringRef s = CFDictionaryGetValue(d, key);
	out[0] = 0;
	if (s && CFGetTypeID(s) == CFStringGetTypeID()) {
		CFStringGetCString(s, out, (CFIndex)n, kCFStringEncodingUTF8);
	}
}

static long
num(CFDictionaryRef d, CFStringRef key)
{
	long v = 0;
	CFNumberRef n = CFDictionaryGetValue(d, key);
	if (n) {
		CFNumberGetValue(n, kCFNumberLongType, &v);
	}
	return v;
}

int
main(void)
{
	CFArrayRef list = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
	    kCGNullWindowID);
	if (!list) {
		fprintf(stderr, "winlist: no window list (not in the console user's session?)\n");
		return 1;
	}
	for (CFIndex i = 0; i < CFArrayGetCount(list); i++) {
		CFDictionaryRef w = CFArrayGetValueAtIndex(list, i);
		char owner[256], name[256];
		str(w, kCGWindowOwnerName, owner, sizeof(owner));
		str(w, kCGWindowName, name, sizeof(name));
		CGRect r = CGRectZero;
		CFDictionaryRef b = CFDictionaryGetValue(w, kCGWindowBounds);
		if (b) {
			CGRectMakeWithDictionaryRepresentation(b, &r);
		}
		printf("pid %5ld layer %3ld %4.0fx%-4.0f at %5.0f,%-5.0f  %s  \"%s\"\n", num(w, kCGWindowOwnerPID),
		    num(w, kCGWindowLayer), r.size.width, r.size.height, r.origin.x, r.origin.y, owner, name);
	}
	CFRelease(list);
	return 0;
}
