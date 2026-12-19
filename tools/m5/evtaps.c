/*
 * evtaps: every Quartz event tap on this Mac (CGGetEventTapList): who taps, which process it taps, whether it is
 * active (filters events: WindowServer waits for it) or listen-only, and its event latency. 2026-12-14: on the phone
 * the mouse arrow kept up while a dragged window trailed by seconds, and WindowServer's main thread was in
 * post_filtered_event_tap_data / add_event_vector_to_tap: a slow active tap delays every event behind it.
 *   clang -O2 -framework ApplicationServices tools/m5/evtaps.c -o out/evtaps
 *   scp out/evtaps guacmac:/var/local/bin/evtaps; ssh guacmac /var/local/bin/evtaps
 */
#include <ApplicationServices/ApplicationServices.h>
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>

int
main(void)
{
	uint32_t n = 0;
	if (CGGetEventTapList(0, NULL, &n) != kCGErrorSuccess) {
		fprintf(stderr, "evtaps: CGGetEventTapList failed\n");
		return 1;
	}
	CGEventTapInformation *t = calloc(n ? n : 1, sizeof(*t));
	if (CGGetEventTapList(n, t, &n) != kCGErrorSuccess) {
		fprintf(stderr, "evtaps: CGGetEventTapList failed\n");
		return 1;
	}
	printf("%u event taps\n", n);
	for (uint32_t i = 0; i < n; i++) {
		char who[256] = "?", what[256] = "all";
		proc_name(t[i].tappingProcess, who, sizeof(who));
		if (t[i].processBeingTapped) {
			proc_name(t[i].processBeingTapped, what, sizeof(what));
		}
		printf("tap %u: %s (pid %d) taps %s (pid %d), %s, %s, point %u, events %#llx, latency min %.0f avg %.0f max %.0f us\n",
		    t[i].eventTapID, who, t[i].tappingProcess, what, t[i].processBeingTapped,
		    t[i].enabled ? "enabled" : "disabled", t[i].options == kCGEventTapOptionListenOnly ? "listen-only" : "ACTIVE (filters)",
		    t[i].tapPoint, (unsigned long long)t[i].eventsOfInterest, t[i].minUsecLatency, t[i].avgUsecLatency,
		    t[i].maxUsecLatency);
	}
	return 0;
}
