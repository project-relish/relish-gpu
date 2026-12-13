// relish-ubench: what the basic libsystem calls cost on this kernel (clock reads, malloc, a mutex, a syscall), in
// nanoseconds a call. relish-mtlnative's per-draw steps each cost ~2.5 us even where they do almost nothing; this tells
// whether a primitive they all use is the reason. Re-runnable, no root, nothing left behind.
//   relish-ubench [iterations]
#include <mach/mach_time.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

static mach_timebase_info_data_t tb;
static uint64_t ns(uint64_t ticks) { return ticks * tb.numer / tb.denom; }
static volatile uint64_t sink;

#define BENCH(name, n, body)                                                                                           \
	do {                                                                                                               \
		uint64_t t0 = mach_absolute_time();                                                                            \
		for (long i = 0; i < (n); i++) {                                                                               \
			body;                                                                                                      \
		}                                                                                                              \
		uint64_t t1 = mach_absolute_time();                                                                            \
		printf("relish-ubench: %-34s %9.1f ns\n", name, (double)ns(t1 - t0) / (double)(n));                         \
		fflush(stdout);                                                                                                \
	} while (0)

static sigjmp_buf trap;
static void on_sigill(int sig) { (void)sig; siglongjmp(trap, 1); }

int main(int argc, char **argv) {
	long n = argc > 1 ? atol(argv[1]) : 200000;
	mach_timebase_info(&tb);
	printf("relish-ubench: timebase %u/%u, %ld iterations\n", tb.numer, tb.denom, n);
	char model[128] = "";
	size_t len = sizeof model;
	sysctlbyname("hw.model", model, &len, NULL, 0);
	printf("relish-ubench: hw.model %s\n", model);

	BENCH("empty loop", n, sink += i);
	BENCH("mach_absolute_time", n, sink += mach_absolute_time());
	BENCH("mach_continuous_time", n, sink += mach_continuous_time());
	BENCH("clock_gettime_nsec_np UPTIME_RAW", n, sink += clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
	struct timespec ts;
	BENCH("clock_gettime MONOTONIC", n, (clock_gettime(CLOCK_MONOTONIC, &ts), sink += ts.tv_nsec));
	BENCH("getpid (syscall)", n / 4, sink += (uint64_t)getppid());
	pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
	BENCH("pthread_mutex lock+unlock", n, (pthread_mutex_lock(&m), pthread_mutex_unlock(&m)));
	BENCH("malloc+free 64 B", n, { void *p = malloc(64); sink += (uintptr_t)p; free(p); });
	BENCH("malloc+free 1 KiB", n, { void *p = malloc(1024); sink += (uintptr_t)p; free(p); });
	BENCH("malloc+free 16 KiB", n / 4, { void *p = malloc(16384); sink += (uintptr_t)p; free(p); });
	BENCH("malloc+free 256 KiB", n / 20, { char *p = malloc(262144); p[0] = 1; sink += (uintptr_t)p; free(p); });
	// 64 live allocations of mixed sizes, freed in another order (closer to Rust's Vec/BTreeMap churn)
	void *live[64] = {0};
	BENCH("malloc+free mixed, 64 live", n, {
		long k = (i * 37) & 63;
		free(live[k]);
		live[k] = malloc(16 + (size_t)((i * 13) & 511));
	});
	for (int k = 0; k < 64; k++) free(live[k]);

	// the counter registers directly: trapped (SIGILL) on a kernel that leaves EL0 access off
	struct sigaction sa = {0}, old;
	sa.sa_handler = on_sigill;
	sigaction(SIGILL, &sa, &old);
	if (sigsetjmp(trap, 1) == 0) {
		uint64_t v;
		__asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
		BENCH("mrs cntvct_el0", n, { __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v)); sink += v; });
	} else {
		printf("relish-ubench: %-34s trapped (SIGILL)\n", "mrs cntvct_el0");
	}
	if (sigsetjmp(trap, 1) == 0) {
		uint64_t v;
		__asm__ volatile("mrs %0, cntpct_el0" : "=r"(v));
		BENCH("mrs cntpct_el0", n, { __asm__ volatile("mrs %0, cntpct_el0" : "=r"(v)); sink += v; });
	} else {
		printf("relish-ubench: %-34s trapped (SIGILL)\n", "mrs cntpct_el0");
	}
	sigaction(SIGILL, &old, NULL);
	printf("relish-ubench: done\n");
	return 0;
}
