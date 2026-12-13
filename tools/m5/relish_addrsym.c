// relish-addrsym: names for addresses in the phone's dyld shared cache (libsystem, libobjc, Foundation, ...) that the
// Mac cannot symbolize from a kern.sweet_profile report. The shared cache sits at the same address in every process of
// one boot, so dladdr here answers for the profiled process too (run it in the same boot). The nearest exported symbol.
//   relish-addrsym 0xADDR...      ->  0xADDR  symbol + offset  (image)
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
	for (int i = 1; i < argc; i++) {
		uintptr_t a = (uintptr_t)strtoull(argv[i], NULL, 16);
		Dl_info info;
		if (dladdr((const void *)a, &info) && info.dli_fname) {
			const char *image = strrchr(info.dli_fname, '/');
			printf("0x%lx  %s + %lu  (%s)\n", (unsigned long)a, info.dli_sname ? info.dli_sname : "?",
			       (unsigned long)(a - (uintptr_t)(info.dli_saddr ? info.dli_saddr : info.dli_fbase)), image ? image + 1 : info.dli_fname);
		} else {
			printf("0x%lx  ?\n", (unsigned long)a);
		}
	}
	return 0;
}
