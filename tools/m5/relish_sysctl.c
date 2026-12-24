/*
 * relish-sysctl: read (or set) a sysctl of any size. The iOS root's sysctl(8) reads strings into a fixed buffer and
 * answers "Cannot allocate memory" for anything larger, e.g. kern.sweet_profile's report (up to 128 KB).
 *   relish-sysctl NAME            prints the value (strings as text, anything else as hex)
 *   relish-sysctl NAME VALUE      sets a string value (e.g. kern.sweet_profile "backboardd 10")
 * Build (macOS host, for the phone's iOS 27): see README (tools/m5/relish_sysctl.c). MIT, Project Relish.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

int main(int argc, char **argv)
{
	if (argc < 2 || argc > 3) {
		fprintf(stderr, "usage: relish-sysctl NAME [VALUE]\n");
		return 2;
	}
	if (argc == 3) {
		if (sysctlbyname(argv[1], NULL, NULL, argv[2], strlen(argv[2]) + 1) != 0) {
			perror(argv[1]);
			return 1;
		}
		return 0;
	}
	for (int tries = 0; tries < 8; tries++) {
		size_t len = 0;
		if (sysctlbyname(argv[1], NULL, &len, NULL, 0) != 0) {
			perror(argv[1]);
			return 1;
		}
		len += len / 4 + 4096;          /* room for a value that grows between the two calls */
		char *buf = malloc(len + 1);
		if (!buf) {
			perror("malloc");
			return 1;
		}
		if (sysctlbyname(argv[1], buf, &len, NULL, 0) == 0) {
			buf[len] = 0;
			size_t text = strnlen(buf, len);
			if (text + 1 >= len) {          /* a string (NUL at the end) */
				fwrite(buf, 1, text, stdout);
				if (text && buf[text - 1] != '\n')
					putchar('\n');
			} else {
				for (size_t i = 0; i < len; i++)
					printf("%02x%s", (unsigned char)buf[i], (i % 32 == 31) ? "\n" : "");
				putchar('\n');
			}
			free(buf);
			return 0;
		}
		free(buf);
	}
	perror(argv[1]);
	return 1;
}
