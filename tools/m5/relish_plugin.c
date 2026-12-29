/*
 * relish-gpu's part of the Metal plugin's executable (build-m5-plugin.sh, since 405). UniXNU's frontend (NativeBridgeMetalFrontend.mm)
 * calls librelish_nmb.dylib's nmb_* functions directly; this file has what stood in the dispatch between them (tools/nmbdispatch.py,
 * until 404): the start of a process, its crash guard, and what only relish has.
 *
 * The crash guard, for the processes a phone is unusable without: a start is counted in /var/local/relish-metal-guard-NAME (the install
 * script makes the files) and the count cleared once the process has lived 30 s. After three starts in a row that did not, the next one
 * gets no Metal device, so iOS draws on the CPU, slowly, as with the boot option No Metal, and something can still be done on the
 * screen. That start too clears the count after 30 s: the respring after it tries the driver again. macOS has no such way out:
 * WindowServer aborts without a device, so it is not guarded.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <fcntl.h>
#include <limits.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void
say(const char *line)
{
	char buf[600];
	int n = snprintf(buf, sizeof buf, "RELISH-METAL[%d %s]: %s\n", getpid(), getprogname(), line);
	if (n > (int)sizeof buf - 1)
		n = sizeof buf - 1;
	int fd = open("/var/local/relish-metal.log", O_WRONLY | O_APPEND);
	if (fd >= 0) {
		(void)!write(fd, buf, (size_t)n);
		close(fd);
	}
	(void)!write(2, buf, (size_t)n);
}

static char guard_path[PATH_MAX];

static void *
guard_clear(void *unused)
{
	(void)unused;
	sleep(30);
	int fd = open(guard_path, O_WRONLY | O_TRUNC);
	if (fd >= 0) {
		(void)!write(fd, "0\n", 2);
		close(fd);
	}
	return NULL;
}

/* true: three starts in a row died within 30 s (a missing or unwritable file: no guard) */
static bool
guard_tripped(void)
{
	static const char *const guarded[] = {"backboardd", "SpringBoard"};
	bool mine = false;
	for (size_t i = 0; i < sizeof guarded / sizeof *guarded; i++)
		mine |= !strcmp(getprogname(), guarded[i]);
	if (!mine)
		return false;
	snprintf(guard_path, sizeof guard_path, "/var/local/relish-metal-guard-%s", getprogname());
	int fd = open(guard_path, O_RDWR);
	if (fd < 0)
		return false;
	char buf[16] = {0};
	(void)!read(fd, buf, sizeof buf - 1);
	const int n = atoi(buf);
	const int len = snprintf(buf, sizeof buf, "%d\n", n < 3 ? n + 1 : n);
	(void)!ftruncate(fd, 0);
	(void)!pwrite(fd, buf, (size_t)len, 0);
	close(fd);
	pthread_t t;
	if (!pthread_create(&t, NULL, guard_clear, NULL))
		pthread_detach(t);
	return n >= 3;
}

/* once a process, before its device is made; false: it gets none */
bool relish_plugin_start(void);
bool
relish_plugin_start(void)
{
	if (guard_tripped()) {
		say("crash guard: 3 starts in a row died within 30 s: no Metal device this time (drawn on the CPU); the next start tries the driver again");
		return false;
	}
	say("native driver (relish-metal)");
	return true;
}

/* entry points UniXNU's header does not declare: the frontend asks for them by name (iOS's OpenGL ES on Metal) */
extern bool nmb_gl_state(void *encoder, const uint32_t *values, float alpha_ref);
extern bool nmb_gl_resolve(void *encoder, uint32_t index, void *texture, uint32_t slice, uint32_t level, bool invert);
void *relish_nmb_symbol(const char *name);
void *
relish_nmb_symbol(const char *name)
{
	return !strcmp(name, "nmb_gl_state") ? (void *)nmb_gl_state : !strcmp(name, "nmb_gl_resolve") ? (void *)nmb_gl_resolve : NULL;
}

/* -[MTLComputeCommandEncoder setImageblockWidth:height:], which UniXNU's encoder does not have (an app's call was dropped): it goes
 * through setThreadgroupMemoryLength:atIndex:, in order with the encoder's other commands, under an index no threadgroup buffer can
 * have (nmb_compute_set_threadgroup_memory in metal/src/nmb.rs) */
static void
set_imageblock_size(id self, SEL cmd, unsigned long w, unsigned long h)
{
	(void)cmd;
	if (w > 0xffff)
		w = 0xffff;
	if (h > 0xffff)
		h = 0xffff;
	((void (*)(id, SEL, unsigned long, unsigned long))objc_msgSend)(self, sel_registerName("setThreadgroupMemoryLength:atIndex:"),
	                                                                w | h << 16, 0xffffff1bul);
}

__attribute__((constructor)) static void
add_encoder_methods(void)
{
	Class encoder = objc_getClass("NBComputeEncoder");
	if (encoder)
		class_addMethod(encoder, sel_registerName("setImageblockWidth:height:"), (IMP)set_imageblock_size, "v@:QQ");
}
