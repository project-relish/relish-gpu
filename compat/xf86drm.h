/*
 * Darwin stand-in for libdrm's xf86drm.h: just what freedreno's common drm code names. There is no DRM on Darwin;
 * every call fails with ENODEV, and the darwin backend never takes those paths (no GEM names, no dma-bufs).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#ifndef RELISH_XF86DRM_COMPAT_H
#define RELISH_XF86DRM_COMPAT_H
#include <errno.h>
#include <stdint.h>

#define DRM_CLOEXEC 02000000
#define DRM_RDWR 02
#define DRM_NODE_RENDER 2
#define DRM_CAP_SYNCOBJ 0x13
#define DRM_IOCTL_GEM_CLOSE 0x09
#define DRM_IOCTL_GEM_FLINK 0x0a
#define DRM_IOCTL_GEM_OPEN 0x0b

struct drm_gem_close { uint32_t handle; uint32_t pad; };
struct drm_gem_flink { uint32_t handle; uint32_t name; };
struct drm_gem_open { uint32_t name; uint32_t handle; uint64_t size; };

typedef struct _drmVersion {
   int version_major, version_minor, version_patchlevel;
   int name_len;
   char *name;
   int date_len;
   char *date;
   int desc_len;
   char *desc;
} drmVersion, *drmVersionPtr;

static inline int drmIoctl(int fd, unsigned long request, void *arg) { (void)fd; (void)request; (void)arg; errno = ENODEV; return -1; }
static inline int drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle) { (void)fd; (void)prime_fd; (void)handle; return -ENODEV; }
static inline int drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *prime_fd) { (void)fd; (void)handle; (void)flags; (void)prime_fd; return -ENODEV; }
static inline int drmGetCap(int fd, uint64_t capability, uint64_t *value) { (void)fd; (void)capability; (void)value; return -ENODEV; }
static inline int drmOpenWithType(const char *name, const char *busid, int type) { (void)name; (void)busid; (void)type; return -1; }
static inline drmVersionPtr drmGetVersion(int fd) { (void)fd; return 0; }
static inline void drmFreeVersion(drmVersionPtr v) { (void)v; }
#endif
