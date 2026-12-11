/*
 * Darwin stand-in for libdrm's xf86drm.h: what freedreno's common drm code and gallium driver name. There is no DRM on
 * Darwin; every call fails with ENODEV and the darwin backend never takes those paths (no GEM names, no dma-bufs, no
 * syncobjs). The structs and ioctl numbers come from Mesa's own copy of the uapi header (it builds on BSD-like systems).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#ifndef RELISH_XF86DRM_COMPAT_H
#define RELISH_XF86DRM_COMPAT_H
#include <errno.h>
#include <stdint.h>

#include "drm-uapi/drm.h"

#define DRM_NODE_PRIMARY 0
#define DRM_NODE_CONTROL 1
#define DRM_NODE_RENDER 2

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
static inline int drmCommandWriteRead(int fd, unsigned long index, void *data, unsigned long size) { (void)fd; (void)index; (void)data; (void)size; return -ENODEV; }
static inline int drmCommandWrite(int fd, unsigned long index, void *data, unsigned long size) { (void)fd; (void)index; (void)data; (void)size; return -ENODEV; }
static inline int drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle) { (void)fd; (void)prime_fd; (void)handle; return -ENODEV; }
static inline int drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *prime_fd) { (void)fd; (void)handle; (void)flags; (void)prime_fd; return -ENODEV; }
static inline int drmGetCap(int fd, uint64_t capability, uint64_t *value) { (void)fd; (void)capability; (void)value; return -ENODEV; }
static inline int drmOpenWithType(const char *name, const char *busid, int type) { (void)name; (void)busid; (void)type; return -1; }
static inline drmVersionPtr drmGetVersion(int fd) { (void)fd; return 0; }
static inline void drmFreeVersion(drmVersionPtr v) { (void)v; }
static inline int drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle) { (void)fd; (void)flags; (void)handle; return -ENODEV; }
static inline int drmSyncobjDestroy(int fd, uint32_t handle) { (void)fd; (void)handle; return -ENODEV; }
static inline int drmSyncobjImportSyncFile(int fd, uint32_t handle, int sync_file_fd) { (void)fd; (void)handle; (void)sync_file_fd; return -ENODEV; }
static inline int drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd) { (void)fd; (void)handle; (void)sync_file_fd; return -ENODEV; }
static inline int drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle) { (void)fd; (void)obj_fd; (void)handle; return -ENODEV; }
static inline int drmSyncobjHandleToFD(int fd, uint32_t handle, int *obj_fd) { (void)fd; (void)handle; (void)obj_fd; return -ENODEV; }
static inline int drmSyncobjReset(int fd, const uint32_t *handles, uint32_t count) { (void)fd; (void)handles; (void)count; return -ENODEV; }
static inline int drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t count) { (void)fd; (void)handles; (void)count; return -ENODEV; }
static inline int drmSyncobjWait(int fd, uint32_t *handles, unsigned num, int64_t timeout, unsigned flags, uint32_t *first) { (void)fd; (void)handles; (void)num; (void)timeout; (void)flags; (void)first; return -ENODEV; }
static inline int drmGetMagic(int fd, unsigned int *magic) { (void)fd; (void)magic; return -ENODEV; }
static inline int drmAuthMagic(int fd, unsigned int magic) { (void)fd; (void)magic; return -ENODEV; }
static inline int drmSetMaster(int fd) { (void)fd; return -ENODEV; }
static inline int drmDropMaster(int fd) { (void)fd; return -ENODEV; }
#endif
