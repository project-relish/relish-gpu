/*
 * freedreno drm backend for Darwin: buffer objects. The kernel allocates (BoAlloc), we place the BO in our own GPU
 * address space (BoMap at an address from util_vma) and map it write-combined for the CPU (BoCpuMap + IOConnectMapMemory64).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <stdlib.h>

#include <mach/mach.h>

#include "darwin_priv.h"

#include <stdio.h>
#include "util/os_time.h"

extern void relish_note_c(const char *line) __attribute__((weak));

static uint64_t
alloc_iova(struct fd_device *dev, uint32_t size)
{
   struct darwin_device *d = to_darwin_device(dev);
   simple_mtx_lock(&d->address_space_lock);
   uint64_t iova = util_vma_heap_alloc(&d->address_space, size, 4096);
   simple_mtx_unlock(&d->address_space_lock);
   return iova;
}

void
darwin_free_iova(struct fd_device *dev, uint64_t iova, uint32_t size)
{
   struct darwin_device *d = to_darwin_device(dev);
   simple_mtx_lock(&d->address_space_lock);
   util_vma_heap_free(&d->address_space, iova, size);
   simple_mtx_unlock(&d->address_space_lock);
}

static int
darwin_bo_offset(struct fd_bo *bo, uint64_t *offset)
{
   return -ENOSYS;           /* no mmap offsets: darwin_bo_map maps through IOKit */
}

static void *
darwin_bo_map(struct fd_bo *bo)
{
   struct darwin_bo *db = to_darwin_bo(bo);
   struct darwin_device *d = to_darwin_device(bo->dev);
   struct NativeAdrenoAbiBoCpuMap req = {.handle = db->kernel_handle};
   struct NativeAdrenoAbiBoCpuMapReply reply = {0};
   kern_return_t kr = darwin_call(bo->dev, NativeAdrenoMethodBoCpuMap, &req, sizeof(req), &reply, sizeof(reply));
   if (kr != KERN_SUCCESS) {
      ERROR_MSG("BoCpuMap failed: 0x%x", kr);
      return MAP_FAILED;
   }
   mach_vm_address_t address = 0;
   mach_vm_size_t length = 0;
   /* the cache mode comes from these options: write-combine (Normal non-cacheable), as the GPU maps BOs non-cacheable */
   kr = IOConnectMapMemory64(d->conn, reply.token, mach_task_self(), &address, &length,
                             kIOMapAnywhere | kIOMapWriteCombineCache);
   if (kr != KERN_SUCCESS || !address || length < bo->size) {
      struct NativeAdrenoAbiBoCpuUnmap undo = {.handle = db->kernel_handle, .token = reply.token};
      darwin_call(bo->dev, NativeAdrenoMethodBoCpuUnmap, &undo, sizeof(undo), NULL, 0);
      ERROR_MSG("IOConnectMapMemory64 failed: 0x%x", kr);
      return MAP_FAILED;
   }
   db->map_token = reply.token;
   return (void *)(uintptr_t)address;
}

/* The CPU view goes through IOKit, not mmap: undo it here so fd_bo_fini_common finds no map to munmap. */
static void
darwin_bo_unmap(struct fd_bo *bo)
{
   struct darwin_bo *db = to_darwin_bo(bo);
   struct darwin_device *d = to_darwin_device(bo->dev);
   if (db->user_memory) {
      bo->map = NULL;        /* the caller's mapping, not ours */
      return;
   }
   if (!bo->map)
      return;
   IOConnectUnmapMemory64(d->conn, db->map_token, mach_task_self(), (mach_vm_address_t)(uintptr_t)bo->map);
   struct NativeAdrenoAbiBoCpuUnmap req = {.handle = db->kernel_handle, .token = db->map_token};
   darwin_call(bo->dev, NativeAdrenoMethodBoCpuUnmap, &req, sizeof(req), NULL, 0);
   bo->map = NULL;
   db->map_token = 0;
}

static int
darwin_bo_cpu_prep(struct fd_bo *bo, struct fd_pipe *pipe, uint32_t op)
{
   /* The common code has already waited on the BO's own fences; what is left is GPU work this process does not track
    * per BO (only shared BOs reach here busy): wait for everything this client submitted. */
   struct darwin_device *d = to_darwin_device(bo->dev);
   simple_mtx_lock(&d->submit_lock);
   uint32_t last = d->inflight_count ? d->inflight[d->inflight_count - 1] : 0;
   simple_mtx_unlock(&d->submit_lock);
   if (!last)
      return 0;
   darwin_wait_why((op & FD_BO_PREP_WRITE) ? "CPU access (write) to a shared BO: waits for all this client's GPU work"
                                           : "CPU access (read) to a shared BO: waits for all this client's GPU work");
   return darwin_wait_kfence(bo->dev, last, (op & FD_BO_PREP_NOSYNC) ? 0 : UINT64_MAX) ? -EBUSY : 0;
}

static int
darwin_bo_madvise(struct fd_bo *bo, int willneed)
{
   return 1;                 /* the kernel never purges: always retained */
}

static uint64_t
darwin_bo_iova(struct fd_bo *bo)
{
   return bo->iova;          /* placed at creation (darwin_bo_new) */
}

static void
darwin_bo_set_name(struct fd_bo *bo, const char *fmt, va_list ap)
{
   struct darwin_bo *db = to_darwin_bo(bo);
   struct NativeAdrenoAbiMetadata req = {.handle = db->kernel_handle};
   int n = vsnprintf(req.text, sizeof(req.text), fmt, ap);
   if (n <= 0)
      return;
   req.bytes = MIN2((uint32_t)n, (uint32_t)sizeof(req.text));
   darwin_call(bo->dev, NativeAdrenoMethodSetMetadata, &req, sizeof(req), NULL, 0);
}

static void
darwin_bo_destroy(struct fd_bo *bo)
{
   darwin_bo_unmap(bo);
   fd_bo_fini_common(bo);    /* calls darwin_bo_close_handle, then frees bo */
}

static const struct fd_bo_funcs funcs = {
   .offset = darwin_bo_offset,
   .map = darwin_bo_map,
   .cpu_prep = darwin_bo_cpu_prep,
   .madvise = darwin_bo_madvise,
   .iova = darwin_bo_iova,
   .set_name = darwin_bo_set_name,
   .destroy = darwin_bo_destroy,
};

/* called by fd_bo_fini_common under table_lock: the kernel object and our GPU address go, once no submitted GPU work
 * can still use them (darwin_free_later) */
void
darwin_bo_close_handle(struct fd_bo *bo)
{
   struct darwin_bo *db = to_darwin_bo(bo);
   darwin_free_later(bo->dev, db->kernel_handle, bo->iova, bo->size);
}

/* A refused allocation goes to relish-metal's log too (ERROR_MSG reaches only stderr, which a system process has
 * nowhere): WindowServer died on one with nothing logged (2026-12-13). At most one line a second. */
static void
note_refused(const char *what, uint32_t size, unsigned kr)
{
   static uint64_t last_ns;
   uint64_t now = os_time_get_nano();
   if (!relish_note_c || now - last_ns < 1000000000ull)
      return;
   last_ns = now;
   char line[200];
   snprintf(line, sizeof(line), "darwin: %s of %u KB refused (0x%x)%s", what, size >> 10, kr,
            kr == 0xe00002bd ? ": the kernel's GPU pool policy (cap, or the compositor's reserve)" : "");
   relish_note_c(line);
}

struct fd_bo *
darwin_bo_new(struct fd_device *dev, uint32_t size, uint32_t flags)
{
   size = align(size, 4096);
   darwin_reap(dev, false);
   uint64_t iova = alloc_iova(dev, size);
   if (!iova) {
      darwin_reap(dev, true);
      iova = alloc_iova(dev, size);
   }
   if (!iova) {
      note_refused("GPU address range for a buffer", size, 0);
      return NULL;
   }

   struct NativeAdrenoAbiBoAlloc alloc = {.bytes = size, .align_log2 = 12, .contiguous = 0};
   struct NativeAdrenoAbiBoAllocReply reply = {0};
   kern_return_t kr = darwin_call(dev, NativeAdrenoMethodBoAlloc, &alloc, sizeof(alloc), &reply, sizeof(reply));
   if (kr != KERN_SUCCESS) {
      /* the pool or the slots may be held by deferred frees: wait for them and try once more */
      darwin_reap(dev, true);
      kr = darwin_call(dev, NativeAdrenoMethodBoAlloc, &alloc, sizeof(alloc), &reply, sizeof(reply));
   }
   if (kr != KERN_SUCCESS) {
      ERROR_MSG("BoAlloc(%u) failed: 0x%x", size, kr);
      note_refused("BoAlloc", size, kr);
      darwin_free_iova(dev, iova, size);
      return NULL;
   }
   struct NativeAdrenoAbiBoMap map = {
      .handle = reply.handle,
      .iova = iova,
      /* relish-gpu 344: every BO GPU-writable (FD_BO_GPUREADONLY was the GPU mapping read-only: freedreno asks it for
       * texture-state and command BOs), so the BO cache can hand any idle BO of the size to any ask (patch 0036): the
       * read-only ones were the cache's remaining misses, 330-960 kernel BoAllocs per 10 s in backboardd (pull343.txt) */
      .permissions = 3u,
      .writeback = 0,
      .shareability = 2,
   };
   struct NativeAdrenoAbiBoMapReply mapped = {0};
   kr = darwin_call(dev, NativeAdrenoMethodBoMap, &map, sizeof(map), &mapped, sizeof(mapped));
   if (kr != KERN_SUCCESS) {
      ERROR_MSG("BoMap(%u at 0x%llx) failed: 0x%x", size, (unsigned long long)iova, kr);
      note_refused("BoMap", size, kr);
      struct NativeAdrenoAbiBoFree undo = {.handle = reply.handle};
      darwin_call(dev, NativeAdrenoMethodBoFree, &undo, sizeof(undo), NULL, 0);
      darwin_free_iova(dev, iova, size);
      return NULL;
   }

   struct darwin_bo *db = calloc(1, sizeof(*db));
   if (!db) {
      struct NativeAdrenoAbiBoFree undo = {.handle = reply.handle};
      darwin_call(dev, NativeAdrenoMethodBoFree, &undo, sizeof(undo), NULL, 0);
      darwin_free_iova(dev, iova, size);
      return NULL;
   }
   struct fd_bo *bo = &db->base;
   db->kernel_handle = reply.handle;
   bo->size = size;
   bo->handle = (uint32_t)reply.handle;   /* the kernel's handles are small slot numbers */
   bo->iova = iova;
   bo->funcs = &funcs;
   fd_bo_init_common(bo, dev);
   return bo;
}

/*
 * The caller's own pages as a BO (fd_bo_new_user_memory: an IOSurface's memory, a no-copy MTLBuffer): BoImport pins
 * them, BoMap places them at an address of ours. They keep the caller's CPU mapping and its cache mode while the GPU
 * maps them non-cacheable, so whoever writes them on the CPU cleans its caches before GPU work, and invalidates them
 * after GPU writes, before reading (NativeAdrenoABI.h, BoImport).
 */
struct fd_bo *
darwin_bo_from_user_memory(struct fd_device *dev, void *ptr, uint32_t size)
{
   struct darwin_device *d = to_darwin_device(dev);
   if (!(d->params.flags & NativeAdrenoParamsHostImport)) {
      ERROR_MSG("BoImport: the kernel does not offer it (params flags 0x%x)", d->params.flags);
      return NULL;
   }
   if (!ptr || ((uintptr_t)ptr & 4095) || !size || (size & 4095)) {
      ERROR_MSG("BoImport: %p, %u bytes: not 4K aligned", ptr, size);
      return NULL;
   }
   darwin_reap(dev, false);
   uint64_t iova = alloc_iova(dev, size);
   if (!iova) {
      darwin_reap(dev, true);
      iova = alloc_iova(dev, size);
   }
   if (!iova)
      return NULL;

   struct NativeAdrenoAbiBoImport import = {.address = (uint64_t)(uintptr_t)ptr, .bytes = size};
   struct NativeAdrenoAbiBoAllocReply reply = {0};
   kern_return_t kr = darwin_call(dev, NativeAdrenoMethodBoImport, &import, sizeof(import), &reply, sizeof(reply));
   if (kr != KERN_SUCCESS) {
      darwin_reap(dev, true);
      kr = darwin_call(dev, NativeAdrenoMethodBoImport, &import, sizeof(import), &reply, sizeof(reply));
   }
   if (kr != KERN_SUCCESS) {
      ERROR_MSG("BoImport(%p, %u) failed: 0x%x", ptr, size, kr);
      darwin_free_iova(dev, iova, size);
      return NULL;
   }
   struct NativeAdrenoAbiBoMap map = {
      .handle = reply.handle,
      .iova = iova,
      .permissions = 3,
      .writeback = 0,
      .shareability = 2,
   };
   struct NativeAdrenoAbiBoMapReply mapped = {0};
   kr = darwin_call(dev, NativeAdrenoMethodBoMap, &map, sizeof(map), &mapped, sizeof(mapped));
   struct darwin_bo *db = kr == KERN_SUCCESS ? calloc(1, sizeof(*db)) : NULL;
   if (!db) {
      ERROR_MSG("BoMap of an import (%u at 0x%llx) failed: 0x%x", size, (unsigned long long)iova, kr);
      struct NativeAdrenoAbiBoFree undo = {.handle = reply.handle};
      darwin_call(dev, NativeAdrenoMethodBoFree, &undo, sizeof(undo), NULL, 0);
      darwin_free_iova(dev, iova, size);
      return NULL;
   }
   struct fd_bo *bo = &db->base;
   db->kernel_handle = reply.handle;
   db->user_memory = true;
   bo->size = size;
   bo->handle = (uint32_t)reply.handle;
   bo->iova = iova;
   bo->funcs = &funcs;
   fd_bo_init_common(bo, dev);
   bo->map = ptr;
   return bo;
}

struct fd_bo *
darwin_bo_from_handle(struct fd_device *dev, uint32_t size, uint32_t handle)
{
   return NULL;              /* no flink names or dma-bufs on Darwin; IOSurfaces come through BoImport later (M5) */
}
