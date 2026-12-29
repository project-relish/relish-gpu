/*
 * freedreno drm backend for Darwin: buffer objects. The kernel allocates (BoAlloc), we place the BO in our own GPU
 * address space (BoMap at an address from util_vma) and map it write-combined for the CPU (BoCpuMap + IOConnectMapMemory64).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>

#include <mach/mach.h>

#include "darwin_priv.h"
#include "compiler/air/relish_flags.h"

#include <stdio.h>
#include "util/os_time.h"
#include "util/u_atomic.h"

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

/* 398: what this process holds of the system's memory (um_bo_new), the BO cache's idle buffers included: noted each time it
 * passes another 128 MB, up or down (`ps` does not count these pages) */
extern int64_t fd_bo_cached_bytes;   /* patch 0049 */
static int64_t um_live_bytes;
static uint32_t um_live_count;

static void
note_um(struct fd_device *dev)
{
   static int64_t last_step;
   const int64_t bytes = p_atomic_read(&um_live_bytes), step = bytes >> 27, last = p_atomic_read(&last_step);
   /* down: only by two steps, so a size around a step does not fill the log */
   if (!relish_note_c || (step <= last && step + 1 >= last) || p_atomic_cmpxchg(&last_step, last, step) != last)
      return;
   char line[160];
   snprintf(line, sizeof(line), "darwin: %lld MB of system memory in %u buffers, %lld MB of it idle in the cache; %u freed ones wait for the GPU",
            (long long)(bytes >> 20), p_atomic_read(&um_live_count), (long long)(p_atomic_read(&fd_bo_cached_bytes) >> 20), to_darwin_device(dev)->nr_zombies);
   relish_note_c(line);
}

/* The CPU view goes through IOKit, not mmap: undo it here so fd_bo_fini_common finds no map to munmap. */
static void
darwin_bo_unmap(struct fd_bo *bo)
{
   struct darwin_bo *db = to_darwin_bo(bo);
   struct darwin_device *d = to_darwin_device(bo->dev);
   if (db->um_bytes) {
      /* the kernel holds the pages until BoFree (darwin_free_later), whatever the GPU still does with them */
      vm_deallocate(mach_task_self(), db->um_address, db->um_bytes);
      p_atomic_add(&um_live_bytes, -(int64_t)db->um_bytes);
      p_atomic_dec(&um_live_count);
      db->um_bytes = 0;
      bo->map = NULL;
      return;
   }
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

/*
 * 396, unified memory: a buffer from the system's own memory instead of the kernel's GPU pool (3 GB carved out of the RAM,
 * full at 1125x2436 and larger on iOS, and in pieces: 13 MB the longest run with 314 MB free at 1320x2868). A memory object
 * of ours, made write-combined while it has no pages, mapped once here and handed to the kernel as an import (BoImport
 * wires the pages, zeroed, and BoMap maps them one by one: they need not be contiguous). No cacheable view of the pages is left,
 * so it behaves like pool memory for the CPU and the GPU. The object's mode is set in a second call (MAP_MEM_ONLY): only that marks
 * the pages to get their normal mode back when they are freed (vm_object_change_wimg_mode). Needs relish73 (the caches
 * flushed when several pages change mode at once). NULL: not possible, nothing logged but the first time.
 */
static struct fd_bo *
um_bo_new(struct fd_device *dev, uint32_t size)
{
   struct darwin_device *d = to_darwin_device(dev);
   if (!(d->params.flags & NativeAdrenoParamsHostImport))
      return NULL;
   const vm_size_t bytes = ((vm_size_t)size + vm_page_size - 1) & ~((vm_size_t)vm_page_size - 1);
   memory_object_size_t asked = bytes;
   mach_port_t entry = MACH_PORT_NULL, none = MACH_PORT_NULL;
   vm_address_t address = 0;
   const char *what = "memory object";
   kern_return_t kr = mach_make_memory_entry_64(mach_task_self(), &asked, 0,
                                                MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE, &entry, MACH_PORT_NULL);
   if (kr == KERN_SUCCESS && asked < bytes)
      kr = KERN_NO_SPACE;
   if (kr == KERN_SUCCESS) {
      vm_prot_t mode = MAP_MEM_ONLY | VM_PROT_READ | VM_PROT_WRITE;
      SET_MAP_MEM(MAP_MEM_WCOMB, mode);
      asked = bytes;
      what = "write-combined mode";
      kr = mach_make_memory_entry_64(mach_task_self(), &asked, 0, mode, &none, entry);
   }
   if (kr == KERN_SUCCESS) {
      what = "mapping";
      kr = vm_map(mach_task_self(), &address, bytes, 0, VM_FLAGS_ANYWHERE, entry, 0, FALSE, VM_PROT_READ | VM_PROT_WRITE,
                  VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_NONE);
   }
   if (entry != MACH_PORT_NULL)
      mach_port_deallocate(mach_task_self(), entry);
   struct fd_bo *bo = NULL;
   if (kr == KERN_SUCCESS) {
      what = "import";
      bo = darwin_bo_from_user_memory(dev, (void *)(uintptr_t)address, size);
      if (!bo)
         vm_deallocate(mach_task_self(), address, bytes);
   }
   static bool told[2];
   if (!told[bo != NULL] && relish_note_c) {
      told[bo != NULL] = true;
      char line[160];
      if (bo)
         snprintf(line, sizeof(line), "darwin: buffers from system memory%s", d->um ? "" : " (the GPU pool is full)");
      else
         snprintf(line, sizeof(line), "darwin: no buffer of %u KB from system memory: %s (0x%x)", size >> 10, what, kr);
      relish_note_c(line);
   }
   if (!bo)
      return NULL;
   struct darwin_bo *db = to_darwin_bo(bo);
   db->user_memory = false;
   db->um_address = address;
   db->um_bytes = (uint32_t)bytes;
   p_atomic_add(&um_live_bytes, (int64_t)bytes);
   p_atomic_inc(&um_live_count);
   note_um(dev);
   return bo;
}

#if RELISH_SPARE
/*
 * 417: freedreno checks none of its small buffers (a shader's code, texture and binding state): refused for good, every one of them ended the
 * process. A few are kept back. When the kernel refuses a small buffer, one of these is given, at once, and what was being recorded
 * ends as it should; until they could all be made again, darwin_memory_ready is false and relish starts nothing new (an encoder's
 * command buffer fails with an error, a pipeline is not made).
 */
static const uint32_t spare_sizes[] = {16384, 16384, 16384, 16384, 16384, 16384, 16384, 16384, 65536, 65536, 131072};
static struct { uint64_t handle, iova; } spare[ARRAY_SIZE(spare_sizes)];
static simple_mtx_t spare_lock = SIMPLE_MTX_INITIALIZER;
static bool spare_whole;
static struct fd_device *spare_dev;

static struct fd_bo *
spare_take(struct fd_device *dev, uint32_t size)
{
   struct fd_bo *bo = NULL;
   simple_mtx_lock(&spare_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(spare_sizes) && !bo && spare_dev == dev; i++) {
      if (!spare[i].handle || spare_sizes[i] < size)
         continue;
      struct darwin_bo *db = calloc(1, sizeof(*db));
      if (!db)
         break;
      bo = &db->base;
      db->kernel_handle = spare[i].handle;
      bo->size = spare_sizes[i];
      bo->handle = (uint32_t)spare[i].handle;
      bo->iova = spare[i].iova;
      bo->funcs = &funcs;
      fd_bo_init_common(bo, dev);
      spare[i].handle = 0;
      p_atomic_set(&spare_whole, false);
   }
   simple_mtx_unlock(&spare_lock);
   return bo;
}

/* a wait that ended without memory is not begun again for two seconds: a process that makes 64 textures would stand for a minute */
static uint64_t waited_in_vain;
static unsigned
wait_rounds(void)
{
   const uint64_t vain = p_atomic_read(&waited_in_vain);
   return vain && os_time_get_nano() - vain < 2000000000ull ? 0 : 50;
}

static bool spare_fill(struct fd_device *dev);

/* whether new work may begin: the buffers kept back are all there, or could be made now, or within a second */
bool
darwin_memory_ready(void)
{
   struct fd_device *dev = p_atomic_read(&spare_dev);
   if (!dev || p_atomic_read(&spare_whole) || spare_fill(dev))
      return true;
   const unsigned rounds = wait_rounds();
   for (unsigned i = 0; i < rounds; i++) {
      usleep(20000);
      if (spare_fill(dev))
         return true;
   }
   if (rounds)
      p_atomic_set(&waited_in_vain, os_time_get_nano());
   note_refused("new GPU work", 0, 0xe00002bd);
   return false;
}

static bool
spare_fill(struct fd_device *dev)
{
   bool whole = true;
   darwin_reap(dev, false);
   simple_mtx_lock(&spare_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(spare_sizes) && whole; i++) {
      if (spare[i].handle)
         continue;
      const uint64_t iova = alloc_iova(dev, spare_sizes[i]);
      struct NativeAdrenoAbiBoAlloc alloc = {.bytes = spare_sizes[i], .align_log2 = 12, .contiguous = 0};
      struct NativeAdrenoAbiBoAllocReply reply = {0};
      if (!iova || darwin_call(dev, NativeAdrenoMethodBoAlloc, &alloc, sizeof(alloc), &reply, sizeof(reply)) != KERN_SUCCESS) {
         if (iova)
            darwin_free_iova(dev, iova, spare_sizes[i]);
         whole = false;
         break;
      }
      struct NativeAdrenoAbiBoMap map = {.handle = reply.handle, .iova = iova, .permissions = 3u, .writeback = 0, .shareability = 2};
      struct NativeAdrenoAbiBoMapReply mapped = {0};
      if (darwin_call(dev, NativeAdrenoMethodBoMap, &map, sizeof(map), &mapped, sizeof(mapped)) != KERN_SUCCESS) {
         struct NativeAdrenoAbiBoFree undo = {.handle = reply.handle};
         darwin_call(dev, NativeAdrenoMethodBoFree, &undo, sizeof(undo), NULL, 0);
         darwin_free_iova(dev, iova, spare_sizes[i]);
         whole = false;
         break;
      }
      spare[i].handle = reply.handle;
      spare[i].iova = iova;
   }
   p_atomic_set(&spare_whole, whole);
   simple_mtx_unlock(&spare_lock);
   return whole;
}
#else
bool
darwin_memory_ready(void)
{
   return true;
}
#endif

struct fd_bo *
darwin_bo_new(struct fd_device *dev, uint32_t size, uint32_t flags)
{
#if RELISH_SPARE
   p_atomic_set(&spare_dev, dev);
#endif
   size = align(size, 4096);
   if (to_darwin_device(dev)->um) {
      struct fd_bo *um = um_bo_new(dev, size);
      if (um)
         return um;
   }
   darwin_reap(dev, false);
   uint64_t iova = alloc_iova(dev, size);
   if (!iova) {
      darwin_reap(dev, true);
      iova = alloc_iova(dev, size);
   }
   if (!iova) {
      /* 431: the idle buffers in the cache hold addresses too */
      fd_bo_cache_cleanup(&dev->bo_cache, 0);
      darwin_reap(dev, true);
      iova = alloc_iova(dev, size);
   }
   if (!iova) {
      note_refused("GPU address range for a buffer", size, 0);
#if RELISH_SPARE
      return spare_take(dev, size);
#else
      return NULL;
#endif
   }

   struct NativeAdrenoAbiBoAlloc alloc = {.bytes = size, .align_log2 = 12, .contiguous = 0};
   struct NativeAdrenoAbiBoAllocReply reply = {0};
   kern_return_t kr = darwin_call(dev, NativeAdrenoMethodBoAlloc, &alloc, sizeof(alloc), &reply, sizeof(reply));
   if (kr != KERN_SUCCESS) {
      /* the pool or the slots may be held by deferred frees: wait for them and try once more */
      darwin_reap(dev, true);
      kr = darwin_call(dev, NativeAdrenoMethodBoAlloc, &alloc, sizeof(alloc), &reply, sizeof(reply));
   }
   if (kr != KERN_SUCCESS && !to_darwin_device(dev)->um) {
      struct fd_bo *um = um_bo_new(dev, size);
      if (um) {
         darwin_free_iova(dev, iova, size);
         return um;
      }
   }
#if RELISH_SPARE
   if (kr != KERN_SUCCESS) {
      struct fd_bo *bo = spare_take(dev, size);
      if (bo) {
         note_refused("BoAlloc (one kept back was used)", size, kr);
         darwin_free_iova(dev, iova, size);
         return bo;
      }
   }
#endif
   /* 395: freedreno does not check its small state buffers and crashes on a refused one (backboardd in
    * fd6_build_bindless_state, FitnessWidget, 2026-12-27, the pool empty for a moment in a respring). Up to a second for
    * others to give memory back; textures, which relish refuses cleanly, are larger and do not wait. */
#if RELISH_SPARE
   const unsigned rounds = wait_rounds();
#else
   const unsigned rounds = 50;
#endif
   for (unsigned i = 0; i < rounds && kr == 0xe00002bd && size <= (1u << 20); i++) {
      usleep(20000);
      darwin_reap(dev, true);
      kr = darwin_call(dev, NativeAdrenoMethodBoAlloc, &alloc, sizeof(alloc), &reply, sizeof(reply));
   }
#if RELISH_SPARE
   if (rounds && kr == 0xe00002bd && size <= (1u << 20))
      p_atomic_set(&waited_in_vain, os_time_get_nano());
#endif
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
