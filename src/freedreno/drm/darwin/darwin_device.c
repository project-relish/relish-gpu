/*
 * freedreno drm backend for Darwin: device (connection to the NativeAdreno user client).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mach/mach.h>

#include "util/os_time.h"
#include "util/u_debug.h"
#include "util/u_atomic.h"
#include "util/log.h"
#include "util/macros.h"

#include "darwin_priv.h"

/* 'NTNL': first word of a tunnelled call (as served by the kernel, see tu_knl_darwin.cc) */
#define DARWIN_TUNNEL_MAGIC 0x4e544e4cu

/* FD_DARWIN_STATS=1: how many kernel calls of each method, and their time, printed when the device goes away */
static uint64_t call_count[32], call_ns[32], call_max[32];
static bool stats = false;

static kern_return_t darwin_call_raw(struct fd_device *dev, uint32_t method, const void *in, size_t in_size, void *out,
                                     size_t out_size);

kern_return_t
darwin_call(struct fd_device *dev, uint32_t method, const void *in, size_t in_size, void *out, size_t out_size)
{
   if (!stats)
      return darwin_call_raw(dev, method, in, in_size, out, out_size);
   uint64_t t0 = os_time_get_nano();
   kern_return_t kr = darwin_call_raw(dev, method, in, in_size, out, out_size);
   p_atomic_inc(&call_count[method & 31]);
   const uint64_t dt = os_time_get_nano() - t0;
   p_atomic_add(&call_ns[method & 31], dt);
   for (uint64_t m = p_atomic_read(&call_max[method & 31]); dt > m;) {
      const uint64_t seen = p_atomic_cmpxchg(&call_max[method & 31], m, dt);
      if (seen == m)
         break;
      m = seen;
   }
   return kr;
}

static const char *const method_names[32] = {
   [NativeAdrenoMethodQuery] = "Query", [NativeAdrenoMethodBoAlloc] = "BoAlloc", [NativeAdrenoMethodBoMap] = "BoMap",
   [NativeAdrenoMethodBoFree] = "BoFree", [NativeAdrenoMethodSubmit] = "Submit", [NativeAdrenoMethodWaitFence] = "WaitFence",
   [NativeAdrenoMethodGetTimestamp] = "GetTimestamp", [NativeAdrenoMethodGetStatus] = "GetStatus",
   [NativeAdrenoMethodSetMetadata] = "SetMetadata", [NativeAdrenoMethodBoCpuMap] = "BoCpuMap",
   [NativeAdrenoMethodBoCpuUnmap] = "BoCpuUnmap", [NativeAdrenoMethodGetDeviceInfo] = "GetDeviceInfo",
};

/* relish 2026-12-19: the counts, wall time and longest call of each method since the last take (then zeroed), for the
 * frametimes line ("frametimes kernel calls"); on when FD_DARWIN_STATS is set or /var/local/relish-nmb-frametimes
 * exists when the device opens. Returns false when the stats are off. */
bool
darwin_stats_take(uint64_t count[32], uint64_t ns[32], uint64_t max_ns[32])
{
   if (!stats)
      return false;
   for (unsigned i = 0; i < 32; i++) {
      count[i] = p_atomic_xchg(&call_count[i], 0);
      ns[i] = p_atomic_xchg(&call_ns[i], 0);
      max_ns[i] = p_atomic_xchg(&call_max[i], 0);
   }
   return true;
}

const char *
darwin_method_name(unsigned method)
{
   return method < 32 && method_names[method] ? method_names[method] : "?";
}

static void
print_stats(void)
{
   const char *const *names = method_names;
   for (unsigned i = 0; i < 32; i++) {
      if (call_count[i])
         fprintf(stderr, "darwin stats: %-14s %8llu calls, %10.3f ms, %7.2f us each\n", names[i] ? names[i] : "?",
                   (unsigned long long)call_count[i], call_ns[i] / 1e6, call_ns[i] / 1e3 / call_count[i]);
   }
}

static kern_return_t
darwin_call_raw(struct fd_device *dev, uint32_t method, const void *in, size_t in_size, void *out, size_t out_size)
{
   struct darwin_device *d = to_darwin_device(dev);
   size_t out_bytes = out_size;
   if (!d->tunnel)
      return IOConnectCallStructMethod(d->conn, method, in, in_size, out_size ? out : NULL, out_size ? &out_bytes : NULL);
   uint8_t buffer[8 + sizeof(struct NativeAdrenoAbiSubmit)];
   if (in_size > sizeof(struct NativeAdrenoAbiSubmit))
      return kIOReturnBadArgument;
   const uint32_t header[2] = {DARWIN_TUNNEL_MAGIC, method};
   memcpy(buffer, header, sizeof(header));
   if (in_size)
      memcpy(buffer + sizeof(header), in, in_size);
   return IOConnectCallStructMethod(d->conn, d->selector, buffer, sizeof(header) + in_size, out_size ? out : NULL,
                                    out_size ? &out_bytes : NULL);
}

static bool
probe_selector(struct darwin_device *d)
{
   const uint32_t header[2] = {DARWIN_TUNNEL_MAGIC, 0xffffffffu};
   for (uint32_t s = 0; s < 256; s++) {
      if (IOConnectCallStructMethod(d->conn, s, header, sizeof(header), NULL, NULL) == KERN_SUCCESS) {
         d->selector = s;
         return true;
      }
   }
   return false;
}

/* 432: frames promised (relish109's kernel, SweetFramePromise): the render server does not wait until its frame is put together; the
 * display holds the swap until the driver says that the work is on the GPU's ring. One device: the first one opened. */
static struct fd_device *frame_dev;
uint64_t darwin_frame_promise(uint32_t surface, bool ask);
void darwin_frame_kept(uint64_t ticket);

uint64_t
darwin_frame_promise(uint32_t surface, bool ask)
{
   static bool none;                 /* a kernel without it: not asked again */
   struct fd_device *dev = p_atomic_read(&frame_dev);
   uint64_t in = surface | (ask ? 1ull << 63 : 0), ticket = 0;
   if (!dev || p_atomic_read(&none))
      return 0;
   if (darwin_call(dev, 21, &in, sizeof(in), &ticket, sizeof(ticket)) != KERN_SUCCESS) {
      p_atomic_set(&none, true);
      return 0;
   }
   return ticket;
}

void
darwin_frame_kept(uint64_t ticket)
{
   struct fd_device *dev = p_atomic_read(&frame_dev);
   if (dev && ticket)
      darwin_call(dev, 22, &ticket, sizeof(ticket), NULL, 0);
}

static void
darwin_device_destroy(struct fd_device *dev)
{
   struct darwin_device *d = to_darwin_device(dev);
   if (p_atomic_read(&frame_dev) == dev)
      p_atomic_set(&frame_dev, NULL);
   if (stats)
      print_stats();
   darwin_reap(dev, true);
   free(d->zombies);
   util_vma_heap_finish(&d->address_space);
   if (d->conn)
      IOServiceClose(d->conn);
   /* the common code frees dev */
}

static const struct fd_device_funcs funcs = {
   .bo_new = darwin_bo_new,
   .bo_from_handle = darwin_bo_from_handle,
   .bo_from_user_memory = darwin_bo_from_user_memory,
   .bo_close_handle = darwin_bo_close_handle,
   .pipe_new = darwin_pipe_new,
   .destroy = darwin_device_destroy,
};

/*
 * FD_DARWIN_SERVICE names the IOKit service, FD_DARWIN_OPEN_TYPE its open type; the defaults are Turnip's (the AGX
 * accelerator service with open type 0x4147, tunnelled: works inside sandboxed processes). NativeAdrenoGpuPublished
 * with open type 0 is the direct form for an unsandboxed process (a test tool run as root).
 */
struct fd_device *
darwin_device_new(void)
{
   stats = debug_get_bool_option("FD_DARWIN_STATS", false) || access("/var/local/relish-nmb-frametimes", F_OK) == 0;
   const char *service_name = getenv("FD_DARWIN_SERVICE");
   if (!service_name || !*service_name)
      service_name = "IOAcceleratorES";
   const char *type_text = getenv("FD_DARWIN_OPEN_TYPE");
   uint32_t open_type = type_text && *type_text ? (uint32_t)strtoul(type_text, NULL, 0) : 0x4147u;
   const bool direct = !strcmp(service_name, "NativeAdrenoGpuPublished");
   if (direct && !(type_text && *type_text))
      open_type = 0;

   io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching(service_name));
   if (!service) {
      ERROR_MSG("no IOKit service %s", service_name);
      return NULL;
   }
   struct darwin_device *d = calloc(1, sizeof(*d));
   if (!d) {
      IOObjectRelease(service);
      return NULL;
   }
   kern_return_t kr = IOServiceOpen(service, mach_task_self(), open_type, &d->conn);
   IOObjectRelease(service);
   if (kr != KERN_SUCCESS) {
      ERROR_MSG("IOServiceOpen(%s, 0x%x) failed: 0x%x", service_name, open_type, kr);
      free(d);
      return NULL;
   }
   d->tunnel = !direct;
   if (d->tunnel && !probe_selector(d)) {
      ERROR_MSG("no external-method selector is admitted for this process");
      IOServiceClose(d->conn);
      free(d);
      return NULL;
   }

   struct fd_device *dev = &d->base;
   kr = darwin_call(dev, NativeAdrenoMethodQuery, NULL, 0, &d->params, sizeof(d->params));
   /* ABI 1 (iOS 16) and 2 (UniXNU's Turnip, what macOS boots with: sweetmtl=3) share every record used here; ABI 2 adds
    * SetPriority (17) and Note (18), which this backend does not send */
   if (kr == KERN_SUCCESS && d->params.abi_version != 1 && d->params.abi_version != 2) {
      ERROR_MSG("NativeAdreno ABI %u: this backend speaks 1 and 2", d->params.abi_version);
      kr = kIOReturnUnsupported;
   }
   if (kr == KERN_SUCCESS)
      kr = darwin_call(dev, NativeAdrenoMethodGetDeviceInfo, NULL, 0, &d->info, sizeof(d->info));
   if (kr != KERN_SUCCESS || !(d->info.flags & NativeAdrenoDeviceClientIova) || !d->info.va_size) {
      ERROR_MSG("NativeAdreno query failed: 0x%x (flags 0x%x, va size 0x%llx)", kr, d->info.flags,
                (unsigned long long)d->info.va_size);
      IOServiceClose(d->conn);
      free(d);
      return NULL;
   }
   INFO_MSG("darwin: ABI %u, chip 0x%x, gmem %u at 0x%llx, va 0x%llx+0x%llx, max bo 0x%llx", d->params.abi_version, d->info.chip_id,
            d->info.gmem_bytes, (unsigned long long)d->info.gmem_base, (unsigned long long)d->info.va_start,
            (unsigned long long)d->info.va_size, (unsigned long long)d->params.max_bo_bytes);

   dev->funcs = &funcs;
   dev->fd = -1;
   /* softpin-class kernel: the client places every BO (FD_VERSION_SOFTPIN), one priority, no fence fds */
   dev->version = FD_VERSION_ROBUSTNESS;
   dev->has_cached_coherent = false;
   dev->bo_size = sizeof(struct darwin_bo);

   util_vma_heap_init(&d->address_space, d->info.va_start, d->info.va_size);
   simple_mtx_init(&d->address_space_lock, mtx_plain);
   simple_mtx_init(&d->submit_lock, mtx_plain);
   simple_mtx_init(&d->zombie_lock, mtx_plain);
   /* relish-gpu 348: freedreno's threaded submit (as virtio's backend): a flushed batch is queued to a submit thread
    * of its own ("relish-sq", user-interactive: darwin_pipe.c) instead of going to the kernel on the thread that
    * flushed it. In backboardd every render pass into a surface flushed its batch inside the replay of the next pass
    * on the encode thread, and a kernel submit waits itself when the GPU's 8 job slots are taken (up to 17 ms, 347);
    * deferring them to the commit instead (patch 0037, 345-347) left the GPU idle until the commit: GPU time per
    * command buffer 2.7-6 ms from 0.5-2.4. Waits on a fence (fd_pipe_flush, fd_fence_flush) wait for the queue to
    * catch up, so ordering is as before. /var/local/relish-nmb-sync-submit: on the flushing thread, as before. */
   /* 396: buffers from system memory (darwin_bo.c um_bo_new). /var/local/relish-nmb-pool-first: from the kernel's GPU pool
    * as before, system memory only when that is full (processes that may not read there do not see the switch) */
   d->um = access("/var/local/relish-nmb-pool-first", F_OK) != 0;
   if (access("/var/local/relish-nmb-sync-submit", F_OK) != 0)
      util_queue_init(&dev->submit_queue, "relish-sq", 8, 1, 0, NULL);
   if (!p_atomic_read(&frame_dev))
      p_atomic_set(&frame_dev, dev);
   return dev;
}

/* relish-metal's log (librelish_nmb.dylib defines it; absent in other programs) */
extern void relish_note_c(const char *line) __attribute__((weak));
/* why the calling thread waits (darwin_wait_why), for the slow-wait line */
static __thread const char *darwin_why;

void
darwin_wait_why(const char *why)
{
   darwin_why = why;
}

/* 334: the calling thread's return addresses (frame-pointer walk, at most 10), as offsets in librelish_nmb.dylib
 * ("+OFFSET", to symbolize against out/ios27/librelish_nmb.dylib) or raw addresses elsewhere ("@ADDR") */
static void
caller_frames(char *out, size_t size)
{
   Dl_info info;
   uintptr_t base = 0;
   if (dladdr((const void *)caller_frames, &info))
      base = (uintptr_t)info.dli_fbase;
   size_t len = 0;
   out[0] = 0;
   uintptr_t *fp = (uintptr_t *)__builtin_frame_address(0);
   for (int i = 0; i < 10 && fp && len + 24 < size; i++) {
      if ((uintptr_t)fp & 7)
         break;
      uintptr_t ret = fp[1] & ((1ull << 47) - 1);
      uintptr_t *next = (uintptr_t *)(fp[0] & ((1ull << 47) - 1));
      if (!ret)
         break;
      if (base && ret >= base && ret - base < (64u << 20))
         len += snprintf(out + len, size - len, " +%lx", (unsigned long)(ret - base));
      else
         len += snprintf(out + len, size - len, " @%lx", (unsigned long)ret);
      if (next <= fp || (uintptr_t)next - (uintptr_t)fp > (1u << 20))
         break;
      fp = next;
   }
}

/* 380: after a wait as long as the kernel's GPU reset for an unmapped address takes (500 ms), where this process's BOs are and which
 * it freed last, once a process: the kernel's line ("smmu CB1 ... FAR") names the address. Completion thread only (it holds
 * no lock of freedreno's while it waits). */
static struct {
   uint64_t iova;
   uint32_t size;
} freed_ring[48];
static unsigned freed_ring_n;

static void
note_bo_map(struct fd_device *dev)
{
   static unsigned told;
   if (p_atomic_inc_return(&told) > 1)
      return;
   char line[640];
   int at = snprintf(line, sizeof(line), "GPU stall: buffers");
   simple_mtx_lock(&table_lock);
   hash_table_foreach (dev->handle_table, e) {
      struct fd_bo *bo = e->data;
      at += snprintf(line + at, sizeof(line) - at, " %llx+%x", (unsigned long long)bo->iova, bo->size);
      if (at > 590) {
         relish_note_c(line);
         at = snprintf(line, sizeof(line), "GPU stall: buffers");
      }
   }
   simple_mtx_unlock(&table_lock);
   relish_note_c(line);
   at = snprintf(line, sizeof(line), "GPU stall: freed");
   for (unsigned i = 0; i < ARRAY_SIZE(freed_ring); i++) {
      if (freed_ring[i].size)
         at += snprintf(line + at, sizeof(line) - at, " %llx+%x", (unsigned long long)freed_ring[i].iova, freed_ring[i].size);
      if (at > 590) {
         relish_note_c(line);
         at = snprintf(line, sizeof(line), "GPU stall: freed");
      }
   }
   relish_note_c(line);
}

/* A wait over 100 ms (334: over 20 ms, the first 60 a process, with the thread and its callers) goes to relish-metal's
 * log: fence, why, how long, and how far the GPU had got. */
static void
note_slow_wait(struct fd_device *dev, uint32_t fence, uint64_t start, int result)
{
   uint64_t ms = (os_time_get_nano() - start) / 1000000;
   if (ms < 20 || !relish_note_c)
      return;
   char thread[32] = "?", frames[260];
   pthread_getname_np(pthread_self(), thread, sizeof(thread));
   /* the completion thread waits for the GPU by design: only its waits over 100 ms, as before */
   if (ms < 100 && !strcmp(thread, "relish-nmb-completion"))
      return;
   static unsigned told;
   if (ms < 100 && p_atomic_inc_return(&told) > 60)
      return;
   caller_frames(frames, sizeof(frames));
   struct darwin_device *d = to_darwin_device(dev);
   /* 395: without submit_lock. submit_chunk waits here for a free kernel job slot with it held, so taking it stopped the
    * submit thread for good, and with it every thread that finished GPU work (SpringBoard frozen at 1125x2436 and
    * 1179x2556, 2026-12-27: more GPU work, so all 8 slots were taken for over 20 ms). For the log only: may be a submit old. */
   unsigned n = MIN2(p_atomic_read(&d->inflight_count), 8);
   uint32_t oldest = n ? d->inflight[0] : 0, newest = n ? d->inflight[n - 1] : 0;
   char line[640];
   snprintf(line, sizeof(line), "slow: darwin fence %u wait %llu ms (%s; %s; %u in flight %u..%u) thread %s, callers%s", fence,
            (unsigned long long)ms, darwin_why ? darwin_why : "?", result == 0 ? "done" : result == -ETIME ? "timed out" : "failed",
            n, oldest, newest, thread[0] ? thread : "?", frames);
   relish_note_c(line);
   if (ms >= 450 && !strcmp(thread, "relish-nmb-completion"))
      note_bo_map(dev);
}

/* A kernel call over 100 ms goes to relish-metal's log. */
void
darwin_note_slow(const char *what, uint64_t start_ns, unsigned count)
{
   uint64_t ms = (os_time_get_nano() - start_ns) / 1000000;
   if (ms < 100 || !relish_note_c)
      return;
   char line[160];
   snprintf(line, sizeof(line), "slow: darwin %s %llu ms (%u buffers)", what, (unsigned long long)ms, count);
   relish_note_c(line);
}

/* The newest fence known to have passed only grows (one ring: fences pass in order). Lets the free path skip a
 * WaitFence call per freed BO (2026-12-13: two kernel calls per BO free on WindowServer's commit path). */
static void
darwin_note_passed(struct fd_device *dev, uint32_t fence)
{
   struct darwin_device *d = to_darwin_device(dev);
   uint32_t cur = p_atomic_read(&d->passed_fence);
   while ((int32_t)(fence - cur) > 0) {
      uint32_t prev = p_atomic_cmpxchg(&d->passed_fence, cur, fence);
      if (prev == cur)
         break;
      cur = prev;
   }
}

static bool
darwin_known_passed(struct fd_device *dev, uint32_t fence)
{
   struct darwin_device *d = to_darwin_device(dev);
   uint32_t cur = p_atomic_read(&d->passed_fence);
   return cur && (int32_t)(fence - cur) <= 0;
}

/* Waits for a kernel fence in short kernel waits (the connection is never held for long). 0 = done, -ETIME = timed out. */
static int darwin_wait_kfence_inner(struct fd_device *dev, uint32_t fence, uint64_t timeout_ns);

/* 334: this thread's time in kernel fence waits, ever (relish-metal's slow-entry notes take differences) */
static __thread uint64_t darwin_thread_wait_total;

uint64_t
darwin_thread_wait_ns(void)
{
   return darwin_thread_wait_total;
}

int
darwin_wait_kfence(struct fd_device *dev, uint32_t fence, uint64_t timeout_ns)
{
   uint64_t start = os_time_get_nano();
   int r = darwin_wait_kfence_inner(dev, fence, timeout_ns);
   darwin_thread_wait_total += os_time_get_nano() - start;
   note_slow_wait(dev, fence, start, r);
   darwin_why = NULL;
   return r;
}

/* 100 ms a kernel wait. The kernel's WaitFence holds no lock while it waits (SweetAccelerator v2Method), spins up to
 * 2 ms for a fence about to land, then sleeps until the GPU's fence interrupt. Slices of 1 ms (before 2026-12-13)
 * never got past the spin: relish's completion thread spun on a CPU for as long as the GPU worked, 20% of
 * backboardd's samples in an iOS profile (kern.sweet_profile), plus a clock read every slice. */
#define DARWIN_WAIT_SLICE_NS 100000000ull

static int
darwin_wait_kfence_inner(struct fd_device *dev, uint32_t fence, uint64_t timeout_ns)
{
   const uint64_t end = timeout_ns == UINT64_MAX ? UINT64_MAX : os_time_get_nano() + timeout_ns;
   for (;;) {
      uint64_t slice = DARWIN_WAIT_SLICE_NS;
      if (end != UINT64_MAX) {
         uint64_t now = os_time_get_nano();
         slice = end <= now ? 0 : MIN2(end - now, DARWIN_WAIT_SLICE_NS);
      }
      struct NativeAdrenoAbiWaitFence req = {.fence = fence, .timeout_ns = slice};
      kern_return_t kr = darwin_call(dev, NativeAdrenoMethodWaitFence, &req, sizeof(req), NULL, 0);
      if (kr == KERN_SUCCESS) {
         darwin_note_passed(dev, fence);
         return 0;
      }
      if (kr != kIOReturnTimeout) {
         ERROR_MSG("wait fence %u failed: 0x%x", fence, kr);
         return -EIO;
      }
      if (slice == 0)
         return -ETIME;
   }
}

/* ---- deferred frees ---- */

static void
bo_free_now(struct fd_device *dev, uint64_t handle, uint64_t iova, uint32_t size)
{
   struct NativeAdrenoAbiBoFree req = {.handle = handle};
   kern_return_t kr = darwin_call(dev, NativeAdrenoMethodBoFree, &req, sizeof(req), NULL, 0);
   if (kr != KERN_SUCCESS)
      ERROR_MSG("BoFree(%llu) failed: 0x%x", (unsigned long long)handle, kr);
   if (iova) {
      unsigned slot = (p_atomic_inc_return(&freed_ring_n) - 1) % ARRAY_SIZE(freed_ring);
      freed_ring[slot].iova = iova;
      freed_ring[slot].size = size;
      darwin_free_iova(dev, iova, size);
   }
}

/* true: the kernel fence has passed (one ring: fences pass in order) */
static bool
fence_passed(struct fd_device *dev, uint32_t fence, bool wait)
{
   if (!fence || darwin_known_passed(dev, fence))
      return true;
   if (wait) {
      darwin_wait_why("a freed BO: waits for the GPU work submitted before the free");
      return darwin_wait_kfence(dev, fence, 5000000000ull) == 0;
   }
   struct NativeAdrenoAbiWaitFence req = {.fence = fence, .timeout_ns = 0};
   if (darwin_call(dev, NativeAdrenoMethodWaitFence, &req, sizeof(req), NULL, 0) != KERN_SUCCESS)
      return false;
   darwin_note_passed(dev, fence);
   return true;
}

static void
note_deferred(struct darwin_device *d)
{
   /* relish-metal's log, every 4096th deferred free: evidence of how often a BO was freed with GPU work pending */
   if (!relish_note_c || (d->zombie_count & 4095) != 1)
      return;
   char line[200];
   snprintf(line, sizeof(line), "darwin: %llu BO frees deferred until the GPU was done with them (%llu MB in all; %u waiting now)",
            (unsigned long long)d->zombie_count, (unsigned long long)(d->zombie_bytes >> 20), d->nr_zombies);
   relish_note_c(line);
}

void
darwin_free_later(struct fd_device *dev, uint64_t handle, uint64_t iova, uint32_t size)
{
   struct darwin_device *d = to_darwin_device(dev);
   simple_mtx_lock(&d->submit_lock);
   uint32_t fence = d->last_fence;
   simple_mtx_unlock(&d->submit_lock);

   /* RELISH_DARWIN_FREE_NOW=1: the old behaviour (free at once), a diagnostic switch only */
   static int free_now = -1;
   if (free_now < 0)
      free_now = getenv("RELISH_DARWIN_FREE_NOW") != NULL;
   /* no kernel call to find out: a fence not known to have passed goes on the list, which darwin_reap frees in a
    * batch at the next submit (one WaitFence for all of them) */
   if (free_now || !fence || darwin_known_passed(dev, fence)) {
      bo_free_now(dev, handle, iova, size);
      return;
   }

   simple_mtx_lock(&d->zombie_lock);
   if (d->nr_zombies == d->max_zombies) {
      unsigned n = d->max_zombies ? d->max_zombies * 2 : 64;
      struct darwin_zombie *z = realloc(d->zombies, n * sizeof(*z));
      if (!z) {
         simple_mtx_unlock(&d->zombie_lock);
         fence_passed(dev, fence, true);
         bo_free_now(dev, handle, iova, size);
         return;
      }
      d->zombies = z;
      d->max_zombies = n;
   }
   d->zombies[d->nr_zombies++] = (struct darwin_zombie){.handle = handle, .iova = iova, .size = size, .fence = fence};
   d->zombie_count++;
   d->zombie_bytes += size;
   note_deferred(d);
   simple_mtx_unlock(&d->zombie_lock);
}

void
darwin_reap(struct fd_device *dev, bool wait)
{
   struct darwin_device *d = to_darwin_device(dev);
   for (;;) {
      simple_mtx_lock(&d->zombie_lock);
      if (!d->nr_zombies) {
         simple_mtx_unlock(&d->zombie_lock);
         return;
      }
      /* the list is in free order, so its fences only grow: the newest one passed frees them all */
      uint32_t newest = d->zombies[d->nr_zombies - 1].fence;
      uint32_t oldest = d->zombies[0].fence;
      simple_mtx_unlock(&d->zombie_lock);

      uint32_t upto;
      if (fence_passed(dev, newest, wait))
         upto = newest;
      else if (fence_passed(dev, oldest, false))
         upto = oldest;
      else
         return;

      struct darwin_zombie ready[64];
      unsigned n = 0;
      simple_mtx_lock(&d->zombie_lock);
      unsigned keep = 0;
      for (unsigned i = 0; i < d->nr_zombies; i++) {
         struct darwin_zombie *z = &d->zombies[i];
         if (n < ARRAY_SIZE(ready) && (int32_t)(z->fence - upto) <= 0)
            ready[n++] = *z;
         else
            d->zombies[keep++] = *z;
      }
      d->nr_zombies = keep;
      simple_mtx_unlock(&d->zombie_lock);

      for (unsigned i = 0; i < n; i++)
         bo_free_now(dev, ready[i].handle, ready[i].iova, ready[i].size);
      if (n < ARRAY_SIZE(ready) && !wait)
         return;
      if (!n)
         return;
   }
}
