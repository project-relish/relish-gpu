/*
 * freedreno drm backend for Darwin: device (connection to the NativeAdreno user client).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mach/mach.h>

#include "util/os_time.h"
#include "util/u_debug.h"
#include "util/u_atomic.h"
#include "util/log.h"

#include "darwin_priv.h"

/* 'NTNL': first word of a tunnelled call (as served by the kernel, see tu_knl_darwin.cc) */
#define DARWIN_TUNNEL_MAGIC 0x4e544e4cu

/* FD_DARWIN_STATS=1: how many kernel calls of each method, and their time, printed when the device goes away */
static uint64_t call_count[32], call_ns[32];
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
   p_atomic_add(&call_ns[method & 31], os_time_get_nano() - t0);
   return kr;
}

static void
print_stats(void)
{
   static const char *const names[32] = {
      [NativeAdrenoMethodQuery] = "Query", [NativeAdrenoMethodBoAlloc] = "BoAlloc", [NativeAdrenoMethodBoMap] = "BoMap",
      [NativeAdrenoMethodBoFree] = "BoFree", [NativeAdrenoMethodSubmit] = "Submit", [NativeAdrenoMethodWaitFence] = "WaitFence",
      [NativeAdrenoMethodGetTimestamp] = "GetTimestamp", [NativeAdrenoMethodGetStatus] = "GetStatus",
      [NativeAdrenoMethodSetMetadata] = "SetMetadata", [NativeAdrenoMethodBoCpuMap] = "BoCpuMap",
      [NativeAdrenoMethodBoCpuUnmap] = "BoCpuUnmap", [NativeAdrenoMethodGetDeviceInfo] = "GetDeviceInfo",
   };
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

static void
darwin_device_destroy(struct fd_device *dev)
{
   struct darwin_device *d = to_darwin_device(dev);
   if (stats)
      print_stats();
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
   stats = debug_get_bool_option("FD_DARWIN_STATS", false);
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
   return dev;
}

/* Waits for a kernel fence in short kernel waits (the connection is never held for long). 0 = done, -ETIME = timed out. */
int
darwin_wait_kfence(struct fd_device *dev, uint32_t fence, uint64_t timeout_ns)
{
   const uint64_t end = timeout_ns == UINT64_MAX ? UINT64_MAX : os_time_get_nano() + timeout_ns;
   for (;;) {
      uint64_t now = os_time_get_nano();
      uint64_t slice = 1000000;
      if (end != UINT64_MAX && end <= now)
         slice = 0;
      struct NativeAdrenoAbiWaitFence req = {.fence = fence, .timeout_ns = slice};
      kern_return_t kr = darwin_call(dev, NativeAdrenoMethodWaitFence, &req, sizeof(req), NULL, 0);
      if (kr == KERN_SUCCESS)
         return 0;
      if (kr != kIOReturnTimeout) {
         ERROR_MSG("wait fence %u failed: 0x%x", fence, kr);
         return -EIO;
      }
      if (slice == 0)
         return -ETIME;
   }
}
