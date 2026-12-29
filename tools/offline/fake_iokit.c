/*
 * The NativeAdreno user client without a kernel or a GPU: the IOKit calls src/freedreno/drm/darwin makes, answered
 * with the Adreno 640's facts (relish-xnu SweetAccelerator.cpp, GetDeviceInfo) and buffers from malloc'd pages.
 * A submit does one thing, writing the fences its command buffers end with, and every kernel fence has passed. For the offline tools only (build-offline.sh); being in the program
 * itself, these win over IOKit.framework's when it is linked.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <IOKit/IOKitLib.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
typedef struct NativeAdrenoAbiSubmitBuffer NativeAdrenoAbiSubmitBuffer;
#include "NativeAdrenoABI.h"

#define FAKE_BOS 65536
static struct { void *map; uint64_t bytes, iova; } bos[FAKE_BOS];
static uint32_t unused[FAKE_BOS], nr_unused;
static uint32_t next_bo = 1;
static uint64_t next_fence = 1;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

CFMutableDictionaryRef IOServiceMatching(const char *name) { (void)name; return NULL; }
io_service_t IOServiceGetMatchingService(mach_port_t port, CFDictionaryRef m) { (void)port; (void)m; return 1; }
kern_return_t IOServiceOpen(io_service_t s, task_port_t t, uint32_t type, io_connect_t *c)
{ (void)s; (void)t; (void)type; *c = 1; return KERN_SUCCESS; }
kern_return_t IOServiceClose(io_connect_t c) { (void)c; return KERN_SUCCESS; }
kern_return_t IOObjectRelease(io_object_t o) { (void)o; return KERN_SUCCESS; }

/* CP_EVENT_WRITE with an address and a value: what freedreno's own fence is (fd_pipe_emit_fence), so that buffers are used again */
static void
write_fences(const uint32_t *d, uint64_t n)
{
   static uint32_t last;
   for (uint64_t i = 0; i + 4 < n; i++) {
      if ((d[i] & 0xf07f7fff) != 0x70460004)
         continue;
      const uint64_t at = d[i + 2] | (uint64_t)d[i + 3] << 32;
      if (!(bos[last].map && at >= bos[last].iova && at + 4 <= bos[last].iova + bos[last].bytes))
         for (last = next_bo - 1; last; last--)
            if (bos[last].map && at >= bos[last].iova && at + 4 <= bos[last].iova + bos[last].bytes)
               break;
      if (last)
         memcpy((char *)bos[last].map + (at - bos[last].iova), &d[i + 4], 4);
   }
}

static void
answer(void *out, size_t *cap, const void *from, size_t n)
{
   if (out && cap) {
      memcpy(out, from, n < *cap ? n : *cap);
      *cap = n < *cap ? n : *cap;
   }
}

kern_return_t
IOConnectCallStructMethod(mach_port_t c, uint32_t method, const void *in, size_t in_size, void *out, size_t *cap)
{
   (void)c;
   (void)in_size;
   kern_return_t kr = KERN_SUCCESS;
   pthread_mutex_lock(&lock);
   switch (method) {
   case NativeAdrenoMethodQuery: {
      struct NativeAdrenoAbiParams p = {.abi_version = 2, .input_bits = 36, .output_bits = 36,
                                        .max_bo_bytes = 1ull << NativeAdrenoAbiMaxBoBytesShift};
      answer(out, cap, &p, sizeof(p));
      break;
   }
   case NativeAdrenoMethodGetDeviceInfo: {
      struct NativeAdrenoAbiDeviceInfo i = {.chip_id = 0x06040001, .gmem_bytes = 0x100000, .gmem_base = 0x100000,
                                            .uche_trap_base = 0x1fffffffff000ull, .va_start = 0x100000000ull,
                                            .va_size = 0xe00000000ull, .highest_bank_bit = 15, .ubwc_swizzle = 6,
                                            .ubwc_version = 3, .flags = NativeAdrenoDeviceClientIova};
      answer(out, cap, &i, sizeof(i));
      break;
   }
   case NativeAdrenoMethodBoAlloc: {
      const struct NativeAdrenoAbiBoAlloc *a = in;
      /* FAKE_REFUSE=FROM,COUNT: these allocations are refused, as by a full pool; FAKE_SIZES=1: every size */
      static uint32_t asked;
      static int from = -2, count;
      if (from == -2 && (from = -1, getenv("FAKE_REFUSE")))
         sscanf(getenv("FAKE_REFUSE"), "%d,%d", &from, &count);
      if (getenv("FAKE_SIZES"))
         fprintf(stderr, "alloc %u\n", (unsigned)a->bytes);
      asked++;
      if (from >= 0 && asked > (uint32_t)from && asked <= (uint32_t)(from + count)) {
         kr = 0xe00002bd;
         break;
      }
      if (next_bo == FAKE_BOS && !nr_unused) {
         kr = kIOReturnNoMemory;
         break;
      }
      void *m = mmap(NULL, a->bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
      if (m == MAP_FAILED) {
         kr = kIOReturnNoMemory;
         break;
      }
      struct NativeAdrenoAbiBoAllocReply r = {.handle = nr_unused ? unused[--nr_unused] : next_bo++};
      bos[r.handle].map = m;
      bos[r.handle].iova = 0;
      bos[r.handle].bytes = a->bytes;
      answer(out, cap, &r, sizeof(r));
      break;
   }
   case NativeAdrenoMethodBoMap: {
      const struct NativeAdrenoAbiBoMap *a = in;
      struct NativeAdrenoAbiBoMapReply r = {.iova = a->iova};
      if (a->handle < next_bo)
         bos[a->handle].iova = a->iova;
      answer(out, cap, &r, sizeof(r));
      break;
   }
   case NativeAdrenoMethodBoFree: {
      uint64_t h = *(const uint64_t *)in;
      if (h < next_bo && bos[h].map) {
         munmap(bos[h].map, bos[h].bytes);
         bos[h].map = NULL;
         unused[nr_unused++] = (uint32_t)h;
      }
      break;
   }
   case NativeAdrenoMethodBoCpuMap: {
      uint64_t h = *(const uint64_t *)in;
      struct NativeAdrenoAbiBoCpuMapReply r = {.token = (uint32_t)h, .bytes = bos[h].bytes};
      answer(out, cap, &r, sizeof(r));
      break;
   }
   case NativeAdrenoMethodSubmit: {
      if (getenv("FAKE_DRAWS")) /* every draw packet in memory at the first submit after each change, by what it draws (32: patches of one vertex) */
         for (uint32_t h = 1; h < next_bo; h++)
            for (uint64_t i = 0; bos[h].map && i + 8 < bos[h].bytes / 4; i++) {
               const uint32_t *d = (const uint32_t *)bos[h].map + i, op = d[0] >> 16 & 0x7f;
               if (d[0] >> 28 == 7 && (op == 0x38 || op == 0x28 || op == 0x2a) && (d[0] & 0x3fff) >= 3 && (d[0] & 0x3fff) < 12 && (d[1] & 0x3f) == 32)
                  fprintf(stderr, "patches: op %x initiator %08x: %u %u %u %u\n", op, d[1], d[2], d[3], d[4], d[5]);
            }
      const struct NativeAdrenoAbiSubmit *a = in;
      for (uint32_t i = 0; i < a->buffer_count; i++) {
         const uint64_t h = a->buffers[i].handle;
         if (h < next_bo && bos[h].map && a->buffers[i].iova >= bos[h].iova &&
             a->buffers[i].iova + a->buffers[i].bytes <= bos[h].iova + bos[h].bytes)
            write_fences((const uint32_t *)((char *)bos[h].map + (a->buffers[i].iova - bos[h].iova)), a->buffers[i].bytes / 4);
      }
      struct NativeAdrenoAbiSubmitReply r = {.fence = next_fence++};
      answer(out, cap, &r, sizeof(r));
      break;
   }
   case NativeAdrenoMethodGetTimestamp: {
      struct NativeAdrenoAbiTimestamp r = {.ticks = 1};
      answer(out, cap, &r, sizeof(r));
      break;
   }
   case NativeAdrenoMethodGetStatus: {
      struct NativeAdrenoAbiStatus r = {0};
      answer(out, cap, &r, sizeof(r));
      break;
   }
   default:
      break; /* WaitFence, SetMetadata, BoCpuUnmap */
   }
   pthread_mutex_unlock(&lock);
   return kr;
}

kern_return_t
IOConnectMapMemory64(io_connect_t c, uint32_t type, task_port_t t, mach_vm_address_t *at, mach_vm_size_t *size, IOOptionBits o)
{
   (void)c; (void)t; (void)o;
   *at = (mach_vm_address_t)(uintptr_t)bos[type].map;
   *size = bos[type].bytes;
   return KERN_SUCCESS;
}
kern_return_t
IOConnectUnmapMemory64(io_connect_t c, uint32_t type, task_port_t t, mach_vm_address_t at)
{ (void)c; (void)type; (void)t; (void)at; return KERN_SUCCESS; }
