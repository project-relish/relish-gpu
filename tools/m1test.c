/*
 * M1 test: freedreno's drm layer on the darwin backend. Opens the GPU, makes a BO, has the CP write 0xcafe0001..n into it
 * (CP_MEM_WRITE), waits on the submit's fence and checks from the CPU. Re-runnable; exits 0 on success.
 *   ./m1test [words]   (the IOAcceleratorES service, open type 0x4147, tunnelled: what Turnip and WindowServer use)
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "freedreno_drmif.h"
#include "freedreno_ringbuffer.h"
#include "adreno_pm4.xml.h"

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);   /* nothing lost if it crashes */
   unsigned words = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 0) : 16;
   if (words < 1 || words > 1000)
      words = 16;
   printf("m1test: opening the GPU\n");
   struct fd_device *dev = fd_device_new(-1);
   if (!dev) {
      fprintf(stderr, "m1test: no device (see the MESA: lines above; FD_DARWIN_SERVICE / FD_DARWIN_OPEN_TYPE pick the IOKit service)\n");
      return 1;
   }
   printf("m1test: device open, making the pipe\n");
   struct fd_pipe *pipe = fd_pipe_new(dev, FD_PIPE_3D);
   if (!pipe) {
      fprintf(stderr, "m1test: no pipe\n");
      return 1;
   }
   uint64_t gpu_id = 0, chip_id = 0, gmem = 0, va = 0, ts0 = 0, ts1 = 0;
   fd_pipe_get_param(pipe, FD_GPU_ID, &gpu_id);
   fd_pipe_get_param(pipe, FD_CHIP_ID, &chip_id);
   fd_pipe_get_param(pipe, FD_GMEM_SIZE, &gmem);
   fd_pipe_get_param(pipe, FD_VA_SIZE, &va);
   fd_pipe_get_param(pipe, FD_TIMESTAMP, &ts0);
   printf("m1test: gpu %" PRIu64 ", chip 0x%" PRIx64 ", gmem %" PRIu64 " KiB, va 0x%" PRIx64 "\n", gpu_id, chip_id,
          gmem >> 10, va);

   struct fd_bo *bo = fd_bo_new(dev, 4096, 0, "m1test-target");
   if (!bo) {
      fprintf(stderr, "m1test: no bo\n");
      return 1;
   }
   uint32_t *map = fd_bo_map(bo);
   if (!map) {
      fprintf(stderr, "m1test: no map\n");
      return 1;
   }
   for (unsigned i = 0; i < words; i++)
      map[i] = 0xdeadbeef;
   __builtin_arm_dsb(15);
   printf("m1test: bo iova 0x%" PRIx64 ", map %p\n", fd_bo_get_iova(bo), (void *)map);

   printf("m1test: building the submit\n");
   struct fd_submit *submit = fd_submit_new(pipe);
   struct fd_ringbuffer *ring = fd_submit_new_ringbuffer(submit, 0x1000, FD_RINGBUFFER_PRIMARY | FD_RINGBUFFER_GROWABLE);
   fd_ringbuffer_attach_bo(ring, bo);   /* FD_BO_NO_HARDPIN (a6xx): BOs are attached once, relocs are plain addresses */
   for (unsigned i = 0; i < words; i++) {
      OUT_PKT7(ring, CP_MEM_WRITE, 3);
      OUT_RELOC(ring, bo, i * 4, 0, 0);
      OUT_RING(ring, 0xcafe0001 + i);
   }
   OUT_PKT7(ring, CP_WAIT_MEM_WRITES, 0);
   OUT_PKT7(ring, CP_WAIT_FOR_IDLE, 0);
   struct fd_fence *fence = fd_submit_flush(submit, -1, false);
   int ret = fd_fence_wait(fence);
   int prep = fd_bo_cpu_prep(bo, pipe, FD_BO_PREP_READ);
   printf("m1test: submitted, fence wait %d, cpu_prep %d (kernel fence %u)\n", ret, prep, fence ? fence->kfence : 0);
   fd_fence_del(fence);
   fd_ringbuffer_del(ring);
   fd_submit_del(submit);

   unsigned good = 0;
   for (unsigned i = 0; i < words; i++)
      good += map[i] == 0xcafe0001 + i;
   fd_pipe_get_param(pipe, FD_TIMESTAMP, &ts1);
   printf("m1test: %u/%u words written by the GPU (first 0x%08x), timestamp %" PRIu64 " -> %" PRIu64 "\n", good, words,
          map[0], ts0, ts1);

   fd_bo_del(bo);
   fd_pipe_del(pipe);
   fd_device_del(dev);
   printf("m1test: %s\n", good == words ? "PASS" : "FAIL");
   return good == words ? 0 : 1;
}
