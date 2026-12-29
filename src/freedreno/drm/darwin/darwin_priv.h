/*
 * freedreno drm backend for Darwin: the NativeAdreno IOKit user client (NativeAdrenoABI.h, version 1).
 * Modelled on drm/virtio (the client chooses GPU addresses) and Turnip's tu_knl_darwin.cc (same kernel interface).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#ifndef DARWIN_PRIV_H_
#define DARWIN_PRIV_H_

#include <IOKit/IOKitLib.h>

/* the ABI header is written for C++ (it names SubmitBuffer without "struct"): the C typedef first */
typedef struct NativeAdrenoAbiSubmitBuffer NativeAdrenoAbiSubmitBuffer;
#include "NativeAdrenoABI.h"

#include "util/vma.h"

#include "freedreno_priv.h"

struct darwin_device {
   struct fd_device base;
   io_connect_t conn;
   bool tunnel;              /* every call goes through one admitted selector as {magic, method, payload} */
   uint32_t selector;
   struct NativeAdrenoAbiParams params;
   struct NativeAdrenoAbiDeviceInfo info;
   struct util_vma_heap address_space;
   simple_mtx_t address_space_lock;
   simple_mtx_t submit_lock;   /* the kernel has one ring per client and at most eight jobs in flight */
   uint32_t inflight[8];
   unsigned inflight_count;
   uint32_t last_fence;        /* the newest kernel fence this client was given (under submit_lock) */
   uint32_t passed_fence;      /* the newest kernel fence known to have passed (a wait or a check said so; atomic) */
   /* BOs freed while GPU work submitted before their free could still use them: the kernel unmaps and unwires (or
    * hands the pages back to the pool) at BoFree, and its submits hold no BO references, so the BoFree and the
    * address waits until that work's fence has passed (darwin_reap) */
   simple_mtx_t zombie_lock;
   struct darwin_zombie *zombies;
   unsigned nr_zombies, max_zombies;
   int um;                     /* 396: buffers from system memory: 1 first (the kernel's GPU pool when that fails), 0 when the pool is full */
   uint64_t zombie_count, zombie_bytes;   /* stats: frees deferred */
};

struct darwin_zombie {
   uint64_t handle;
   uint64_t iova;
   uint32_t size;
   uint32_t fence;
};
FD_DEFINE_CAST(fd_device, darwin_device);

struct darwin_pipe {
   struct fd_pipe base;
   uint32_t gpu_id;
   uint64_t chip_id;
   uint32_t gmem;
   uint64_t gmem_base;
};
FD_DEFINE_CAST(fd_pipe, darwin_pipe);

struct darwin_bo {
   struct fd_bo base;
   uint64_t kernel_handle;
   uint32_t map_token;       /* clientMemoryForType token while CPU-mapped, else 0 */
   uint32_t um_bytes;        /* 396: pages this backend took from the system for it (um_bo_new), mapped at um_address; 0: none */
   uintptr_t um_address;
   bool user_memory;         /* the caller's own pages (BoImport): bo->map is their address, never unmapped here */
};
FD_DEFINE_CAST(fd_bo, darwin_bo);

struct fd_device *darwin_device_new(void);
bool darwin_stats_take(uint64_t count[32], uint64_t ns[32], uint64_t max_ns[32]);
uint64_t darwin_thread_wait_ns(void);
uint64_t darwin_now_ns(void);
void darwin_flush_pending(void); /* 353 */
bool darwin_memory_ready(void); /* 417 */
uint32_t darwin_fence_near(uint64_t t_ns, int after);
uint32_t darwin_others_between(uint64_t t0_ns, uint64_t t1_ns, uint32_t *ours);
const char *darwin_method_name(unsigned method);
kern_return_t darwin_call(struct fd_device *dev, uint32_t method, const void *in, size_t in_size, void *out,
                          size_t out_size);

struct fd_bo *darwin_bo_new(struct fd_device *dev, uint32_t size, uint32_t flags);
struct fd_bo *darwin_bo_from_handle(struct fd_device *dev, uint32_t size, uint32_t handle);
struct fd_bo *darwin_bo_from_user_memory(struct fd_device *dev, void *ptr, uint32_t size);
void darwin_bo_close_handle(struct fd_bo *bo);
/* BoFree and the GPU address of a BO, now or (GPU work still pending) once that work is done */
void darwin_free_later(struct fd_device *dev, uint64_t handle, uint64_t iova, uint32_t size);
/* frees the deferred BOs whose fence has passed; wait: waits for all of them */
void darwin_reap(struct fd_device *dev, bool wait);
void darwin_free_iova(struct fd_device *dev, uint64_t iova, uint32_t size);

struct fd_pipe *darwin_pipe_new(struct fd_device *dev, enum fd_pipe_id id, uint32_t prio);

int darwin_wait_kfence(struct fd_device *dev, uint32_t fence, uint64_t timeout_ns);
/* names the next darwin_wait_kfence on this thread in its slow-wait line */
void darwin_wait_why(const char *why);
/* notes a kernel call that took over 100 ms (relish-metal log) */
void darwin_note_slow(const char *what, uint64_t start_ns, unsigned count);

#endif
