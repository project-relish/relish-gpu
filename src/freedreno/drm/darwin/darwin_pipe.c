/*
 * freedreno drm backend for Darwin: pipe (the client's one GPU ring) and submits (fd_submit_sp, flushed as
 * NativeAdreno Submit calls of up to 16 indirect buffers; the kernel keeps at most eight jobs in flight).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <unistd.h>
#include <pthread.h>
#include <pthread/qos.h>

#include "compiler/air/relish_flags.h"
#include "util/os_time.h"

#include "freedreno_ringbuffer_sp.h"
#include "darwin_priv.h"

static int
darwin_pipe_get_param(struct fd_pipe *pipe, enum fd_param_id param, uint64_t *value)
{
   struct darwin_pipe *p = to_darwin_pipe(pipe);
   struct darwin_device *d = to_darwin_device(pipe->dev);
   switch (param) {
   case FD_DEVICE_ID:
   case FD_GPU_ID:
      *value = p->gpu_id;
      return 0;
   case FD_GMEM_SIZE:
      *value = p->gmem;
      return 0;
   case FD_GMEM_BASE:
      *value = p->gmem_base;
      return 0;
   case FD_CHIP_ID:
      *value = p->chip_id;
      return 0;
   case FD_MAX_FREQ:
      *value = 675000000;    /* a640 top level on SM8150 */
      return 0;
   case FD_TIMESTAMP: {
      struct NativeAdrenoAbiTimestamp ts = {0};
      if (darwin_call(pipe->dev, NativeAdrenoMethodGetTimestamp, NULL, 0, &ts, sizeof(ts)) != KERN_SUCCESS)
         return -1;
      *value = ts.ticks;
      return 0;
   }
   case FD_NR_PRIORITIES:
      *value = 1;
      return 0;
   case FD_CTX_FAULTS:
   case FD_GLOBAL_FAULTS:
   case FD_SUSPEND_COUNT: {
      struct NativeAdrenoAbiStatus st = {0};
      if (darwin_call(pipe->dev, NativeAdrenoMethodGetStatus, NULL, 0, &st, sizeof(st)) != KERN_SUCCESS)
         return -1;
      *value = param == FD_SUSPEND_COUNT ? st.suspends : st.faults;
      return 0;
   }
   case FD_VA_SIZE:
      *value = d->info.va_size;
      return 0;
   case FD_UCHE_TRAP_BASE:
      *value = d->info.uche_trap_base;
      return 0;
   default:
      ERROR_MSG("invalid param id: %d", param);
      return -1;
   }
}

static int
darwin_pipe_set_param(struct fd_pipe *pipe, enum fd_param_id param, uint64_t value)
{
   return -1;
}

static int
darwin_pipe_wait(struct fd_pipe *pipe, const struct fd_fence *fence, uint64_t timeout)
{
   if (!fence->kfence)
      return 0;
   darwin_wait_why("fence wait (pipe)");
   return darwin_wait_kfence(pipe->dev, fence->kfence, timeout);
}

static void
darwin_pipe_destroy(struct fd_pipe *pipe)
{
   fd_pipe_sp_ringpool_fini(pipe);
   free(to_darwin_pipe(pipe));
}

/* 336: this process's submits, (time, kernel fence), the last 64: the fences are one sequence for every process (one
 * ring), so the gap between two of ours is how many other processes submitted in between (darwin_fence_near) */
static struct {
   uint64_t ns;
   uint32_t fence;
} fence_ring[64];
static unsigned fence_ring_n;

uint64_t
darwin_now_ns(void)
{
   return os_time_get_nano();
}

/* The fence of this process's last submit at or before t_ns (after 0), or of its first at or after t_ns (after 1);
 * 0 if the ring has none */
uint32_t
darwin_fence_near(uint64_t t_ns, int after)
{
   uint64_t best_ns = after ? UINT64_MAX : 0;
   uint32_t best = 0;
   for (unsigned i = 0; i < 64; i++) {
      uint64_t ns = fence_ring[i].ns;
      if (!ns)
         continue;
      if (after ? (ns >= t_ns && ns < best_ns) : (ns <= t_ns && ns >= best_ns)) {
         best_ns = ns;
         best = fence_ring[i].fence;
      }
   }
   return best;
}

/* Other processes' submits between this process's last submit at or before t0_ns and its first at or after t1_ns:
 * the fences between them that are not this process's (*ours: this process's own in that span). UINT32_MAX: not known
 * (the ring does not reach back that far). */
uint32_t
darwin_others_between(uint64_t t0_ns, uint64_t t1_ns, uint32_t *ours)
{
   uint32_t a = darwin_fence_near(t0_ns, 0), b = darwin_fence_near(t1_ns, 1);
   *ours = 0;
   if (!a || !b || (int32_t)(b - a) <= 0)
      return UINT32_MAX;
   uint32_t n = 0;
   for (unsigned i = 0; i < 64; i++) {
      uint32_t f = fence_ring[i].fence;
      if (fence_ring[i].ns && (int32_t)(f - a) > 0 && (int32_t)(b - f) >= 0)
         n++;
   }
   *ours = n;
   return (b - a) - n;
}

static void
note_fence(struct darwin_device *d, uint32_t fence)
{
   unsigned slot = fence_ring_n++ & 63;
   fence_ring[slot].fence = fence;
   fence_ring[slot].ns = os_time_get_nano();
   if (d->inflight_count == 8) {
      memmove(d->inflight, d->inflight + 1, 7 * sizeof(d->inflight[0]));
      d->inflight_count = 7;
   }
   d->inflight[d->inflight_count++] = fence;
   d->last_fence = fence;
}

/* One kernel submission; when all eight kernel job slots are taken, waits for the oldest job and tries again. */
static int
submit_chunk(struct fd_device *dev, const struct NativeAdrenoAbiSubmitBuffer *buffers, unsigned count, uint32_t *fence)
{
   struct darwin_device *d = to_darwin_device(dev);
   struct NativeAdrenoAbiSubmit req = {.buffer_count = count, .queue = 0};
   memcpy(req.buffers, buffers, count * sizeof(buffers[0]));
   for (unsigned attempt = 0; attempt < 64; attempt++) {
      struct NativeAdrenoAbiSubmitReply reply = {0};
      uint64_t t0 = os_time_get_nano();
      kern_return_t kr = darwin_call(dev, NativeAdrenoMethodSubmit, &req, sizeof(req), &reply, sizeof(reply));
      darwin_note_slow("kernel submit", t0, count);
      if (kr == KERN_SUCCESS) {
         *fence = (uint32_t)reply.fence;
         note_fence(d, *fence);
         return 0;
      }
      if (kr != kIOReturnBusy) {
         ERROR_MSG("submit failed: 0x%x", kr);
         return -EIO;
      }
      uint32_t oldest = d->inflight_count ? d->inflight[0] : 0;
      if (!oldest)
         usleep(100);
      else if ((darwin_wait_why("submit: all 8 kernel job slots taken, waiting for the oldest"), darwin_wait_kfence(dev, oldest, 5000000000ull)))
         return -ETIME;
   }
   return -EBUSY;
}

static int
flush_submit_list(struct list_head *submit_list)
{
   struct fd_submit_sp *fd_submit = to_fd_submit_sp(last_submit(submit_list));
   struct fd_pipe *pipe = fd_submit->base.pipe;
   struct fd_device *dev = pipe->dev;
   struct darwin_device *d = to_darwin_device(dev);

   /* 348: on the submit queue's thread (darwin_device.c), at the user-interactive QoS as relish's completion thread:
    * at the default it waited behind ordinary threads while the frame waited for its submit */
   static __thread bool qos_set;
   if (!qos_set) {
      qos_set = true;
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
   }

   unsigned nr_cmds = 0;
   foreach_submit (submit, submit_list)
      nr_cmds += to_fd_ringbuffer_sp(submit->primary)->u.nr_cmds;

   struct NativeAdrenoAbiSubmitBuffer cmds[nr_cmds ? nr_cmds : 1];
   unsigned n = 0;
#if RELISH_MERGE
   /* relish 413: the cmds of every submit in the list, in order. Their buffer lists stay their own: every buffer has its fence since
    * fd_submit_sp_flush_prep, the kernel is told the cmds alone, and a submit kept until the kernel has them keeps its buffers. */
   struct list_head sent;
   list_inithead(&sent);
   foreach_submit_safe (submit, submit_list) {
      struct fd_ringbuffer_sp *primary = to_fd_ringbuffer_sp(submit->primary);
      for (unsigned i = 0; i < primary->u.nr_cmds; i++) {
         struct fd_bo *ring_bo = primary->u.cmds[i].ring_bo;
         struct fd_bo *backing = suballoc_bo(ring_bo) ? fd_bo_heap_block(ring_bo) : ring_bo;
         cmds[n].handle = to_darwin_bo(backing)->kernel_handle;
         cmds[n].iova = backing->iova + submit_offset(ring_bo, primary->offset);
         cmds[n].bytes = primary->u.cmds[i].size;
         n++;
      }
      if (submit == last_submit(submit_list))
         break;
      list_del(&submit->node);
      list_addtail(&submit->node, &sent);
   }
#else

   /* the cmds of every submit in the list, in order; all but the last submit are merged into the last (as msm does) */
   foreach_submit_safe (submit, submit_list) {
      struct fd_ringbuffer_sp *primary = to_fd_ringbuffer_sp(submit->primary);
      for (unsigned i = 0; i < primary->u.nr_cmds; i++) {
         struct fd_bo *ring_bo = primary->u.cmds[i].ring_bo;
         fd_submit_append_bo(fd_submit, ring_bo);
         struct fd_bo *backing = suballoc_bo(ring_bo) ? fd_bo_heap_block(ring_bo) : ring_bo;
         cmds[n].handle = to_darwin_bo(backing)->kernel_handle;
         cmds[n].iova = backing->iova + submit_offset(ring_bo, primary->offset);
         cmds[n].bytes = primary->u.cmds[i].size;
         n++;
      }
      if (submit == last_submit(submit_list))
         break;
      struct fd_submit_sp *deferred = to_fd_submit_sp(submit);
      for (unsigned i = 0; i < deferred->nr_bos; i++)
         fd_submit_append_bo(fd_submit, deferred->bos[i]);
      list_del(&submit->node);
      fd_submit_del(submit);
   }
#endif

   /* No GPU-side waits and no fence fds on this kernel: an in-fence would have to be waited on the CPU. */
   if (fd_submit->in_fence_fd != -1) {
      close(fd_submit->in_fence_fd);
      fd_submit->in_fence_fd = -1;
   }

   int ret = 0;
   uint32_t fence = 0;
   simple_mtx_lock(&d->submit_lock);
   for (unsigned at = 0; at < n && !ret; at += NativeAdrenoAbiMaxBuffers) {
      unsigned count = MIN2(n - at, (unsigned)NativeAdrenoAbiMaxBuffers);
      ret = submit_chunk(dev, &cmds[at], count, &fence);
   }
   simple_mtx_unlock(&d->submit_lock);
#if RELISH_MERGE
   foreach_submit_safe (submit, &sent) {
      list_del(&submit->node);
      fd_submit_del(submit);
   }
#endif
   darwin_reap(dev, false);

   if (!ret) {
      fd_submit->out_fence->kfence = fence;
      fd_submit->out_fence->fence_fd = -1;
   }
   return ret;
}

/* 353: the device relish's replay pushes deferred submits on (darwin_flush_pending): this backend's one 3D pipe's */
static struct fd_device *flush_dev;

void
darwin_flush_pending(void)
{
   struct fd_device *dev = flush_dev;
   if (dev)
      fd_submit_sp_flush_deferred(dev);
}

static struct fd_submit *
darwin_submit_new(struct fd_pipe *pipe)
{
   return fd_submit_sp_new(pipe, flush_submit_list);
}

static const struct fd_pipe_funcs funcs = {
   .ringbuffer_new_object = fd_ringbuffer_sp_new_object,
   .submit_new = darwin_submit_new,
   .flush = fd_pipe_sp_flush,
   .get_param = darwin_pipe_get_param,
   .set_param = darwin_pipe_set_param,
   .wait = darwin_pipe_wait,
   .destroy = darwin_pipe_destroy,
};

struct fd_pipe *
darwin_pipe_new(struct fd_device *dev, enum fd_pipe_id id, uint32_t prio)
{
   struct darwin_device *d = to_darwin_device(dev);
   if (id != FD_PIPE_3D)
      return NULL;
   struct darwin_pipe *p = calloc(1, sizeof(*p));
   if (!p)
      return NULL;
   p->base.funcs = &funcs;
   p->base.dev = dev;        /* before get_param() */
   p->chip_id = d->info.chip_id;
   /* gpu_id as freedreno spells it (640 for the a640), from the chip id's core/major/minor bytes */
   p->gpu_id = ((d->info.chip_id >> 24) & 0xff) * 100 + ((d->info.chip_id >> 16) & 0xff) * 10 +
               ((d->info.chip_id >> 8) & 0xff);
   p->gmem = d->info.gmem_bytes;
   p->gmem_base = d->info.gmem_base;
   INFO_MSG("darwin pipe: gpu %u, chip 0x%" PRIx64 ", gmem 0x%x", p->gpu_id, p->chip_id, p->gmem);
   fd_pipe_sp_ringpool_init(&p->base);   /* the slab fd_submit_sp's ringbuffers come from */
   flush_dev = dev;
   return &p->base;
}
