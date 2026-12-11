/*
 * relish_gallium: the narrow C interface the Metal frontend (Rust, relish-metal) uses to drive gallium freedreno on the
 * Darwin backend. Everything Metal-specific stays in Rust; this is buffers, compute shaders from metal2vulkan's SPIR-V,
 * bindings, dispatches and submits. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#ifndef RELISH_GALLIUM_H
#define RELISH_GALLIUM_H
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rg_device rg_device;
typedef struct rg_buffer rg_buffer;
typedef struct rg_compute rg_compute;
typedef struct rg_fence rg_fence;

/* One binding of a pipeline's Vulkan layout: set/binding -> a gallium SSBO (uniform = false) or constant buffer (true)
 * index. Constant buffer 0 is reserved for push constants. */
typedef struct rg_binding {
   uint32_t set, binding;
   uint32_t index;
   bool uniform;
} rg_binding;

typedef struct rg_spec {
   uint32_t id, size;
   uint64_t value;
} rg_spec;

rg_device *rg_device_create(void);
void rg_device_destroy(rg_device *dev);
const char *rg_device_name(rg_device *dev);

/* Buffers are CPU-visible (shared storage) and persistently mapped: rg_buffer_contents stays valid for their life. */
rg_buffer *rg_buffer_create(rg_device *dev, uint64_t size);
void *rg_buffer_contents(rg_buffer *buf);
uint64_t rg_buffer_size(rg_buffer *buf);
void rg_buffer_destroy(rg_device *dev, rg_buffer *buf);

/* A compute shader from SPIR-V (metal2vulkan's), specialized, with its layout's bindings. NULL on failure. */
rg_compute *rg_compute_create(rg_device *dev, const uint32_t *words, uint32_t nwords, const char *entry,
                              const rg_spec *spec, uint32_t nspec, const rg_binding *bindings, uint32_t nbindings);
void rg_compute_block(rg_compute *cs, uint32_t block[3]);
void rg_compute_destroy(rg_device *dev, rg_compute *cs);

/* Encoder state. Each call goes to gallium as given: deduplication is the caller's (the frontend tracks its state). */
void rg_bind_compute(rg_device *dev, rg_compute *cs);
void rg_set_ssbo(rg_device *dev, uint32_t index, rg_buffer *buf, uint64_t offset, uint64_t size, bool writable);
void rg_set_cbuf(rg_device *dev, uint32_t index, rg_buffer *buf, uint64_t offset, uint64_t size);
void rg_set_cbuf_bytes(rg_device *dev, uint32_t index, const void *bytes, uint32_t size);
void rg_dispatch(rg_device *dev, const uint32_t groups[3], const uint32_t block[3]);

/* Blit encoder work on buffers (the a6xx 2D engine; freedreno falls back to the CPU only for what it cannot do).
 * Ordered with dispatches on the same context by freedreno's resource tracking. */
void rg_copy_buffer(rg_device *dev, rg_buffer *src, uint64_t src_offset, rg_buffer *dst, uint64_t dst_offset,
                    uint64_t size);
void rg_fill_buffer(rg_device *dev, rg_buffer *buf, uint64_t offset, uint64_t size, uint8_t value);

/* Submit what was recorded since the last flush; the fence says when the GPU finished it. */
rg_fence *rg_flush(rg_device *dev);
bool rg_fence_wait(rg_device *dev, rg_fence *fence, uint64_t timeout_ns);
void rg_fence_destroy(rg_device *dev, rg_fence *fence);

#ifdef __cplusplus
}
#endif
#endif
