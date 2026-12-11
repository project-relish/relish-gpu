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
typedef struct rg_texture rg_texture;

/* Texture types (MTLTextureType subset) */
enum rg_texture_type { RG_TEX_2D = 0, RG_TEX_2D_ARRAY = 1, RG_TEX_3D = 2 };
/* Usage bits (MTLTextureUsage) */
enum { RG_USAGE_SHADER_READ = 1, RG_USAGE_SHADER_WRITE = 2, RG_USAGE_RENDER_TARGET = 4 };

/* One binding of a pipeline's Vulkan layout: set/binding -> a gallium SSBO (uniform = false) or constant buffer (true)
 * index. Constant buffer 0 is reserved for push constants. */
enum rg_binding_kind {
   RG_BIND_BUFFER = 0,   /* SSBO, or constant buffer when `uniform` */
   RG_BIND_TEXTURE = 1,  /* sampled image: sampler view `index` */
   RG_BIND_SAMPLER = 2,  /* sampler state `index` */
   RG_BIND_IMAGE = 3,    /* storage image: shader image `index` */
   RG_BIND_COMBINED = 4, /* combined image sampler: sampler view and sampler state `index` */
};

typedef struct rg_binding {
   uint32_t set, binding;
   uint32_t index;
   bool uniform;
   uint32_t kind;
} rg_binding;

/* A sampler: Vulkan sampler values (VkFilter, VkSamplerMipmapMode, VkSamplerAddressMode, VkBorderColor,
 * VkSamplerReductionMode), as metal2vulkan derives them from an MTLSamplerDescriptor. compare < 0: none. */
typedef struct rg_sampler_desc {
   int32_t mag_filter, min_filter, mipmap_mode;
   int32_t address[3];
   float lod_bias, min_lod, max_lod;
   float max_anisotropy; /* 0: off */
   int32_t compare;
   int32_t border_color;
   int32_t reduction;
   uint32_t unnormalized;
} rg_sampler_desc;
typedef struct rg_sampler rg_sampler;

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
/* setBytes data a shader reads as a storage buffer: copied into a new GPU buffer bound read-only (gallium keeps it
 * alive for the work that uses it) */
void rg_set_ssbo_bytes(rg_device *dev, uint32_t index, const void *bytes, uint32_t size);
void rg_dispatch(rg_device *dev, const uint32_t groups[3], const uint32_t block[3]);

/* Textures. Formats are MTLPixelFormat values; rg_format_supported says which this layer maps (and its bytes per
 * pixel). Contents go in and out through gallium transfers, which wait for the GPU work that uses the texture. */
uint32_t rg_format_bytes(uint32_t mtl_pixel_format); /* 0: not supported */
rg_texture *rg_texture_create(rg_device *dev, uint32_t mtl_pixel_format, uint32_t type, uint32_t width, uint32_t height,
                              uint32_t depth, uint32_t array_length, uint32_t mip_levels, uint32_t usage);
void rg_texture_destroy(rg_device *dev, rg_texture *tex);
void rg_texture_replace(rg_device *dev, rg_texture *tex, uint32_t level, uint32_t slice, const uint32_t origin[3],
                        const uint32_t size[3], const void *bytes, uint32_t bytes_per_row, uint32_t bytes_per_image);
void rg_texture_read(rg_device *dev, rg_texture *tex, uint32_t level, uint32_t slice, const uint32_t origin[3],
                     const uint32_t size[3], void *bytes, uint32_t bytes_per_row, uint32_t bytes_per_image);
void rg_copy_texture(rg_device *dev, rg_texture *src, uint32_t src_slice, uint32_t src_level, const uint32_t src_origin[3],
                     const uint32_t size[3], rg_texture *dst, uint32_t dst_slice, uint32_t dst_level,
                     const uint32_t dst_origin[3]);

rg_sampler *rg_sampler_create(rg_device *dev, const rg_sampler_desc *desc);
void rg_sampler_destroy(rg_device *dev, rg_sampler *smp);

/* Compute bindings for textures. level < 0: every level (a sampled view); a storage image is one level. */
void rg_set_texture(rg_device *dev, uint32_t index, rg_texture *tex, int32_t level);
void rg_set_sampler(rg_device *dev, uint32_t index, rg_sampler *smp);
void rg_set_image(rg_device *dev, uint32_t index, rg_texture *tex, uint32_t level);

/* Blit encoder work on buffers (the a6xx 2D engine; freedreno falls back to the CPU only for what it cannot do).
 * Ordered with dispatches on the same context by freedreno's resource tracking. */
void rg_copy_buffer(rg_device *dev, rg_buffer *src, uint64_t src_offset, rg_buffer *dst, uint64_t dst_offset,
                    uint64_t size);
void rg_fill_buffer(rg_device *dev, rg_buffer *buf, uint64_t offset, uint64_t size, uint8_t value);

/* ---- render (M5) ---- */

/* the stages the rg_set_* calls bind into: the compute encoder binds CS, a render encoder VS|FS (a Vulkan
 * descriptor binding is visible to both stages; each stage's shader was compiled with the same slot numbers) */
enum { RG_STAGE_VS = 1, RG_STAGE_FS = 2, RG_STAGE_CS = 4 };
void rg_bind_stages(rg_device *dev, uint32_t mask);

typedef struct rg_shader rg_shader;
/* a vertex (stage 0) or fragment (stage 1) shader from metal2vulkan SPIR-V */
rg_shader *rg_shader_create(rg_device *dev, uint32_t stage, const uint32_t *words, uint32_t nwords, const char *entry,
                            const rg_spec *spec, uint32_t nspec, const rg_binding *bindings, uint32_t nbindings);
void rg_shader_destroy(rg_device *dev, rg_shader *sh);

/* a render pipeline's fixed-function state */
typedef struct rg_render_desc {
   uint32_t ncolor;
   uint32_t write_mask[8]; /* VkColorComponentFlags per color attachment */
} rg_render_desc;
typedef struct rg_render_state rg_render_state;
rg_render_state *rg_render_state_create(rg_device *dev, const rg_render_desc *desc);
void rg_render_state_destroy(rg_device *dev, rg_render_state *rs);

/* A render pass on one color attachment (a level/slice of a texture made with RENDER_TARGET usage): binds it, clears
 * it when `clear`, sets the viewport to the whole attachment. */
void rg_begin_render(rg_device *dev, rg_texture *color, uint32_t level, uint32_t slice, bool clear,
                     const double clear_color[4]);
/* MTLViewport (origin top-left, y down; Metal's clip space is y up, which this flips) */
void rg_set_viewport(rg_device *dev, double x, double y, double w, double h, double znear, double zfar);
void rg_bind_render(rg_device *dev, rg_shader *vs, rg_shader *fs, rg_render_state *rs);
/* mode: VkPrimitiveTopology */
void rg_draw(rg_device *dev, uint32_t mode, uint32_t first_vertex, uint32_t vertex_count, uint32_t instance_count,
             uint32_t base_instance);

/* Submit what was recorded since the last flush; the fence says when the GPU finished it. */
rg_fence *rg_flush(rg_device *dev);
bool rg_fence_wait(rg_device *dev, rg_fence *fence, uint64_t timeout_ns);
void rg_fence_destroy(rg_device *dev, rg_fence *fence);

#ifdef __cplusplus
}
#endif
#endif
