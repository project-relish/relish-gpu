/*
 * relish_gallium: the narrow C interface the Metal frontend (Rust, relish-metal) uses to drive gallium freedreno on the
 * Darwin backend. Everything Metal-specific stays in Rust; this is buffers, shaders from
 * Metal's AIR, bindings, dispatches and submits. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#ifndef RELISH_GALLIUM_H
#define RELISH_GALLIUM_H
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rg_device rg_device;
typedef struct rg_shader rg_shader;
typedef struct rg_buffer rg_buffer;
typedef struct rg_compute rg_compute;
typedef struct rg_fence rg_fence;
typedef struct rg_texture rg_texture;

/* Texture types (MTLTextureType subset) */
/* 358: RG_TEX_CUBE (6 layers, a face each) and RG_TEX_CUBE_ARRAY (6 layers a cube) */
enum rg_texture_type { RG_TEX_2D = 0, RG_TEX_2D_ARRAY = 1, RG_TEX_3D = 2, RG_TEX_2D_MS = 3, RG_TEX_CUBE = 4, RG_TEX_CUBE_ARRAY = 5 };
/* Usage bits (MTLTextureUsage) */
enum { RG_USAGE_SHADER_READ = 1, RG_USAGE_SHADER_WRITE = 2, RG_USAGE_RENDER_TARGET = 4 };

/* A sampler: Vulkan sampler values (VkFilter, VkSamplerMipmapMode, VkSamplerAddressMode, VkBorderColor,
 * VkSamplerReductionMode), as metal/src/tables.rs makes them of an MTLSamplerDescriptor. compare < 0: none. */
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

/* linked-NIR cache hits and stores, ir3 variants created, ir3 disk cache hits, ns compiling, ns draws waited */
void rg_shader_stats(uint64_t out[6]);
void *rg_texture_resource(rg_texture *tex);
/* a function constant (MTLFunctionConstantValues) */
typedef struct rg_air_const {
   uint32_t index, supplied;
   uint64_t bits;
} rg_air_const;
/* 402: a [[visible]] function the pipeline links with a stage (MTLLinkedFunctions), under the name the stage calls it by */
typedef struct rg_air_linked {
   const char *name;
   const uint8_t *bc;
   size_t size;
   const rg_air_const *consts;
   uint32_t nconsts;
} rg_air_linked;
/* 416: what a tessellation pipeline's shaders depend on beside their functions: its MTLVertexDescriptor and tessellation state, in Metal's
 * numbers (MTLVertexFormat, MTLVertexStepFunction, MTLTessellationPartitionMode, MTLTessellationFactorStepFunction) */
typedef struct rg_air_tess_attr {
   uint32_t there, format, buffer, offset, stride, step, rate;
} rg_air_tess_attr;
typedef struct rg_air_tess {
   uint32_t partition, ccw, index_size, factor_step, scaled;
   float max_factor;
   rg_air_tess_attr attr[31];
} rg_air_tess;
/* a patch draw's own buffers: tessellation factors, patch indices, control point indices (NULL: none), at 64-aligned offsets */
typedef struct rg_tess_draw {
   rg_buffer *factors, *patches, *points;
   uint64_t factors_at, patches_at, points_at;
} rg_tess_draw;
void rg_set_tess(rg_device *dev, const rg_tess_draw *d);
#ifdef RELISH_OFFLINE
/* for the offline test (plugin_smoke.mm, fuzz), NULL otherwise: called before each draw. rg_bound says what a stage (0 vertex, 1 fragment) really
 * gets: constant buffer slot n's first byte (its address, and the CPU's view of it), and a texture slot's resource */
extern void (*rg_draw_hook)(rg_device *dev);
uint64_t rg_bound(rg_device *dev, unsigned stage, unsigned cbuf, const void **cpu);
const void *rg_bound_texture(rg_device *dev, unsigned stage, unsigned slot);
#endif
typedef struct rg_air_stage_in {
   const uint8_t *bc;
   size_t size;
   const char *entry;
   const rg_air_const *consts;
   uint32_t nconsts;
   uint32_t nlinked;
   const rg_air_linked *linked;
   const rg_air_tess *tess; /* 416: a post-tessellation vertex function's; NULL */
} rg_air_stage_in;
/* 403: a function's arguments for a pipeline's `reflection:`, specialized with its constants: JSON (air_reflect.h), or NULL with *why.
 * What air_module_describe says of a bare AIR module. Both are the caller's to free (free). No device, no lock. */
char *rg_air_reflect(const rg_air_stage_in *in, char *why, size_t whylen);
char *rg_air_describe(const uint8_t *bc, size_t size, char *why, size_t whylen);
/* AIR native layout (322): what a pipeline's AIR shaders read, by Metal index per stage (0 vertex, 1 fragment), so
 * the draw binds them itself: constant buffer n at gallium constant buffer 1 + n,
 * device buffer n at SSBO n, texture t at sampler view t, sampler s at sampler state s, image n at image n; each
 * buffer's offset remainder below 64 bytes in the push block (constant buffer 0) at stage * 128 + 4 * n. `fixed` holds
 * the gallium sampler states of the shaders' constexpr samplers (owned by the caller: rg_sampler_destroy). */
/* 406: a member of an argument buffer a shader reads: the buffer or texture or sampler whose handle lies at `offset` of the argument
 * buffer at Metal index `set` is wanted at index `index`, which no argument of the function itself has */
#define RG_AIR_MEMBERS 96
typedef struct rg_air_member {
   uint8_t kind; /* 0 buffer, 1 texture, 2 sampler */
   uint8_t set, index, pad;
   uint32_t offset;
} rg_air_member;
typedef struct rg_air_native {
   uint32_t cb[2], sb[2], tex[2], smp[2], img[2];
   uint32_t fbfetch;
   rg_sampler *fixed[2][16];
   /* 384: the Metal vertex attributes the shader reads (with the high bit of nlocs set: they are the vertex elements, by
    * rising index), which of them as floats, the color attachments it writes, RG_AIR_FACT_* */
   uint32_t attrs, attrs_float, colors, facts;
   uint8_t tex_from[2][32]; /* 393: the Metal texture in slot n of a stage (n itself, but for ones past 31) */
   uint8_t cb_from[2][16];  /* 402: the Metal buffer in constant buffer 1 + n of a stage (n itself, but for ones past 14) */
   uint32_t smp_compare[2]; /* 403: the samplers a stage samples with a comparison (sample_compare): their state must compare */
   uint32_t nmembers[2];
   rg_air_member members[2][RG_AIR_MEMBERS];
} rg_air_native;
enum { RG_AIR_FACT_DISCARD = 1, RG_AIR_FACT_SAMPLE_MASK = 2, RG_AIR_FACT_FS_WRITES = 4, RG_AIR_FACT_VS_WRITES = 8,
       /* 402: a stage compares buffer addresses: the push block goes on for 256 bytes with 32 bits of each bound buffer's, its offset
        * included, at 256 + stage * 128 + 4 * index; 0: nothing bound */
       RG_AIR_FACT_ADDRESSES = 16 };
/* a pipeline's shaders built or loaded on the calling thread, no driver lock needed, and kept under `key` (render.rs's hash of
 * everything given): 1 ready, -1 refused, *why says */
int rg_air_prepare(rg_device *dev, uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs, const uint32_t *locs,
                   uint32_t nlocs, char *why, size_t whylen);
/* under the driver lock, once rg_air_prepare said ready: the shaders of `key` made now, the caller's to destroy: 1, else -1 */
int rg_air_render(rg_device *dev, uint64_t key, rg_shader **vs_out, rg_shader **fs_out, rg_air_native *native);
/* COMPUTE (391): a Metal kernel from its AIR. Its resources get gallium slots in the order the
 * shader uses them (a pipeline has its own, unlike the render layout): constant buffer i + 1 holds Metal buffer cb[i],
 * SSBO i Metal buffer sb[i], view i texture tex[i], sampler i sampler smp[i] (0xff: the kernel's own, fixed[i], owned by
 * the caller), image i texture img[i]. Constant buffer 0 is an rg_air_cs_push. */
#define RG_AIR_CS_CB 14
#define RG_AIR_CS_SB 32
#define RG_AIR_CS_TEX 32
#define RG_AIR_CS_SMP 16
#define RG_AIR_CS_IMG 16
typedef struct rg_air_cs_info {
   uint32_t ncb, nsb, ntex, nsmp, nimg;
   uint8_t cb[RG_AIR_CS_CB], sb[RG_AIR_CS_SB], tex[RG_AIR_CS_TEX], smp[RG_AIR_CS_SMP], img[RG_AIR_CS_IMG];
   uint32_t sized;    /* a barrier or threadgroup memory: one state per threadgroup size */
   uint32_t tg_args;  /* 407: a bit for the Metal index of each threadgroup memory argument */
   uint32_t simd;     /* SIMD-group functions: 64 threads wide, as threadExecutionWidth says */
   uint32_t ib_stride; /* 392: bytes a pixel of its imageblock (threadgroup memory past the rest), 0 none */
   uint32_t addresses; /* 402: it compares buffer addresses (rg_air_cs_push.address) */
   uint32_t smp_compare; /* 403: the sampler slots it samples with a comparison */
   uint32_t nmembers;
   rg_air_member members[RG_AIR_MEMBERS];
   uint32_t grid; /* 408: it reads how large its grid is */
   uint32_t faces; /* 421: the texture slots that take a cube as the array of its faces (rg_set_texture's level -2) */
   rg_sampler *fixed[RG_AIR_CS_SMP];
} rg_air_cs_info;
typedef struct rg_air_cs_push {
   uint32_t cb_offset[16], sb_offset[32]; /* what is left of each buffer's offset below its binding's alignment */
   uint32_t size[4];    /* threads per threadgroup as dispatched (a group at the grid's edge may be smaller) */
   uint32_t groups[4];  /* threadgroups per grid */
   uint32_t threads[4]; /* threads per grid; [3] (408): not 0: groups times size instead, the groups being the GPU's to know */
   uint32_t base[4];    /* the first threadgroup of this part of the grid */
   uint32_t address[32]; /* 402, when asked for: 32 bits of each Metal buffer's address with its offset; 0: nothing bound */
} rg_air_cs_push;
typedef struct rg_air_kernel rg_air_kernel;
/* the kernel translated, or read from the cache, on the calling thread; no driver lock needed. NULL: refused, *why says */
rg_air_kernel *rg_air_kernel_create(rg_device *dev, const rg_air_stage_in *in, char *why, size_t whylen);
void rg_air_kernel_destroy(rg_air_kernel *k);
bool rg_air_kernel_is_sized(const rg_air_kernel *k);
/* under the driver lock: what the caller binds (makes the fixed samplers) */
void rg_air_kernel_info(rg_device *dev, const rg_air_kernel *k, rg_air_cs_info *out);
/* a state for a threadgroup size (ignored unless sized), the threadgroup arguments' lengths by Metal index (31, multiples of 16; NULL: none), and the images (a bit each) whose
 * texture is sRGB; NULL: ir3 refuses it. ib (392), for a kernel with an imageblock: its width and height, and those of the
 * part of it this group's threads cover */
rg_compute *rg_air_kernel_state(rg_device *dev, const rg_air_kernel *k, const uint32_t size[3], const uint32_t *tg_lens, uint32_t srgb,
                                const uint32_t ib[4]);
/* an image as the texture view it is: its own format (sRGB as linear), level and slices */
void rg_set_image_view(rg_device *dev, uint32_t index, rg_texture *tex);
bool rg_texture_is_srgb(rg_texture *tex);
rg_device *rg_device_create(void);
void rg_device_destroy(rg_device *dev);
const char *rg_device_name(rg_device *dev);

/* Buffers are CPU-visible (shared storage) and persistently mapped: rg_buffer_contents stays valid for their life. */
rg_buffer *rg_buffer_create(rg_device *dev, uint64_t size);
void *rg_buffer_contents(rg_buffer *buf);
/* The CPU may read the buffer (write: write it): waits for the GPU's work on it recorded or submitted so far, if any. */
void rg_buffer_cpu_sync(rg_device *dev, rg_buffer *buf, bool write);
uint64_t rg_buffer_size(rg_buffer *buf);
void rg_buffer_destroy(rg_device *dev, rg_buffer *buf);
/* A buffer over the caller's own pages (an IOSurface's memory, newBufferWithBytesNoCopy): ptr 4K aligned, size rounded
 * up to 4K must be the caller's. The caller keeps them mapped until the buffer is destroyed. The GPU maps them
 * non-cacheable, the CPU keeps its cacheable mapping: rg_cpu_cache_flush them after CPU writes, before GPU work reads
 * them, and after GPU work wrote them, before the CPU reads. NULL where the kernel or the address refuses. */
rg_buffer *rg_buffer_create_user(rg_device *dev, void *ptr, uint64_t size);
/* clean + invalidate the CPU's data caches over [ptr, ptr + size) (dc civac; then dsb) */
void rg_cpu_cache_flush(const void *ptr, uint64_t size);
/* the same over only the pages still mapped readable; returns the bytes skipped */
uint64_t rg_cpu_cache_flush_mapped(const void *ptr, uint64_t size);
/* every render pass in sysmem (bypass), none in GMEM tiles: a test switch (patch 0018) */
void rg_set_force_sysmem(bool on);
void rg_set_binning(bool on);
/* the pass's earlier writes visible to a framebuffer fetch (texture_barrier FRAMEBUFFER) */
void rg_fb_fetch_barrier(rg_device *dev);
/* a diagnostic: flush before sampling a texture over a buffer */
void rg_set_alias_sample_flush(bool on);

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
/* the earlier dispatches' writes finished and visible to the next one (before each Metal dispatch) */
void rg_dispatch_barrier(rg_device *dev);
void rg_dispatch(rg_device *dev, const uint32_t groups[3], const uint32_t block[3]);
/* 408: as many threadgroups as three words of a buffer say when the GPU gets there */
void rg_dispatch_indirect(rg_device *dev, rg_buffer *args, uint64_t offset, const uint32_t block[3]);

/* Textures. Formats are MTLPixelFormat values; rg_format_supported says which this layer maps (and its bytes per
 * pixel). Contents go in and out through gallium transfers, which wait for the GPU work that uses the texture. */
uint32_t rg_format_bytes(uint32_t mtl_pixel_format); /* 0: not supported */
void rg_format_block(uint32_t mtl_pixel_format, uint32_t *w, uint32_t *h);
rg_texture *rg_texture_create(rg_device *dev, uint32_t mtl_pixel_format, uint32_t type, uint32_t width, uint32_t height,
                              uint32_t depth, uint32_t array_length, uint32_t mip_levels, uint32_t usage,
                              uint32_t samples);
void rg_texture_destroy(rg_device *dev, rg_texture *tex);
/* A linear 2D texture over a buffer's memory at offset, rows bytes_per_row apart (one level, one slice): Metal's
 * textures over buffers and IOSurface planes. Both share the memory. NULL where the a6xx cannot use the layout: rows
 * must be 64-byte aligned for 1-4 byte texels (128 for 8, 256 for 16), and it must fit in the buffer. */
rg_texture *rg_texture_over_buffer(rg_device *dev, rg_buffer *buf, uint32_t mtl_pixel_format, uint32_t width,
                                   uint32_t height, uint64_t offset, uint32_t bytes_per_row, uint32_t usage);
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
/* The rg_copy_buffer calls between true and false go to the GPU together; nothing but copies in between. */
void rg_copy_run(rg_device *dev, bool on);
void rg_fill_buffer(rg_device *dev, rg_buffer *buf, uint64_t offset, uint64_t size, uint8_t value);

/* ---- render (M5) ---- */

/* the stages the rg_set_* calls bind into: the compute encoder binds CS, a render encoder VS or FS */
enum { RG_STAGE_VS = 1, RG_STAGE_FS = 2, RG_STAGE_CS = 4, RG_STAGE_DS = 8, RG_STAGE_HS = 16 }; /* DS, HS (416): domain, hull */
void rg_bind_stages(rg_device *dev, uint32_t mask);

void rg_shader_destroy(rg_device *dev, rg_shader *sh);

/* a render pipeline's fixed-function state: Vulkan values (VkBlendFactor, VkBlendOp, VkColorComponentFlags) */
typedef struct rg_blend_rt {
   uint32_t enable;
   int32_t src_color, dst_color, color_op, src_alpha, dst_alpha, alpha_op;
   uint32_t write_mask;
} rg_blend_rt;
typedef struct rg_render_desc {
   uint32_t ncolor;
   rg_blend_rt rt[8];
} rg_render_desc;
typedef struct rg_render_state rg_render_state;
rg_render_state *rg_render_state_create(rg_device *dev, const rg_render_desc *desc);
void rg_render_state_destroy(rg_device *dev, rg_render_state *rs);

/* MTLDepthStencilState: MTLCompareFunction and MTLStencilOperation values */
typedef struct rg_stencil_face {
   uint32_t compare, fail_op, depth_fail_op, pass_op, read_mask, write_mask;
} rg_stencil_face;
typedef struct rg_dsa_desc {
   uint32_t depth_compare, depth_write;
   uint32_t stencil; /* front/back given */
   rg_stencil_face front, back;
} rg_dsa_desc;
typedef struct rg_dsa rg_dsa;
rg_dsa *rg_dsa_create(rg_device *dev, const rg_dsa_desc *desc);
void rg_dsa_destroy(rg_device *dev, rg_dsa *dsa);
void rg_bind_dsa(rg_device *dev, rg_dsa *dsa); /* NULL: depth and stencil off (Metal's default) */
void rg_set_stencil_ref(rg_device *dev, uint32_t front, uint32_t back);
void rg_set_blend_color(rg_device *dev, const float rgba[4]);

/* the encoder's rasterizer state: MTLCullMode (0 none, 1 front, 2 back), MTLWinding (0 clockwise, 1 ccw),
 * MTLTriangleFillMode (0 fill, 1 lines), MTLDepthClipMode (0 clip, 1 clamp) */
void rg_set_raster(rg_device *dev, uint32_t cull, uint32_t winding, uint32_t fill, uint32_t depth_clamp);
/* setDepthBias:slopeScale:clamp:, used by the next rg_set_raster (a pass starts with none) */
void rg_set_depth_bias(rg_device *dev, float bias, float slope, float clamp);
/* What Metal's private OpenGL state changes in a pass (iOS's OpenGL ES on Metal); a pass starts with none of it. Set it before
 * rg_set_raster, rg_bind_dsa, viewports and scissors, which read it. */
#define RG_GL_POINT_FLIP 1u     /* [[point_coord]] counts from the bottom (pointCoordYFlipEnabled) */
#define RG_GL_PROVOKING_LAST 2u /* a flat varying is the primitive's last vertex's (setProvokingVertexMode:1) */
#define RG_GL_CLIP_Z 8u         /* clip space's z runs from -w to w (openGLModeEnabled); the viewport takes it to 0..1 */
#define RG_GL_NO_RESTART 4u     /* the all-ones index is a vertex (setPrimitiveRestartEnabled:NO) */
typedef struct rg_gl {
   uint32_t flags;
   uint32_t alpha_func; /* 0: no alpha test, else MTLCompareFunction + 1 */
   float alpha_ref;
   uint32_t invert; /* the target's height when its rows are stored bottom up (yInvert), else 0 */
} rg_gl;
void rg_set_gl(rg_device *dev, const rg_gl *gl);

/* A render pass: one color attachment (may be NULL), an optional depth/stencil attachment; each cleared or not.
 * Sets the viewport and scissor to the whole pass and the default rasterizer and depth/stencil state. */
typedef struct rg_pass_color {
   rg_texture *texture; /* NULL: no attachment at this index */
   uint32_t level, slice, clear;
   double clear_color[4];
   rg_texture *resolve; /* multisample resolve target (MTLStoreActionMultisampleResolve), or NULL */
   uint32_t resolve_level, resolve_slice, resolve_flip; /* flip: into it upside down (OpenGL's yInvert) */
} rg_pass_color;
typedef struct rg_pass_desc {
   uint32_t ncolor;
   rg_pass_color color[8];
   rg_texture *depth;
   uint32_t depth_level, depth_slice, depth_clear, stencil_clear;
   double clear_depth;
   uint32_t clear_stencil;
   rg_texture *stencil; /* the stencil attachment when it is a texture of its own (Depth32Float + Stencil8), or NULL */
} rg_pass_desc;
void rg_begin_render(rg_device *dev, const rg_pass_desc *pass);
/* the end of the pass: multisample resolves */
void rg_end_render(rg_device *dev);
/* MTLViewport (origin top-left, y down; Metal's clip space is y up, which this flips) */
void rg_set_viewport(rg_device *dev, double x, double y, double w, double h, double znear, double zfar);
/* MTLScissorRect */
void rg_set_scissor(rg_device *dev, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
/* setViewports:count: / setScissorRects:count:: the viewport or scissor of one index (below 16) */
void rg_set_viewport_index(rg_device *dev, uint32_t index, double x, double y, double w, double h, double znear,
                           double zfar);
void rg_set_scissor_index(rg_device *dev, uint32_t index, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
/* Vertex fetch (a pipeline's vertex descriptor). mtl_format: MTLVertexFormat; the attributes feed the vertex shader's
 * inputs in location order. */
typedef struct rg_vertex_attr {
   uint32_t location, binding, offset, mtl_format;
} rg_vertex_attr;
/* 402: whether MTLVertexFormat f can be fetched, and what the fetch gives: 0 floats, 1 unsigned, 2 signed integers; -1: no */
int rg_vertex_format_class(rg_device *dev, uint32_t mtl_format);
typedef struct rg_vertex_binding {
   uint32_t binding, stride, per_instance, divisor;
} rg_vertex_binding;
typedef struct rg_velems rg_velems;
rg_velems *rg_velems_create(rg_device *dev, const rg_vertex_attr *attrs, uint32_t nattrs,
                            const rg_vertex_binding *bindings, uint32_t nbindings);
void rg_velems_destroy(rg_device *dev, rg_velems *ve);
/* vertex buffer slots 0..count-1: a buffer at an offset, or bytes (setVertexBytes) copied into a new buffer */
typedef struct rg_vb {
   rg_buffer *buffer;
   uint64_t offset;
   const void *bytes;
   uint32_t size;
} rg_vb;
void rg_set_vertex_buffers(rg_device *dev, uint32_t count, const rg_vb *vbs);
/* velems NULL: no fixed-function vertex fetch */
void rg_bind_render(rg_device *dev, rg_shader *vs, rg_shader *fs, rg_render_state *rs, rg_velems *velems);
/* mode: VkPrimitiveTopology */
void rg_draw(rg_device *dev, uint32_t mode, uint32_t first_vertex, uint32_t vertex_count, uint32_t instance_count,
             uint32_t base_instance);
/* draws whose arguments the GPU reads (MTLDrawPrimitivesIndirectArguments / MTLDrawIndexedPrimitivesIndirectArguments
 * layouts); indices NULL for the non-indexed form; the arguments count from index first_index of the buffer */
void rg_draw_indirect(rg_device *dev, uint32_t mode, rg_buffer *args, uint64_t offset, uint32_t draw_count, uint32_t stride,
                      rg_buffer *indices, uint32_t index_size, uint32_t first_index);
/* index_size 2 or 4; first_index counts indices from the buffer's start */
void rg_draw_indexed(rg_device *dev, uint32_t mode, rg_buffer *indices, uint32_t index_size, uint32_t first_index,
                     uint32_t index_count, int32_t base_vertex, uint32_t instance_count, uint32_t base_instance);

/* Submit what was recorded since the last flush; the fence says when the GPU finished it. */
rg_fence *rg_flush(rg_device *dev);
bool rg_fence_wait(rg_device *dev, rg_fence *fence, uint64_t timeout_ns);
bool rg_fence_wait_detached(rg_device *dev, rg_fence *fence, uint64_t timeout_ns);
void rg_fence_destroy(rg_device *dev, rg_fence *fence);

#define RG_DEVICE_LIMITS 15
void rg_device_limits(rg_device *dev, uint32_t out[RG_DEVICE_LIMITS]);

/* texture views, descriptor swizzles, mipmap generation (M5 batch, 2026-12-11) */
rg_texture *rg_texture_view(rg_device *dev, rg_texture *src, uint32_t mtl_pixel_format, uint32_t type, uint32_t first_level,
                            uint32_t levels, uint32_t first_slice, uint32_t slices, const uint32_t swizzle[4]);
void rg_texture_set_swizzle(rg_device *dev, rg_texture *tex, const uint32_t swizzle[4]);
bool rg_generate_mipmaps(rg_device *dev, rg_texture *tex);

#ifdef __cplusplus
}
#endif
#endif
