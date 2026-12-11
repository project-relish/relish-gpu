/*
 * relish_gallium: gallium freedreno (Darwin backend) behind the small C interface in relish_gallium.h, for the Metal
 * frontend. The shader path is M3's: metal2vulkan SPIR-V -> spirv_to_nir -> Vulkan set/binding lowered to gallium SSBO
 * and constant-buffer indices (push constants in constant buffer 0) -> ir3.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/macros.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/u_math.h"
#include "util/xmlconfig.h"

#include "relish_gallium.h"

struct renderonly;
struct pipe_screen *fd_screen_create(int fd, const struct pipe_screen_config *config, struct renderonly *ro);

static const driOptionDescription relish_driconf[] = {
#include "pipe-loader/driinfo_gallium.h"
#include "freedreno/driinfo_freedreno.h"
};

#define RG_MAX_CBUF 16
#define RG_CBUF_BYTES 4096
#define RG_MAX_BINDINGS 64

struct rg_device {
   struct pipe_screen *screen;
   struct pipe_context *ctx;
   driOptionCache driconf_info, driconf;
   /* Constant-buffer bytes (setBytes, push constants) live here: freedreno reads a user buffer when it emits the
    * dispatch, so the pointer it holds stays valid until the slot is set again. */
   uint8_t cbuf[3][RG_MAX_CBUF][RG_CBUF_BYTES] __attribute__((aligned(16)));
   /* which stages rg_set_* bind into (RG_STAGE_x): the compute encoder sets CS, a render encoder VS|FS */
   uint32_t stages;
   /* render state made once: no vertex elements (vertices are fetched by the shaders) */
   void *velems;
};

static const mesa_shader_stage rg_stages[3] = {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE};
/* each gallium stage in dev->stages: st its mesa_shader_stage, si its index in rg_stages (and its RG_STAGE_x bit) */
#define FOREACH_STAGE(dev, st, si)                                                                                   \
   for (unsigned si = 0, st##_done = 0; si < 3; si++, st##_done = 0)                                                \
      for (mesa_shader_stage st = rg_stages[si]; !st##_done && ((dev)->stages & (1u << si)); st##_done = 1)

struct rg_buffer {
   struct pipe_resource *res;
   struct pipe_transfer *transfer;
   void *map;
   uint64_t size;
};

struct rg_compute {
   void *cso;
   uint32_t block[3];
};

struct rg_fence {
   struct pipe_fence_handle *fence;
};

#define RG_MAX_VIEW_LEVELS 16

struct rg_texture {
   struct pipe_resource *res;
   uint32_t type;
   /* sampled views, made on first use: [0] every level, [1 + i] level i alone */
   struct pipe_sampler_view *views[1 + RG_MAX_VIEW_LEVELS];
};

struct rg_sampler {
   void *cso;
};

rg_device *
rg_device_create(void)
{
   rg_device *dev = calloc(1, sizeof(*dev));
   if (!dev)
      return NULL;
   glsl_type_singleton_init_or_ref();
   driParseOptionInfo(&dev->driconf_info, relish_driconf, ARRAY_SIZE(relish_driconf));
   struct pipe_screen_config config = {.options = &dev->driconf, .options_info = &dev->driconf_info};
   dev->screen = fd_screen_create(-1, &config, NULL);
   dev->ctx = dev->screen ? dev->screen->context_create(dev->screen, NULL, 0) : NULL;
   dev->stages = RG_STAGE_CS;
   if (!dev->ctx) {
      fprintf(stderr, "relish_gallium: no gallium screen/context (is sweetmtl=3 booted?)\n");
      if (dev->screen)
         dev->screen->destroy(dev->screen);
      glsl_type_singleton_decref();
      free(dev);
      return NULL;
   }
   return dev;
}

void
rg_device_destroy(rg_device *dev)
{
   if (!dev)
      return;
   if (dev->velems)
      dev->ctx->delete_vertex_elements_state(dev->ctx, dev->velems);
   dev->ctx->destroy(dev->ctx);
   dev->screen->destroy(dev->screen);
   driDestroyOptionInfo(&dev->driconf_info);
   glsl_type_singleton_decref();
   free(dev);
}

const char *
rg_device_name(rg_device *dev)
{
   return dev->screen->get_name(dev->screen);
}

rg_buffer *
rg_buffer_create(rg_device *dev, uint64_t size)
{
   rg_buffer *buf = calloc(1, sizeof(*buf));
   /* padded: metal2vulkan's descriptor ranges are at least 16 bytes and may reach the allocation padded to 16 */
   uint64_t alloc = align64(MAX2(size, 1), 256);
   buf->res = pipe_buffer_create(dev->screen, PIPE_BIND_SHADER_BUFFER | PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_STAGING,
                                 alloc);
   if (!buf->res) {
      free(buf);
      return NULL;
   }
   buf->size = size;
   /* Metal shared storage: one persistent, coherent CPU mapping for the buffer's life */
   buf->map = pipe_buffer_map_range(dev->ctx, buf->res, 0, alloc,
                                    PIPE_MAP_READ | PIPE_MAP_WRITE | PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT |
                                       PIPE_MAP_UNSYNCHRONIZED,
                                    &buf->transfer);
   if (!buf->map) {
      pipe_resource_reference(&buf->res, NULL);
      free(buf);
      return NULL;
   }
   return buf;
}

void *
rg_buffer_contents(rg_buffer *buf)
{
   return buf->map;
}

uint64_t
rg_buffer_size(rg_buffer *buf)
{
   return buf->size;
}

void
rg_buffer_destroy(rg_device *dev, rg_buffer *buf)
{
   if (!buf)
      return;
   if (buf->transfer)
      pipe_buffer_unmap(dev->ctx, buf->transfer);
   pipe_resource_reference(&buf->res, NULL);
   free(buf);
}

struct lower_data {
   const rg_binding *bindings;
   uint32_t n;
   bool failed;
};

/* vulkan_resource_index(set, binding, array) -> (gallium index + array, 0); reindex adds; load_vulkan_descriptor passes
 * the index through: what nir_lower_explicit_io's 32bit_index_offset format then reads as (block, offset) */
static bool
lower_vk_resources(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct lower_data *ld = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned set = nir_intrinsic_desc_set(intr), binding = nir_intrinsic_binding(intr), index = 0;
      for (unsigned i = 0; i < ld->n; i++) {
         if (ld->bindings[i].set == set && ld->bindings[i].binding == binding) {
            index = ld->bindings[i].index;
            break;
         }
      }
      nir_def *idx = nir_iadd_imm(b, intr->src[0].ssa, index);
      nir_def_replace(&intr->def, nir_vec2(b, idx, nir_imm_int(b, 0)));
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex: {
      nir_def *base = intr->src[0].ssa;
      nir_def *idx = nir_iadd(b, nir_channel(b, base, 0), intr->src[1].ssa);
      nir_def_replace(&intr->def, nir_vec2(b, idx, nir_channel(b, base, 1)));
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   default:
      return false;
   }
}

static const rg_binding *
find_binding(const struct lower_data *ld, const nir_variable *var)
{
   for (unsigned i = 0; i < ld->n; i++)
      if (ld->bindings[i].set == var->data.descriptor_set && ld->bindings[i].binding == var->data.binding)
         return &ld->bindings[i];
   return NULL;
}

/* the gallium index of a texture, sampler or image deref: the binding's index plus a constant array index */
static bool
deref_index(const struct lower_data *ld, nir_deref_instr *deref, const rg_binding **out, unsigned *index)
{
   unsigned offset = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false; /* dynamic indexing of texture arrays: not yet */
      offset = nir_src_as_uint(deref->arr.index);
   }
   nir_variable *var = nir_deref_instr_get_variable(deref);
   const rg_binding *bd = var ? find_binding(ld, var) : NULL;
   if (!bd)
      return false;
   *out = bd;
   *index = bd->index + offset;
   return true;
}

/* texture/sampler derefs -> texture_index/sampler_index; image_deref_* -> image_* with a constant index */
static bool
lower_textures(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_data *ld = data;
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      bool progress = false;
      for (int i = 0; i < (int)tex->num_srcs; i++) {
         nir_tex_src_type type = tex->src[i].src_type;
         if (type != nir_tex_src_texture_deref && type != nir_tex_src_sampler_deref)
            continue;
         const rg_binding *bd;
         unsigned index;
         if (!deref_index(ld, nir_src_as_deref(tex->src[i].src), &bd, &index)) {
            ld->failed = true;
            continue;
         }
         if (type == nir_tex_src_texture_deref) {
            tex->texture_index = index;
            if (bd->kind == RG_BIND_COMBINED)
               tex->sampler_index = index;
         } else {
            tex->sampler_index = index;
         }
         nir_tex_instr_remove_src(tex, i);
         i--;
         progress = true;
      }
      return progress;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_levels: {
      const rg_binding *bd;
      unsigned index;
      if (!deref_index(ld, nir_src_as_deref(intr->src[0]), &bd, &index)) {
         ld->failed = true;
         return false;
      }
      b->cursor = nir_before_instr(instr);
      nir_rewrite_image_intrinsic(intr, nir_imm_int(b, index), false);
      return true;
   }
   default:
      return false;
   }
}

static bool
lower_push_constants(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
   nir_def *v = nir_load_ubo(b, intr->def.num_components, intr->def.bit_size, nir_imm_int(b, 0), offset,
                             .align_mul = 4, .align_offset = 0, .range_base = 0, .range = ~0);
   nir_def_replace(&intr->def, v);
   return true;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   uint32_t comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   *size = comp_size * glsl_get_vector_elements(type);
   *align = comp_size;
}

/* metal2vulkan SPIR-V of one stage -> NIR in gallium's model (Vulkan set/binding -> gallium slots), not yet finalized */
static nir_shader *
compile_nir(rg_device *dev, mesa_shader_stage stage, const uint32_t *words, uint32_t nwords, const char *entry,
            const rg_spec *spec, uint32_t nspec, const rg_binding *bindings, uint32_t nbindings)
{
   static struct spirv_capabilities caps;
   memset(&caps, 1, sizeof(caps)); /* permissive: metal2vulkan declared what it uses for its profile */
   const struct spirv_to_nir_options options = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .global_addr_format = nir_address_format_64bit_global,
   };
   struct nir_spirv_specialization_entry entries[64];
   uint64_t values[64];
   if (nspec > 64 || nbindings > RG_MAX_BINDINGS)
      return NULL;
   for (uint32_t i = 0; i < nspec; i++) {
      values[i] = spec[i].value;
      entries[i] = (struct nir_spirv_specialization_entry){.id = spec[i].id, .size = spec[i].size, .data = (uint8_t *)&values[i]};
   }
   struct nir_spirv_specialization sp = {.num_entries = nspec, .entries = entries};
   struct pipe_screen *screen = dev->screen;
   nir_shader *nir = spirv_to_nir(words, nwords, &sp, stage, entry, &options, screen->nir_options[stage]);
   if (!nir)
      return NULL;

   struct lower_data ld = {bindings, nbindings, false};
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_memcpy);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_vk_resources, nir_metadata_control_flow, &ld);
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_textures, nir_metadata_control_flow, &ld);
   if (ld.failed) {
      fprintf(stderr, "relish_gallium: a texture, sampler or image the shader uses has no binding (or is indexed "
                      "dynamically)\n");
      ralloc_free(nir);
      return NULL;
   }
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_uniform | nir_var_image, NULL);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo, nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constants, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global, nir_address_format_64bit_global);
   if (stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
   NIR_PASS(_, nir, nir_opt_dce);

   unsigned ssbo = 0, cb = 1, tex = 0, img = 0;
   for (uint32_t i = 0; i < nbindings; i++) {
      switch (bindings[i].kind) {
      case RG_BIND_BUFFER:
         if (bindings[i].uniform)
            cb = MAX2(cb, bindings[i].index + 1);
         else
            ssbo = MAX2(ssbo, bindings[i].index + 1);
         break;
      case RG_BIND_IMAGE:
         img = MAX2(img, bindings[i].index + 1);
         break;
      default:
         tex = MAX2(tex, bindings[i].index + 1);
         break;
      }
   }
   nir->info.num_ssbos = ssbo;
   nir->info.num_ubos = cb;
   nir->info.num_textures = tex;
   nir->info.num_images = img;
   if (stage != MESA_SHADER_COMPUTE) {
      /* inputs and outputs keep metal2vulkan's locations (VARYING_SLOT_VAR0 + n, FRAG_RESULT_DATA0 + n), which
       * is how the vertex and fragment stages of a pipeline meet */
      nir_assign_io_var_locations(nir, nir_var_shader_in);
      nir_assign_io_var_locations(nir, nir_var_shader_out);
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (getenv("RG_PRINT_NIR"))
      nir_print_shader(nir, stdout);
   return nir;
}

rg_compute *
rg_compute_create(rg_device *dev, const uint32_t *words, uint32_t nwords, const char *entry, const rg_spec *spec,
                  uint32_t nspec, const rg_binding *bindings, uint32_t nbindings)
{
   struct pipe_screen *screen = dev->screen;
   nir_shader *nir = compile_nir(dev, MESA_SHADER_COMPUTE, words, nwords, entry, spec, nspec, bindings, nbindings);
   if (!nir)
      return NULL;
   rg_compute *cs = calloc(1, sizeof(*cs));
   cs->block[0] = nir->info.workgroup_size[0];
   cs->block[1] = nir->info.workgroup_size[1];
   cs->block[2] = nir->info.workgroup_size[2];
   screen->finalize_nir(screen, nir, true);
   struct pipe_compute_state state = {.ir_type = PIPE_SHADER_IR_NIR, .prog = nir, .static_shared_mem = nir->info.shared_size};
   cs->cso = dev->ctx->create_compute_state(dev->ctx, &state);
   if (!cs->cso) {
      free(cs);
      return NULL;
   }
   return cs;
}

void
rg_compute_block(rg_compute *cs, uint32_t block[3])
{
   memcpy(block, cs->block, sizeof(cs->block));
}

void
rg_compute_destroy(rg_device *dev, rg_compute *cs)
{
   if (!cs)
      return;
   dev->ctx->delete_compute_state(dev->ctx, cs->cso);
   free(cs);
}

void
rg_bind_compute(rg_device *dev, rg_compute *cs)
{
   dev->ctx->bind_compute_state(dev->ctx, cs ? cs->cso : NULL);
}

void
rg_set_ssbo(rg_device *dev, uint32_t index, rg_buffer *buf, uint64_t offset, uint64_t size, bool writable)
{
   struct pipe_shader_buffer sb = {.buffer = buf ? buf->res : NULL, .buffer_offset = (unsigned)offset,
                                   .buffer_size = (unsigned)size};
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_shader_buffers(dev->ctx, st, index, 1, &sb, writable ? 1 : 0);
}

void
rg_set_cbuf(rg_device *dev, uint32_t index, rg_buffer *buf, uint64_t offset, uint64_t size)
{
   struct pipe_constant_buffer cb = {.buffer = buf ? buf->res : NULL, .buffer_offset = (unsigned)offset,
                                     .buffer_size = (unsigned)size};
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_constant_buffer(dev->ctx, st, index, &cb);
}

void
rg_set_cbuf_bytes(rg_device *dev, uint32_t index, const void *bytes, uint32_t size)
{
   if (index >= RG_MAX_CBUF || size > RG_CBUF_BYTES)
      return;
   uint32_t padded = align(MAX2(size, 16), 16);
   FOREACH_STAGE (dev, st, si) {
      memcpy(dev->cbuf[si][index], bytes, size);
      memset(dev->cbuf[si][index] + size, 0, padded - size);
      struct pipe_constant_buffer cb = {.user_buffer = dev->cbuf[si][index], .buffer_size = padded};
      dev->ctx->set_constant_buffer(dev->ctx, st, index, &cb);
   }
}

void
rg_set_ssbo_bytes(rg_device *dev, uint32_t index, const void *bytes, uint32_t size)
{
   uint32_t padded = align(MAX2(size, 16), 16);
   struct pipe_resource *res = pipe_buffer_create(dev->screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_STREAM, padded);
   if (!res)
      return;
   dev->ctx->buffer_subdata(dev->ctx, res, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, 0, size, bytes);
   struct pipe_shader_buffer sb = {.buffer = res, .buffer_offset = 0, .buffer_size = padded};
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_shader_buffers(dev->ctx, st, index, 1, &sb, 0);
   pipe_resource_reference(&res, NULL);
}

void
rg_dispatch(rg_device *dev, const uint32_t groups[3], const uint32_t block[3])
{
   struct pipe_grid_info info = {0};
   info.work_dim = 3;
   memcpy(info.block, block, sizeof(info.block));
   memcpy(info.grid, groups, sizeof(info.grid));
   dev->ctx->launch_grid(dev->ctx, &info);
}

void
rg_copy_buffer(rg_device *dev, rg_buffer *src, uint64_t src_offset, rg_buffer *dst, uint64_t dst_offset, uint64_t size)
{
   if (!size)
      return;
   struct pipe_box box;
   u_box_1d((int)src_offset, (int)size, &box);
   dev->ctx->resource_copy_region(dev->ctx, dst->res, 0, (unsigned)dst_offset, 0, 0, src->res, 0, &box);
}

void
rg_fill_buffer(rg_device *dev, rg_buffer *buf, uint64_t offset, uint64_t size, uint8_t value)
{
   if (!size)
      return;
   /* the widest element the range allows: the 2D engine clears R32 a texel per 4 bytes */
   uint32_t v = value * 0x01010101u;
   int width = (offset % 4 == 0 && size % 4 == 0) ? 4 : (offset % 2 == 0 && size % 2 == 0) ? 2 : 1;
   dev->ctx->clear_buffer(dev->ctx, buf->res, (unsigned)offset, (unsigned)size, &v, width);
}

/* MTLPixelFormat -> pipe_format (the formats this layer maps so far) */
static enum pipe_format
mtl_format(uint32_t f)
{
   switch (f) {
   case 10: return PIPE_FORMAT_R8_UNORM;            /* R8Unorm */
   case 25: return PIPE_FORMAT_R16_FLOAT;           /* R16Float */
   case 30: return PIPE_FORMAT_R8G8_UNORM;          /* RG8Unorm */
   case 53: return PIPE_FORMAT_R32_UINT;            /* R32Uint */
   case 54: return PIPE_FORMAT_R32_SINT;            /* R32Sint */
   case 55: return PIPE_FORMAT_R32_FLOAT;           /* R32Float */
   case 65: return PIPE_FORMAT_R16G16_FLOAT;        /* RG16Float */
   case 70: return PIPE_FORMAT_R8G8B8A8_UNORM;      /* RGBA8Unorm */
   case 71: return PIPE_FORMAT_R8G8B8A8_SRGB;       /* RGBA8Unorm_sRGB */
   case 80: return PIPE_FORMAT_B8G8R8A8_UNORM;      /* BGRA8Unorm */
   case 81: return PIPE_FORMAT_B8G8R8A8_SRGB;       /* BGRA8Unorm_sRGB */
   case 90: return PIPE_FORMAT_R10G10B10A2_UNORM;   /* RGB10A2Unorm */
   case 105: return PIPE_FORMAT_R32G32_FLOAT;       /* RG32Float */
   case 115: return PIPE_FORMAT_R16G16B16A16_FLOAT; /* RGBA16Float */
   case 123: return PIPE_FORMAT_R32G32B32A32_UINT;  /* RGBA32Uint */
   case 125: return PIPE_FORMAT_R32G32B32A32_FLOAT; /* RGBA32Float */
   default: return PIPE_FORMAT_NONE;
   }
}

uint32_t
rg_format_bytes(uint32_t f)
{
   enum pipe_format pf = mtl_format(f);
   return pf == PIPE_FORMAT_NONE ? 0 : util_format_get_blocksize(pf);
}

rg_texture *
rg_texture_create(rg_device *dev, uint32_t mtl_pixel_format, uint32_t type, uint32_t width, uint32_t height,
                  uint32_t depth, uint32_t array_length, uint32_t mip_levels, uint32_t usage)
{
   enum pipe_format pf = mtl_format(mtl_pixel_format);
   if (pf == PIPE_FORMAT_NONE || !width || !height)
      return NULL;
   struct pipe_resource templ = {0};
   templ.format = pf;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = type == RG_TEX_3D ? MAX2(depth, 1) : 1;
   templ.array_size = type == RG_TEX_2D_ARRAY ? MAX2(array_length, 1) : 1;
   templ.last_level = mip_levels ? mip_levels - 1 : 0;
   templ.target = type == RG_TEX_3D ? PIPE_TEXTURE_3D : type == RG_TEX_2D_ARRAY ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
   templ.usage = PIPE_USAGE_DEFAULT;
   templ.bind = PIPE_BIND_SAMPLER_VIEW;
   if (usage & RG_USAGE_SHADER_WRITE)
      templ.bind |= PIPE_BIND_SHADER_IMAGE;
   if (usage & RG_USAGE_RENDER_TARGET)
      templ.bind |= PIPE_BIND_RENDER_TARGET;
   if (!dev->screen->is_format_supported(dev->screen, pf, templ.target, 0, 0, templ.bind))
      return NULL;
   rg_texture *tex = calloc(1, sizeof(*tex));
   tex->res = dev->screen->resource_create(dev->screen, &templ);
   if (!tex->res) {
      free(tex);
      return NULL;
   }
   tex->type = type;
   return tex;
}

void
rg_texture_destroy(rg_device *dev, rg_texture *tex)
{
   if (!tex)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(tex->views); i++)
      pipe_sampler_view_release_ptr(&tex->views[i]);
   pipe_resource_reference(&tex->res, NULL);
   free(tex);
}

/* a Metal (slice, origin, size) as a gallium box: an array slice is a z layer, a 3D texture's z is z */
static void
tex_box(const rg_texture *tex, uint32_t slice, const uint32_t origin[3], const uint32_t size[3], struct pipe_box *box)
{
   if (tex->type == RG_TEX_3D)
      u_box_3d(origin[0], origin[1], origin[2], size[0], size[1], size[2], box);
   else
      u_box_3d(origin[0], origin[1], slice, size[0], size[1], 1, box);
}

void
rg_texture_replace(rg_device *dev, rg_texture *tex, uint32_t level, uint32_t slice, const uint32_t origin[3],
                   const uint32_t size[3], const void *bytes, uint32_t bytes_per_row, uint32_t bytes_per_image)
{
   struct pipe_box box;
   tex_box(tex, slice, origin, size, &box);
   dev->ctx->texture_subdata(dev->ctx, tex->res, level, PIPE_MAP_WRITE, &box, bytes, bytes_per_row, bytes_per_image);
}

void
rg_texture_read(rg_device *dev, rg_texture *tex, uint32_t level, uint32_t slice, const uint32_t origin[3],
                const uint32_t size[3], void *bytes, uint32_t bytes_per_row, uint32_t bytes_per_image)
{
   struct pipe_box box;
   tex_box(tex, slice, origin, size, &box);
   struct pipe_transfer *t = NULL;
   const uint8_t *map = dev->ctx->texture_map(dev->ctx, tex->res, level, PIPE_MAP_READ, &box, &t);
   if (!map)
      return;
   const uint32_t row = util_format_get_stride(tex->res->format, box.width);
   const uint32_t rows = util_format_get_nblocksy(tex->res->format, box.height);
   for (int z = 0; z < box.depth; z++)
      for (uint32_t y = 0; y < rows; y++)
         memcpy((uint8_t *)bytes + z * bytes_per_image + y * bytes_per_row,
                map + z * t->layer_stride + y * t->stride, row);
   dev->ctx->texture_unmap(dev->ctx, t);
}

void
rg_copy_texture(rg_device *dev, rg_texture *src, uint32_t src_slice, uint32_t src_level, const uint32_t src_origin[3],
                const uint32_t size[3], rg_texture *dst, uint32_t dst_slice, uint32_t dst_level,
                const uint32_t dst_origin[3])
{
   struct pipe_box box;
   tex_box(src, src_slice, src_origin, size, &box);
   unsigned dz = dst->type == RG_TEX_3D ? dst_origin[2] : dst_slice;
   dev->ctx->resource_copy_region(dev->ctx, dst->res, dst_level, dst_origin[0], dst_origin[1], dz, src->res, src_level,
                                  &box);
}

rg_sampler *
rg_sampler_create(rg_device *dev, const rg_sampler_desc *d)
{
   static const unsigned wrap[] = {PIPE_TEX_WRAP_REPEAT, PIPE_TEX_WRAP_MIRROR_REPEAT, PIPE_TEX_WRAP_CLAMP_TO_EDGE,
                                   PIPE_TEX_WRAP_CLAMP_TO_BORDER, PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE};
   struct pipe_sampler_state st = {0};
   for (unsigned a = 0; a < 3; a++) {
      unsigned w = d->address[a] >= 0 && d->address[a] < 5 ? wrap[d->address[a]] : PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      if (a == 0)
         st.wrap_s = w;
      else if (a == 1)
         st.wrap_t = w;
      else
         st.wrap_r = w;
   }
   st.mag_img_filter = d->mag_filter == 1 ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   st.min_img_filter = d->min_filter == 1 ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   st.min_mip_filter = d->mipmap_mode == 1 ? PIPE_TEX_MIPFILTER_LINEAR : PIPE_TEX_MIPFILTER_NEAREST;
   st.lod_bias = d->lod_bias;
   st.min_lod = d->min_lod;
   st.max_lod = d->max_lod;
   st.max_anisotropy = d->max_anisotropy > 1 ? MIN2((unsigned)d->max_anisotropy, 16) : 0;
   if (d->compare >= 0) {
      st.compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE;
      st.compare_func = d->compare & 7; /* VkCompareOp and PIPE_FUNC_x share their order */
   }
   st.unnormalized_coords = d->unnormalized != 0;
   st.reduction_mode = d->reduction & 3;
   /* VkBorderColor: FLOAT/INT x TRANSPARENT_BLACK, OPAQUE_BLACK, OPAQUE_WHITE */
   st.border_color_is_integer = d->border_color & 1;
   float one = 1.0f;
   uint32_t ione = 1;
   switch (d->border_color >> 1) {
   case 1: /* opaque black */
      if (st.border_color_is_integer)
         st.border_color.ui[3] = ione;
      else
         st.border_color.f[3] = one;
      break;
   case 2: /* opaque white */
      for (unsigned c = 0; c < 4; c++) {
         if (st.border_color_is_integer)
            st.border_color.ui[c] = ione;
         else
            st.border_color.f[c] = one;
      }
      break;
   default:
      break;
   }
   rg_sampler *smp = calloc(1, sizeof(*smp));
   smp->cso = dev->ctx->create_sampler_state(dev->ctx, &st);
   if (!smp->cso) {
      free(smp);
      return NULL;
   }
   return smp;
}

void
rg_sampler_destroy(rg_device *dev, rg_sampler *smp)
{
   if (!smp)
      return;
   dev->ctx->delete_sampler_state(dev->ctx, smp->cso);
   free(smp);
}

static struct pipe_sampler_view *
texture_view(rg_device *dev, rg_texture *tex, int32_t level)
{
   unsigned slot = level < 0 ? 0 : 1 + MIN2((unsigned)level, RG_MAX_VIEW_LEVELS - 1);
   if (!tex->views[slot]) {
      struct pipe_sampler_view templ;
      u_sampler_view_default_template(&templ, tex->res, tex->res->format);
      if (level >= 0) {
         templ.u.tex.first_level = level;
         templ.u.tex.last_level = level;
      }
      tex->views[slot] = dev->ctx->create_sampler_view(dev->ctx, tex->res, &templ);
   }
   return tex->views[slot];
}

void
rg_set_texture(rg_device *dev, uint32_t index, rg_texture *tex, int32_t level)
{
   struct pipe_sampler_view *view = tex ? texture_view(dev, tex, level) : NULL;
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_sampler_views(dev->ctx, st, index, 1, 0, &view);
}

void
rg_set_sampler(rg_device *dev, uint32_t index, rg_sampler *smp)
{
   void *cso = smp ? smp->cso : NULL;
   FOREACH_STAGE (dev, st, si)
      dev->ctx->bind_sampler_states(dev->ctx, st, index, 1, &cso);
}

void
rg_set_image(rg_device *dev, uint32_t index, rg_texture *tex, uint32_t level)
{
   struct pipe_image_view iv = {0};
   if (tex) {
      iv.resource = tex->res;
      iv.format = tex->res->format;
      iv.access = PIPE_IMAGE_ACCESS_READ_WRITE;
      iv.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
      iv.u.tex.level = level;
      iv.u.tex.first_layer = 0;
      iv.u.tex.last_layer = tex->res->target == PIPE_TEXTURE_3D ? u_minify(tex->res->depth0, level) - 1
                                                                 : tex->res->array_size - 1;
   }
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_shader_images(dev->ctx, st, index, 1, 0, &iv);
}

void
rg_bind_stages(rg_device *dev, uint32_t mask)
{
   dev->stages = mask;
}

struct rg_shader {
   mesa_shader_stage stage;
   void *cso;
};

rg_shader *
rg_shader_create(rg_device *dev, uint32_t stage, const uint32_t *words, uint32_t nwords, const char *entry,
                 const rg_spec *spec, uint32_t nspec, const rg_binding *bindings, uint32_t nbindings)
{
   mesa_shader_stage st = stage == 0 ? MESA_SHADER_VERTEX : MESA_SHADER_FRAGMENT;
   nir_shader *nir = compile_nir(dev, st, words, nwords, entry, spec, nspec, bindings, nbindings);
   if (!nir)
      return NULL;
   dev->screen->finalize_nir(dev->screen, nir, true);
   struct pipe_shader_state state = {.type = PIPE_SHADER_IR_NIR, .ir.nir = nir};
   rg_shader *sh = calloc(1, sizeof(*sh));
   sh->stage = st;
   sh->cso = st == MESA_SHADER_VERTEX ? dev->ctx->create_vs_state(dev->ctx, &state)
                                      : dev->ctx->create_fs_state(dev->ctx, &state);
   if (!sh->cso) {
      free(sh);
      return NULL;
   }
   return sh;
}

void
rg_shader_destroy(rg_device *dev, rg_shader *sh)
{
   if (!sh)
      return;
   if (sh->stage == MESA_SHADER_VERTEX)
      dev->ctx->delete_vs_state(dev->ctx, sh->cso);
   else
      dev->ctx->delete_fs_state(dev->ctx, sh->cso);
   free(sh);
}

struct rg_render_state {
   void *rast, *blend, *dsa;
};

rg_render_state *
rg_render_state_create(rg_device *dev, const rg_render_desc *desc)
{
   struct pipe_rasterizer_state rs = {0};
   /* Vulkan's conventions, which metal2vulkan's shaders follow: depth 0..1, upper-left origin, pixel centers at
    * .5, the first vertex provoking */
   rs.clip_halfz = 1;
   rs.half_pixel_center = 1;
   rs.bottom_edge_rule = 0;
   rs.flatshade_first = 1;
   rs.depth_clip_near = 1;
   rs.depth_clip_far = 1;
   rs.cull_face = PIPE_FACE_NONE; /* Metal's default (setCullMode: comes later) */
   rs.fill_front = PIPE_POLYGON_MODE_FILL;
   rs.fill_back = PIPE_POLYGON_MODE_FILL;
   rs.point_size = 1.0f;
   rs.point_size_per_vertex = 1;
   rs.line_width = 1.0f;
   rs.point_quad_rasterization = 1;
   rs.front_ccw = 0;

   struct pipe_blend_state bs = {0};
   bs.independent_blend_enable = 1;
   for (unsigned i = 0; i < MIN2(desc->ncolor, 8); i++) {
      uint32_t m = desc->write_mask[i]; /* VK_COLOR_COMPONENT_R/G/B/A = 1/2/4/8, as PIPE_MASK_RGBA */
      bs.rt[i].colormask = m & 0xf;
   }

   struct pipe_depth_stencil_alpha_state dsa = {0};

   rg_render_state *r = calloc(1, sizeof(*r));
   r->rast = dev->ctx->create_rasterizer_state(dev->ctx, &rs);
   r->blend = dev->ctx->create_blend_state(dev->ctx, &bs);
   r->dsa = dev->ctx->create_depth_stencil_alpha_state(dev->ctx, &dsa);
   if (!dev->velems)
      dev->velems = dev->ctx->create_vertex_elements_state(dev->ctx, 0, NULL);
   return r;
}

void
rg_render_state_destroy(rg_device *dev, rg_render_state *r)
{
   if (!r)
      return;
   dev->ctx->delete_rasterizer_state(dev->ctx, r->rast);
   dev->ctx->delete_blend_state(dev->ctx, r->blend);
   dev->ctx->delete_depth_stencil_alpha_state(dev->ctx, r->dsa);
   free(r);
}

void
rg_set_viewport(rg_device *dev, double x, double y, double w, double h, double znear, double zfar)
{
   /* metal2vulkan's shaders are Vulkan's: y down in clip space; Metal's clip space is y up, so the viewport is
    * flipped, as a Vulkan consumer does with a negative height (y + h, -h) */
   struct pipe_viewport_state vp = {0};
   vp.scale[0] = w / 2;
   vp.translate[0] = x + w / 2;
   vp.scale[1] = -h / 2;
   vp.translate[1] = y + h / 2;
   vp.scale[2] = zfar - znear;
   vp.translate[2] = znear;
   vp.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   vp.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   vp.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   vp.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   dev->ctx->set_viewport_states(dev->ctx, 0, 1, &vp);
}

void
rg_begin_render(rg_device *dev, rg_texture *color, uint32_t level, uint32_t slice, bool clear,
                const double clear_color[4])
{
   struct pipe_framebuffer_state fb = {0};
   fb.width = u_minify(color->res->width0, level);
   fb.height = u_minify(color->res->height0, level);
   fb.layers = 1;
   fb.samples = 1;
   fb.nr_cbufs = 1;
   fb.cbufs[0].format = color->res->format;
   fb.cbufs[0].texture = color->res;
   fb.cbufs[0].level = level;
   fb.cbufs[0].first_layer = slice;
   fb.cbufs[0].last_layer = slice;
   dev->ctx->set_framebuffer_state(dev->ctx, &fb);
   dev->ctx->set_sample_mask(dev->ctx, ~0u);
   dev->ctx->set_min_samples(dev->ctx, 1);
   struct pipe_stencil_ref ref = {{0, 0}};
   dev->ctx->set_stencil_ref(dev->ctx, ref);
   struct pipe_blend_color bc = {{0, 0, 0, 0}};
   dev->ctx->set_blend_color(dev->ctx, &bc);
   rg_set_viewport(dev, 0, 0, fb.width, fb.height, 0, 1);
   if (clear) {
      union pipe_color_union c;
      for (unsigned i = 0; i < 4; i++)
         c.f[i] = (float)clear_color[i];
      dev->ctx->clear(dev->ctx, PIPE_CLEAR_COLOR0, 0, 0, NULL, &c, 0.0, 0);
   }
}

void
rg_bind_render(rg_device *dev, rg_shader *vs, rg_shader *fs, rg_render_state *rs)
{
   dev->ctx->bind_vs_state(dev->ctx, vs ? vs->cso : NULL);
   dev->ctx->bind_fs_state(dev->ctx, fs ? fs->cso : NULL);
   dev->ctx->bind_rasterizer_state(dev->ctx, rs->rast);
   dev->ctx->bind_blend_state(dev->ctx, rs->blend);
   dev->ctx->bind_depth_stencil_alpha_state(dev->ctx, rs->dsa);
   dev->ctx->bind_vertex_elements_state(dev->ctx, dev->velems);
}

void
rg_draw(rg_device *dev, uint32_t mode, uint32_t first_vertex, uint32_t vertex_count, uint32_t instance_count,
        uint32_t base_instance)
{
   static const enum mesa_prim prims[] = {MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
                                          MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, MESA_PRIM_TRIANGLE_FAN};
   if (mode >= ARRAY_SIZE(prims) || !vertex_count || !instance_count)
      return;
   struct pipe_draw_info info = {0};
   info.mode = prims[mode];
   info.instance_count = instance_count;
   info.start_instance = base_instance;
   struct pipe_draw_start_count_bias draw = {.start = first_vertex, .count = vertex_count, .index_bias = 0};
   dev->ctx->draw_vbo(dev->ctx, &info, 0, NULL, &draw, 1);
}

rg_fence *
rg_flush(rg_device *dev)
{
   rg_fence *f = calloc(1, sizeof(*f));
   dev->ctx->flush(dev->ctx, &f->fence, 0);
   return f;
}

bool
rg_fence_wait(rg_device *dev, rg_fence *fence, uint64_t timeout_ns)
{
   if (!fence || !fence->fence)
      return true;
   return dev->screen->fence_finish(dev->screen, dev->ctx, fence->fence, timeout_ns);
}

void
rg_fence_destroy(rg_device *dev, rg_fence *fence)
{
   if (!fence)
      return;
   dev->screen->fence_reference(dev->screen, &fence->fence, NULL);
   free(fence);
}
