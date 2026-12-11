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
   /* render state made once: no vertex elements (vertices are fetched by the shaders), depth/stencil off, the
    * rasterizer states by their Metal settings (rg_set_raster) */
   void *velems;
   void *dsa_off;
   void *rast[64];
   /* the current render pass: its sample count (the rasterizer's multisample bit) and its resolves */
   uint32_t pass_samples;
   struct {
      struct pipe_resource *src, *dst;
      uint32_t src_level, src_slice, dst_level, dst_slice;
   } resolve[8];
   uint32_t nresolve;
};

/* RG_DEBUG, read once (several of its prints sit on per-draw paths) */
static bool
rg_debug(void)
{
   static int on = -1;
   if (on < 0)
      on = getenv("RG_DEBUG") != NULL;
   return on;
}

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
   if (dev->dsa_off)
      dev->ctx->delete_depth_stencil_alpha_state(dev->ctx, dev->dsa_off);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->rast); i++)
      if (dev->rast[i])
         dev->ctx->delete_rasterizer_state(dev->ctx, dev->rast[i]);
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
   buf->res = pipe_buffer_create(dev->screen,
                                 PIPE_BIND_SHADER_BUFFER | PIPE_BIND_CONSTANT_BUFFER | PIPE_BIND_VERTEX_BUFFER |
                                    PIPE_BIND_INDEX_BUFFER,
                                 PIPE_USAGE_STAGING,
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

rg_buffer *
rg_buffer_create_user(rg_device *dev, void *ptr, uint64_t size)
{
   if (!dev->screen->resource_from_user_memory || !ptr || ((uintptr_t)ptr & 4095) || !size || size > UINT32_MAX)
      return NULL;
   struct pipe_resource templ = {0};
   templ.target = PIPE_BUFFER;
   templ.format = PIPE_FORMAT_R8_UNORM;
   templ.width0 = (uint32_t)size;
   templ.height0 = 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.usage = PIPE_USAGE_STAGING;
   templ.bind = PIPE_BIND_SHADER_BUFFER | PIPE_BIND_CONSTANT_BUFFER | PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER;
   rg_buffer *buf = calloc(1, sizeof(*buf));
   buf->res = dev->screen->resource_from_user_memory(dev->screen, &templ, ptr);
   if (!buf->res) {
      free(buf);
      return NULL;
   }
   buf->size = size;
   buf->map = ptr;            /* the caller's mapping: no transfer of ours */
   return buf;
}

void
rg_cpu_cache_flush(const void *ptr, uint64_t size)
{
   /* 64 bytes: the SM8150's (Kryo 485, Cortex-A76/A55) data cache line. Not read from CTR_EL0: this kernel does not
    * let EL0 read it (SCTLR_EL1.UCT clear), and the mrs was a SIGILL (surftest, 2026-12-11). dc civac itself is
    * allowed at EL0 (the turnip v2test cleans imports the same way). */
   const uintptr_t line = 64;
   uintptr_t p = (uintptr_t)ptr & ~(line - 1), end = (uintptr_t)ptr + size;
   for (; p < end; p += line)
      __asm__ volatile("dc civac, %0" ::"r"(p) : "memory");
   __asm__ volatile("dsb sy" ::: "memory");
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
   /* gather_info leaves textures_used/samplers_used to the frontend (GL's linker, tgsi_to_nir, turnip). ir3 sizes
    * the stage's texture/sampler count (SP_xS_CONFIG NTEX/NSAMP) from textures_used: left empty, a fragment
    * shader's getsize/getinfo/isam/sam all read nothing (compute happened to work without it) */
   BITSET_ZERO(nir->info.textures_used);
   BITSET_ZERO(nir->info.textures_used_by_txf);
   BITSET_ZERO(nir->info.samplers_used);
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *t = nir_instr_as_tex(instr);
            BITSET_SET(nir->info.textures_used, t->texture_index);
            if (t->op == nir_texop_txf || t->op == nir_texop_txf_ms)
               BITSET_SET(nir->info.textures_used_by_txf, t->texture_index);
            if (nir_tex_instr_need_sampler(t))
               BITSET_SET(nir->info.samplers_used, t->sampler_index);
         }
      }
   }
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
   case 250: return PIPE_FORMAT_Z16_UNORM;           /* Depth16Unorm */
   case 252: return PIPE_FORMAT_Z32_FLOAT;           /* Depth32Float */
   case 253: return PIPE_FORMAT_S8_UINT;             /* Stencil8 */
   case 255: return PIPE_FORMAT_Z24_UNORM_S8_UINT;   /* Depth24Unorm_Stencil8 */
   case 260: return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT; /* Depth32Float_Stencil8 */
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
                  uint32_t depth, uint32_t array_length, uint32_t mip_levels, uint32_t usage, uint32_t samples)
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
   if (samples > 1) {
      templ.nr_samples = samples;
      templ.nr_storage_samples = samples;
      templ.last_level = 0;
   }
   templ.bind = PIPE_BIND_SAMPLER_VIEW;
   if (usage & RG_USAGE_SHADER_WRITE)
      templ.bind |= PIPE_BIND_SHADER_IMAGE;
   if (usage & RG_USAGE_RENDER_TARGET)
      templ.bind |= util_format_is_depth_or_stencil(pf) ? PIPE_BIND_DEPTH_STENCIL : PIPE_BIND_RENDER_TARGET;
   if (!dev->screen->is_format_supported(dev->screen, pf, templ.target, templ.nr_samples, templ.nr_storage_samples,
                                         templ.bind))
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

/* Mesa patch 0013 (freedreno_resource.c) */
struct pipe_resource *relish_fd_texture_over_buffer(struct pipe_screen *pscreen, struct pipe_resource *pbuf,
                                                    const struct pipe_resource *tmpl, uint32_t offset, uint32_t pitch);

rg_texture *
rg_texture_over_buffer(rg_device *dev, rg_buffer *buf, uint32_t mtl_pixel_format, uint32_t width, uint32_t height,
                       uint64_t offset, uint32_t bytes_per_row, uint32_t usage)
{
   enum pipe_format pf = mtl_format(mtl_pixel_format);
   if (!buf || pf == PIPE_FORMAT_NONE || util_format_is_depth_or_stencil(pf) || !width || !height ||
       offset > UINT32_MAX)
      return NULL;
   struct pipe_resource templ = {0};
   templ.format = pf;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.target = PIPE_TEXTURE_2D;
   templ.usage = PIPE_USAGE_DEFAULT;
   templ.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
   if (usage & RG_USAGE_SHADER_WRITE)
      templ.bind |= PIPE_BIND_SHADER_IMAGE;
   if (usage & RG_USAGE_RENDER_TARGET)
      templ.bind |= PIPE_BIND_RENDER_TARGET;
   if (!dev->screen->is_format_supported(dev->screen, pf, templ.target, 0, 0, templ.bind & ~PIPE_BIND_LINEAR))
      return NULL;
   struct pipe_resource *res = relish_fd_texture_over_buffer(dev->screen, buf->res, &templ, (uint32_t)offset,
                                                              bytes_per_row);
   if (!res) {
      if (rg_debug())
         fprintf(stderr, "rg: texture over buffer refused: format %u %ux%u offset %llu row %u\n", mtl_pixel_format,
                 width, height, (unsigned long long)offset, bytes_per_row);
      return NULL;
   }
   rg_texture *tex = calloc(1, sizeof(*tex));
   tex->res = res;
   tex->type = RG_TEX_2D;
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
   if (rg_debug())
      fprintf(stderr, "rg: set_texture stages 0x%x index %u view %p res %p fmt %u target %u level %d\n", dev->stages, index,
              (void *)view, tex ? (void *)tex->res : NULL, view ? (unsigned)view->format : 0,
              view ? (unsigned)view->target : 0, level);
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_sampler_views(dev->ctx, st, index, 1, 0, &view);
}

void
rg_set_sampler(rg_device *dev, uint32_t index, rg_sampler *smp)
{
   void *cso = smp ? smp->cso : NULL;
   if (rg_debug())
      fprintf(stderr, "rg: set_sampler stages 0x%x index %u cso %p\n", dev->stages, index, cso);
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
   void *blend;
};

static unsigned
pipe_blendfactor(int32_t f)
{
   static const unsigned map[] = {
      PIPE_BLENDFACTOR_ZERO,          PIPE_BLENDFACTOR_ONE,           PIPE_BLENDFACTOR_SRC_COLOR,
      PIPE_BLENDFACTOR_INV_SRC_COLOR, PIPE_BLENDFACTOR_DST_COLOR,     PIPE_BLENDFACTOR_INV_DST_COLOR,
      PIPE_BLENDFACTOR_SRC_ALPHA,     PIPE_BLENDFACTOR_INV_SRC_ALPHA, PIPE_BLENDFACTOR_DST_ALPHA,
      PIPE_BLENDFACTOR_INV_DST_ALPHA, PIPE_BLENDFACTOR_CONST_COLOR,   PIPE_BLENDFACTOR_INV_CONST_COLOR,
      PIPE_BLENDFACTOR_CONST_ALPHA,   PIPE_BLENDFACTOR_INV_CONST_ALPHA, PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
      PIPE_BLENDFACTOR_SRC1_COLOR,    PIPE_BLENDFACTOR_INV_SRC1_COLOR, PIPE_BLENDFACTOR_SRC1_ALPHA,
      PIPE_BLENDFACTOR_INV_SRC1_ALPHA,
   };
   return f >= 0 && f < (int32_t)ARRAY_SIZE(map) ? map[f] : PIPE_BLENDFACTOR_ONE;
}

static unsigned
pipe_blendop(int32_t op)
{
   static const unsigned map[] = {PIPE_BLEND_ADD, PIPE_BLEND_SUBTRACT, PIPE_BLEND_REVERSE_SUBTRACT, PIPE_BLEND_MIN,
                                  PIPE_BLEND_MAX};
   return op >= 0 && op < (int32_t)ARRAY_SIZE(map) ? map[op] : PIPE_BLEND_ADD;
}

rg_render_state *
rg_render_state_create(rg_device *dev, const rg_render_desc *desc)
{
   struct pipe_blend_state bs = {0};
   bs.independent_blend_enable = 1;
   /* the last render target index: drivers (freedreno's fd6_blend) set up render targets 0..max_rt only */
   bs.max_rt = desc->ncolor ? MIN2(desc->ncolor, 8) - 1 : 0;
   for (unsigned i = 0; i < MIN2(desc->ncolor, 8); i++) {
      const rg_blend_rt *rt = &desc->rt[i];
      bs.rt[i].colormask = rt->write_mask & 0xf; /* VK_COLOR_COMPONENT_R/G/B/A = 1/2/4/8, as PIPE_MASK_RGBA */
      bs.rt[i].blend_enable = rt->enable != 0;
      bs.rt[i].rgb_func = pipe_blendop(rt->color_op);
      bs.rt[i].rgb_src_factor = pipe_blendfactor(rt->src_color);
      bs.rt[i].rgb_dst_factor = pipe_blendfactor(rt->dst_color);
      bs.rt[i].alpha_func = pipe_blendop(rt->alpha_op);
      bs.rt[i].alpha_src_factor = pipe_blendfactor(rt->src_alpha);
      bs.rt[i].alpha_dst_factor = pipe_blendfactor(rt->dst_alpha);
   }
   if (rg_debug()) {
      fprintf(stderr, "relish_gallium: blend state, %u color attachments:", desc->ncolor);
      for (unsigned i = 0; i < MIN2(desc->ncolor, 8); i++)
         fprintf(stderr, " [%u mask %x blend %u]", i, bs.rt[i].colormask, bs.rt[i].blend_enable);
      fprintf(stderr, "\n");
   }
   rg_render_state *r = calloc(1, sizeof(*r));
   r->blend = dev->ctx->create_blend_state(dev->ctx, &bs);
   if (!dev->velems)
      dev->velems = dev->ctx->create_vertex_elements_state(dev->ctx, 0, NULL);
   return r;
}

void
rg_render_state_destroy(rg_device *dev, rg_render_state *r)
{
   if (!r)
      return;
   dev->ctx->delete_blend_state(dev->ctx, r->blend);
   free(r);
}

/* MTLStencilOperation -> PIPE_STENCIL_OP */
static unsigned
pipe_stencil_op(uint32_t op)
{
   static const unsigned map[] = {PIPE_STENCIL_OP_KEEP,      PIPE_STENCIL_OP_ZERO,      PIPE_STENCIL_OP_REPLACE,
                                  PIPE_STENCIL_OP_INCR,      PIPE_STENCIL_OP_DECR,      PIPE_STENCIL_OP_INVERT,
                                  PIPE_STENCIL_OP_INCR_WRAP, PIPE_STENCIL_OP_DECR_WRAP};
   return op < ARRAY_SIZE(map) ? map[op] : PIPE_STENCIL_OP_KEEP;
}

struct rg_dsa {
   void *cso;
};

rg_dsa *
rg_dsa_create(rg_device *dev, const rg_dsa_desc *d)
{
   struct pipe_depth_stencil_alpha_state st = {0};
   /* MTLCompareFunction and PIPE_FUNC_x share their order (never, less, equal, lequal, greater, notequal,
    * gequal, always); Metal tests depth always (an Always test without writes is the same as off) */
   st.depth_enabled = !(d->depth_compare == 7 && !d->depth_write);
   st.depth_func = d->depth_compare & 7;
   st.depth_writemask = d->depth_write != 0;
   if (d->stencil) {
      const rg_stencil_face *f[2] = {&d->front, &d->back};
      for (unsigned i = 0; i < 2; i++) {
         st.stencil[i].enabled = 1;
         st.stencil[i].func = f[i]->compare & 7;
         st.stencil[i].fail_op = pipe_stencil_op(f[i]->fail_op);
         st.stencil[i].zfail_op = pipe_stencil_op(f[i]->depth_fail_op);
         st.stencil[i].zpass_op = pipe_stencil_op(f[i]->pass_op);
         st.stencil[i].valuemask = f[i]->read_mask & 0xff;
         st.stencil[i].writemask = f[i]->write_mask & 0xff;
      }
   }
   rg_dsa *dsa = calloc(1, sizeof(*dsa));
   dsa->cso = dev->ctx->create_depth_stencil_alpha_state(dev->ctx, &st);
   return dsa;
}

void
rg_dsa_destroy(rg_device *dev, rg_dsa *dsa)
{
   if (!dsa)
      return;
   dev->ctx->delete_depth_stencil_alpha_state(dev->ctx, dsa->cso);
   free(dsa);
}

void
rg_bind_dsa(rg_device *dev, rg_dsa *dsa)
{
   if (!dsa) {
      if (!dev->dsa_off) {
         struct pipe_depth_stencil_alpha_state off = {0};
         dev->dsa_off = dev->ctx->create_depth_stencil_alpha_state(dev->ctx, &off);
      }
      dev->ctx->bind_depth_stencil_alpha_state(dev->ctx, dev->dsa_off);
   } else {
      dev->ctx->bind_depth_stencil_alpha_state(dev->ctx, dsa->cso);
   }
}

void
rg_set_stencil_ref(rg_device *dev, uint32_t front, uint32_t back)
{
   struct pipe_stencil_ref ref = {{front & 0xff, back & 0xff}};
   dev->ctx->set_stencil_ref(dev->ctx, ref);
}

void
rg_set_blend_color(rg_device *dev, const float rgba[4])
{
   struct pipe_blend_color bc;
   memcpy(bc.color, rgba, sizeof(bc.color));
   dev->ctx->set_blend_color(dev->ctx, &bc);
}

/* Front faces. Metal's winding maps to gallium's front_ccw as it is: gallium decides the winding with the viewport's
 * y flip taken into account (relish-metalbench's rcull: clockwise in Metal's y-up clip space is front by default,
 * as on Apple GPUs). RG_WINDING_FLIP 1 inverts it. */
#ifndef RG_WINDING_FLIP
#define RG_WINDING_FLIP 0
#endif

void
rg_set_raster(rg_device *dev, uint32_t cull, uint32_t winding, uint32_t fill, uint32_t depth_clamp)
{
   unsigned ms = dev->pass_samples > 1;
   unsigned key = (cull & 3) | (winding & 1) << 2 | (fill & 1) << 3 | (depth_clamp & 1) << 4 | ms << 5;
   if (!dev->rast[key]) {
      struct pipe_rasterizer_state rs = {0};
      /* Vulkan's conventions, which metal2vulkan's shaders follow: depth 0..1, upper-left origin, pixel centers at
       * .5, the first vertex provoking */
      rs.clip_halfz = 1;
      rs.half_pixel_center = 1;
      rs.bottom_edge_rule = 0;
      rs.flatshade_first = 1;
      rs.depth_clip_near = !(depth_clamp & 1);
      rs.depth_clip_far = !(depth_clamp & 1);
      rs.depth_clamp = depth_clamp & 1;
      rs.cull_face = (cull & 3) == 1 ? PIPE_FACE_FRONT : (cull & 3) == 2 ? PIPE_FACE_BACK : PIPE_FACE_NONE;
      rs.front_ccw = ((winding & 1) != 0) ^ RG_WINDING_FLIP;
      rs.fill_front = (fill & 1) ? PIPE_POLYGON_MODE_LINE : PIPE_POLYGON_MODE_FILL;
      rs.fill_back = rs.fill_front;
      rs.point_size = 1.0f;
      rs.point_size_per_vertex = 1;
      rs.line_width = 1.0f;
      rs.point_quad_rasterization = 1;
      rs.scissor = 1; /* Metal always scissors (to the whole pass by default) */
      rs.multisample = ms;
      dev->rast[key] = dev->ctx->create_rasterizer_state(dev->ctx, &rs);
   }
   dev->ctx->bind_rasterizer_state(dev->ctx, dev->rast[key]);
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
rg_set_scissor(rg_device *dev, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
   struct pipe_scissor_state sc = {.minx = x, .miny = y, .maxx = x + w, .maxy = y + h};
   dev->ctx->set_scissor_states(dev->ctx, 0, 1, &sc);
}

static void
fill_surface(struct pipe_surface *s, rg_texture *t, uint32_t level, uint32_t slice)
{
   s->format = t->res->format;
   s->texture = t->res;
   s->level = level;
   s->first_layer = slice;
   s->last_layer = slice;
}

void
rg_begin_render(rg_device *dev, const rg_pass_desc *p)
{
   struct pipe_framebuffer_state fb = {0};
   rg_texture *any = p->depth;
   uint32_t level = p->depth_level;
   for (uint32_t i = 0; i < MIN2(p->ncolor, 8); i++) {
      if (p->color[i].texture) {
         any = p->color[i].texture;
         level = p->color[i].level;
         break;
      }
   }
   if (!any)
      return;
   fb.width = u_minify(any->res->width0, level);
   fb.height = u_minify(any->res->height0, level);
   fb.layers = 1;
   fb.samples = MAX2(any->res->nr_samples, 1);
   dev->pass_samples = fb.samples;
   dev->nresolve = 0;
   fb.nr_cbufs = MIN2(p->ncolor, 8);
   for (uint32_t i = 0; i < fb.nr_cbufs; i++) {
      const rg_pass_color *c = &p->color[i];
      if (!c->texture)
         continue;
      fill_surface(&fb.cbufs[i], c->texture, c->level, c->slice);
      if (c->resolve) {
         unsigned n = dev->nresolve++;
         dev->resolve[n].src = c->texture->res;
         dev->resolve[n].dst = c->resolve->res;
         dev->resolve[n].src_level = c->level;
         dev->resolve[n].src_slice = c->slice;
         dev->resolve[n].dst_level = c->resolve_level;
         dev->resolve[n].dst_slice = c->resolve_slice;
      }
   }
   if (p->depth)
      fill_surface(&fb.zsbuf, p->depth, p->depth_level, p->depth_slice);
   if (rg_debug()) {
      fprintf(stderr, "relish_gallium: pass %ux%u, %u samples, %u color:", fb.width, fb.height, fb.samples, fb.nr_cbufs);
      for (unsigned i = 0; i < fb.nr_cbufs; i++)
         fprintf(stderr, " [%u %s]", i, fb.cbufs[i].texture ? util_format_short_name(fb.cbufs[i].format) : "none");
      fprintf(stderr, "%s\n", p->depth ? " +depth" : "");
   }
   dev->ctx->set_framebuffer_state(dev->ctx, &fb);
   dev->ctx->set_sample_mask(dev->ctx, ~0u);
   dev->ctx->set_min_samples(dev->ctx, 1);
   rg_set_stencil_ref(dev, 0, 0);
   const float zero[4] = {0, 0, 0, 0};
   rg_set_blend_color(dev, zero);
   rg_set_viewport(dev, 0, 0, fb.width, fb.height, 0, 1);
   rg_set_scissor(dev, 0, 0, fb.width, fb.height);
   rg_set_raster(dev, 0, 0, 0, 0);
   rg_bind_dsa(dev, NULL);
   /* each color attachment its own clear color: one clear per attachment */
   for (uint32_t i = 0; i < fb.nr_cbufs; i++) {
      const rg_pass_color *c = &p->color[i];
      if (!c->texture || !c->clear)
         continue;
      union pipe_color_union col;
      for (unsigned k = 0; k < 4; k++)
         col.f[k] = (float)c->clear_color[k];
      dev->ctx->clear(dev->ctx, PIPE_CLEAR_COLOR0 << i, 0xf, 0, NULL, &col, 0.0, 0);
   }
   unsigned buffers = 0;
   if (p->depth && p->depth_clear && util_format_has_depth(util_format_description(p->depth->res->format)))
      buffers |= PIPE_CLEAR_DEPTH;
   if (p->depth && p->stencil_clear && util_format_has_stencil(util_format_description(p->depth->res->format)))
      buffers |= PIPE_CLEAR_STENCIL;
   if (buffers) {
      union pipe_color_union none = {0};
      dev->ctx->clear(dev->ctx, buffers, 0, 0xff, NULL, &none, p->clear_depth, p->clear_stencil & 0xff);
   }
}

void
rg_end_render(rg_device *dev)
{
   for (uint32_t i = 0; i < dev->nresolve; i++) {
      struct pipe_blit_info b;
      memset(&b, 0, sizeof(b));
      struct pipe_resource *src = dev->resolve[i].src, *dst = dev->resolve[i].dst;
      b.src.resource = src;
      b.src.level = dev->resolve[i].src_level;
      b.src.format = src->format;
      u_box_3d(0, 0, dev->resolve[i].src_slice, u_minify(src->width0, b.src.level), u_minify(src->height0, b.src.level),
               1, &b.src.box);
      b.dst.resource = dst;
      b.dst.level = dev->resolve[i].dst_level;
      b.dst.format = dst->format;
      u_box_3d(0, 0, dev->resolve[i].dst_slice, u_minify(dst->width0, b.dst.level), u_minify(dst->height0, b.dst.level),
               1, &b.dst.box);
      b.mask = PIPE_MASK_RGBA;
      b.filter = PIPE_TEX_FILTER_NEAREST;
      dev->ctx->blit(dev->ctx, &b);
   }
   dev->nresolve = 0;
   dev->pass_samples = 1;
}

/* VkFormat -> pipe_format, for vertex attributes */
static enum pipe_format
vk_vertex_format(uint32_t f)
{
   switch (f) {
   case 9: return PIPE_FORMAT_R8_UNORM;
   case 10: return PIPE_FORMAT_R8_SNORM;
   case 13: return PIPE_FORMAT_R8_UINT;
   case 14: return PIPE_FORMAT_R8_SINT;
   case 16: return PIPE_FORMAT_R8G8_UNORM;
   case 17: return PIPE_FORMAT_R8G8_SNORM;
   case 20: return PIPE_FORMAT_R8G8_UINT;
   case 21: return PIPE_FORMAT_R8G8_SINT;
   case 37: return PIPE_FORMAT_R8G8B8A8_UNORM;
   case 38: return PIPE_FORMAT_R8G8B8A8_SNORM;
   case 41: return PIPE_FORMAT_R8G8B8A8_UINT;
   case 42: return PIPE_FORMAT_R8G8B8A8_SINT;
   case 44: return PIPE_FORMAT_B8G8R8A8_UNORM;
   case 64: return PIPE_FORMAT_R10G10B10A2_UNORM;
   case 65: return PIPE_FORMAT_R10G10B10A2_SNORM;
   case 70: return PIPE_FORMAT_R16_UNORM;
   case 71: return PIPE_FORMAT_R16_SNORM;
   case 74: return PIPE_FORMAT_R16_UINT;
   case 75: return PIPE_FORMAT_R16_SINT;
   case 76: return PIPE_FORMAT_R16_FLOAT;
   case 77: return PIPE_FORMAT_R16G16_UNORM;
   case 78: return PIPE_FORMAT_R16G16_SNORM;
   case 81: return PIPE_FORMAT_R16G16_UINT;
   case 82: return PIPE_FORMAT_R16G16_SINT;
   case 83: return PIPE_FORMAT_R16G16_FLOAT;
   case 91: return PIPE_FORMAT_R16G16B16A16_UNORM;
   case 92: return PIPE_FORMAT_R16G16B16A16_SNORM;
   case 95: return PIPE_FORMAT_R16G16B16A16_UINT;
   case 96: return PIPE_FORMAT_R16G16B16A16_SINT;
   case 97: return PIPE_FORMAT_R16G16B16A16_FLOAT;
   case 98: return PIPE_FORMAT_R32_UINT;
   case 99: return PIPE_FORMAT_R32_SINT;
   case 100: return PIPE_FORMAT_R32_FLOAT;
   case 101: return PIPE_FORMAT_R32G32_UINT;
   case 102: return PIPE_FORMAT_R32G32_SINT;
   case 103: return PIPE_FORMAT_R32G32_FLOAT;
   case 104: return PIPE_FORMAT_R32G32B32_UINT;
   case 105: return PIPE_FORMAT_R32G32B32_SINT;
   case 106: return PIPE_FORMAT_R32G32B32_FLOAT;
   case 107: return PIPE_FORMAT_R32G32B32A32_UINT;
   case 108: return PIPE_FORMAT_R32G32B32A32_SINT;
   case 109: return PIPE_FORMAT_R32G32B32A32_FLOAT;
   default: return PIPE_FORMAT_NONE;
   }
}

struct rg_velems {
   void *cso;
};

static int
attr_by_location(const void *a, const void *b)
{
   const rg_vertex_attr *x = a, *y = b;
   return (int)x->location - (int)y->location;
}

rg_velems *
rg_velems_create(rg_device *dev, const rg_vertex_attr *attrs, uint32_t nattrs, const rg_vertex_binding *bindings,
                 uint32_t nbindings)
{
   if (nattrs > PIPE_MAX_ATTRIBS)
      return NULL;
   rg_vertex_attr sorted[PIPE_MAX_ATTRIBS];
   memcpy(sorted, attrs, nattrs * sizeof(*attrs));
   qsort(sorted, nattrs, sizeof(*sorted), attr_by_location);
   struct pipe_vertex_element ve[PIPE_MAX_ATTRIBS] = {0};
   for (uint32_t i = 0; i < nattrs; i++) {
      enum pipe_format pf = vk_vertex_format(sorted[i].vk_format);
      if (pf == PIPE_FORMAT_NONE) {
         fprintf(stderr, "relish_gallium: vertex format %u (VkFormat) not mapped\n", sorted[i].vk_format);
         return NULL;
      }
      ve[i].src_offset = sorted[i].offset;
      ve[i].vertex_buffer_index = sorted[i].binding;
      ve[i].src_format = pf;
      for (uint32_t b = 0; b < nbindings; b++) {
         if (bindings[b].binding != sorted[i].binding)
            continue;
         ve[i].src_stride = bindings[b].stride;
         ve[i].instance_divisor = bindings[b].per_instance ? MAX2(bindings[b].divisor, 1) : 0;
      }
   }
   rg_velems *v = calloc(1, sizeof(*v));
   v->cso = dev->ctx->create_vertex_elements_state(dev->ctx, nattrs, ve);
   if (!v->cso) {
      free(v);
      return NULL;
   }
   return v;
}

void
rg_velems_destroy(rg_device *dev, rg_velems *v)
{
   if (!v)
      return;
   dev->ctx->delete_vertex_elements_state(dev->ctx, v->cso);
   free(v);
}

void
rg_set_vertex_buffers(rg_device *dev, uint32_t count, const rg_vb *vbs)
{
   struct pipe_vertex_buffer vb[PIPE_MAX_ATTRIBS] = {0};
   struct pipe_resource *temps[PIPE_MAX_ATTRIBS] = {0};
   count = MIN2(count, PIPE_MAX_ATTRIBS);
   for (uint32_t i = 0; i < count; i++) {
      if (vbs[i].buffer) {
         vb[i].buffer.resource = vbs[i].buffer->res;
         vb[i].buffer_offset = (unsigned)vbs[i].offset;
      } else if (vbs[i].bytes && vbs[i].size) {
         temps[i] = pipe_buffer_create(dev->screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_STREAM, vbs[i].size);
         if (temps[i])
            dev->ctx->buffer_subdata(dev->ctx, temps[i], PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, 0,
                                     vbs[i].size, vbs[i].bytes);
         vb[i].buffer.resource = temps[i];
      }
   }
   dev->ctx->set_vertex_buffers(dev->ctx, count, vb); /* gallium takes its own references */
   for (uint32_t i = 0; i < count; i++)
      pipe_resource_reference(&temps[i], NULL);
}

void
rg_bind_render(rg_device *dev, rg_shader *vs, rg_shader *fs, rg_render_state *rs, rg_velems *velems)
{
   dev->ctx->bind_vs_state(dev->ctx, vs ? vs->cso : NULL);
   dev->ctx->bind_fs_state(dev->ctx, fs ? fs->cso : NULL);
   dev->ctx->bind_blend_state(dev->ctx, rs->blend);
   dev->ctx->bind_vertex_elements_state(dev->ctx, velems ? velems->cso : dev->velems);
}

static const enum mesa_prim rg_prims[] = {MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
                                          MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP, MESA_PRIM_TRIANGLE_FAN};

void
rg_draw(rg_device *dev, uint32_t mode, uint32_t first_vertex, uint32_t vertex_count, uint32_t instance_count,
        uint32_t base_instance)
{
   if (mode >= ARRAY_SIZE(rg_prims) || !vertex_count || !instance_count)
      return;
   struct pipe_draw_info info = {0};
   info.mode = rg_prims[mode];
   info.instance_count = instance_count;
   info.start_instance = base_instance;
   struct pipe_draw_start_count_bias draw = {.start = first_vertex, .count = vertex_count, .index_bias = 0};
   if (rg_debug())
      fprintf(stderr, "rg: draw mode %u first %u count %u instances %u stages 0x%x\n", mode, first_vertex, vertex_count,
              instance_count, dev->stages);
   dev->ctx->draw_vbo(dev->ctx, &info, 0, NULL, &draw, 1);
}

void
rg_draw_indirect(rg_device *dev, uint32_t mode, rg_buffer *args, uint64_t offset, uint32_t draw_count, uint32_t stride,
                 rg_buffer *indices, uint32_t index_size)
{
   if (mode >= ARRAY_SIZE(rg_prims) || !draw_count || (indices && index_size != 2 && index_size != 4))
      return;
   struct pipe_draw_info info = {0};
   info.mode = rg_prims[mode];
   if (indices) {
      info.index_size = index_size;
      info.index.resource = indices->res;
      info.max_index = ~0u;
   }
   struct pipe_draw_indirect_info ind = {0};
   ind.buffer = args->res;
   ind.offset = (unsigned)offset;
   ind.stride = stride;
   ind.draw_count = draw_count;
   struct pipe_draw_start_count_bias draw = {0};
   dev->ctx->draw_vbo(dev->ctx, &info, 0, &ind, &draw, 1);
}

void
rg_draw_indexed(rg_device *dev, uint32_t mode, rg_buffer *indices, uint32_t index_size, uint32_t first_index,
                uint32_t index_count, int32_t base_vertex, uint32_t instance_count, uint32_t base_instance)
{
   if (mode >= ARRAY_SIZE(rg_prims) || !index_count || !instance_count || (index_size != 2 && index_size != 4))
      return;
   struct pipe_draw_info info = {0};
   info.mode = rg_prims[mode];
   info.index_size = index_size;
   info.index.resource = indices->res;
   info.instance_count = instance_count;
   info.start_instance = base_instance;
   info.index_bounds_valid = false;
   info.max_index = ~0u;
   struct pipe_draw_start_count_bias draw = {.start = first_index, .count = index_count, .index_bias = base_vertex};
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

/* the same without the context: from another thread (the fence was flushed by rg_flush, so only the kernel
 * submission and the wait are left, which freedreno's drm layer does under its own locks) */
bool
rg_fence_wait_detached(rg_device *dev, rg_fence *fence, uint64_t timeout_ns)
{
   if (!fence || !fence->fence)
      return true;
   return dev->screen->fence_finish(dev->screen, NULL, fence->fence, timeout_ns);
}

void
rg_fence_destroy(rg_device *dev, rg_fence *fence)
{
   if (!fence)
      return;
   dev->screen->fence_reference(dev->screen, &fence->fence, NULL);
   free(fence);
}
