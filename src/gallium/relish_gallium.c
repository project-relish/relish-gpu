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
#include "util/u_inlines.h"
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
   uint8_t cbuf[RG_MAX_CBUF][RG_CBUF_BYTES] __attribute__((aligned(16)));
};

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

rg_compute *
rg_compute_create(rg_device *dev, const uint32_t *words, uint32_t nwords, const char *entry, const rg_spec *spec,
                  uint32_t nspec, const rg_binding *bindings, uint32_t nbindings)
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
   nir_shader *nir = spirv_to_nir(words, nwords, &sp, MESA_SHADER_COMPUTE, entry, &options,
                                  screen->nir_options[MESA_SHADER_COMPUTE]);
   if (!nir)
      return NULL;

   struct lower_data ld = {bindings, nbindings};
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
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo, nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constants, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global, nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
   NIR_PASS(_, nir, nir_opt_dce);

   unsigned ssbo = 0, cb = 1;
   for (uint32_t i = 0; i < nbindings; i++) {
      if (bindings[i].uniform)
         cb = MAX2(cb, bindings[i].index + 1);
      else
         ssbo = MAX2(ssbo, bindings[i].index + 1);
   }
   nir->info.num_ssbos = ssbo;
   nir->info.num_ubos = cb;
   if (getenv("RG_PRINT_NIR"))
      nir_print_shader(nir, stdout);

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
   dev->ctx->set_shader_buffers(dev->ctx, MESA_SHADER_COMPUTE, index, 1, &sb, writable ? 1 : 0);
}

void
rg_set_cbuf(rg_device *dev, uint32_t index, rg_buffer *buf, uint64_t offset, uint64_t size)
{
   struct pipe_constant_buffer cb = {.buffer = buf ? buf->res : NULL, .buffer_offset = (unsigned)offset,
                                     .buffer_size = (unsigned)size};
   dev->ctx->set_constant_buffer(dev->ctx, MESA_SHADER_COMPUTE, index, &cb);
}

void
rg_set_cbuf_bytes(rg_device *dev, uint32_t index, const void *bytes, uint32_t size)
{
   if (index >= RG_MAX_CBUF || size > RG_CBUF_BYTES)
      return;
   uint32_t padded = align(MAX2(size, 16), 16);
   memcpy(dev->cbuf[index], bytes, size);
   memset(dev->cbuf[index] + size, 0, padded - size);
   struct pipe_constant_buffer cb = {.user_buffer = dev->cbuf[index], .buffer_size = padded};
   dev->ctx->set_constant_buffer(dev->ctx, MESA_SHADER_COMPUTE, index, &cb);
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
