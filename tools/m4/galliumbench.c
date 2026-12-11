/*
 * M4 gallium bench (on the phone), from m3run: a bundle from relish-m3prep (a Metal compute kernel translated by metal2vulkan: SPIR-V, its
 * Vulkan layout as Metal buffer slots, push constants, specialization and group counts) run through gallium freedreno:
 * spirv_to_nir -> NIR lowered to gallium's model (set/binding -> SSBO or constant-buffer slots, push constants ->
 * constant buffer 0) -> ir3 -> launch_grid. Checks every buffer the bundle has an expected result for.
 *   ./relish-m3run BUNDLE_DIR KERNEL         (re-runnable; prints PASS/FAIL)
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <inttypes.h>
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
#include "util/macros.h"
#include "util/driconf.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/xmlconfig.h"

struct pipe_screen *fd_screen_create(int fd, const struct pipe_screen_config *config, struct renderonly *ro);

static const driOptionDescription relish_driconf[] = {
#include "pipe-loader/driinfo_gallium.h"
#include "freedreno/driinfo_freedreno.h"
};

#define MAX_ITEMS 32

struct bundle {
   char kernel[128], spirv[256], entry[128];
   unsigned threads, group;
   struct {
      unsigned slot, bytes;
      char init[256], expect[256];
      void *data;
      struct pipe_resource *res;
   } buf[MAX_ITEMS];
   unsigned nbuf;
   struct {
      unsigned set, binding, element, slot;
      uint64_t offset, range;
      bool uniform;           /* UNIFORM_BUFFER: a constant buffer; else a storage buffer */
      unsigned index;         /* the gallium SSBO or constant-buffer index it becomes */
   } bind[MAX_ITEMS];
   unsigned nbind;
   unsigned push_size;
   struct {
      unsigned groups[3];
      struct nir_spirv_specialization_entry spec[MAX_ITEMS];
      uint8_t spec_data[MAX_ITEMS][8];
      unsigned nspec;
      uint8_t push[256];
   } region[8];
   unsigned nregion;
};

static int
unhex(const char *s, uint8_t *out, unsigned max)
{
   unsigned n = 0;
   while (s[0] && s[1] && n < max) {
      unsigned v;
      if (sscanf(s, "%2x", &v) != 1)
         break;
      out[n++] = (uint8_t)v;
      s += 2;
   }
   return (int)n;
}

static void *
read_file(const char *dir, const char *name, size_t *len)
{
   char path[512];
   snprintf(path, sizeof(path), "%s/%s", dir, name);
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "m3run: cannot open %s\n", path);
      return NULL;
   }
   fseek(f, 0, SEEK_END);
   long n = ftell(f);
   fseek(f, 0, SEEK_SET);
   void *p = malloc(n ? n : 1);
   if (fread(p, 1, n, f) != (size_t)n) {
      fclose(f);
      free(p);
      return NULL;
   }
   fclose(f);
   *len = n;
   return p;
}

static bool
read_bundle(const char *dir, const char *kernel, struct bundle *b)
{
   char path[512], line[4096];
   snprintf(path, sizeof(path), "%s/%s.bundle", dir, kernel);
   FILE *f = fopen(path, "r");
   if (!f) {
      fprintf(stderr, "m3run: cannot open %s\n", path);
      return false;
   }
   memset(b, 0, sizeof(*b));
   while (fgets(line, sizeof(line), f)) {
      char word[32], a[256], c[256];
      unsigned x, y, z, w;
      if (sscanf(line, "%31s", word) != 1)
         continue;
      if (!strcmp(word, "kernel"))
         sscanf(line, "kernel %127s", b->kernel);
      else if (!strcmp(word, "spirv"))
         sscanf(line, "spirv %255s", b->spirv);
      else if (!strcmp(word, "entry"))
         sscanf(line, "entry %127s", b->entry);
      else if (!strcmp(word, "threads"))
         sscanf(line, "threads %u %u", &b->threads, &b->group);
      else if (!strcmp(word, "buffer") && b->nbuf < MAX_ITEMS) {
         c[0] = 0;
         int n = sscanf(line, "buffer %u %u %255s %255s", &x, &y, a, c);
         if (n >= 3) {
            b->buf[b->nbuf].slot = x;
            b->buf[b->nbuf].bytes = y;
            strcpy(b->buf[b->nbuf].init, a);
            strcpy(b->buf[b->nbuf].expect, n == 4 ? c : "");
            b->nbuf++;
         }
      } else if (!strcmp(word, "pushsize"))
         sscanf(line, "pushsize %u", &b->push_size);
      else if (!strcmp(word, "binding") && b->nbind < MAX_ITEMS) {
         uint64_t off = 0, range = 0;
         char type[64];
         if (sscanf(line, "binding %u %u %u %63s slot %u offset %" SCNu64 " range %" SCNu64, &x, &y, &z, type, &w, &off,
                    &range) == 7) {
            b->bind[b->nbind].set = x;
            b->bind[b->nbind].binding = y;
            b->bind[b->nbind].element = z;
            b->bind[b->nbind].slot = w;
            b->bind[b->nbind].offset = off;
            b->bind[b->nbind].range = range;
            b->bind[b->nbind].uniform = strstr(type, "UNIFORM") != NULL || strstr(type, "Uniform") != NULL;
            b->nbind++;
         } else {
            fprintf(stderr, "m3run: cannot read: %s", line);
         }
      } else if (!strcmp(word, "region") && b->nregion < 8) {
         sscanf(line, "region %u %u %u", &x, &y, &z);
         b->region[b->nregion].groups[0] = x;
         b->region[b->nregion].groups[1] = y;
         b->region[b->nregion].groups[2] = z;
         b->nregion++;
      } else if (!strcmp(word, "spec") && b->nregion) {
         unsigned id, size;
         char hexs[64];
         if (sscanf(line, "spec %u %u %63s", &id, &size, hexs) == 3) {
            unsigned r = b->nregion - 1, i = b->region[r].nspec++;
            unhex(hexs, b->region[r].spec_data[i], 8);
            b->region[r].spec[i].id = id;
            b->region[r].spec[i].size = size;
            b->region[r].spec[i].data = b->region[r].spec_data[i];
         }
      } else if (!strcmp(word, "push") && b->nregion) {
         unsigned off;
         char hexs[1024];
         if (sscanf(line, "push %u %1023s", &off, hexs) == 2 && off < 256)
            unhex(hexs, b->region[b->nregion - 1].push + off, 256 - off);
      }
   }
   fclose(f);
   /* storage and uniform buffers numbered in bundle order: SSBO 0.., constant buffer 1.. (0 holds push constants) */
   unsigned ssbo = 0, cb = 1;
   for (unsigned i = 0; i < b->nbind; i++)
      b->bind[i].index = b->bind[i].uniform ? cb++ : ssbo++;
   return b->spirv[0] && b->entry[0] && b->nregion;
}

/* vulkan_resource_index(set, binding, array) -> (gallium index + array, 0); reindex adds; load_vulkan_descriptor passes
 * the index through: what nir_lower_explicit_io's 32bit_index_offset format then reads as (block, offset) */
static bool
lower_vk_resources(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct bundle *bun = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned set = nir_intrinsic_desc_set(intr), binding = nir_intrinsic_binding(intr), index = 0;
      for (unsigned i = 0; i < bun->nbind; i++) {
         if (bun->bind[i].set == set && bun->bind[i].binding == binding) {
            index = bun->bind[i].index;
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

/* push constants live in constant buffer 0 */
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

static nir_shader *
compile(struct pipe_screen *screen, const struct bundle *b, const uint32_t *words, size_t nwords, unsigned r)
{
   static struct spirv_capabilities caps;
   memset(&caps, 1, sizeof(caps));   /* permissive: metal2vulkan declared what it uses for its profile */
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
   struct nir_spirv_specialization spec = {.num_entries = b->region[r].nspec,
                                           .entries = (struct nir_spirv_specialization_entry *)b->region[r].spec};
   const nir_shader_compiler_options *nir_options = screen->nir_options[MESA_SHADER_COMPUTE];
   nir_shader *nir = spirv_to_nir(words, nwords, &spec, MESA_SHADER_COMPUTE, b->entry, &options, nir_options);
   if (!nir)
      return NULL;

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
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_vk_resources, nir_metadata_control_flow, (void *)b);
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
   for (unsigned i = 0; i < b->nbind; i++)
      b->bind[i].uniform ? cb++ : ssbo++;
   nir->info.num_ssbos = ssbo;
   nir->info.num_ubos = cb;
   if (getenv("M3_PRINT_NIR"))
      nir_print_shader(nir, stdout);
   return nir;
}

static double
ms(int64_t a, int64_t b)
{
   return (b - a) / 1e6;
}

/*
 * The same work as tools/m4/metalbench.m, straight on gallium: per dispatch rebind the compute state, the SSBO and a
 * 4-byte constant (what setComputePipelineState + setBuffer + setBytes do), launch_grid; flush every PER_CB dispatches and
 * wait. The floor of what a native Metal driver on gallium costs per call (the Metal frontend adds its own work on top).
 *   ./relish-galliumbench BUNDLE_DIR [dispatches] [per-flush]      (the fill bundle from build-m3.sh)
 */
int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   if (argc < 2) {
      fprintf(stderr, "usage: relish-galliumbench BUNDLE_DIR [dispatches] [per-flush]\n");
      return 2;
   }
   unsigned total = argc > 2 ? (unsigned)strtoul(argv[2], NULL, 0) : 2000;
   unsigned per_cb = argc > 3 ? (unsigned)strtoul(argv[3], NULL, 0) : 100;
   if (!total)
      total = 2000;
   if (!per_cb)
      per_cb = 100;
   static struct bundle b;
   if (!read_bundle(argv[1], "fill", &b))
      return 1;
   size_t spirv_len;
   uint32_t *words = read_file(argv[1], b.spirv, &spirv_len);
   if (!words)
      return 1;

   glsl_type_singleton_init_or_ref();
   static driOptionCache driconf_info, driconf;
   driParseOptionInfo(&driconf_info, relish_driconf, ARRAY_SIZE(relish_driconf));
   struct pipe_screen_config config = {.options = &driconf, .options_info = &driconf_info};
   int64_t s0 = os_time_get_nano();
   struct pipe_screen *screen = fd_screen_create(-1, &config, NULL);
   struct pipe_context *ctx = screen ? screen->context_create(screen, NULL, 0) : NULL;
   if (!ctx) {
      fprintf(stderr, "galliumbench: no screen/context\n");
      return 1;
   }
   int64_t s1 = os_time_get_nano();
   nir_shader *nir = compile(screen, &b, words, spirv_len / 4, 0);
   unsigned block[3] = {nir->info.workgroup_size[0], nir->info.workgroup_size[1], nir->info.workgroup_size[2]};
   screen->finalize_nir(screen, nir, true);
   struct pipe_compute_state cs = {.ir_type = PIPE_SHADER_IR_NIR, .prog = nir, .static_shared_mem = nir->info.shared_size};
   void *cso = ctx->create_compute_state(ctx, &cs);
   int64_t s2 = os_time_get_nano();
   printf("galliumbench: screen + context %.2f ms, shader %.2f ms\n", ms(s0, s1), ms(s1, s2));

   struct pipe_resource *buf = pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_STAGING, b.buf[0].bytes);
   uint32_t base = 0xcafe0000u;
   struct pipe_grid_info info = {0};
   info.work_dim = 3;
   memcpy(info.block, block, sizeof(block));
   memcpy(info.grid, b.region[0].groups, sizeof(info.grid));

   double encode = 0, flush = 0, wait = 0;
   const char *dd = getenv("GB_DEDUPE");
   const bool dedupe = dd && !strcmp(dd, "1");
   printf("galliumbench: %s\n", dedupe ? "state bound once (GB_DEDUPE)" : "state rebound every dispatch");
   unsigned done = 0, flushes = 0;
   int64_t t0 = os_time_get_nano();
   while (done < total) {
      unsigned n = MIN2(per_cb, total - done);
      int64_t e0 = os_time_get_nano();
      for (unsigned i = 0; i < n; i++) {
         /* GB_DEDUPE=1: bind the pipeline, the SSBO and the push constants only when they change (once), as a Metal
          * frontend that tracks its encoder state would; the 4-byte setBytes value is still uploaded every time */
         if (!dedupe || (done == 0 && i == 0)) {
            ctx->bind_compute_state(ctx, cso);
            struct pipe_shader_buffer sb = {.buffer = buf, .buffer_offset = 0, .buffer_size = b.buf[0].bytes};
            ctx->set_shader_buffers(ctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1);
            struct pipe_constant_buffer pc = {.user_buffer = b.region[0].push, .buffer_size = b.push_size};
            ctx->set_constant_buffer(ctx, MESA_SHADER_COMPUTE, 0, &pc);
         }
         struct pipe_constant_buffer bytes = {.user_buffer = &base, .buffer_size = 16};
         ctx->set_constant_buffer(ctx, MESA_SHADER_COMPUTE, 1, &bytes);
         ctx->launch_grid(ctx, &info);
      }
      int64_t e1 = os_time_get_nano();
      struct pipe_fence_handle *fence = NULL;
      ctx->flush(ctx, &fence, 0);
      int64_t e2 = os_time_get_nano();
      screen->fence_finish(screen, ctx, fence, OS_TIMEOUT_INFINITE);
      screen->fence_reference(screen, &fence, NULL);
      int64_t e3 = os_time_get_nano();
      encode += e1 - e0;
      flush += e2 - e1;
      wait += e3 - e2;
      done += n;
      flushes++;
   }
   int64_t t1 = os_time_get_nano();

   struct pipe_transfer *t;
   uint32_t *p = pipe_buffer_map(ctx, buf, PIPE_MAP_READ, &t);
   unsigned good = 0, count = b.buf[0].bytes / 4;
   for (unsigned i = 0; i < count; i++)
      good += p[i] == 0xcafe0000u + i;
   pipe_buffer_unmap(ctx, t);

   printf("galliumbench: %u dispatches in %u flushes\n", total, flushes);
   printf("galliumbench: encode %.2f us per dispatch (CPU)\n", encode / total / 1e3);
   printf("galliumbench: flush  %.2f us per flush (CPU)\n", flush / flushes / 1e3);
   printf("galliumbench: wait   %.2f us per flush (wall)\n", wait / flushes / 1e3);
   printf("galliumbench: total  %.2f ms, %.0f dispatches/s\n", ms(t0, t1), total / ((t1 - t0) / 1e9));
   printf("galliumbench: result %u/%u words right: %s\n", good, count, good == count ? "PASS" : "FAIL");

   ctx->delete_compute_state(ctx, cso);
   pipe_resource_reference(&buf, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   return good == count ? 0 : 1;
}
