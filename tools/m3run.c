/*
 * M3 run (on the phone): a bundle from relish-m3prep (a Metal compute kernel translated by metal2vulkan: SPIR-V, its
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

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   if (argc < 3) {
      fprintf(stderr, "usage: relish-m3run BUNDLE_DIR KERNEL\n");
      return 2;
   }
   static struct bundle b;
   if (!read_bundle(argv[1], argv[2], &b))
      return 1;
   printf("m3run: %s: %u threads (%u per group), %u buffers, %u bindings, %u regions, push %u bytes\n", b.kernel,
          b.threads, b.group, b.nbuf, b.nbind, b.nregion, b.push_size);
   size_t spirv_len;
   uint32_t *words = read_file(argv[1], b.spirv, &spirv_len);
   if (!words)
      return 1;

   glsl_type_singleton_init_or_ref();
   static driOptionCache driconf_info, driconf;
   driParseOptionInfo(&driconf_info, relish_driconf, ARRAY_SIZE(relish_driconf));
   struct pipe_screen_config config = {.options = &driconf, .options_info = &driconf_info};
   struct pipe_screen *screen = fd_screen_create(-1, &config, NULL);
   if (!screen) {
      fprintf(stderr, "m3run: no screen\n");
      return 1;
   }
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);

   for (unsigned i = 0; i < b.nbuf; i++) {
      size_t len;
      b.buf[i].data = read_file(argv[1], b.buf[i].init, &len);
      if (!b.buf[i].data || len != b.buf[i].bytes)
         return 1;
      /* padded to 256 bytes: Metal constant buffers bind 16-byte windows (saxpy's 4-byte float is bound as 16) */
      b.buf[i].res = pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER | PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_STAGING,
                                        align(b.buf[i].bytes, 256));
      pipe_buffer_write(ctx, b.buf[i].res, 0, b.buf[i].bytes, b.buf[i].data);
   }

   struct pipe_shader_buffer sb[MAX_ITEMS] = {0};
   unsigned nssbo = 0;
   for (unsigned i = 0; i < b.nbind; i++) {
      struct pipe_resource *res = NULL;
      unsigned bytes = 0;
      for (unsigned k = 0; k < b.nbuf; k++) {
         if (b.buf[k].slot == b.bind[i].slot) {
            res = b.buf[k].res;
            bytes = b.buf[k].bytes;
         }
      }
      if (!res) {
         fprintf(stderr, "m3run: binding %u/%u wants Metal buffer %u, which the bundle does not have\n", b.bind[i].set,
                 b.bind[i].binding, b.bind[i].slot);
         return 1;
      }
      unsigned range = b.bind[i].range ? (unsigned)b.bind[i].range : bytes - (unsigned)b.bind[i].offset;
      printf("m3run: set %u binding %u -> %s %u: Metal buffer %u, offset %" PRIu64 ", %u bytes\n", b.bind[i].set,
             b.bind[i].binding, b.bind[i].uniform ? "constant buffer" : "SSBO", b.bind[i].index, b.bind[i].slot,
             b.bind[i].offset, range);
      if (b.bind[i].uniform) {
         struct pipe_constant_buffer cbuf = {.buffer = res, .buffer_offset = (unsigned)b.bind[i].offset, .buffer_size = range};
         ctx->set_constant_buffer(ctx, MESA_SHADER_COMPUTE, b.bind[i].index, &cbuf);
      } else {
         sb[b.bind[i].index] = (struct pipe_shader_buffer){.buffer = res, .buffer_offset = (unsigned)b.bind[i].offset,
                                                           .buffer_size = range};
         nssbo = MAX2(nssbo, b.bind[i].index + 1);
      }
   }
   if (nssbo)
      ctx->set_shader_buffers(ctx, MESA_SHADER_COMPUTE, 0, nssbo, sb, (1u << nssbo) - 1);

   int64_t t0 = os_time_get_nano(), compile_ns = 0;
   for (unsigned r = 0; r < b.nregion; r++) {
      int64_t c0 = os_time_get_nano();
      nir_shader *nir = compile(screen, &b, words, spirv_len / 4, r);
      if (!nir) {
         fprintf(stderr, "m3run: spirv_to_nir failed\n");
         return 1;
      }
      unsigned block[3] = {nir->info.workgroup_size[0], nir->info.workgroup_size[1], nir->info.workgroup_size[2]};
      if (screen->finalize_nir)
         screen->finalize_nir(screen, nir, true);
      struct pipe_compute_state cs = {.ir_type = PIPE_SHADER_IR_NIR, .prog = nir, .static_shared_mem = nir->info.shared_size};
      void *cso = ctx->create_compute_state(ctx, &cs);
      compile_ns += os_time_get_nano() - c0;
      if (!cso) {
         fprintf(stderr, "m3run: no compute state\n");
         return 1;
      }
      ctx->bind_compute_state(ctx, cso);
      if (b.push_size) {
         struct pipe_constant_buffer pc = {.user_buffer = b.region[r].push, .buffer_size = b.push_size};
         ctx->set_constant_buffer(ctx, MESA_SHADER_COMPUTE, 0, &pc);
      }
      struct pipe_grid_info info = {0};
      info.work_dim = 3;
      memcpy(info.block, block, sizeof(block));
      memcpy(info.grid, b.region[r].groups, sizeof(info.grid));
      printf("m3run: region %u: %u x %u x %u groups of %u x %u x %u, %u spec constants\n", r, info.grid[0], info.grid[1],
             info.grid[2], block[0], block[1], block[2], b.region[r].nspec);
      ctx->launch_grid(ctx, &info);
      ctx->delete_compute_state(ctx, cso);
   }
   struct pipe_fence_handle *fence = NULL;
   ctx->flush(ctx, &fence, 0);
   bool done = screen->fence_finish(screen, ctx, fence, OS_TIMEOUT_INFINITE);
   screen->fence_reference(screen, &fence, NULL);
   int64_t t1 = os_time_get_nano();
   printf("m3run: ran: %s, %.3f ms (%.3f ms of it compiling)\n", done ? "done" : "NOT DONE", (t1 - t0) / 1e6,
          compile_ns / 1e6);

   bool pass = true;
   for (unsigned i = 0; i < b.nbuf; i++) {
      if (!b.buf[i].expect[0])
         continue;
      size_t len;
      uint32_t *want = read_file(argv[1], b.buf[i].expect, &len);
      struct pipe_transfer *t;
      uint32_t *got = pipe_buffer_map(ctx, b.buf[i].res, PIPE_MAP_READ, &t);
      unsigned n = (unsigned)(len / 4), good = 0, bad = ~0u;
      for (unsigned k = 0; k < n; k++) {
         if (got[k] == want[k])
            good++;
         else if (bad == ~0u)
            bad = k;
      }
      printf("m3run: Metal buffer %u: %u/%u words as expected", b.buf[i].slot, good, n);
      if (bad != ~0u)
         printf(" (first wrong at %u: 0x%08x, want 0x%08x)", bad, got[bad], want[bad]);
      printf("\n");
      pass &= good == n;
      pipe_buffer_unmap(ctx, t);
      free(want);
   }
   for (unsigned i = 0; i < b.nbuf; i++)
      pipe_resource_reference(&b.buf[i].res, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   printf("m3run: %s %s\n", b.kernel, pass ? "PASS" : "FAIL");
   return pass ? 0 : 1;
}
