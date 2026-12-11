/*
 * M2 test: gallium freedreno on the Darwin backend. Creates the a6xx pipe_screen and a context, builds a compute shader
 * in NIR (each invocation i stores 0xcafe0000 + i into an SSBO), runs it with launch_grid, maps the buffer and checks.
 *   ./relish-m2test [invocations]     (default 4096; re-runnable)
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/macros.h"
#include "util/driconf.h"
#include "util/xmlconfig.h"

/* the options a pipe-loader would hand the driver: gallium's common ones and freedreno's (fd_screen_create queries them) */
static const driOptionDescription relish_driconf[] = {
#include "pipe-loader/driinfo_gallium.h"
#include "freedreno/driinfo_freedreno.h"
};

struct pipe_screen *fd_screen_create(int fd, const struct pipe_screen_config *config, struct renderonly *ro);

static nir_shader *
fill_shader(const nir_shader_compiler_options *options, unsigned local)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, "relish-m2-fill");
   b.shader->info.workgroup_size[0] = local;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *value = nir_iadd_imm(&b, id, 0xcafe0000);
   nir_store_ssbo(&b, value, nir_imm_int(&b, 0), nir_imul_imm(&b, id, 4), .write_mask = 1, .align_mul = 4);
   return b.shader;
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   unsigned count = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 0) : 4096;
   const unsigned local = 64;
   if (count < local || count > (1u << 22))
      count = 4096;
   count = count / local * local;

   glsl_type_singleton_init_or_ref();   /* NIR's type cache: every frontend takes a reference first */
   printf("m2test: creating the screen\n");
   static driOptionCache driconf_info, driconf;
   driParseOptionInfo(&driconf_info, relish_driconf, ARRAY_SIZE(relish_driconf));
   struct pipe_screen_config config = {.options = &driconf, .options_info = &driconf_info};
   struct pipe_screen *screen = fd_screen_create(-1, &config, NULL);
   if (!screen) {
      fprintf(stderr, "m2test: no screen (see the MESA: lines above)\n");
      return 1;
   }
   printf("m2test: screen %s / %s\n", screen->get_name(screen), screen->get_vendor(screen));
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   if (!ctx) {
      fprintf(stderr, "m2test: no context\n");
      return 1;
   }

   const nir_shader_compiler_options *options = screen->nir_options[MESA_SHADER_COMPUTE];
   nir_shader *nir = fill_shader(options, local);
   NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   if (screen->finalize_nir)
      screen->finalize_nir(screen, nir, true);
   struct pipe_compute_state cs = {.ir_type = PIPE_SHADER_IR_NIR, .prog = nir};
   printf("m2test: compiling the compute shader (%u invocations, %u per group)\n", count, local);
   void *cso = ctx->create_compute_state(ctx, &cs);
   if (!cso) {
      fprintf(stderr, "m2test: no compute state\n");
      return 1;
   }
   ctx->bind_compute_state(ctx, cso);

   struct pipe_resource *buf = pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_STAGING, count * 4);
   if (!buf) {
      fprintf(stderr, "m2test: no buffer\n");
      return 1;
   }
   struct pipe_transfer *t;
   uint32_t *map = pipe_buffer_map(ctx, buf, PIPE_MAP_WRITE, &t);
   for (unsigned i = 0; i < count; i++)
      map[i] = 0xdeadbeef;
   pipe_buffer_unmap(ctx, t);

   struct pipe_shader_buffer sb = {.buffer = buf, .buffer_offset = 0, .buffer_size = count * 4};
   ctx->set_shader_buffers(ctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0x1);
   struct pipe_grid_info info = {0};
   info.work_dim = 1;
   info.block[0] = local;
   info.block[1] = info.block[2] = 1;
   info.grid[0] = count / local;
   info.grid[1] = info.grid[2] = 1;

   int64_t t0 = os_time_get_nano();
   ctx->launch_grid(ctx, &info);
   struct pipe_fence_handle *fence = NULL;
   ctx->flush(ctx, &fence, 0);
   bool done = screen->fence_finish(screen, ctx, fence, OS_TIMEOUT_INFINITE);
   int64_t t1 = os_time_get_nano();
   screen->fence_reference(screen, &fence, NULL);
   printf("m2test: dispatched and waited: %s, %.3f ms\n", done ? "done" : "NOT DONE", (t1 - t0) / 1e6);

   map = pipe_buffer_map(ctx, buf, PIPE_MAP_READ, &t);
   unsigned good = 0, first_bad = ~0u;
   for (unsigned i = 0; i < count; i++) {
      if (map[i] == 0xcafe0000 + i)
         good++;
      else if (first_bad == ~0u)
         first_bad = i;
   }
   printf("m2test: %u/%u values written by the shader (first 0x%08x", good, count, map[0]);
   if (first_bad != ~0u)
      printf(", first wrong at %u: 0x%08x", first_bad, map[first_bad]);
   printf(")\n");
   pipe_buffer_unmap(ctx, t);

   ctx->delete_compute_state(ctx, cso);
   pipe_resource_reference(&buf, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   printf("m2test: %s\n", good == count ? "PASS" : "FAIL");
   return good == count ? 0 : 1;
}
