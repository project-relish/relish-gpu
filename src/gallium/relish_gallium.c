/*
 * relish_gallium: gallium freedreno (Darwin backend) behind the small C interface in relish_gallium.h, for the Metal
 * frontend. Shaders: a Metal function's AIR -> NIR (src/compiler/air) -> its Metal indices at gallium slots -> ir3.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <inttypes.h>
#include <sys/mman.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#include <mach/mach.h>
#if TARGET_OS_OSX
#include <mach/mach_vm.h>
#else
/* the iPhoneOS SDK's mach_vm.h is an #error; the call itself is in libsystem_kernel on iOS too */
extern kern_return_t mach_vm_region(vm_map_read_t target_task, mach_vm_address_t *address, mach_vm_size_t *size,
                                    vm_region_flavor_t flavor, vm_region_info_t info, mach_msg_type_number_t *infoCnt,
                                    mach_port_t *object_name);
#endif
#endif

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "compiler/air/nir_air.h"
#include "compiler/air/relish_flags.h"
#include "util/os_time.h"
#include <pthread.h>
#include <pthread/qos.h>
#include "pipe/p_context.h"
#include "util/u_upload_mgr.h"
#include "util/u_gen_mipmap.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/macros.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/u_math.h"
#include "util/half_float.h"
#include "util/xmlconfig.h"

#include "relish_gallium.h"
#include "util/disk_cache.h"
#include "util/disk_cache_os.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/mesa-blake3.h"
#include "util/hash_table.h"
/* build-m2.sh writes it: a hash of Mesa's sources, our patches and this file (the linked-NIR cache's identity) */
#if __has_include("relish_nir_cache_id.h")
#include "relish_nir_cache_id.h"
#else
#define RELISH_NIR_CACHE_ID "unversioned"
#endif
/* relish-metal's log (librelish_nmb.dylib defines it) */
extern void relish_note_c(const char *line) __attribute__((weak));
#define rg_note_c relish_note_c
#include "freedreno/freedreno_screen.h"
#include "freedreno/freedreno_context.h"
#include "freedreno/freedreno_resource.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"
/* from gallium freedreno's ir3/ir3_descriptor.h (same reason as below); AIR shadow mode */
bool ir3_nir_lower_io_to_bindless(nir_shader *shader);
/* from gallium freedreno's ir3/ir3_gallium.h, which needs freedreno's own folder on the include path */
struct ir3_shader_state;
struct util_debug_callback;
struct ir3_shader *ir3_get_shader(struct ir3_shader_state *hwcso);
struct ir3_shader_variant *ir3_shader_variant(struct ir3_shader *shader, struct ir3_shader_key key, bool binning_pass,
                                              struct util_debug_callback *debug);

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
   bool copy_run_alias; /* 431: this run of copies (rg_copy_run) had its rg_alias_flush */
   bool tess_bound; /* 416: the last pipeline bound was one of patches */
   uint8_t cbuf[5][RG_MAX_CBUF][RG_CBUF_BYTES] __attribute__((aligned(16)));
   /* which stages rg_set_* bind into (RG_STAGE_x): the compute encoder sets CS, a render encoder VS|FS */
   uint32_t stages;
   /* render state made once: no vertex elements (vertices are fetched by the shaders), depth/stencil off, the
    * rasterizer states by their Metal settings (rg_set_raster) */
   void *velems;
   void *rast[9 * 512];
   uint32_t raster_set[4]; /* 409: rg_set_raster's last arguments, for a pipeline with other clip distances */
   unsigned clip;
   /* relish 364: setDepthBias:slopeScale:clamp: (0 0 0: none); rasterizer states with a bias, made as asked, the
    * last 32 kept (rg_set_raster) */
   float bias[3];
   struct { unsigned key; float bias[3]; void *rs; } rast_bias[32];
   unsigned rast_bias_next;
   /* the current render pass: its sample count (the rasterizer's multisample bit) and its resolves */
   uint32_t pass_samples;
   struct {
      struct pipe_resource *src, *dst;
      uint32_t src_level, src_slice, dst_level, dst_slice, flip;
   } resolve[8];
   uint32_t nresolve;
   /* the viewports and scissors last given to gallium (2026-12-19): an unchanged one is not set again (each set made
    * freedreno recompute and re-emit them: fd_set_viewport_states 1.2% of backboardd in prof294) */
   struct pipe_viewport_state last_vp[PIPE_MAX_VIEWPORTS];
   struct pipe_scissor_state last_sc[PIPE_MAX_VIEWPORTS];
   uint32_t vp_known, sc_known;
   /* the pass's OpenGL state (rg_set_gl) and the depth/stencil state bound under it (its alpha test: rg_bind_dsa) */
   rg_gl gl;
   rg_dsa *dsa_none;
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

static const mesa_shader_stage rg_stages[5] = {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE, MESA_SHADER_TESS_EVAL,
                                               MESA_SHADER_TESS_CTRL};
/* each gallium stage in dev->stages: st its mesa_shader_stage, si its index in rg_stages (and its RG_STAGE_x bit) */
#define FOREACH_STAGE(dev, st, si)                                                                                   \
   for (unsigned si = 0, st##_done = 0; si < 5; si++, st##_done = 0)                                                \
      for (mesa_shader_stage st = rg_stages[si]; !st##_done && ((dev)->stages & (1u << si)); st##_done = 1)

struct rg_buffer {
   struct pipe_resource *res;
   struct pipe_transfer *transfer;
   void *map;
   uint64_t size;
   /* a texture shares its BO (rg_texture_over_buffer): freedreno tracks work per resource, so neither sees the
    * other's pending writes (rg_alias_flush) */
   bool aliased;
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
   /* a view (rg_texture_view) or a swizzled texture: what its sampled views read; is_view false = the whole
    * resource as it is */
   bool is_view;
   enum pipe_format view_format;
   unsigned first_level, last_level, first_layer, last_layer;
   unsigned char swizzle[4];
   /* made over a buffer's BO (rg_texture_over_buffer): see rg_buffer.aliased */
   bool over_buffer;
   /* a Stencil8 texture drawn to without a depth attachment: the depth plane freedreno needs beside it (begin_stencil_only) */
   struct pipe_resource *depth_plane;
   /* a depth texture pair_stencil gave a stencil plane */
   bool paired;
   /* sampled views, made on first use: [0] every level, [1 + i] level i alone */
   struct pipe_sampler_view *views[2 + RG_MAX_VIEW_LEVELS]; /* the last (421): a cube as the array of its faces */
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
   /* Draws and blits in the order they were recorded (freedreno's "inorder"). With reordering, freedreno orders its
    * batches by the resources it sees them use, and relish-metal makes a new gallium resource for every texture over
    * the same IOSurface or buffer (WindowServer: one over the framebuffer each frame): a blit or a pass that read the
    * framebuffer through one resource ran before the pass that wrote it through another. WindowServer then composed
    * from stale or never-drawn framebuffers: black areas and trails wherever a window moved (2026-12-11).
    * RELISH_REORDER=1 keeps freedreno's reordering; FD_MESA_DEBUG set by the caller is left as it is. */
   if (!getenv("FD_MESA_DEBUG") && !getenv("RELISH_REORDER"))
      setenv("FD_MESA_DEBUG", "inorder", 0);
   /* ir3's disk cache of compiled shaders, shared by every process (WindowServer, Safari's GPU process, ...): Core
    * Animation's glass shader (Xghfc, 395k words of SPIR-V) took ~13 s to compile in each process that drew it, and
    * Safari's GPU process, unresponsive that long, was killed every time and the page reloaded (2026-12-12). The
    * directory is world-writable (sticky); tools/m5/install-plugin.sh makes it, and so does this if it can.
    * MESA_SHADER_CACHE_DIR set by the caller wins; RELISH_NO_SHADER_CACHE=1 turns the cache off (a test). */
   if (getenv("RELISH_NO_SHADER_CACHE")) {
      setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
   } else {
      /* The plugin's front end points MESA_SHADER_CACHE_DIR at the process's own ~/Library/Caches/org.unixnu.metal/ir3
       * (Turnip's): one cache per user and per sandbox container, so Safari's GPU process, killed mid-compile, never
       * stored the glass shader and never found WindowServer's. The shared folder replaces it where this process may
       * write there; RELISH_SHADER_CACHE_DIR names another. */
      const char *dir = getenv("RELISH_SHADER_CACHE_DIR") ?: "/var/local/relish-shader-cache";
      if (mkdir(dir, 01777) == 0)
         chmod(dir, 01777);
      if (access(dir, W_OK | X_OK) == 0) {
         setenv("MESA_SHADER_CACHE_DIR", dir, 1);
         /* WindowServer runs with uid 0 and euid 88: Mesa turns its cache off for such a process unless told
          * (patches/mesa/0019); the folder is ours and sticky */
         setenv("RELISH_SHADER_CACHE_TRUSTED", "1", 1);
      }
      setenv("MESA_SHADER_CACHE_MAX_SIZE", "1G", 0);
   }
   /* /var/local/relish-nmb-gputrace (a test, 2026-12-19): freedreno's own GPU tracepoints (Mesa u_trace, print_csv),
    * GPU-timestamped: every render pass (size, format, bins), its binning, tile loads, draws, tile stores, clears and
    * blits, to /var/local/relish-gputrace/NAME-PID.csv: what each pass costs on the GPU (iOS Control Center was
    * GPU-bound at the top clock). Read once when the process starts: respring after making or removing the file. The
    * file may name one process ("backboardd"); empty: every relish process. A few MB a second while drawing.
    * tools/gputrace-summary.py sums it per pass. */
   char gputrace_path[256] = {0};
   {
      FILE *gt = fopen("/var/local/relish-nmb-gputrace", "r");
      if (gt) {
         char want[64] = {0};
         if (!fgets(want, sizeof(want), gt))
            want[0] = 0;
         fclose(gt);
         want[strcspn(want, " \t\r\n")] = 0;
         const char *me = getprogname();
         if (!want[0] || (me && strcmp(want, me) == 0)) {
            /* a folder anyone may write in (sticky, like the shader cache's): backboardd may not create files in
             * /var/local itself (Permission denied, 2026-12-19); make it as root with mode 1777 if this cannot */
            if (mkdir("/var/local/relish-gputrace", 01777) == 0)
               chmod("/var/local/relish-gputrace", 01777);
            snprintf(gputrace_path, sizeof(gputrace_path), "/var/local/relish-gputrace/%s-%d.csv", me ? me : "process",
                     (int)getpid());
            setenv("MESA_GPU_TRACES", "print_csv", 1);
            setenv("MESA_GPU_TRACEFILE", gputrace_path, 1);
         }
      }
   }
   /* /var/local/relish-nmb-gmem-for (2026-12-19): processes (one name a line) whose render passes go to GMEM tiles
    * wherever freedreno may, instead of its autotune's sysmem choice for few-draw passes (FD_MESA_DEBUG=gmem).
    * MercuryPosterExtension's lock screen / wallpaper passes are 828x1792 sysmem with ~6 full-screen draws at 7-14 ms
    * of GPU each, up to 44% of the GPU and 170-290 ms stalls for every process (gputrace 308); full-screen blended
    * layers cost about half in GMEM on the a6xx (ios-redfin hmbench). Read once when the process starts. */
   {
      FILE *gf = fopen("/var/local/relish-nmb-gmem-for", "r");
      if (gf) {
         const char *me = getprogname();
         char line[96];
         bool hit = false;
         while (me && fgets(line, sizeof(line), gf)) {
            line[strcspn(line, " \t\r\n")] = 0;
            if (line[0] && strcmp(line, me) == 0)
               hit = true;
         }
         fclose(gf);
         if (hit) {
            const char *old = getenv("FD_MESA_DEBUG");
            char v[256];
            snprintf(v, sizeof(v), "%s%sgmem", old && *old ? old : "", old && *old ? "," : "");
            setenv("FD_MESA_DEBUG", v, 1);
            if (relish_note_c) {
               char n[160];
               snprintf(n, sizeof(n), "gmem-for: %s renders its passes in GMEM where it may (FD_MESA_DEBUG=%s)", me, v);
               relish_note_c(n);
            }
         }
      }
   }
   dev->screen = fd_screen_create(-1, &config, NULL);
   dev->ctx = dev->screen ? dev->screen->context_create(dev->screen, NULL, 0) : NULL;
   /* the trace file opened here: u_trace opens MESA_GPU_TRACEFILE only for a "normal user" (uid == euid), and
    * backboardd is not one (its trace went to stdout, 2026-12-19) */
   if (gputrace_path[0] && dev->ctx) {
      struct fd_context *fctx = fd_context(dev->ctx);
      FILE *tf = fopen(gputrace_path, "w");
      int err = errno;
      unsigned types;
      fd_context_access_begin(fctx);
      if (tf) {
         chmod(gputrace_path, 0644);
         fprintf(tf, "frame,batch,time_ns,event,\n");
         fctx->trace_context.out = tf;
      }
      types = (unsigned)fctx->trace_context.enabled_traces;
      fd_context_access_end(fctx);
      char line[400];
      snprintf(line, sizeof(line), "gputrace %s: %s (u_trace types 0x%x)", gputrace_path, tf ? "writing" : strerror(err),
               types);
      fprintf(stderr, "relish_gallium: %s\n", line);
      if (relish_note_c)
         relish_note_c(line);
   }
   dev->stages = RG_STAGE_CS;
   if (dev->ctx) {
      /* whether ir3's disk cache came up (empty folder, 2026-12-12: say why) */
      struct disk_cache *dc = dev->screen->get_disk_shader_cache ? dev->screen->get_disk_shader_cache(dev->screen) : NULL;
      if (rg_note_c) {
         char line[256];
         snprintf(line, sizeof(line), "shader cache: %s (enabled %d, MESA_SHADER_CACHE_DIR %s, uid %d euid %d)",
                  dc ? "on" : "off", disk_cache_enabled(), getenv("MESA_SHADER_CACHE_DIR") ?: "unset", (int)getuid(),
                  (int)geteuid());
         rg_note_c(line);
      }
   }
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
   rg_dsa_destroy(dev, dev->dsa_none);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->rast); i++)
      if (dev->rast[i])
         dev->ctx->delete_rasterizer_state(dev->ctx, dev->rast[i]);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->rast_bias); i++)
      if (dev->rast_bias[i].rs)
         dev->ctx->delete_rasterizer_state(dev->ctx, dev->rast_bias[i].rs);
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
   /* padded: a shader's last vec4 may reach the allocation padded to 16 */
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

/* rg_cpu_cache_flush over only the pages of [ptr, ptr+size) still mapped readable in this process; the bytes it
 * skipped. dc civac on an unmapped page is a SIGSEGV at EL0: WindowServer's completion thread flushed a surface's
 * pages after they were unmapped (relish-nmb-completion, KERN_INVALID_ADDRESS, 2026-12-11). */
/* 2026-12-19 (relish 292-304): a mincore check of a range's first and last page here instead of the region walk
 * crashed backboardd (relish-nmb-completion, byte write translation fault in dc civac): an imported range can span
 * several VM regions with a no-access guard region between them (CoreAnimation's, 64 KB), which mincore reports as
 * mapped. Only the region walk below sees each region's protection, so it stays. */
uint64_t
rg_cpu_cache_flush_mapped(const void *ptr, uint64_t size)
{
#ifdef __APPLE__
   mach_vm_address_t at = (mach_vm_address_t)(uintptr_t)ptr;
   const mach_vm_address_t end = at + size;
   uint64_t skipped = 0;
   while (at < end) {
      mach_vm_address_t addr = at;
      mach_vm_size_t len = 0;
      vm_region_basic_info_data_64_t info;
      mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
      mach_port_t object = MACH_PORT_NULL;
      kern_return_t kr = mach_vm_region(mach_task_self(), &addr, &len, VM_REGION_BASIC_INFO_64,
                                        (vm_region_info_t)&info, &count, &object);
      if (kr != KERN_SUCCESS || addr >= end) {
         skipped += end - at;
         break;
      }
      if (addr > at) {
         skipped += addr - at;
         at = addr;
      }
      mach_vm_address_t stop = MIN2(addr + len, end);
      if (info.protection & VM_PROT_READ)
         rg_cpu_cache_flush((const void *)(uintptr_t)at, stop - at);
      else
         skipped += stop - at;
      at = stop;
   }
   return skipped;
#else
   rg_cpu_cache_flush(ptr, size);
   return 0;
#endif
}

extern bool relish_force_sysmem; /* freedreno_gmem.c, patch 0018 */
extern bool fd_binning_enabled;   /* freedreno_screen.c */

void
rg_set_force_sysmem(bool on)
{
   relish_force_sysmem = on;
}

/* freedreno's hardware binning (the visibility pass that lets GMEM skip bins without geometry), on or off from now on
 * (a test: /var/local/relish-nmb-nobin, relish-metal nmb.rs) */
static bool rg_alias_sample_flush;
void
rg_set_alias_sample_flush(bool on)
{
   rg_alias_sample_flush = on;
}

void
rg_set_binning(bool on)
{
   fd_binning_enabled = on;
}

void *
rg_buffer_contents(rg_buffer *buf)
{
   return buf->map;
}

static void rg_alias_flush(rg_device *dev, const char *why);

void
rg_buffer_cpu_sync(rg_device *dev, rg_buffer *buf, bool write)
{
   if (buf->aliased)
      rg_alias_flush(dev, "CPU access"); /* a texture over it: its writes are not tracked on the buffer */
   struct pipe_transfer *t = NULL;
   if (pipe_buffer_map_range(dev->ctx, buf->res, 0, buf->size, write ? PIPE_MAP_READ_WRITE : PIPE_MAP_READ, &t))
      pipe_buffer_unmap(dev->ctx, t);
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

/* relish-metal's log (librelish_nmb.dylib defines it) */
extern void relish_note_c(const char *line) __attribute__((weak));

static rg_compute *
rg_compute_from_nir(rg_device *dev, nir_shader *nir, const char *entry)
{
   rg_compute *cs = calloc(1, sizeof(*cs));
   cs->block[0] = nir->info.workgroup_size[0];
   cs->block[1] = nir->info.workgroup_size[1];
   cs->block[2] = nir->info.workgroup_size[2];
   struct pipe_compute_state state = {.ir_type = PIPE_SHADER_IR_NIR, .prog = nir, .static_shared_mem = nir->info.shared_size};
   cs->cso = dev->ctx->create_compute_state(dev->ctx, &state);
   if (!cs->cso) {
      free(cs);
      return NULL;
   }
   /* Compile the kernel now: freedreno compiles a compute shader at its first dispatch and, when ir3 cannot, used
    * the NULL variant anyway (fd6_launch_grid: cp->v->shader_id; iOS 27's backboardd died there with SIGSEGV at 0xc
    * a few seconds into every start and the watchdog rebooted the phone, 2026-12-13). A kernel ir3 refuses is now a
    * refused pipeline, logged with its entry point; the variant is ir3's cached one, so the first dispatch no longer
    * stalls on the compile either. The a6xx compute CSO (fd6_compute.h, C++) starts with the ir3 hwcso pointer. */
   struct ir3_shader_state *hwcso = *(struct ir3_shader_state **)cs->cso;
   struct ir3_shader_key key = {0};
   struct ir3_shader_variant *v = hwcso ? ir3_shader_variant(ir3_get_shader(hwcso), key, false, NULL) : NULL;
   if (!v) {
      char line[300];
      snprintf(line, sizeof(line), "refused: compute kernel %s does not compile in ir3 (its pipeline is refused)",
               entry ? entry : "?");
      fprintf(stderr, "relish_gallium: %s\n", line);
      if (rg_note_c)
         rg_note_c(line);
      dev->ctx->delete_compute_state(dev->ctx, cs->cso);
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
   /* 391: the descriptor counts words, rounded down: a buffer of 1000 shorts at an odd word lost its last one. Whole words: the
    * bytes after the end are the allocation's own padding (a page's rest, at the least 4 bytes' alignment) */
   struct pipe_shader_buffer sb = {.buffer = buf ? buf->res : NULL, .buffer_offset = (unsigned)offset,
                                   .buffer_size = align((unsigned)size, 4)};
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_shader_buffers(dev->ctx, st, index, 1, &sb, writable ? 1 : 0);
}

#ifdef RELISH_OFFLINE
/* RELISH_FAULT="cbuf 500": every 500th such call is lost, to see that the fuzz test notices (cbuf, bytes, texture) */
static bool
rg_fault(const char *what)
{
   static unsigned n;
   const char *f = getenv("RELISH_FAULT");
   const size_t l = strlen(what);
   return f && !strncmp(f, what, l) && f[l] == ' ' && ++n % (unsigned)MAX2(atoi(f + l), 1) == 0;
}
#else
#define rg_fault(what) false
#endif

void
rg_set_cbuf(rg_device *dev, uint32_t index, rg_buffer *buf, uint64_t offset, uint64_t size)
{
   if (rg_fault("cbuf"))
      return;
   struct pipe_constant_buffer cb = {.buffer = buf ? buf->res : NULL, .buffer_offset = (unsigned)offset,
                                     .buffer_size = (unsigned)size};
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_constant_buffer(dev->ctx, st, index, &cb);
}

void
rg_set_cbuf_bytes(rg_device *dev, uint32_t index, const void *bytes, uint32_t size)
{
   if (rg_fault("bytes"))
      return;
   uint32_t padded = align(MAX2(size, 16), 16);
   if (index >= RG_MAX_CBUF || padded > RG_CBUF_BYTES) {
      /* past the inline blocks (a binding plan's range can be the shader's whole declared block, above 4 KB): from the
       * context's stream uploader instead. These were dropped without a word, and the shader read whatever the slot
       * held before (relish-metal, 2026-12-11). */
      static int told;
      if (told++ < 8 && relish_note_c) {
         char line[128];
         snprintf(line, sizeof(line), "constant bytes of %u bytes at slot %u: uploaded (past the %u-byte inline blocks)",
                  size, index, RG_CBUF_BYTES);
         relish_note_c(line);
      }
      struct pipe_resource *res = NULL;
      unsigned offset = 0;
      uint8_t *staging = calloc(1, padded);
      if (!staging)
         return;
      memcpy(staging, bytes, size);
      u_upload_data_ref(dev->ctx->stream_uploader, 0, padded, 256, staging, &offset, &res);
      free(staging);
      if (!res)
         return;
      struct pipe_constant_buffer cb = {.buffer = res, .buffer_offset = offset, .buffer_size = padded};
      FOREACH_STAGE (dev, st, si)
         dev->ctx->set_constant_buffer(dev->ctx, st, index, &cb);
      pipe_resource_reference(&res, NULL);
      return;
   }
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
   /* the context's stream uploader (one mapped ring), not a new buffer each time: setBytes is per draw
    * (relish-mtlnative profile 2026-12-11: buffer creation was ~10% of a one-draw command buffer) */
   struct pipe_resource *res = NULL;
   unsigned offset = 0;
   u_upload_data_ref(dev->ctx->stream_uploader, 0, padded, 256, bytes, &offset, &res);
   if (!res)
      return;
   struct pipe_shader_buffer sb = {.buffer = res, .buffer_offset = offset, .buffer_size = padded};
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_shader_buffers(dev->ctx, st, index, 1, &sb, 0);
   pipe_resource_reference(&res, NULL);
}

/* Before a dispatch: what the dispatches before it wrote is finished and visible to it, as Metal's compute encoders
 * promise. freedreno tracks resources between batches only: dispatches share one batch (batch_nondraw) and run without
 * any wait between them unless memory_barrier asks. Without it a kernel sampled a texture the one before was still
 * writing; with UBWC the half-written compression flags hung the GPU or sent writes to unmapped memory (MPS's blur in the
 * lock screen's Now Playing background, 2026-12-24; relish-chain: every chained run hung, none with noubwc). FRAMEBUFFER
 * as well: that is what adds the UCHE invalidate and WAIT_FOR_ME. Only inside a compute batch: with none, the flags would
 * land in the draw batch, and a new batch starts with its own invalidate and wait. */
void
rg_dispatch_barrier(rg_device *dev)
{
   struct fd_context *fctx = fd_context(dev->ctx);
   fd_context_access_begin(fctx);
   bool in_compute = fctx->batch_nondraw != NULL;
   fd_context_access_end(fctx);
   if (!in_compute)
      return;
   dev->ctx->memory_barrier(dev->ctx, PIPE_BARRIER_TEXTURE | PIPE_BARRIER_IMAGE | PIPE_BARRIER_SHADER_BUFFER |
                                         PIPE_BARRIER_CONSTANT_BUFFER | PIPE_BARRIER_FRAMEBUFFER);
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
rg_dispatch_indirect(rg_device *dev, rg_buffer *args, uint64_t offset, const uint32_t block[3])
{
   struct pipe_grid_info info = {.work_dim = 3, .indirect = args->res, .indirect_offset = (unsigned)offset};
   memcpy(info.block, block, sizeof(info.block));
   dev->ctx->launch_grid(dev->ctx, &info);
}

/* A texture over a buffer and the buffer are two gallium resources on one BO, and freedreno orders work by resource:
 * a 2D-engine copy (its own batch, submitted at once) on one of them does not wait for the draw batch still being
 * built that writes the other (a copy freedreno did as a draw, a render pass into an IOSurface texture). It ran first
 * and read or overwrote stale memory: copies into a staging buffer for rows not 64-byte aligned came back wrong (every
 * 426- and 574-wide WindowServer capture, replay 51), small Core Animation layers glitched. So whatever is pending is
 * submitted before such a copy, and after a copy into a texture over a buffer. */
static void
rg_alias_flush(rg_device *dev, const char *why)
{
   static int told;
   if (relish_note_c && told < 8) {
      told++;
      char line[128];
      snprintf(line, sizeof(line), "pending work submitted before a copy on a shared BO (%s)", why);
      relish_note_c(line);
   }
   dev->ctx->flush(dev->ctx, NULL, PIPE_FLUSH_ASYNC);
}

void
rg_copy_run(rg_device *dev, bool on)
{
   struct fd_context *fctx = fd_context(dev->ctx);
   fd_context_access_begin(fctx);
   fctx->relish_copy_run = on;
   dev->copy_run_alias = false;
   if (!on && fctx->relish_copy_batch) {
      fd_batch_flush(fctx->relish_copy_batch);
      fd_batch_reference(&fctx->relish_copy_batch, NULL);
   }
   fd_context_access_end(fctx);
}

void
rg_copy_buffer(rg_device *dev, rg_buffer *src, uint64_t src_offset, rg_buffer *dst, uint64_t dst_offset, uint64_t size)
{
   if (!size)
      return;
   /* in a run no draw can have come between, so once its batch is open nothing older is pending: only the copies, in order */
   struct fd_context *fctx = fd_context(dev->ctx);
   fd_context_access_begin(fctx);
   const bool open = fctx->relish_copy_batch && !fctx->relish_copy_batch->flushed && dev->copy_run_alias;
   fd_context_access_end(fctx);
   if ((src->aliased || dst->aliased) && !open) {
      rg_alias_flush(dev, "buffer copy");
      dev->copy_run_alias = true;
   }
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
   if (buf->aliased)
      rg_alias_flush(dev, "buffer fill");
   uint32_t v = value * 0x01010101u;
   int width = (offset % 4 == 0 && size % 4 == 0) ? 4 : (offset % 2 == 0 && size % 2 == 0) ? 2 : 1;
   dev->ctx->clear_buffer(dev->ctx, buf->res, (unsigned)offset, (unsigned)size, &v, width);
}

/* MTLPixelFormat -> pipe_format: every uncompressed Metal color format with a gallium equal, and the depth/stencil
 * formats. Whether freedreno renders or samples one is the screen's answer when the texture is made (A8Unorm and
 * RGBA16Unorm were refused here: Core Animation's masks and wide-color layers, WindowServer 2026-12-11). */
static enum pipe_format
mtl_format(uint32_t f)
{
   switch (f) {
   case 1: return PIPE_FORMAT_A8_UNORM;             /* A8Unorm */
   case 10: return PIPE_FORMAT_R8_UNORM;            /* R8Unorm */
   case 11: return PIPE_FORMAT_R8_SRGB;             /* R8Unorm_sRGB */
   case 12: return PIPE_FORMAT_R8_SNORM;            /* R8Snorm */
   case 13: return PIPE_FORMAT_R8_UINT;             /* R8Uint */
   case 14: return PIPE_FORMAT_R8_SINT;             /* R8Sint */
   case 20: return PIPE_FORMAT_R16_UNORM;           /* R16Unorm */
   case 22: return PIPE_FORMAT_R16_SNORM;           /* R16Snorm */
   case 23: return PIPE_FORMAT_R16_UINT;            /* R16Uint */
   case 24: return PIPE_FORMAT_R16_SINT;            /* R16Sint */
   case 25: return PIPE_FORMAT_R16_FLOAT;           /* R16Float */
   case 30: return PIPE_FORMAT_R8G8_UNORM;          /* RG8Unorm */
   case 31: return PIPE_FORMAT_R8G8_SRGB;           /* RG8Unorm_sRGB */
   case 32: return PIPE_FORMAT_R8G8_SNORM;          /* RG8Snorm */
   case 33: return PIPE_FORMAT_R8G8_UINT;           /* RG8Uint */
   case 34: return PIPE_FORMAT_R8G8_SINT;           /* RG8Sint */
   case 40: return PIPE_FORMAT_B5G6R5_UNORM;        /* B5G6R5Unorm */
   case 41: return PIPE_FORMAT_A1B5G5R5_UNORM;      /* A1BGR5Unorm */
   case 42: return PIPE_FORMAT_A4B4G4R4_UNORM;      /* ABGR4Unorm */
   case 43: return PIPE_FORMAT_B5G5R5A1_UNORM;      /* BGR5A1Unorm */
   case 44: return PIPE_FORMAT_B4G4R4A4_UNORM;      /* BGRA4 (private: OpenGL ES's GL_BGRA 4_4_4_4_REV) */
   case 53: return PIPE_FORMAT_R32_UINT;            /* R32Uint */
   case 54: return PIPE_FORMAT_R32_SINT;            /* R32Sint */
   case 55: return PIPE_FORMAT_R32_FLOAT;           /* R32Float */
   case 60: return PIPE_FORMAT_R16G16_UNORM;        /* RG16Unorm */
   case 62: return PIPE_FORMAT_R16G16_SNORM;        /* RG16Snorm */
   case 63: return PIPE_FORMAT_R16G16_UINT;         /* RG16Uint */
   case 64: return PIPE_FORMAT_R16G16_SINT;         /* RG16Sint */
   case 65: return PIPE_FORMAT_R16G16_FLOAT;        /* RG16Float */
   case 70: return PIPE_FORMAT_R8G8B8A8_UNORM;      /* RGBA8Unorm */
   case 71: return PIPE_FORMAT_R8G8B8A8_SRGB;       /* RGBA8Unorm_sRGB */
   case 72: return PIPE_FORMAT_R8G8B8A8_SNORM;      /* RGBA8Snorm */
   case 73: return PIPE_FORMAT_R8G8B8A8_UINT;       /* RGBA8Uint */
   case 74: return PIPE_FORMAT_R8G8B8A8_SINT;       /* RGBA8Sint */
   case 80: return PIPE_FORMAT_B8G8R8A8_UNORM;      /* BGRA8Unorm */
   case 81: return PIPE_FORMAT_B8G8R8A8_SRGB;       /* BGRA8Unorm_sRGB */
   case 90: return PIPE_FORMAT_R10G10B10A2_UNORM;   /* RGB10A2Unorm */
   case 91: return PIPE_FORMAT_R10G10B10A2_UINT;    /* RGB10A2Uint */
   case 92: return PIPE_FORMAT_R11G11B10_FLOAT;     /* RG11B10Float */
   case 93: return PIPE_FORMAT_R9G9B9E5_FLOAT;      /* RGB9E5Float */
   case 94: return PIPE_FORMAT_B10G10R10A2_UNORM;   /* BGR10A2Unorm */
   case 103: return PIPE_FORMAT_R32G32_UINT;        /* RG32Uint */
   case 104: return PIPE_FORMAT_R32G32_SINT;        /* RG32Sint */
   case 105: return PIPE_FORMAT_R32G32_FLOAT;       /* RG32Float */
   case 110: return PIPE_FORMAT_R16G16B16A16_UNORM; /* RGBA16Unorm */
   case 112: return PIPE_FORMAT_R16G16B16A16_SNORM; /* RGBA16Snorm */
   case 113: return PIPE_FORMAT_R16G16B16A16_UINT;  /* RGBA16Uint */
   case 114: return PIPE_FORMAT_R16G16B16A16_SINT;  /* RGBA16Sint */
   case 115: return PIPE_FORMAT_R16G16B16A16_FLOAT; /* RGBA16Float */
   case 123: return PIPE_FORMAT_R32G32B32A32_UINT;  /* RGBA32Uint */
   case 124: return PIPE_FORMAT_R32G32B32A32_SINT;  /* RGBA32Sint */
   case 125: return PIPE_FORMAT_R32G32B32A32_FLOAT; /* RGBA32Float */
   case 250: return PIPE_FORMAT_Z16_UNORM;           /* Depth16Unorm */
   case 252: return PIPE_FORMAT_Z32_FLOAT;           /* Depth32Float */
   case 253: return PIPE_FORMAT_S8_UINT;             /* Stencil8 */
   case 255: return PIPE_FORMAT_Z24_UNORM_S8_UINT;   /* Depth24Unorm_Stencil8 */
   case 260: return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT; /* Depth32Float_Stencil8 */
   /* Metal's private formats without alpha, which OpenGL ES makes its GL_RGB textures of (AppleMetalGLRenderer's
    * _glrTextureFormats); the integer ones have no X format here, and OpenGL reads their alpha as one by swizzle */
   case 300: return PIPE_FORMAT_R8G8B8X8_UNORM;      /* RGBX8Unorm */
   case 301: return PIPE_FORMAT_R8G8B8X8_SRGB;       /* RGBX8Unorm_sRGB */
   case 302: return PIPE_FORMAT_R8G8B8X8_SNORM;      /* RGBX8Snorm */
   case 303: return PIPE_FORMAT_R8G8B8A8_UINT;       /* RGBX8Uint */
   case 304: return PIPE_FORMAT_R8G8B8A8_SINT;       /* RGBX8Sint */
   case 315: return PIPE_FORMAT_R16G16B16X16_FLOAT;  /* RGBX16Float */
   /* 358: the stencil-only view formats (newTextureViewWithPixelFormat: of a depth/stencil texture; Cut the Rope,
    * 2026-12-20: "a view as format 261 of a texture of format 260"): the same texel size, sampled as the stencil */
   case 261: return PIPE_FORMAT_X32_S8X24_UINT;      /* X32_Stencil8 */
   case 262: return PIPE_FORMAT_X24S8_UINT;          /* X24_Stencil8 */
   /* block-compressed formats the a6xx samples (iOS 27's backboardd: "pixel format 204", ASTC 4x4, 2026-12-13): ETC2 /
    * EAC and ASTC LDR. Sampled only (no render target); rows of a region are rows of blocks (rg_format_block). */
   case 170: return PIPE_FORMAT_ETC2_R11_UNORM;      /* EAC_R11Unorm */
   case 172: return PIPE_FORMAT_ETC2_R11_SNORM;      /* EAC_R11Snorm */
   case 174: return PIPE_FORMAT_ETC2_RG11_UNORM;     /* EAC_RG11Unorm */
   case 176: return PIPE_FORMAT_ETC2_RG11_SNORM;     /* EAC_RG11Snorm */
   case 178: return PIPE_FORMAT_ETC2_RGBA8;          /* EAC_RGBA8 */
   case 179: return PIPE_FORMAT_ETC2_SRGBA8;         /* EAC_RGBA8_sRGB */
   case 180: return PIPE_FORMAT_ETC2_RGB8;           /* ETC2_RGB8 */
   case 181: return PIPE_FORMAT_ETC2_SRGB8;          /* ETC2_RGB8_sRGB */
   case 182: return PIPE_FORMAT_ETC2_RGB8A1;         /* ETC2_RGB8A1 */
   case 183: return PIPE_FORMAT_ETC2_SRGB8A1;        /* ETC2_RGB8A1_sRGB */
   case 186: return PIPE_FORMAT_ASTC_4x4_SRGB;       /* ASTC_4x4_sRGB */
   case 187: return PIPE_FORMAT_ASTC_5x4_SRGB;
   case 188: return PIPE_FORMAT_ASTC_5x5_SRGB;
   case 189: return PIPE_FORMAT_ASTC_6x5_SRGB;
   case 190: return PIPE_FORMAT_ASTC_6x6_SRGB;
   case 192: return PIPE_FORMAT_ASTC_8x5_SRGB;
   case 193: return PIPE_FORMAT_ASTC_8x6_SRGB;
   case 194: return PIPE_FORMAT_ASTC_8x8_SRGB;
   case 195: return PIPE_FORMAT_ASTC_10x5_SRGB;
   case 196: return PIPE_FORMAT_ASTC_10x6_SRGB;
   case 197: return PIPE_FORMAT_ASTC_10x8_SRGB;
   case 198: return PIPE_FORMAT_ASTC_10x10_SRGB;
   case 199: return PIPE_FORMAT_ASTC_12x10_SRGB;
   case 200: return PIPE_FORMAT_ASTC_12x12_SRGB;
   case 204: return PIPE_FORMAT_ASTC_4x4;            /* ASTC_4x4_LDR */
   case 205: return PIPE_FORMAT_ASTC_5x4;
   case 206: return PIPE_FORMAT_ASTC_5x5;
   case 207: return PIPE_FORMAT_ASTC_6x5;
   case 208: return PIPE_FORMAT_ASTC_6x6;
   case 210: return PIPE_FORMAT_ASTC_8x5;
   case 211: return PIPE_FORMAT_ASTC_8x6;
   case 212: return PIPE_FORMAT_ASTC_8x8;
   case 213: return PIPE_FORMAT_ASTC_10x5;
   case 214: return PIPE_FORMAT_ASTC_10x6;
   case 215: return PIPE_FORMAT_ASTC_10x8;
   case 216: return PIPE_FORMAT_ASTC_10x10;
   case 217: return PIPE_FORMAT_ASTC_12x10;
   case 218: return PIPE_FORMAT_ASTC_12x12;
   default: return PIPE_FORMAT_NONE;
   }
}

uint32_t
rg_format_bytes(uint32_t f)
{
   enum pipe_format pf = mtl_format(f);
   return pf == PIPE_FORMAT_NONE ? 0 : util_format_get_blocksize(pf);
}

/* the format's block in pixels (1x1 for every uncompressed format; rg_format_bytes is the bytes of one block) */
void
rg_format_block(uint32_t f, uint32_t *w, uint32_t *h)
{
   enum pipe_format pf = mtl_format(f);
   *w = pf == PIPE_FORMAT_NONE ? 1 : util_format_get_blockwidth(pf);
   *h = pf == PIPE_FORMAT_NONE ? 1 : util_format_get_blockheight(pf);
}

/* the gallium target of a relish texture type */
static enum pipe_texture_target
rg_pipe_target(uint32_t type)
{
   switch (type) {
   case RG_TEX_3D: return PIPE_TEXTURE_3D;
   case RG_TEX_2D_ARRAY: return PIPE_TEXTURE_2D_ARRAY;
   case RG_TEX_CUBE: return PIPE_TEXTURE_CUBE;
   case RG_TEX_CUBE_ARRAY: return PIPE_TEXTURE_CUBE_ARRAY;
   default: return PIPE_TEXTURE_2D;
   }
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
   templ.array_size = type == RG_TEX_2D_ARRAY ? MAX2(array_length, 1)
                      : type == RG_TEX_CUBE   ? 6
                      : type == RG_TEX_CUBE_ARRAY ? 6 * MAX2(array_length, 1)
                                              : 1;
   templ.last_level = mip_levels ? mip_levels - 1 : 0;
   templ.target = rg_pipe_target(type);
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
   /* stencil on its own is no depth/stencil surface to freedreno; as the second plane of one it is (pair_stencil) */
   if (!dev->screen->is_format_supported(dev->screen, pf, templ.target, templ.nr_samples, templ.nr_storage_samples,
                                         pf == PIPE_FORMAT_S8_UINT ? templ.bind & ~PIPE_BIND_DEPTH_STENCIL : templ.bind))
      return NULL;
   /* a mipmapped colour texture can be the blitter's target (generateMipmapsForTexture: rg_generate_mipmaps) */
   if (templ.last_level && !util_format_is_depth_or_stencil(pf) &&
       dev->screen->is_format_supported(dev->screen, pf, templ.target, 0, 0, templ.bind | PIPE_BIND_RENDER_TARGET))
      templ.bind |= PIPE_BIND_RENDER_TARGET;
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
   tex->over_buffer = true;
   buf->aliased = true;
   return tex;
}

/* The device's limits as gallium states them, for Metal's device queries (relish-metal nmb_device_answer):
 * [0] max 2D size, [1] array layers, [2] 3D levels, [3] render targets, [4] viewports, [5] fragment sampler views,
 * [6] fragment samplers, [7] fragment SSBOs, [8] fragment constant buffers, [9] compute threads per block,
 * [10] compute shared memory, [11..13] BGRA8 render targets of 2, 4, 8 samples, [14] Z24S8 depth-stencil */
void
rg_device_limits(rg_device *dev, uint32_t out[RG_DEVICE_LIMITS])
{
   struct pipe_screen *s = dev->screen;
   const struct pipe_shader_caps *fs = &s->shader_caps[MESA_SHADER_FRAGMENT];
   out[0] = s->caps.max_texture_2d_size;
   out[1] = s->caps.max_texture_array_layers;
   out[2] = s->caps.max_texture_3d_levels;
   out[3] = s->caps.max_render_targets;
   out[4] = s->caps.max_viewports;
   out[5] = fs->max_sampler_views;
   out[6] = fs->max_texture_samplers;
   out[7] = fs->max_shader_buffers;
   out[8] = fs->max_const_buffers;
   out[9] = s->compute_caps.max_threads_per_block;
   out[10] = s->compute_caps.max_local_size;
   for (unsigned i = 0; i < 3; i++) {
      const unsigned n = 2u << i;
      out[11 + i] = s->is_format_supported(s, PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_TEXTURE_2D, n, n, PIPE_BIND_RENDER_TARGET);
   }
   out[14] = s->is_format_supported(s, PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_TEXTURE_2D, 0, 0, PIPE_BIND_DEPTH_STENCIL);
}

/* MTLTextureSwizzle (0 zero, 1 one, 2 red, 3 green, 4 blue, 5 alpha) as a gallium swizzle */
static unsigned char
mtl_swizzle(uint32_t s)
{
   static const unsigned char map[6] = {PIPE_SWIZZLE_0, PIPE_SWIZZLE_1, PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z,
                                        PIPE_SWIZZLE_W};
   return s < 6 ? map[s] : PIPE_SWIZZLE_X;
}

/* newTextureViewWithPixelFormat:textureType:levels:slices:swizzle: as a texture of its own over the same resource:
 * sampled views read the given format, levels, slices and swizzle (swizzle: R, G, B, A as MTLTextureSwizzle). The
 * format must have the resource's texel size; NULL when it does not or is unknown. */
rg_texture *
rg_texture_view(rg_device *dev, rg_texture *src, uint32_t mtl_pixel_format, uint32_t type, uint32_t first_level,
                uint32_t levels, uint32_t first_slice, uint32_t slices, const uint32_t swizzle[4])
{
   enum pipe_format pf = mtl_format(mtl_pixel_format);
   if (!src)
      return NULL;
   /* a Depth32Float with a stencil plane behind it (pair_stencil) is still 4 bytes of depth to Metal */
   const enum pipe_format sf = pf == PIPE_FORMAT_Z32_FLOAT && src->res->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ? pf : src->res->format;
   if (pf == PIPE_FORMAT_NONE || util_format_get_blocksize(pf) != util_format_get_blocksize(sf) ||
       !levels || !slices)
      return NULL;
   const unsigned base_level = src->is_view ? src->first_level : 0;
   const unsigned base_layer = src->is_view ? src->first_layer : 0;
   if (base_level + first_level + levels - 1 > src->res->last_level)
      return NULL;
   rg_texture *tex = calloc(1, sizeof(*tex));
   pipe_resource_reference(&tex->res, src->res);
   tex->type = type;
   tex->is_view = true;
   tex->view_format = pf;
   tex->first_level = base_level + first_level;
   tex->last_level = tex->first_level + levels - 1;
   tex->first_layer = base_layer + first_slice;
   tex->last_layer = tex->first_layer + slices - 1;
   for (unsigned i = 0; i < 4; i++)
      tex->swizzle[i] = swizzle ? mtl_swizzle(swizzle[i]) : (unsigned char)(PIPE_SWIZZLE_X + i);
   (void)dev;
   return tex;
}

/* A texture made with a swizzle in its descriptor: every sampled view reads through it. */
void
rg_texture_set_swizzle(rg_device *dev, rg_texture *tex, const uint32_t swizzle[4])
{
   (void)dev;
   if (!tex->is_view) {
      tex->is_view = true;
      tex->view_format = tex->res->format;
      tex->first_level = 0;
      tex->last_level = tex->res->last_level;
      tex->first_layer = 0;
      tex->last_layer = tex->res->target == PIPE_TEXTURE_3D ? 0 : tex->res->array_size - 1;
   }
   for (unsigned i = 0; i < 4; i++)
      tex->swizzle[i] = mtl_swizzle(swizzle[i]);
   for (unsigned i = 0; i < ARRAY_SIZE(tex->views); i++)
      pipe_sampler_view_release_ptr(&tex->views[i]);
}

/* generateMipmapsForTexture: every level from level 0, every slice, linear filter (gallium's blitter) */
bool
rg_generate_mipmaps(rg_device *dev, rg_texture *tex)
{
   struct pipe_resource *r = tex->res;
   if (!r->last_level)
      return true;
   const unsigned last_layer = r->target == PIPE_TEXTURE_3D ? 0 : r->array_size - 1;
   return util_gen_mipmap(dev->ctx, r, r->format, 0, r->last_level, 0, last_layer, PIPE_TEX_FILTER_LINEAR);
}

void
rg_texture_destroy(rg_device *dev, rg_texture *tex)
{
   if (!tex)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(tex->views); i++)
      pipe_sampler_view_release_ptr(&tex->views[i]);
   pipe_resource_reference(&tex->depth_plane, NULL);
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
   if (src->over_buffer || dst->over_buffer)
      rg_alias_flush(dev, "texture copy");
   dev->ctx->resource_copy_region(dev->ctx, dst->res, dst_level, dst_origin[0], dst_origin[1], dz, src->res, src_level,
                                  &box);
   if (dst->over_buffer)
      dev->ctx->flush(dev->ctx, NULL, PIPE_FLUSH_ASYNC); /* if freedreno copied with a draw: before the buffer is used */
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
   /* the a6xx holds these as fixed point (TEX_SAMP_0 LOD_BIAS, TEX_SAMP_1 MIN_LOD/MAX_LOD: 4.8 bits), and fd6's packing
    * masks without clamping: a maxLod of 16 or more (a descriptor's FLT_MAX) wrapped
    * to a small value or 0, so mipmapped samples read the base level. Clamped as Turnip does (tu_CreateSampler). */
   st.lod_bias = CLAMP(d->lod_bias, -16.0f, 4095.0f / 256.0f);
   st.min_lod = CLAMP(d->min_lod, 0.0f, 4095.0f / 256.0f);
   st.max_lod = CLAMP(d->max_lod, 0.0f, 4095.0f / 256.0f);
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
   const bool faces = level == -2;
   unsigned slot = faces ? 1 + RG_MAX_VIEW_LEVELS : level < 0 ? 0 : 1 + MIN2((unsigned)level, RG_MAX_VIEW_LEVELS - 1);
   if (!tex->views[slot]) {
      struct pipe_sampler_view templ;
      u_sampler_view_default_template(&templ, tex->res, tex->is_view ? tex->view_format : tex->res->format);
      if (tex->is_view) {
         templ.u.tex.first_level = tex->first_level;
         templ.u.tex.last_level = tex->last_level;
         if (tex->res->target != PIPE_TEXTURE_3D) {
            templ.u.tex.first_layer = tex->first_layer;
            templ.u.tex.last_layer = tex->last_layer;
         }
         /* 358: a view of a cube (or a cube view of an array) samples as the view's own type: a face as 2D, the faces
          * as a 2D array, six layers of an array as a cube; other views keep the resource's target as before */
         const bool cubes = tex->res->target == PIPE_TEXTURE_CUBE || tex->res->target == PIPE_TEXTURE_CUBE_ARRAY ||
                            tex->type == RG_TEX_CUBE || tex->type == RG_TEX_CUBE_ARRAY;
         if (cubes)
            templ.target = rg_pipe_target(tex->type);
         templ.swizzle_r = tex->swizzle[0];
         templ.swizzle_g = tex->swizzle[1];
         templ.swizzle_b = tex->swizzle[2];
         templ.swizzle_a = tex->swizzle[3];
      }
      if (faces)
         templ.target = PIPE_TEXTURE_2D_ARRAY;
      if (level >= 0) {
         templ.u.tex.first_level += level;
         templ.u.tex.last_level = templ.u.tex.first_level;
      }
      tex->views[slot] = dev->ctx->create_sampler_view(dev->ctx, tex->res, &templ);
   }
   return tex->views[slot];
}

/* the gallium resource a texture (or a view of it) is over: the same for every view of one texture's memory (draw
 * culling: whether a draw samples a render pass's attachment) */
void *
rg_texture_resource(rg_texture *tex)
{
   return tex ? (void *)tex->res : NULL;
}

void
rg_set_texture(rg_device *dev, uint32_t index, rg_texture *tex, int32_t level)
{
   if (rg_fault("texture"))
      return;
   /* diagnostic (/var/local/relish-nmb-alias-sample-flush): pending work submitted before a texture over a buffer is
    * sampled, in case an earlier pass wrote its BO through another gallium resource (Codex review 2026-12-13, #1) */
   if (tex && tex->over_buffer && rg_alias_sample_flush)
      rg_alias_flush(dev, "sample texture over buffer");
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
   unsigned clip; /* 409: the clip distances it writes */
   void *patch_vs, *patch_hs; /* 416: cso is a domain shader, and these run before it */
};

/* The linked-NIR cache (2026-12-13): a render pipeline's two shaders translated, lowered, linked and
 * finalized, serialized in
 * /var/local/relish-shader-cache/nir/<blake3>.nir. Every process redid that work for every pipeline it made: 20-700 ms
 * per backboardd commit after a restart, 2-3 s for one of iconservicesagent's, and each app launch again. A cached
 * pair goes to gallium as is; ir3 then finds its variants in its own disk cache (the same NIR, so the same key).
 * Keyed by RELISH_NIR_CACHE_ID, the bitcode, entry points, constants and what of the pipeline the shaders depend on (rg_air_hex). */
uint64_t rg_nir_cache_stats[2]; /* hits, stores */

static const char *
rg_nir_cache_dir(void)
{
   static char dir[512];
   static int state; /* 0 not yet, 1 usable, -1 not */
   if (!state) {
      const char *base = getenv("RELISH_SHADER_CACHE_DIR") ?: "/var/local/relish-shader-cache";
      snprintf(dir, sizeof(dir), "%s/nir", base);
      if (mkdir(dir, 01777) == 0)
         chmod(dir, 01777);
      state = !getenv("RELISH_NO_SHADER_CACHE") && access(dir, W_OK | X_OK) == 0 ? 1 : -1;
   }
   return state > 0 ? dir : NULL;
}

/* file: "RGN1", vertex size, fragment size (uint32 each), then the two nir_serialize blobs */
static bool
rg_nir_cache_load(rg_device *dev, const char *dir, const char *hex, nir_shader **v, nir_shader **f)
{
   char path[640];
   snprintf(path, sizeof(path), "%s/%s.nir", dir, hex);
   FILE *fp = fopen(path, "rb");
   if (!fp)
      return false;
   bool ok = false;
   uint8_t *data = NULL;
   struct stat st;
   if (fstat(fileno(fp), &st) == 0 && st.st_size > 12 && (data = malloc(st.st_size)) &&
       fread(data, 1, st.st_size, fp) == (size_t)st.st_size && memcmp(data, "RGN1", 4) == 0) {
      uint32_t vn, fn;
      memcpy(&vn, data + 4, 4);
      memcpy(&fn, data + 8, 4);
      if ((uint64_t)12 + vn + fn == (uint64_t)st.st_size) {
         struct blob_reader r;
         blob_reader_init(&r, data + 12, vn);
         *v = nir_deserialize(NULL, dev->screen->nir_options[MESA_SHADER_VERTEX], &r);
         bool vok = *v && !r.overrun;
         blob_reader_init(&r, data + 12 + vn, fn);
         *f = vok ? nir_deserialize(NULL, dev->screen->nir_options[MESA_SHADER_FRAGMENT], &r) : NULL;
         ok = vok && *f && !r.overrun;
         if (!ok) {
            ralloc_free(*v);
            ralloc_free(*f);
            *v = *f = NULL;
         }
      }
   }
   free(data);
   fclose(fp);
   if (!ok) {
      static int told;
      if (told++ < 4 && relish_note_c) {
         char line[700];
         snprintf(line, sizeof(line), "linked-NIR cache: %s unreadable, compiled again", path);
         relish_note_c(line);
      }
   }
   return ok;
}

static void
rg_nir_cache_store(const char *dir, const char *hex, const nir_shader *v, const nir_shader *f)
{
   struct blob bv, bf;
   blob_init(&bv);
   blob_init(&bf);
   nir_serialize(&bv, v, false);
   nir_serialize(&bf, f, false);
   if (!bv.out_of_memory && !bf.out_of_memory) {
      char path[640], tmp[700];
      snprintf(path, sizeof(path), "%s/%s.nir", dir, hex);
      snprintf(tmp, sizeof(tmp), "%s.%d.tmp", path, (int)getpid());
      FILE *fp = fopen(tmp, "wb");
      if (fp) {
         uint32_t vn = (uint32_t)bv.size, fn = (uint32_t)bf.size;
         bool ok = fwrite("RGN1", 1, 4, fp) == 4 && fwrite(&vn, 4, 1, fp) == 1 && fwrite(&fn, 4, 1, fp) == 1 &&
                   fwrite(bv.data, 1, bv.size, fp) == bv.size && fwrite(bf.data, 1, bf.size, fp) == bf.size;
         ok = fclose(fp) == 0 && ok;
         if (ok && rename(tmp, path) == 0) {
            chmod(path, 0666);
            __atomic_fetch_add(&rg_nir_cache_stats[1], 1, __ATOMIC_RELAXED);
         } else {
            unlink(tmp);
         }
      }
   }
   blob_finish(&bv);
   blob_finish(&bf);
}

/* for relish's slow-commit notes: linked-NIR cache hits and stores, then ir3's variants created, disk cache hits,
 * ms compiling, ms draws waited (patches/mesa/0027) */
extern uint64_t ir3_relish_stats[4];
/* /var/local/relish-nmb-shaderstats (2026-12-19; patches/mesa/0028): one relish log line per ir3 variant this process
 * makes, from the disk cache or compiled: stage, name, instructions (nops), registers (full / half), waves a core can
 * run, private memory (register spills: very slow on Adreno; ios-redfin's GPU guide), constants, sync counts. Read when
 * the first variant is made; respring after making it. A GPU-bound pass (tools/gputrace-summary.py) is then matched to
 * its shaders: few waves or private memory in a full-screen fragment shader is the usual cause. */
void relish_ir3_variant_note(struct ir3_shader *shader, struct ir3_shader_variant *v, bool from_disk);
void
relish_ir3_variant_note(struct ir3_shader *shader, struct ir3_shader_variant *v, bool from_disk)
{
   static int on = -1;
   if (on < 0)
      on = access("/var/local/relish-nmb-shaderstats", F_OK) == 0;
   if (!on || !v || !relish_note_c)
      return;
   (void)shader;
   char line[400];
   snprintf(line, sizeof(line),
            "shaderstats %s %s: %u instrs (%u nops), regs full %d half %d, waves %d, pvtmem %u, constlen %u, ss %u sy %u%s",
            _mesa_shader_stage_to_abbrev(v->type), v->name ? v->name : "?", v->info.instrs_count, v->info.nops_count,
            v->info.max_reg + 1, v->info.max_half_reg + 1, v->info.max_waves, v->pvtmem_size, v->constlen, v->info.ss,
            v->info.sy, from_disk ? ", from disk" : ", compiled");
   relish_note_c(line);
}

void
rg_shader_stats(uint64_t out[6])
{
   out[0] = __atomic_load_n(&rg_nir_cache_stats[0], __ATOMIC_RELAXED);
   out[1] = __atomic_load_n(&rg_nir_cache_stats[1], __ATOMIC_RELAXED);
   for (int i = 0; i < 4; i++)
      out[2 + i] = __atomic_load_n(&ir3_relish_stats[i], __ATOMIC_RELAXED);
}

static rg_shader *
rg_shader_wrap(rg_device *dev, mesa_shader_stage st, nir_shader *nir)
{
   struct pipe_shader_state state = {.type = PIPE_SHADER_IR_NIR, .ir.nir = nir};
   rg_shader *sh = calloc(1, sizeof(*sh));
   sh->stage = st;
   sh->clip = st == MESA_SHADER_VERTEX ? MIN2(nir->info.clip_distance_array_size, 8) : 0;
   sh->cso = nir->info.stage == MESA_SHADER_TESS_EVAL ? dev->ctx->create_tes_state(dev->ctx, &state)
             : st == MESA_SHADER_VERTEX ? dev->ctx->create_vs_state(dev->ctx, &state)
                                      : dev->ctx->create_fs_state(dev->ctx, &state);
   if (!sh->cso) {
      free(sh);
      return NULL;
   }
   return sh;
}

/* relish-air-warm's threads (nmb_air_warm) hand their NIR to rg_warm_ir3 instead of making gallium shader states (the
 * context is not to be shared between threads), and record no recipe */
static __thread bool rg_warming;

/* ir3's initial variants of a shader, as ir3_gallium.c's create_initial_variants makes them when a shader state is
 * created (the vertex shader's binning-pass one too), into ir3's disk cache: the draw-time compile of a respawned
 * process (iconservicesagent, quit by iOS whenever it is idle) then finds them. Takes `nir`. */
static void
rg_warm_ir3(rg_device *dev, nir_shader *nir)
{
   if (!nir)
      return;
   struct fd_screen *fds = fd_screen(dev->screen);
   ir3_nir_lower_io_to_bindless(nir);
   enum ir3_wavesize_option ws =
      fds->info->props.supports_double_threadsize ? IR3_SINGLE_OR_DOUBLE : IR3_SINGLE_ONLY;
   ralloc_steal(NULL, nir);
   struct ir3_shader *sh =
      ir3_shader_from_nir(fds->compiler, nir, &(struct ir3_shader_options){.api_wavesize = ws, .real_wavesize = ws});
   if (!sh)
      return;
   struct ir3_shader_key key = {
      .tessellation = IR3_TESS_NONE,
      .ucp_enables = BITFIELD_MASK(nir->info.clip_distance_array_size),
      .msaa = true,
   };
   for (int bin = 0; bin < (nir->info.stage == MESA_SHADER_VERTEX ? 2 : 1); bin++) {
      key.safe_constlen = false;
      struct ir3_shader_variant *v = ir3_shader_variant(sh, key, bin != 0, NULL);
      if (v && v->constlen > ((struct ir3_compiler *)fds->compiler)->max_const_safe) {
         key.safe_constlen = true;
         ir3_shader_variant(sh, key, bin != 0, NULL);
      }
   }
   ir3_shader_destroy(sh);
}

static bool rg_air_write_file(const char *path, const void *a, size_t an, const void *b, size_t bn);

void
rg_shader_destroy(rg_device *dev, rg_shader *sh)
{
   if (!sh)
      return;
   if (sh->patch_hs) {
      dev->ctx->delete_tes_state(dev->ctx, sh->cso);
      dev->ctx->delete_tcs_state(dev->ctx, sh->patch_hs);
      dev->ctx->delete_vs_state(dev->ctx, sh->patch_vs);
   } else if (sh->stage == MESA_SHADER_VERTEX)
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
   /* OpenGL's alpha test is part of this state in gallium: the last few (function, reference) asked with it */
   struct pipe_depth_stencil_alpha_state st;
   struct { void *cso; uint32_t func; float ref; } alpha[4];
   unsigned alpha_next;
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
   dsa->st = st;
   return dsa;
}

void
rg_dsa_destroy(rg_device *dev, rg_dsa *dsa)
{
   if (!dsa)
      return;
   dev->ctx->delete_depth_stencil_alpha_state(dev->ctx, dsa->cso);
   for (unsigned i = 0; i < ARRAY_SIZE(dsa->alpha); i++)
      if (dsa->alpha[i].cso)
         dev->ctx->delete_depth_stencil_alpha_state(dev->ctx, dsa->alpha[i].cso);
   free(dsa);
}

void
rg_bind_dsa(rg_device *dev, rg_dsa *dsa)
{
   if (!dsa) {
      if (!dev->dsa_none) {
         dev->dsa_none = calloc(1, sizeof(*dev->dsa_none));
         dev->dsa_none->cso = dev->ctx->create_depth_stencil_alpha_state(dev->ctx, &dev->dsa_none->st);
      }
      dsa = dev->dsa_none;
   }
   void *cso = dsa->cso;
   if (dev->gl.alpha_func && dev->gl.alpha_func != 8 /* always */) {
      unsigned i = 0;
      while (i < ARRAY_SIZE(dsa->alpha) && !(dsa->alpha[i].cso && dsa->alpha[i].func == dev->gl.alpha_func && dsa->alpha[i].ref == dev->gl.alpha_ref))
         i++;
      if (i == ARRAY_SIZE(dsa->alpha)) {
         i = dsa->alpha_next++ % ARRAY_SIZE(dsa->alpha);
         struct pipe_depth_stencil_alpha_state st = dsa->st;
         st.alpha_enabled = 1;
         st.alpha_func = (dev->gl.alpha_func - 1) & 7; /* PIPE_FUNC_x is MTLCompareFunction's order */
         st.alpha_ref_value = dev->gl.alpha_ref;
         void *made = dev->ctx->create_depth_stencil_alpha_state(dev->ctx, &st), *old = dsa->alpha[i].cso;
         dsa->alpha[i].cso = made;
         dsa->alpha[i].func = dev->gl.alpha_func;
         dsa->alpha[i].ref = dev->gl.alpha_ref;
         dev->ctx->bind_depth_stencil_alpha_state(dev->ctx, made);
         if (old)
            dev->ctx->delete_depth_stencil_alpha_state(dev->ctx, old);
         return;
      }
      cso = dsa->alpha[i].cso;
   }
   dev->ctx->bind_depth_stencil_alpha_state(dev->ctx, cso);
}

void
rg_set_gl(rg_device *dev, const rg_gl *gl)
{
   dev->gl = *gl;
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
   const uint32_t was_winding = winding;
   unsigned ms = dev->pass_samples > 1;
   /* OpenGL: a target stored bottom up is drawn upside down, which turns every triangle around and the point coordinate over */
   const bool inverted = dev->gl.invert != 0;
   const bool point_flip = ((dev->gl.flags & RG_GL_POINT_FLIP) != 0) != inverted, last = (dev->gl.flags & RG_GL_PROVOKING_LAST) != 0;
   winding = (winding & 1) ^ inverted;
   dev->raster_set[0] = cull, dev->raster_set[1] = was_winding, dev->raster_set[2] = fill, dev->raster_set[3] = depth_clamp;
   unsigned key = dev->clip << 9 | (cull & 3) | (winding & 1) << 2 | (fill & 1) << 3 | (depth_clamp & 1) << 4 | ms << 5 | point_flip << 6 | last << 7 |
                  (dev->gl.flags & RG_GL_CLIP_Z ? 1u << 8 : 0);
   const bool biased = dev->bias[0] != 0.0f || dev->bias[1] != 0.0f;
   int slot = -1;
   if (biased) {
      for (unsigned i = 0; i < ARRAY_SIZE(dev->rast_bias); i++)
         if (dev->rast_bias[i].rs && dev->rast_bias[i].key == key && !memcmp(dev->rast_bias[i].bias, dev->bias, sizeof(dev->bias))) {
            dev->ctx->bind_rasterizer_state(dev->ctx, dev->rast_bias[i].rs);
            return;
         }
      slot = dev->rast_bias_next++ % ARRAY_SIZE(dev->rast_bias);
   }
   if (biased || !dev->rast[key]) {
      struct pipe_rasterizer_state rs = {0};
      /* Vulkan's conventions, which the AIR shaders follow: depth 0..1, upper-left origin, pixel centers at
       * .5, the first vertex provoking */
      rs.clip_halfz = !(dev->gl.flags & RG_GL_CLIP_Z);
      rs.clip_plane_enable = BITFIELD_MASK(dev->clip); /* (freedreno clips by the distances named here alone) */
      rs.half_pixel_center = 1;
      rs.bottom_edge_rule = 0;
      rs.flatshade_first = !last;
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
      /* PNTC (a fragment shader's [[point_coord]]) is the sprite coordinate, origin top left as in Metal */
      /* bit 7: TEX7, where a fragment shader reads the point coordinate (rg_air_build_stage). Upper-left is the
       * hardware's own T, 0 at the target's first row, as Metal's is; the lower-left mode here until 378 had every point
       * upside down (seen beside an Apple GPU's: gl-test.sh points, 2026-12-26) */
      rs.sprite_coord_enable = (1u << 8) | (1u << 7);
      rs.sprite_coord_mode = point_flip ? PIPE_SPRITE_COORD_LOWER_LEFT : PIPE_SPRITE_COORD_UPPER_LEFT;
      rs.scissor = 1; /* Metal always scissors (to the whole pass by default) */
      rs.multisample = ms;
      if (biased) {
         /* Metal's depth bias: a constant in the depth format's smallest steps, a slope factor and a clamp (0: none),
          * on filled and line triangles alike */
         rs.offset_tri = 1;
         rs.offset_line = 1;
         rs.offset_point = 1;
         rs.offset_units = dev->bias[0];
         rs.offset_scale = dev->bias[1];
         rs.offset_clamp = dev->bias[2];
         if (dev->rast_bias[slot].rs)
            dev->ctx->delete_rasterizer_state(dev->ctx, dev->rast_bias[slot].rs);
         dev->rast_bias[slot].key = key;
         memcpy(dev->rast_bias[slot].bias, dev->bias, sizeof(dev->bias));
         dev->rast_bias[slot].rs = dev->ctx->create_rasterizer_state(dev->ctx, &rs);
         dev->ctx->bind_rasterizer_state(dev->ctx, dev->rast_bias[slot].rs);
         return;
      }
      dev->rast[key] = dev->ctx->create_rasterizer_state(dev->ctx, &rs);
   }
   dev->ctx->bind_rasterizer_state(dev->ctx, dev->rast[key]);
}

void
rg_set_depth_bias(rg_device *dev, float bias, float slope, float clamp)
{
   dev->bias[0] = bias;
   dev->bias[1] = slope;
   dev->bias[2] = clamp;
}

void
rg_set_viewport(rg_device *dev, double x, double y, double w, double h, double znear, double zfar)
{
   rg_set_viewport_index(dev, 0, x, y, w, h, znear, zfar);
}

/* one of setViewports:count:'s viewports (index < 16, the a6xx's; a shader's [[viewport_array_index]] picks it) */
void
rg_set_viewport_index(rg_device *dev, uint32_t index, double x, double y, double w, double h, double znear,
                      double zfar)
{
   if (index >= PIPE_MAX_VIEWPORTS)
      return;
   /* the shaders are Vulkan's: y down in clip space; Metal's clip space is y up, so the viewport is
    * flipped, as a Vulkan consumer does with a negative height (y + h, -h) */
   if (dev->gl.invert) {
      y = dev->gl.invert - y;
      h = -h;
   }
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
   if ((dev->vp_known & (1u << index)) && !memcmp(&dev->last_vp[index], &vp, sizeof(vp)))
      return;
   dev->last_vp[index] = vp;
   dev->vp_known |= 1u << index;
   dev->ctx->set_viewport_states(dev->ctx, index, 1, &vp);
}

void
rg_set_scissor(rg_device *dev, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
   rg_set_scissor_index(dev, 0, x, y, w, h);
}

/* one of setScissorRects:count:'s rectangles (the viewport of the same index's) */
void
rg_set_scissor_index(rg_device *dev, uint32_t index, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
   if (index >= PIPE_MAX_VIEWPORTS)
      return;
   if (dev->gl.invert) {
      uint32_t end = MIN2(y + h, dev->gl.invert);
      h = end > y ? end - y : 0;
      y = dev->gl.invert - end;
   }
   struct pipe_scissor_state sc = {.minx = x, .miny = y, .maxx = x + w, .maxy = y + h};
   if ((dev->sc_known & (1u << index)) && !memcmp(&dev->last_sc[index], &sc, sizeof(sc)))
      return;
   dev->last_sc[index] = sc;
   dev->sc_known |= 1u << index;
   dev->ctx->set_scissor_states(dev->ctx, index, 1, &sc);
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

/* A pass whose stencil attachment is a texture of its own: OpenGL ES's depth-stencil formats are Depth32Float and Stencil8 side by
 * side on Metal. gallium has one depth/stencil surface, and freedreno's Z32_FLOAT_S8X24 is just those two planes: a depth resource
 * with a stencil resource behind it. So the depth texture becomes that, with this stencil texture as its second plane. */
static void
pair_stencil(rg_device *dev, struct pipe_resource *depth, struct pipe_resource *stencil)
{
   struct fd_resource *d = fd_resource(depth);
   if (stencil->format != PIPE_FORMAT_S8_UINT || (depth->format != PIPE_FORMAT_Z32_FLOAT && depth->format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) ||
       (d->stencil && &d->stencil->b.b == stencil))
      return;
   struct pipe_resource *old = d->stencil ? &d->stencil->b.b : NULL, *now = NULL;
   if (old)
      dev->ctx->flush(dev->ctx, NULL, 0); /* passes recorded with the other plane */
   pipe_resource_reference(&now, stencil); /* dropped with the depth resource (u_transfer_helper_resource_destroy) */
   d->stencil = fd_resource(now);
   depth->format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   pipe_resource_reference(&old, NULL);
}

/* A depth texture that had a stencil plane, in a pass without one: plain depth again. */
static void
unpair_stencil(rg_device *dev, rg_texture *t)
{
   struct fd_resource *d = fd_resource(t->res);
   struct pipe_resource *old = d->stencil ? &d->stencil->b.b : NULL;
   dev->ctx->flush(dev->ctx, NULL, 0);
   d->stencil = NULL;
   t->res->format = PIPE_FORMAT_Z32_FLOAT;
   t->paired = false;
   pipe_resource_reference(&old, NULL);
}

/* A pass with a Stencil8 attachment and no depth: a depth plane of its size, kept with the texture, takes the stencil as its second
 * plane. Nothing reads that depth. NULL: no memory for it. */
static struct pipe_resource *
begin_stencil_only(rg_device *dev, rg_texture *s)
{
   if (!s->depth_plane) {
      struct pipe_resource t = {0};
      t.target = s->res->target;
      t.format = PIPE_FORMAT_Z32_FLOAT;
      t.width0 = s->res->width0;
      t.height0 = s->res->height0;
      t.depth0 = s->res->depth0;
      t.array_size = s->res->array_size;
      t.last_level = s->res->last_level;
      t.nr_samples = s->res->nr_samples;
      t.nr_storage_samples = s->res->nr_storage_samples;
      t.usage = PIPE_USAGE_DEFAULT;
      t.bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW;
      s->depth_plane = dev->screen->resource_create(dev->screen, &t);
      if (!s->depth_plane)
         return NULL;
   }
   pair_stencil(dev, s->depth_plane, s->res);
   return s->depth_plane;
}

void
rg_begin_render(rg_device *dev, const rg_pass_desc *p)
{
   memset(&dev->gl, 0, sizeof(dev->gl));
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
         dev->resolve[n].flip = c->resolve_flip;
         dev->resolve[n].src = c->texture->res;
         dev->resolve[n].dst = c->resolve->res;
         dev->resolve[n].src_level = c->level;
         dev->resolve[n].src_slice = c->slice;
         dev->resolve[n].dst_level = c->resolve_level;
         dev->resolve[n].dst_slice = c->resolve_slice;
      }
   }
   if (p->depth && p->stencil) {
      pair_stencil(dev, p->depth->res, p->stencil->res);
      p->depth->paired = fd_resource(p->depth->res)->stencil != NULL;
   } else if (p->depth && p->depth->paired) {
      unpair_stencil(dev, p->depth);
   }
   if (p->depth)
      fill_surface(&fb.zsbuf, p->depth, p->depth_level, p->depth_slice);
   const bool stencil_only = p->depth && p->depth->res->format == PIPE_FORMAT_S8_UINT;
   if (stencil_only) {
      fb.zsbuf.texture = begin_stencil_only(dev, p->depth);
      fb.zsbuf.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   }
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
   /* every viewport and scissor index the whole pass: a shader's [[viewport_array_index]] above the ones the encoder
    * sets draws as Metal's default viewport would */
   for (uint32_t i = 0; i < PIPE_MAX_VIEWPORTS; i++) {
      rg_set_viewport_index(dev, i, 0, 0, fb.width, fb.height, 0, 1);
      rg_set_scissor_index(dev, i, 0, 0, fb.width, fb.height);
   }
   rg_set_depth_bias(dev, 0, 0, 0);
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
   if (buffers && fb.zsbuf.texture) {
      union pipe_color_union none = {0};
      /* 380: a stencil without depth: freedreno, clearing one of the two planes, loads the other into every tile. The depth
       * plane here is ours, never written and never read: cleared with the stencil, and not stored. */
      if (stencil_only)
         buffers |= PIPE_CLEAR_DEPTH;
      dev->ctx->clear(dev->ctx, buffers, 0, 0xff, NULL, &none, p->clear_depth, p->clear_stencil & 0xff);
      if (stencil_only) {
         struct fd_context *fctx = fd_context(dev->ctx);
         fd_context_access_begin(fctx);
         if (fctx->batch)
            fctx->batch->resolve &= ~FD_BUFFER_DEPTH;
         fd_context_access_end(fctx);
      }
   }
}

/* Before a draw whose fragment function reads the color attachment (Metal programmable blending, raster order) when
 * an earlier draw of the pass may have written the pixels it reads: the earlier writes made visible to the texture pipe
 * the fetch reads through (CCU clean, UCHE invalidate, WFI). freedreno's FLUSH_PER_OVERLAP alone left window edges
 * blended with the desktop instead of the shadow drawn under them (2026-12-13). */
void
rg_fb_fetch_barrier(rg_device *dev)
{
   dev->ctx->texture_barrier(dev->ctx, PIPE_TEXTURE_BARRIER_FRAMEBUFFER);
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
      if (dev->resolve[i].flip) {
         b.dst.box.y = b.dst.box.height;
         b.dst.box.height = -b.dst.box.height;
      }
      b.mask = PIPE_MASK_RGBA;
      b.filter = PIPE_TEX_FILTER_NEAREST;
      dev->ctx->blit(dev->ctx, &b);
   }
   dev->nresolve = 0;
   dev->pass_samples = 1;
}

/* 402: MTLVertexFormat -> pipe_format, Metal's numbering (MTLVertexDescriptor.h) */
static enum pipe_format
mtl_vertex_format(uint32_t f)
{
   static const enum pipe_format formats[] = {
      [1] = PIPE_FORMAT_R8G8_UINT, PIPE_FORMAT_R8G8B8_UINT, PIPE_FORMAT_R8G8B8A8_UINT,
      [4] = PIPE_FORMAT_R8G8_SINT, PIPE_FORMAT_R8G8B8_SINT, PIPE_FORMAT_R8G8B8A8_SINT,
      [7] = PIPE_FORMAT_R8G8_UNORM, PIPE_FORMAT_R8G8B8_UNORM, PIPE_FORMAT_R8G8B8A8_UNORM,
      [10] = PIPE_FORMAT_R8G8_SNORM, PIPE_FORMAT_R8G8B8_SNORM, PIPE_FORMAT_R8G8B8A8_SNORM,
      [13] = PIPE_FORMAT_R16G16_UINT, PIPE_FORMAT_R16G16B16_UINT, PIPE_FORMAT_R16G16B16A16_UINT,
      [16] = PIPE_FORMAT_R16G16_SINT, PIPE_FORMAT_R16G16B16_SINT, PIPE_FORMAT_R16G16B16A16_SINT,
      [19] = PIPE_FORMAT_R16G16_UNORM, PIPE_FORMAT_R16G16B16_UNORM, PIPE_FORMAT_R16G16B16A16_UNORM,
      [22] = PIPE_FORMAT_R16G16_SNORM, PIPE_FORMAT_R16G16B16_SNORM, PIPE_FORMAT_R16G16B16A16_SNORM,
      [25] = PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R16G16B16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
      [28] = PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R32G32_FLOAT, PIPE_FORMAT_R32G32B32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT,
      [32] = PIPE_FORMAT_R32_SINT, PIPE_FORMAT_R32G32_SINT, PIPE_FORMAT_R32G32B32_SINT, PIPE_FORMAT_R32G32B32A32_SINT,
      [36] = PIPE_FORMAT_R32_UINT, PIPE_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32B32_UINT, PIPE_FORMAT_R32G32B32A32_UINT,
      [40] = PIPE_FORMAT_R10G10B10A2_SNORM, PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_FORMAT_B8G8R8A8_UNORM,
      [45] = PIPE_FORMAT_R8_UINT, PIPE_FORMAT_R8_SINT, PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R8_SNORM,
      [49] = PIPE_FORMAT_R16_UINT, PIPE_FORMAT_R16_SINT, PIPE_FORMAT_R16_UNORM, PIPE_FORMAT_R16_SNORM, PIPE_FORMAT_R16_FLOAT,
      [54] = PIPE_FORMAT_R11G11B10_FLOAT, PIPE_FORMAT_R9G9B9E5_FLOAT,
   };
   return f < ARRAY_SIZE(formats) ? formats[f] : PIPE_FORMAT_NONE;
}

int
rg_vertex_format_class(rg_device *dev, uint32_t mtl_format)
{
   const enum pipe_format pf = mtl_vertex_format(mtl_format);
   if (pf == PIPE_FORMAT_NONE || !dev->screen->is_format_supported(dev->screen, pf, PIPE_BUFFER, 0, 0, PIPE_BIND_VERTEX_BUFFER))
      return -1;
   return util_format_is_pure_uint(pf) ? 1 : util_format_is_pure_sint(pf) ? 2 : 0;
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
      enum pipe_format pf = mtl_vertex_format(sorted[i].mtl_format);
      if (pf == PIPE_FORMAT_NONE) {
         fprintf(stderr, "relish_gallium: vertex format %u (MTLVertexFormat) not mapped\n", sorted[i].mtl_format);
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
         unsigned offset = 0;
         u_upload_data_ref(dev->ctx->stream_uploader, 0, vbs[i].size, 16, vbs[i].bytes, &offset, &temps[i]);
         vb[i].buffer.resource = temps[i];
         vb[i].buffer_offset = offset;
      }
   }
   dev->ctx->set_vertex_buffers(dev->ctx, count, vb); /* gallium takes its own references */
   for (uint32_t i = 0; i < count; i++)
      pipe_resource_reference(&temps[i], NULL);
}

void
rg_bind_render(rg_device *dev, rg_shader *vs, rg_shader *fs, rg_render_state *rs, rg_velems *velems)
{
   const bool tess = vs && vs->patch_hs;
   if (tess || dev->tess_bound) {
      dev->ctx->bind_tcs_state(dev->ctx, tess ? vs->patch_hs : NULL);
      dev->ctx->bind_tes_state(dev->ctx, tess ? vs->cso : NULL);
      if (tess)
         dev->ctx->set_patch_vertices(dev->ctx, 1);
      dev->tess_bound = tess;
   }
   dev->ctx->bind_vs_state(dev->ctx, tess ? vs->patch_vs : vs ? vs->cso : NULL);
   dev->ctx->bind_fs_state(dev->ctx, fs ? fs->cso : NULL);
   const unsigned clip = vs ? vs->clip : 0;
   if (clip != dev->clip) {
      dev->clip = clip;
      rg_set_raster(dev, dev->raster_set[0], dev->raster_set[1], dev->raster_set[2], dev->raster_set[3]);
   }
   dev->ctx->bind_blend_state(dev->ctx, rs->blend);
   dev->ctx->bind_vertex_elements_state(dev->ctx, velems ? velems->cso : dev->velems);
}

static const enum mesa_prim rg_prims[] = {MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
                                          MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP,
                                          /* private, OpenGL's (AppleMetalGLRenderer's sPrimType) */
                                          MESA_PRIM_LINE_LOOP, MESA_PRIM_TRIANGLE_FAN,
                                          MESA_PRIM_PATCHES /* 416: a vertex a patch */};

/* Metal restarts every indexed strip at the all-ones index (0xffff / 0xffffffff), always; Vulkan's translation enables
 * primitiveRestart for strips. Without it freedreno draws 0xffff as a vertex and joins each strip to the next: long
 * slivers across RenderBox's path_exterior strips (its signed coverage spikes: the streaked app icons, 2026-12-13). */
static void
rg_index_restart(rg_device *dev, struct pipe_draw_info *info, uint32_t mode, uint32_t index_size)
{
   if (dev->gl.flags & RG_GL_NO_RESTART)
      return;
   if (rg_prims[mode] == MESA_PRIM_LINE_STRIP || rg_prims[mode] == MESA_PRIM_TRIANGLE_STRIP ||
       rg_prims[mode] == MESA_PRIM_TRIANGLE_FAN || rg_prims[mode] == MESA_PRIM_LINE_LOOP) {
      info->primitive_restart = true;
      info->restart_index = index_size == 2 ? 0xffffu : 0xffffffffu;
   }
}

#ifdef RELISH_OFFLINE
void (*rg_draw_hook)(rg_device *dev);

uint64_t
rg_bound(rg_device *dev, unsigned stage, unsigned cbuf, const void **cpu)
{
   const struct pipe_constant_buffer *cb = &fd_context(dev->ctx)->constbuf[rg_stages[stage]].cb[cbuf];
   if (!cb->buffer)
      return 0;
   struct fd_bo *bo = fd_resource(cb->buffer)->bo;
   *cpu = (const char *)fd_bo_map(bo) + cb->buffer_offset;
   return fd_bo_get_iova(bo) + cb->buffer_offset;
}

const void *
rg_bound_texture(rg_device *dev, unsigned stage, unsigned slot)
{
   struct fd_context *ctx = fd_context(dev->ctx);
   fd_context_access_begin(ctx);
   const struct pipe_sampler_view *v = ctx->tex[rg_stages[stage]].textures[slot];
   const void *texture = v ? v->texture : NULL;
   fd_context_access_end(ctx);
   return texture;
}
#endif

void
rg_draw(rg_device *dev, uint32_t mode, uint32_t first_vertex, uint32_t vertex_count, uint32_t instance_count,
        uint32_t base_instance)
{
#ifdef RELISH_OFFLINE
   if (rg_draw_hook)
      rg_draw_hook(dev);
#endif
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
                 rg_buffer *indices, uint32_t index_size, uint32_t first_index)
{
   if (mode >= ARRAY_SIZE(rg_prims) || !draw_count || (indices && index_size != 2 && index_size != 4))
      return;
   struct pipe_draw_info info = {0};
   info.mode = rg_prims[mode];
   if (indices) {
      info.index_size = index_size;
      info.index.resource = indices->res;
      info.max_index = ~0u;
      rg_index_restart(dev, &info, mode, index_size);
   }
   struct pipe_draw_indirect_info ind = {0};
   ind.buffer = args->res;
   ind.offset = (unsigned)offset;
   ind.stride = stride;
   ind.draw_count = draw_count;
   /* 402: where the indices begin (Metal's indexBufferOffset), which gallium has no field for: patches/mesa/0050 reads it here */
   struct pipe_draw_start_count_bias draw = {.start = indices ? first_index : 0};
   dev->ctx->draw_vbo(dev->ctx, &info, 0, &ind, &draw, 1);
}

void
rg_draw_indexed(rg_device *dev, uint32_t mode, rg_buffer *indices, uint32_t index_size, uint32_t first_index,
                uint32_t index_count, int32_t base_vertex, uint32_t instance_count, uint32_t base_instance)
{
#ifdef RELISH_OFFLINE
   if (rg_draw_hook)
      rg_draw_hook(dev);
#endif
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
   rg_index_restart(dev, &info, mode, index_size);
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

static int
rg_air_type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

static unsigned
rg_air_nir_instrs(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block)
            n++;
   return n;
}

/* the table of builds (rg_air_entries) */
static pthread_mutex_t rg_air_lock = PTHREAD_MUTEX_INITIALIZER;

/* /var/local/relish-nmb-air-dump: Metal function names (one a line, "*" for all); their NIR is written to
 * /var/local/relish-gputrace/air-NAME-PID-N-STEP.nir after the frontend's lowering ("lowered") and after finalize
 * ("final"). Apple-derived: stays on the phone or in a gitignored folder, never in a repo. Read each time (cheap). */
/* a switch file of function names, one a line ("*": all): whether `entry` is listed */
static bool
rg_air_listed(const char *path, const char *entry)
{
   FILE *f = fopen(path, "r");
   if (!f)
      return false;
   char line[200];
   bool hit = false;
   while (!hit && fgets(line, sizeof(line), f)) {
      line[strcspn(line, "\r\n")] = 0;
      if (line[0] && (!strcmp(line, "*") || !strcmp(line, entry)))
         hit = true;
   }
   fclose(f);
   return hit;
}

static bool
rg_air_dump_wanted(const char *entry)
{
   return rg_air_listed("/var/local/relish-nmb-air-dump", entry);
}

/* /var/local/relish-nmb-air-f32 (a test, 324): functions whose 16-bit float arithmetic is done at 32 bits, as
 * metal2vulkan's SPIR-V did it. Part of the AIR cache key. */
#define RG_AIR_F32_LIST "/var/local/relish-nmb-air-f32"

static bool
rg_air_f32_wanted(const char *entry)
{
   return entry && rg_air_listed(RG_AIR_F32_LIST, entry);
}

/* every 16-bit float ALU result (and the moves, vectors and selects of them) made at 32 bits; a widened value's
 * consumers take the 32-bit value directly, so chains of half arithmetic never round to 16 bits between steps; what
 * still wants 16 bits (stores, conversions, texture coordinates) gets the value converted back */
static bool
rg_air_widen_f16(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      struct hash_table *map = _mesa_pointer_hash_table_create(NULL);
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            const nir_op_info *oi = &nir_op_infos[alu->op];
            if (alu->def.bit_size != 16 || oi->is_conversion)
               continue;
            bool carrier = alu->op == nir_op_mov || alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
                           alu->op == nir_op_vec4 || alu->op == nir_op_bcsel;
            bool flt = nir_alu_type_get_base_type(oi->output_type) == nir_type_float &&
                       nir_alu_type_get_type_size(oi->output_type) == 0;
            if (!flt && !carrier)
               continue;
            /* a carrier is widened only when one of its values already is */
            bool any_mapped = false;
            for (unsigned i = 0; i < oi->num_inputs; i++)
               any_mapped |= _mesa_hash_table_search(map, alu->src[i].src.ssa) != NULL;
            if (carrier && !any_mapped)
               continue;
            b.cursor = nir_before_instr(instr);
            b.fp_math_ctrl = alu->fp_math_ctrl;
            nir_def *srcs[NIR_MAX_VEC_COMPONENTS] = {NULL};
            bool ok = true;
            for (unsigned i = 0; i < oi->num_inputs && ok; i++) {
               nir_def *orig = alu->src[i].src.ssa;
               unsigned nc = nir_ssa_alu_instr_src_components(alu, i);
               unsigned swz[NIR_MAX_VEC_COMPONENTS];
               for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; c++)
                  swz[c] = alu->src[i].swizzle[c];
               nir_alu_type it = oi->input_types[i];
               struct hash_entry *he = _mesa_hash_table_search(map, orig);
               nir_def *v = nir_swizzle(&b, he ? (nir_def *)he->data : orig, swz, nc);
               if (!he && v->bit_size == 16 && nir_alu_type_get_type_size(it) == 0) {
                  /* an unwidened 16-bit value: a float input, or a carrier's value (float data here) */
                  if (nir_alu_type_get_base_type(it) == nir_type_float || carrier)
                     v = nir_f2f32(&b, v);
                  else
                     ok = false;
               }
               srcs[i] = v;
            }
            if (!ok)
               continue;
            nir_def *n = nir_build_alu_src_arr(&b, alu->op, srcs);
            nir_def *back = nir_f2f16(&b, n);
            nir_def_rewrite_uses(&alu->def, back);
            nir_instr_remove(instr);
            _mesa_hash_table_insert(map, back, n);
            progress = true;
         }
      }
      _mesa_hash_table_destroy(map, NULL);
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return progress;
}

/* 16-bit derivatives at 32 bits: ir3 emits dsx/dsy (and the fine macros) typed f32 whatever the value's size
 * (ir3_compiler_nir.c), which GLSL's and SPIR-V's paths never reach with a half; Metal's half code does, and a half
 * register read as f32 gave garbage per pixel (the wallpaper poster's film grain, ddx + ddy of a noise texture: 325) */
static bool
rg_air_derivs_32(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   (void)data;
   switch (in->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy_coarse:
      break;
   default:
      return false;
   }
   if (in->def.bit_size != 16)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_src_rewrite(&in->src[0], nir_f2f32(b, in->src[0].ssa));
   in->def.bit_size = 32;
   b->cursor = nir_after_instr(&in->instr);
   nir_def *half = nir_f2f16(b, &in->def);
   nir_def_rewrite_uses_after(&in->def, half);
   return true;
}

static void
rg_air_dump(nir_shader *nir, const char *entry, unsigned n, const char *step)
{
   char path[400], safe[160];
   snprintf(safe, sizeof(safe), "%s", entry);
   for (char *c = safe; *c; c++)
      if (*c == '/' || *c == ':' || *c == ' ')
         *c = '_';
   snprintf(path, sizeof(path), "/var/local/relish-gputrace/air-%s-%d-%u-%s.nir", safe, (int)getpid(), n, step);
   FILE *f = fopen(path, "w");
   if (!f)
      return;
   nir_print_shader(nir, f);
   fclose(f);
}

/* relish 386: function constant fc's value from what render.rs gives (air_consts): a vector longer than 8 bytes has a second
 * entry, its index with RG_AIR_CONST_HI, so that the entries, and the recipes that hold them, stay as they were */
#define RG_AIR_CONST_HI 0x80000000u
static bool
rg_air_const_take(struct air_constant_value *fc, const rg_air_const *c)
{
   if (c->index == fc->index) {
      fc->bits = c->bits;
      fc->supplied = true;
      return true;
   }
   if (c->index == (fc->index | RG_AIR_CONST_HI)) {
      fc->bits_hi = c->bits;
      fc->has_hi = true;
   }
   return false;
}

/* what a stage is translated with. 388: the supplied constants are the list (constants_as_supplied); 402: linked functions */
static struct air_constant_value *
rg_air_constants(void *mem, const rg_air_const *in, uint32_t n, unsigned *out_n)
{
   struct air_constant_value *fc = rzalloc_array(mem, struct air_constant_value, MAX2(n, 1));
   *out_n = 0;
   for (uint32_t k = 0; k < n; k++) {
      if (in[k].index & RG_AIR_CONST_HI)
         continue;
      struct air_constant_value *v = &fc[(*out_n)++];
      v->index = in[k].index;
      for (uint32_t h = 0; h < n; h++)
         rg_air_const_take(v, &in[h]);
   }
   return fc;
}

/* a module without its wrapper header; false: the header points past the end */
static bool
rg_air_unwrap(const uint8_t **bc, size_t *size)
{
   static const uint8_t magic[4] = {0xde, 0xc0, 0x17, 0x0b};
   if (*size < 20 || memcmp(*bc, magic, 4))
      return true;
   uint32_t off, len;
   memcpy(&off, *bc + 8, 4);
   memcpy(&len, *bc + 12, 4);
   if ((uint64_t)off + len > *size)
      return false;
   *bc += off;
   *size = len;
   return true;
}

static void
rg_air_options(void *mem, struct air_to_nir_options *o, const rg_air_const *consts, uint32_t nconsts, const rg_air_linked *linked,
               uint32_t nlinked)
{
   memset(o, 0, sizeof(*o));
   o->constants = rg_air_constants(mem, consts, nconsts, &o->num_constants);
   o->constants_as_supplied = true;
   struct air_linked_function *l = rzalloc_array(mem, struct air_linked_function, MAX2(nlinked, 1));
   for (uint32_t i = 0; i < nlinked; i++) {
      const uint8_t *bc = linked[i].bc;
      size_t size = linked[i].size;
      if (!rg_air_unwrap(&bc, &size))
         continue;
      l[o->num_linked] = (struct air_linked_function){.name = linked[i].name, .bitcode = bc, .size = size};
      l[o->num_linked].constants = rg_air_constants(mem, linked[i].consts, linked[i].nconsts, &l[o->num_linked].num_constants);
      o->num_linked++;
   }
   o->linked = l;
}

struct rg_air_stage_copy {
   uint8_t *bc;
   size_t size;
   char *entry;
   rg_air_const *consts;
   uint32_t nconsts;
   rg_air_linked *linked; /* 402: with copies of all they point to */
   uint32_t nlinked;
};

enum { RG_AIR_PENDING, RG_AIR_BUILT, RG_AIR_FAILED, RG_AIR_TAKEN };

/* what a native-layout build learned of its shaders (rg_air_native), kept beside the cached NIR as NAME.air */
struct rg_air_meta {
   uint32_t magic; /* RG_AIR_META_MAGIC */
   uint32_t cb[2], sb[2], tex[2], smp[2], img[2], inl[2], fbfetch;
   struct air_sampler_state inl_state[2][16];
   /* 384, for the pipeline (render.rs OwnState): the Metal vertex attributes read (the vertex
    * elements, in this order), those read as floats, the color attachments written, RG_AIR_FACT_* */
   uint32_t attrs, attrs_float, colors, facts;
   uint8_t tex_from[2][32]; /* 393: the Metal texture in each slot */
   uint8_t cb_from[2][16];  /* 402: the Metal buffer in each constant buffer */
   uint32_t smp_compare[2]; /* 403 */
   uint32_t nmembers[2];    /* 406 */
   rg_air_member members[2][RG_AIR_MEMBERS];
};
#define RG_AIR_META_MAGIC 0x41495237u
/* set in nlocs: locs are the attributes the vertex descriptor has, and the shader's own live ones become the vertex
 * elements, by rising index (rg_air_meta.attrs); else locs are the elements, which the shader must read exactly */
#define RG_AIR_OWN_ATTRS 0x80000000u
/* 402: with it, a loc's bits from here: what the vertex format's fetch gives (rg_vertex_format_class): 1 or 2, integers, which a
 * shader that reads the attribute as floats converts */
#define RG_AIR_LOC_CLASS 8
/* 402: with it, a pipeline without rasterization (rasterizationEnabled = NO): its vertex function runs for what it writes to memory,
 * and every primitive is clipped away */
#define RG_AIR_NO_RASTER 0x40000000u
/* 418: with it, constant buffers may be bound at any multiple of 4 */
#define RG_AIR_LOOSE 0x20000000u
#define RG_AIR_LOCS_MASK 0xffu

#define RG_TESS_BLOCK 512 /* 416: where a patch draw's air_patch_params begin in constant buffer 0 */

struct rg_air_build {
   struct rg_air_build *next_entry; /* the table (rg_air_entries) */
   struct rg_air_meta meta;
   uint64_t key;
   int state;
   rg_device *dev;
   struct rg_air_stage_copy st[2];
   uint32_t *locs;
   uint32_t nlocs;
   nir_shader *out[2];
   char hex[BLAKE3_HEX_LEN];
   char why[400]; /* RG_AIR_FAILED */
   bool cache;
   bool has_tess; /* 416 */
   rg_air_tess tess;
   /* where a build's time went, per stage (the built line): translation, the constants' pruning (and its rounds and
    * the instructions before and after it), everything after */
   double ms_translate[2], ms_prune[2], ms_rest[2];
   unsigned prune_rounds[2], nir_translated[2], nir_pruned[2];
};
static struct rg_air_build *rg_air_entries;
/* 384: a build finished (rg_air_prepare waits for another thread's of the same pipeline) */
static pthread_cond_t rg_air_done = PTHREAD_COND_INITIALIZER;

static void
rg_air_maplog(char *log, size_t loglen, const char *item)
{
   if (!log || strstr(log, item))
      return;
   size_t l = strlen(log);
   if (l + strlen(item) + 2 < loglen)
      snprintf(log + l, loglen - l, "%s%s", l ? " " : "", item);
}

/* 387: RenderBox's uber_fragment declares 16 samplers of its own beside the pipeline's: the frontend numbers them after those,
 * past the 16 slots there are, though a specialized shader uses a few. The live ones past the end get free slots (one for
 * equal states). to[i]: the slot of the shader's sampler i; false when there are not enough. */
static bool
rg_air_inline_slots(nir_function_impl *impl, const struct air_shader_info *info, uint8_t to[128])
{
   const struct air_resource *own[128] = {NULL};
   uint32_t used = 0;
   for (unsigned i = 0; i < 128; i++)
      to[i] = i;
   for (unsigned i = 0; i < info->num_resources; i++)
      if (info->resources[i].kind == AIR_RESOURCE_SAMPLER && info->resources[i].inline_sampler && info->resources[i].index < 128)
         own[info->resources[i].index] = &info->resources[i];
   for (int past = 0; past < 2; past++) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_tex || !nir_tex_instr_need_sampler(nir_instr_as_tex(instr)))
               continue;
            const unsigned sm = nir_instr_as_tex(instr)->sampler_index;
            if (!past) {
               used |= sm < 16 ? 1u << sm : 0;
               continue;
            }
            if (sm < 16 || sm >= 128 || !own[sm] || to[sm] < 16)
               continue;
            int slot = -1;
            for (unsigned k = 0; k < 128 && slot < 0; k++)
               if (own[k] && to[k] < 16 && (used & (1u << to[k])) && !memcmp(&own[k]->sampler, &own[sm]->sampler, sizeof(own[k]->sampler)))
                  slot = to[k];
            for (int k = 15; k >= 0 && slot < 0; k--)
               if (!(used & (1u << k)))
                  slot = k;
            if (slot < 0)
               return false;
            used |= 1u << slot;
            to[sm] = slot;
         }
      }
   }
   return true;
}

/* 393: the camera's photo fusion numbers its textures up to 35. Those past the 32 slots (patches/mesa/0047) go to free
 * ones. from[i]: the Metal texture in slot i; the number of live textures when that is more than 32. */
static unsigned
rg_air_texture_slots(nir_function_impl *impl, const struct air_shader_info *info, uint8_t from[32])
{
   BITSET_DECLARE(live, 128) = {0};
   nir_foreach_block (block, impl)
      nir_foreach_instr (instr, block)
         if (instr->type == nir_instr_type_tex && nir_instr_as_tex(instr)->texture_index < 128)
            BITSET_SET(live, nir_instr_as_tex(instr)->texture_index);
   for (unsigned i = 0; i < info->num_resources; i++)
      if (info->resources[i].kind == AIR_RESOURCE_TEXTURE && info->resources[i].null_texture && info->resources[i].index < 128)
         BITSET_CLEAR(live, info->resources[i].index);
   for (unsigned i = 0; i < 32; i++)
      from[i] = i;
   unsigned slot = 0;
   for (unsigned i = 32; i < 128; i++) {
      if (!BITSET_TEST(live, i))
         continue;
      while (slot < 32 && BITSET_TEST(live, slot))
         slot++;
      if (slot == 32)
         return BITSET_COUNT(live);
      from[slot++] = i;
   }
   return 0;
}

/* 402: the constant buffer slot of each Metal buffer a stage reads as one (gallium has 15 beside the push block, Metal 31 indices):
 * its own index, or for one past 14 a slot that no other uses; 0xff: none left */
static void
rg_air_constant_slots(nir_function_impl *impl, uint8_t to[32])
{
   uint32_t used = 0;
   nir_foreach_block (block, impl)
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic || nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_ubo)
            continue;
         const nir_src *i = &nir_instr_as_intrinsic(instr)->src[0];
         if (nir_src_is_const(*i) && nir_src_as_uint(*i) < 32)
            used |= 1u << nir_src_as_uint(*i);
      }
   uint32_t taken = used & 0x7fff;
   for (unsigned i = 0; i < 32; i++) {
      to[i] = i < 15 ? i : 0xff;
      if (i < 15 || !(used & (1u << i)) || taken == 0x7fff)
         continue;
      to[i] = ffs(~taken) - 1;
      taken |= 1u << to[i];
   }
}

/* 406: the members of argument buffers among a shader's resources, those `wanted` says it reads; false: more than there is room for */
static bool
rg_air_list_members(const struct air_shader_info *info, bool (*wanted)(const void *, enum air_resource_kind, unsigned), const void *ctx,
                    uint32_t *n, rg_air_member out[RG_AIR_MEMBERS])
{
   *n = 0;
   for (unsigned i = 0; i < info->num_resources; i++) {
      const struct air_resource *r = &info->resources[i];
      if (r->argbuf_set == ~0u || !wanted(ctx, r->kind, r->index))
         continue;
      if (*n == RG_AIR_MEMBERS || r->index > 255 || r->argbuf_set > 30)
         return false;
      const bool buffer = r->kind == AIR_RESOURCE_CONSTANT_BUFFER || r->kind == AIR_RESOURCE_DEVICE_BUFFER;
      out[(*n)++] = (rg_air_member){.kind = buffer ? 0 : r->kind == AIR_RESOURCE_SAMPLER ? 2 : 1, .set = r->argbuf_set, .index = r->index,
                                    .offset = r->argbuf_offset};
   }
   return true;
}

struct rg_air_wanted_ctx {
   const struct rg_air_meta *meta;
   uint32_t stage;
};

static bool
rg_air_wanted(const void *data, enum air_resource_kind kind, unsigned index)
{
   const struct rg_air_wanted_ctx *w = data;
   const struct rg_air_meta *m = w->meta;
   const uint32_t s = w->stage;
   switch (kind) {
   case AIR_RESOURCE_CONSTANT_BUFFER:
      for (unsigned i = 0; i < 16; i++)
         if ((m->cb[s] & (1u << i)) && m->cb_from[s][i] == index)
            return true;
      return false;
   case AIR_RESOURCE_DEVICE_BUFFER:
      return index < 32 && (m->sb[s] & (1u << index));
   case AIR_RESOURCE_TEXTURE:
      for (unsigned i = 0; i < 32; i++)
         if ((m->tex[s] & (1u << i)) && m->tex_from[s][i] == index)
            return true;
      return false;
   case AIR_RESOURCE_IMAGE:
      return index < 32 && (m->img[s] & (1u << index));
   case AIR_RESOURCE_SAMPLER:
      return index < 32 && (m->smp[s] & (1u << index));
   default:
      return false;
   }
}

static bool
rg_cs_wanted(const void *data, enum air_resource_kind kind, unsigned index)
{
   const rg_air_cs_info *ci = data;
   const uint8_t *list;
   uint32_t n;
   switch (kind) {
   case AIR_RESOURCE_CONSTANT_BUFFER: list = ci->cb, n = ci->ncb; break;
   case AIR_RESOURCE_DEVICE_BUFFER: list = ci->sb, n = ci->nsb; break;
   case AIR_RESOURCE_TEXTURE: list = ci->tex, n = ci->ntex; break;
   case AIR_RESOURCE_IMAGE: list = ci->img, n = ci->nimg; break;
   case AIR_RESOURCE_SAMPLER: list = ci->smp, n = ci->nsmp; break;
   default: return false;
   }
   for (uint32_t i = 0; i < n; i++)
      if (list[i] == index)
         return true;
   return false;
}

/* The shader's Metal resource indices to gallium slots, the native layout (322): every Metal index at its own slot, a constant buffer's
 * one further (0 is the push block); those past the slots there are go to free ones (rg_air_constant_slots and its like). What the
 * shader reads goes into *meta. A buffer is bound at its offset rounded down, and the rest, in the push block, is added here to every
 * access (318). false with *why on anything without a slot. */
static bool
rg_air_remap(nir_shader *nir, uint32_t stage, const struct air_shader_info *info, char *why, size_t whylen, char *log, size_t loglen,
             struct rg_air_meta *meta, bool tight)
{
   char item[64];
   const char *sn = stage ? "fs" : "vs";
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   uint8_t sampler_to[128], cb_to[32];
   bool patch_indices = false;
   if (!rg_air_inline_slots(impl, info, sampler_to)) {
      snprintf(why, whylen, "more than 16 samplers, its own included");
      return false;
   }
   const unsigned too_many = rg_air_texture_slots(impl, info, meta->tex_from[stage]);
   if (too_many) {
      snprintf(why, whylen, "%u textures read (32 is the most)", too_many);
      return false;
   }
   rg_air_constant_slots(impl, cb_to);
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs; i++) {
               nir_tex_src_type ty = t->src[i].src_type;
               if (ty == nir_tex_src_texture_offset || ty == nir_tex_src_sampler_offset ||
                   ty == nir_tex_src_texture_handle || ty == nir_tex_src_sampler_handle ||
                   ty == nir_tex_src_texture_deref || ty == nir_tex_src_sampler_deref) {
                  snprintf(why, whylen, "a texture or sampler indexed dynamically");
                  return false;
               }
            }
            int tx = (int)t->texture_index;
            const int sm = (int)t->sampler_index;
            const struct air_resource *own = NULL;
            bool nulltex = false;
            for (unsigned i = 0; i < info->num_resources; i++) {
               const struct air_resource *r = &info->resources[i];
               nulltex |= r->kind == AIR_RESOURCE_TEXTURE && (int)r->index == tx && r->null_texture;
               if (r->kind == AIR_RESOURCE_SAMPLER && (int)r->index == sm && r->inline_sampler)
                  own = r;
            }
            if (t->backend_flags == AIR_TEX_FACES) {
               snprintf(why, whylen, "a cube read texel by texel (kernels alone do so far)");
               return false;
            }
            /* the frontend's null texture (a reserved slot no application binds): reads zero, as Metal's does */
            if (nulltex) {
               snprintf(item, sizeof(item), "%s:t%d(null)=0", sn, tx);
               rg_air_maplog(log, loglen, item);
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&t->def, nir_imm_zero(&b, t->def.num_components, t->def.bit_size));
               continue;
            }
            for (int i = 0; tx >= 32 && i < 32; i++)
               if (meta->tex_from[stage][i] == tx)
                  t->texture_index = tx = i;
            const bool samples = nir_tex_instr_need_sampler(t);
            const int slot = samples && sm < 128 ? sampler_to[sm] : sm;
            if (tx >= 32 || (samples && slot >= 16)) {
               snprintf(why, whylen, "texture %d / sampler %d past the 32 / 16 there are", tx, sm);
               return false;
            }
            meta->tex[stage] |= 1u << tx;
            if (samples && own) {
               /* the shader's own sampler: a state of its own at its slot (rg_air_native_fill makes it) */
               meta->inl_state[stage][slot] = own->sampler;
               meta->inl[stage] |= 1u << slot;
               t->sampler_index = slot;
            } else if (samples) {
               meta->smp[stage] |= 1u << sm;
               if (t->is_shadow)
                  meta->smp_compare[stage] |= 1u << sm;
            }
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         int src = 0, osrc = -1;
         enum { CB, SB, IMG } kind;
         switch (in->intrinsic) {
         case nir_intrinsic_load_ubo:
            osrc = 1, kind = CB;
            break;
         case nir_intrinsic_get_ubo_size:
            kind = CB;
            break;
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
            osrc = 1, kind = SB;
            break;
         case nir_intrinsic_store_ssbo:
            src = 1, osrc = 2, kind = SB;
            break;
         case nir_intrinsic_get_ssbo_size: { /* 402: a buffer's address (nir_air.h) */
            if (!nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0]) > 30) {
               snprintf(why, whylen, "a comparison of buffer addresses");
               return false;
            }
            const unsigned at = 256 + stage * 128 + 4 * nir_src_as_uint(in->src[0]);
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&in->def, nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, at), .align_mul = 16,
                                                   .align_offset = at % 16, .range_base = 0, .range = 512));
            meta->facts |= RG_AIR_FACT_ADDRESSES;
            continue;
         }
         case nir_intrinsic_image_load:
         case nir_intrinsic_image_store:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_image_size:
         case nir_intrinsic_image_samples:
            kind = IMG;
            break;
         default: {
            const char *n = nir_intrinsic_infos[in->intrinsic].name;
            if (in->intrinsic == nir_intrinsic_load_global || in->intrinsic == nir_intrinsic_load_global_constant ||
                in->intrinsic == nir_intrinsic_store_global || in->intrinsic == nir_intrinsic_global_atomic ||
                in->intrinsic == nir_intrinsic_global_atomic_swap || strstr(n, "image_deref") || strstr(n, "bindless")) {
               snprintf(why, whylen, "a device address or handle (%s)", n);
               return false;
            }
            continue;
         }
         }
         if (!nir_src_is_const(in->src[src])) {
            snprintf(why, whylen, "%s with a dynamic index", nir_intrinsic_infos[in->intrinsic].name);
            return false;
         }
         const unsigned metal = nir_src_as_uint(in->src[src]);
         if (metal == AIR_PATCH_SLOT && kind != IMG && !stage && nir->info.stage == MESA_SHADER_TESS_EVAL) {
            /* 416: a patch draw's own block and its control point indices (air_patch_fetch) */
            if (kind == CB) {
               b.cursor = nir_before_instr(instr);
               nir_src_rewrite(&in->src[0], nir_imm_int(&b, 0));
               nir_src_rewrite(&in->src[1], nir_iadd_imm(&b, in->src[1].ssa, RG_TESS_BLOCK));
            } else {
               patch_indices = true;
            }
            continue;
         }
         if (metal >= (kind == IMG ? 8 : 31) || (kind == CB && cb_to[metal] >= 15)) {
            snprintf(why, whylen, "%s %u past the slots there are", kind == IMG ? "image" : "buffer", metal);
            return false;
         }
         const unsigned slot = kind == CB ? cb_to[metal] : metal;
         *(kind == IMG ? &meta->img[stage] : kind == CB ? &meta->cb[stage] : &meta->sb[stage]) |= 1u << slot;
         if (kind == CB)
            meta->cb_from[stage][slot] = metal;
         snprintf(item, sizeof(item), "%s:%s%u", sn, kind == IMG ? "img" : kind == CB ? "cb" : "sb", metal);
         rg_air_maplog(log, loglen, item);
         b.cursor = nir_before_instr(instr);
         nir_src_rewrite(&in->src[src], nir_imm_int(&b, kind == CB ? slot + 1 : slot));
         if (osrc < 0)
            continue;
         nir_def *res = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, stage * 128 + 4 * metal), .align_mul = 4,
                                     .align_offset = 0, .range_base = 0, .range = ~0);
         const int fixed_at = nir_src_is_const(in->src[osrc]) ? (int)(nir_src_as_uint(in->src[osrc]) & 15) : -1;
         nir_src_rewrite(&in->src[osrc], nir_iadd(&b, in->src[osrc].ssa, res));
         if (nir_intrinsic_has_align_mul(in)) {
            uint32_t al = MIN2(nir_combined_align(nir_intrinsic_align_mul(in), nir_intrinsic_align_offset(in)), 4);
            uint32_t at = nir_intrinsic_align_offset(in);
            if (tight && kind == CB) {
               /* 418: the residual offset is a multiple of 16 (render.rs takes the other shaders for a draw where it is not), so that ir3 knows
                * where in a vector of four each value lies: it chose them by the offset at the start of every draw, ~600 instructions for
                * Core Animation's usual pair, vertex, binning and fragment shader together */
               al = MIN2(nir_intrinsic_align_mul(in), 16);
               if (fixed_at >= 0)
                  al = 16, at = fixed_at;
            }
            nir_intrinsic_set_align(in, al, at % al);
         }
         if (nir_intrinsic_has_range_base(in)) {
            nir_intrinsic_set_range_base(in, 0);
            nir_intrinsic_set_range(in, ~0u);
         }
      }
   }
   nir->info.num_ubos = meta->cb[stage] ? util_last_bit(meta->cb[stage]) + 1 : 1;
   nir->info.num_ssbos = patch_indices ? AIR_PATCH_SLOT + 1 : util_last_bit(meta->sb[stage]);
   nir->info.num_images = util_last_bit(meta->img[stage]);
   (void)nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

/* the AIR shaders' narrow buffer loads as 32-bit ones (316): the frontend keeps Metal's half and short fields at their
 * width (`16x4 load_ubo` for a blur's weights), and gallium freedreno reads a 16-bit SSBO element through its R32
 * buffer descriptors at the wrong address (a 16-bit ldib counts in units of a descriptor freedreno does not make); constant buffers
 * too, where a 16-bit read of a pushed range is the other suspect for 315's missing blur and glass */
static nir_mem_access_size_align
air_loads_32(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size, uint32_t align_mul, uint32_t align_offset,
             bool offset_is_const, enum gl_access_qualifier access, const void *data)
{
   uint32_t align = nir_combined_align(align_mul, align_offset);
   if ((intrin == nir_intrinsic_load_ssbo || intrin == nir_intrinsic_load_ubo) && (bit_size < 32 || align < 4))
      return (nir_mem_access_size_align){.num_components = 1, .bit_size = 32, .align = 4,
                                          .shift = nir_mem_access_shift_method_scalar};
   return (nir_mem_access_size_align){.num_components = bytes / (bit_size / 8), .bit_size = bit_size, .align = 1,
                                       .shift = nir_mem_access_shift_method_scalar};
}

/* coord::pixel constexpr samplers (317): the frontend leaves their coordinates in texels and expects the runtime to make
 * an unnormalized sampler state (its air_run harness does); relish's sampler states are
 * normalized, so the coordinates are divided by the level-0 size here, before
 * the slots are rewritten (the size query copies the texture index) */
static bool
rg_air_pixel_coords(nir_shader *nir, const struct air_shader_info *info, unsigned *count)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(instr);
         if (!nir_tex_instr_need_sampler(t))
            continue;
         const struct air_resource *r = NULL;
         for (unsigned i = 0; i < info->num_resources; i++)
            if (info->resources[i].kind == AIR_RESOURCE_SAMPLER && info->resources[i].index == t->sampler_index &&
                info->resources[i].inline_sampler)
               r = &info->resources[i];
         if (!r || !r->sampler.pixel_coord)
            continue;
         int ci = nir_tex_instr_src_index(t, nir_tex_src_coord);
         if (ci < 0)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *coord = t->src[ci].src.ssa;
         unsigned n = t->coord_components - (t->is_array ? 1 : 0);
         nir_def *size = nir_i2fN(&b, nir_get_texture_size(&b, t), coord->bit_size);
         nir_def *c[4];
         for (unsigned k = 0; k < coord->num_components && k < 4; k++)
            c[k] = k < n ? nir_fdiv(&b, nir_channel(&b, coord, k), nir_channel(&b, size, k)) : nir_channel(&b, coord, k);
         nir_src_rewrite(&t->src[ci].src, nir_vec(&b, c, coord->num_components));
         (*count)++;
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* 16-bit varyings as 32-bit ones (321): the frontend passes Metal's half varyings at their width (Core Animation's
 * `color_lin` is an f16vec4 from the vertex stage to the fragment stage), and gallium freedreno's varying linking
 * (ir3_link_shaders, the VPC layout) is only ever fed 32-bit ones by its other frontends -- the 320 lock screen's and
 * 319 Settings' fills took their colour from a half varying and came out saturated garbage. The vertex stage widens
 * its stores, the fragment stage loads 32 bits and narrows; */
static bool
rg_air_widen_varyings(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   mesa_shader_stage st = b->shader->info.stage;
   if ((st == MESA_SHADER_VERTEX || st == MESA_SHADER_TESS_EVAL) && in->intrinsic == nir_intrinsic_store_output) {
      nir_io_semantics sem = nir_intrinsic_io_semantics(in);
      if (in->src[0].ssa->bit_size != 16 || sem.location < VARYING_SLOT_VAR0)
         return false;
      b->cursor = nir_before_instr(&in->instr);
      nir_alu_type t = nir_intrinsic_src_type(in);
      nir_def *v = nir_alu_type_get_base_type(t) == nir_type_float ? nir_f2f32(b, in->src[0].ssa)
                   : nir_alu_type_get_base_type(t) == nir_type_int ? nir_i2i32(b, in->src[0].ssa)
                                                                   : nir_u2u32(b, in->src[0].ssa);
      nir_src_rewrite(&in->src[0], v);
      nir_intrinsic_set_src_type(in, nir_alu_type_get_base_type(t) | 32);
      return true;
   }
   if (st == MESA_SHADER_FRAGMENT &&
       (in->intrinsic == nir_intrinsic_load_interpolated_input || in->intrinsic == nir_intrinsic_load_input)) {
      nir_io_semantics sem = nir_intrinsic_io_semantics(in);
      if (in->def.bit_size != 16 || sem.location < VARYING_SLOT_VAR0)
         return false;
      nir_alu_type t = nir_intrinsic_dest_type(in);
      in->def.bit_size = 32;
      nir_intrinsic_set_dest_type(in, nir_alu_type_get_base_type(t) | 32);
      b->cursor = nir_after_instr(&in->instr);
      nir_def *n = nir_alu_type_get_base_type(t) == nir_type_float ? nir_f2f16(b, &in->def)
                   : nir_alu_type_get_base_type(t) == nir_type_int ? nir_i2i16(b, &in->def)
                                                                   : nir_u2u16(b, &in->def);
      nir_def_rewrite_uses_after(&in->def, n);
      return true;
   }
   return false;
}

/* 402: a vertex input the shader reads as floats whose format holds integers (Minecraft's UShort2): fetched as integers, which is what
 * the vertex elements give, and converted here (a value of 3 is 3.0, as in Metal) */
static bool
rg_air_int_attribute(nir_shader *nir, nir_variable *var, bool is_signed)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   const unsigned comps = glsl_get_vector_elements(var->type);
   if (!glsl_type_is_vector_or_scalar(var->type))
      return false;
   nir_foreach_block (block, impl)
      nir_foreach_instr (instr, block)
         if (instr->type == nir_instr_type_deref && nir_instr_as_deref(instr)->deref_type != nir_deref_type_var &&
             nir_deref_instr_get_variable(nir_instr_as_deref(instr)) == var)
            return false;
   var->type = glsl_vector_type(is_signed ? GLSL_TYPE_INT : GLSL_TYPE_UINT, comps);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type == nir_deref_type_var && d->var == var)
               d->type = var->type;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic || nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_deref ||
             nir_intrinsic_get_var(nir_instr_as_intrinsic(instr), 0) != var)
            continue;
         nir_def *def = &nir_instr_as_intrinsic(instr)->def;
         const unsigned bits = def->bit_size;
         def->bit_size = 32;
         b.cursor = nir_after_instr(instr);
         nir_def *f = is_signed ? nir_i2fN(&b, def, bits) : nir_u2fN(&b, def, bits);
         nir_def_rewrite_uses_after(def, f);
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

static nir_shader *
rg_air_build_stage(struct rg_air_build *bd, unsigned si, void *mem, struct air_shader_info *info,
                   const struct air_shader_info *vs_info, char *why, size_t whylen, char *log, size_t loglen)
{
   struct rg_air_stage_copy *sc = &bd->st[si];
   struct pipe_screen *screen = bd->dev->screen;
   const bool tess = si == 0 && bd->has_tess;
   mesa_shader_stage st = si ? MESA_SHADER_FRAGMENT : tess ? MESA_SHADER_TESS_EVAL : MESA_SHADER_VERTEX;
   const uint8_t *bc = sc->bc;
   size_t size = sc->size;
   if (!rg_air_unwrap(&bc, &size)) {
      snprintf(why, whylen, "%s: bitcode wrapper points past the module", sc->entry);
      return NULL;
   }
   struct air_to_nir_options options;
   rg_air_options(mem, &options, sc->consts, sc->nconsts, sc->linked, sc->nlinked);
   struct air_patch_fetch fetch = {0};
   if (tess) {
      const rg_air_tess *t = &bd->tess;
      for (unsigned i = 0; i < 31; i++) {
         const rg_air_tess_attr *a = &t->attr[i];
         fetch.attr[i].there = a->there;
         fetch.attr[i].format = a->format, fetch.attr[i].buffer = a->buffer, fetch.attr[i].step = a->step;
         fetch.attr[i].offset = a->offset, fetch.attr[i].stride = a->stride, fetch.attr[i].rate = a->rate;
      }
      fetch.index_size = t->index_size;
      /* pow2 (0): the control shader rounds, and then it is integer (1) */
      fetch.spacing = t->partition == 2 ? TESS_SPACING_FRACTIONAL_ODD : t->partition == 3 ? TESS_SPACING_FRACTIONAL_EVEN : TESS_SPACING_EQUAL;
      fetch.ccw = t->ccw;
      options.patch = &fetch;
   }
   const char *err = NULL;
   uint64_t tt0 = os_time_get_nano();
   nir_shader *nir;
   if (st == MESA_SHADER_FRAGMENT && !size) {
      /* 402: no fragment function: depth and stencil alone, by a shader that does nothing (freedreno draws nothing without one) */
      memset(info, 0, sizeof(*info));
      nir_builder nb = nir_builder_init_simple_shader(st, screen->nir_options[st], "relish_no_fragment");
      nir = nb.shader;
      ralloc_steal(mem, nir);
   } else {
      nir = air_to_nir(mem, bc, size, sc->entry, &options, screen->nir_options[st], info, &err);
   }
   uint64_t tt1 = os_time_get_nano();
   bd->ms_translate[si] = (tt1 - tt0) / 1e6;
   if (!nir || nir->info.stage != st) {
      snprintf(why, whylen, "%s: %s", sc->entry, !nir ? (err ? err : "refused") : "another stage's function");
      return NULL;
   }
   char name[200];
   snprintf(name, sizeof(name), "air:%s", sc->entry);
   nir->info.name = ralloc_strdup(nir, name);
   /* the branches the pipeline's constants switch off go first (316): Core Animation's uber shader is ~80k NIR
    * instructions as translated and a few hundred live, and the vertex attributes metal2vulkan's plan has are the
    * ones the specialized shader still reads */
   bd->nir_translated[si] = rg_air_nir_instrs(nir);
   /* scratch (the translated allocas) to SSA values first: the constants' values reach their branches through it,
    * and the pruning below stopped at half of a fixed_frag_lph_cph (79551 -> 39644 in 2 rounds, then ~1.8 s of the
    * later passes on what was left: 324) */
   {
      bool early_scratch = false;
      NIR_PASS(early_scratch, nir, nir_lower_scratch_to_var);
      if (early_scratch) {
         NIR_PASS(_, nir, nir_split_var_copies);
         NIR_PASS(_, nir, nir_lower_var_copies);
      }
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }
   bd->prune_rounds[si] = 0;
   for (int pass = 0; pass < 12; pass++) {
      bool progress = false;
      bd->prune_rounds[si]++;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_dce);
      if (!progress)
         break;
   }
   /* 387: a call of a function the pipeline does not link, not folded away (air_to_nir.c's mark for one) */
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block)
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_printf_buffer_size) {
               snprintf(why, whylen, "%s: calls a visible function that is not linked", sc->entry);
               return NULL;
            }
   uint64_t tt2 = os_time_get_nano();
   bd->ms_prune[si] = (tt2 - tt1) / 1e6;
   bd->nir_pruned[si] = rg_air_nir_instrs(nir);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
   unsigned pixel = 0;
   NIR_PASS(_, nir, rg_air_pixel_coords, info, &pixel);
   if (pixel) {
      char item[96];
      snprintf(item, sizeof(item), "%s:%u-pixel-coord-samples", si ? "fs" : "vs", pixel);
      rg_air_maplog(log, loglen, item);
   }
   /* [[point_coord]]: the TEX7 varying, which the vertex
    * stage writes as 0 (below) and the rasterizer replaces with the sprite coordinate for point draws
    * (sprite_coord_enable bit 7). Core Animation's general fragment shader reads it on every draw. */
   if (st == MESA_SHADER_FRAGMENT) {
      const nir_lower_sysvals_to_varyings_options sysvals = {.point_coord = true};
      bool pntc = false;
      NIR_PASS(pntc, nir, nir_lower_sysvals_to_varyings, &sysvals);
      if (pntc) {
         nir_foreach_shader_in_variable (var, nir)
            if (var->data.location == VARYING_SLOT_PNTC) {
               var->data.location = VARYING_SLOT_TEX7;
               var->data.driver_location = nir->num_inputs++;
            }
         rg_air_maplog(log, loglen, "fs:point_coord->TEX7");
      }
   } else {
      nir_function_impl *vimpl = nir_shader_get_entrypoint(nir);
      nir_builder vb = nir_builder_at(nir_after_impl(vimpl));
      nir_variable *pv = nir_variable_create(nir, nir_var_shader_out, glsl_vec_type(2), "relish_pntc");
      pv->data.location = VARYING_SLOT_TEX7;
      pv->data.driver_location = nir->num_outputs++;
      nir_store_var(&vb, pv, nir_imm_vec2(&vb, 0.0f, 0.0f), 0x3);
      /* 402: a vertex function without a position (void: it writes buffers), or a pipeline that does not rasterize */
      nir_variable *pos = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
      if (!pos || (bd->nlocs & RG_AIR_NO_RASTER)) {
         if (!pos) {
            pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "relish_no_position");
            pos->data.location = VARYING_SLOT_POS;
            pos->data.driver_location = nir->num_outputs++;
         }
         nir_store_var(&vb, pos, nir_imm_vec4(&vb, -2.0f, -2.0f, -2.0f, 1.0f), 0xf);
         rg_air_maplog(log, loglen, "vs:clipped");
      }
      (void)nir_progress(true, vimpl, nir_metadata_control_flow);
   }
   char r[300];
   if (!rg_air_remap(nir, si, info, r, sizeof(r), log, loglen, &bd->meta, RELISH_TIGHT && !(bd->nlocs & RG_AIR_LOOSE))) {
      snprintf(why, whylen, "%s: %s", sc->entry, r);
      return NULL;
   }
   if (!rg_air_list_members(info, rg_air_wanted, &(struct rg_air_wanted_ctx){&bd->meta, si}, &bd->meta.nmembers[si], bd->meta.members[si])) {
      snprintf(why, whylen, "%s: more than %u members of argument buffers", sc->entry, RG_AIR_MEMBERS);
      return NULL;
   }
   if (tess) {
      /* its attributes are read from the buffers (air_patch_fetch) */
   } else if (st == MESA_SHADER_VERTEX) {
      /* the vertex elements are the attributes the shader still reads, by rising Metal index (384), element i feeding the i-th input
       * (fd6 VFD_DEST_CNTL): an attribute's place among them is its driver_location */
      nir_variable *in[32];
      unsigned count = 0;
      bool many = false;
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.location < VERT_ATTRIB_GENERIC0)
            continue;
         if (count == 32) {
            many = true;
            break;
         }
         in[count++] = var;
      }
      const uint32_t nlocs = bd->nlocs & RG_AIR_LOCS_MASK;
      if (!many) {
         uint32_t live = 0, as_float = 0;
         for (unsigned i = 0; i < count; i++) {
            uint32_t l = in[i]->data.location - VERT_ATTRIB_GENERIC0;
            bool has = false;
            unsigned class = 0;
            for (uint32_t k = 0; k < nlocs; k++)
               if ((bd->locs[k] & ((1u << RG_AIR_LOC_CLASS) - 1)) == l) {
                  has = true;
                  class = bd->locs[k] >> RG_AIR_LOC_CLASS;
               }
            if (l > 31 || !has) {
               snprintf(why, whylen, "%s: reads attribute %u, which the vertex descriptor does not have", sc->entry, l);
               return NULL;
            }
            live |= 1u << l;
            const bool flt = glsl_type_is_float_16_32_64(glsl_without_array(in[i]->type));
            if (flt && class) {
               if (!rg_air_int_attribute(nir, in[i], class == 2)) {
                  snprintf(why, whylen, "%s: reads the integers of attribute %u as floats in a form not known", sc->entry, l);
                  return NULL;
               }
               char item[48];
               snprintf(item, sizeof(item), "vs:attr%u=float(%s)", l, class == 2 ? "int" : "uint");
               rg_air_maplog(log, loglen, item);
            } else if (flt) {
               as_float |= 1u << l;
            }
         }
         if (util_bitcount(live) != count) {
            snprintf(why, whylen, "%s: a vertex attribute in more than one input", sc->entry);
            return NULL;
         }
         for (unsigned i = 0; i < count; i++)
            in[i]->data.driver_location =
               util_bitcount(live & ((1u << (in[i]->data.location - VERT_ATTRIB_GENERIC0)) - 1));
         bd->meta.attrs = live;
         bd->meta.attrs_float = as_float;
      }
      if (many) {
         snprintf(why, whylen, "%s: reads more than 32 vertex attributes", sc->entry);
         return NULL;
      }
      nir->num_inputs = count;
   } else {
      /* inputs to the vertex stage's outputs by their AIR names (each module numbers its own varyings) */
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.location < VARYING_SLOT_VAR0)
            continue;
         const char *vname = NULL;
         for (unsigned i = 0; i < info->num_varyings; i++)
            if (info->varyings[i].slot == (unsigned)var->data.location)
               vname = info->varyings[i].name;
         int to = -1;
         for (unsigned i = 0; vname && vs_info && i < vs_info->num_varyings; i++)
            if (vs_info->varyings[i].name && !strcmp(vs_info->varyings[i].name, vname))
               to = (int)vs_info->varyings[i].slot;
         if (to < 0) {
            snprintf(why, whylen, "%s: input %s has no vertex output of that name", sc->entry, vname ? vname : "?");
            return NULL;
         }
         var->data.location = to;
      }
      /* raster order for framebuffer fetch (Metal's programmable blending: each fragment sees the ones drawn before it) */
      nir_foreach_shader_out_variable (var, nir) {
         if (var->data.fb_fetch_output) {
            var->data.access |= ACCESS_COHERENT;
            nir->info.fs.fbfetch_coherent = true;
         }
      }
   }
   NIR_PASS(_, nir, nir_lower_system_values);
   const nir_lower_compute_system_values_options csv = {0};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, rg_air_type_size_vec4,
            nir_lower_io_use_interpolated_input_intrinsics);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_air_widen_varyings, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_air_derivs_32, nir_metadata_control_flow, NULL);
   bool scratch = false;
   NIR_PASS(scratch, nir, nir_lower_scratch_to_var);
   if (scratch) {
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   {
      const nir_lower_mem_access_bit_sizes_options narrow = {.callback = air_loads_32,
                                                             .modes = nir_var_mem_ssbo | nir_var_mem_ubo};
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &narrow);
   }
   if (rg_air_f32_wanted(sc->entry)) {
      bool w = false;
      NIR_PASS(w, nir, rg_air_widen_f16);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
      char note[300];
      snprintf(note, sizeof(note), "air draw %s: half arithmetic at 32 bits (%s)", sc->entry,
               w ? "widened" : "none found");
      relish_note_c(note);
   }
   unsigned ubos = nir->info.num_ubos, ssbos = nir->info.num_ssbos, imgs = nir->info.num_images;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ubos = ubos;
   nir->info.num_ssbos = ssbos;
   nir->info.num_images = imgs;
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
   if (nir->info.writes_memory)
      bd->meta.facts |= si == 0 ? RG_AIR_FACT_VS_WRITES : RG_AIR_FACT_FS_WRITES;
   if (st == MESA_SHADER_FRAGMENT) {
      const uint64_t written = nir->info.outputs_written;
      if (nir->info.fs.uses_discard)
         bd->meta.facts |= RG_AIR_FACT_DISCARD;
      if (written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))
         bd->meta.facts |= RG_AIR_FACT_SAMPLE_MASK;
      bd->meta.colors = written & BITFIELD64_BIT(FRAG_RESULT_COLOR) ? 0xff : (written >> FRAG_RESULT_DATA0) & 0xff;
   }
   screen->finalize_nir(screen, nir, true);
   /* After finalize, as the linked path does it. What the shader leaves undefined (an uninitialised local after scratch became SSA, the frontend's undef for a
    * load through null, a varying the vertex stage never writes) gets no register write in ir3 and reads whatever
    * the register held: a different picture every draw. The linked metal2vulkan path zeroes it for that reason
    * (rg_shaders_create_linked, WindowServer's flicker, 2026-12-12); the AIR path did not (the glass flickered in
    * 327). Noted once per function when it finds any. */
   {
      bool uz = false;
      NIR_PASS(uz, nir, nir_lower_undef_to_zero, NULL);
      if (uz) {
         char item[96];
         snprintf(item, sizeof(item), "%s:undef=0", si ? "fs" : "vs");
         rg_air_maplog(log, loglen, item);
      }
   }
   /* /var/local/relish-nmb-air-dump names functions whose drawn NIR is written out (as the shadow mode's) */
   if (rg_air_dump_wanted(sc->entry)) {
      static unsigned dn;
      rg_air_dump(nir, sc->entry, 1000 + ++dn, "draw");
   }
   bd->ms_rest[si] = (os_time_get_nano() - tt2) / 1e6;
   ralloc_steal(NULL, nir);
   return nir;
}

static void
rg_air_meta_store(const char *dir, const char *hex, const struct rg_air_meta *m)
{
   char path[640], tmp[700];
   snprintf(path, sizeof(path), "%s/%s.air", dir, hex);
   snprintf(tmp, sizeof(tmp), "%s.%d.tmp", path, (int)getpid());
   FILE *fp = fopen(tmp, "wb");
   if (!fp)
      return;
   bool ok = fwrite(m, sizeof(*m), 1, fp) == 1;
   ok = fclose(fp) == 0 && ok;
   if (ok && rename(tmp, path) == 0)
      chmod(path, 0666);
   else
      unlink(tmp);
}

static bool
rg_air_meta_load(const char *dir, const char *hex, struct rg_air_meta *m)
{
   char path[640];
   snprintf(path, sizeof(path), "%s/%s.air", dir, hex);
   FILE *fp = fopen(path, "rb");
   if (!fp)
      return false;
   bool ok = fread(m, sizeof(*m), 1, fp) == 1 && m->magic == RG_AIR_META_MAGIC;
   fclose(fp);
   return ok;
}

/* a Metal constexpr sampler (the frontend's decoded word) as a gallium sampler state; coord::pixel stays normalized
 * (rg_air_pixel_coords divides in the shader) */
static rg_sampler *
rg_air_make_sampler(rg_device *dev, const struct air_sampler_state *a)
{
   /* AIR address -> VkSamplerAddressMode (rg_sampler_create's numbering) and the border it needs */
   static const int addr[] = {3 /* clamp to zero: border, transparent */, 2, 0, 1, 3};
   rg_sampler_desc d = {0};
   for (int i = 0; i < 3; i++)
      d.address[i] = a->address[i] <= AIR_SAMPLER_CLAMP_TO_BORDER ? addr[a->address[i]] : 2;
   d.mag_filter = a->mag_filter == AIR_SAMPLER_NEAREST ? 0 : 1;
   d.min_filter = a->min_filter == AIR_SAMPLER_NEAREST ? 0 : 1;
   d.mipmap_mode = a->mip_filter == AIR_SAMPLER_MIP_LINEAR ? 1 : 0;
   d.lod_bias = 0;
   d.min_lod = _mesa_half_to_float(a->lod_min);
   d.max_lod = _mesa_half_to_float(a->lod_max);
   if (a->mip_filter == AIR_SAMPLER_MIP_NONE) {
      /* 403: not 0: a level of detail of 0 counts as magnified, and the minification filter was never used (tables.rs) */
      d.min_lod = MIN2(d.min_lod, 0.25f);
      d.max_lod = 0.25f;
   }
   d.max_anisotropy = a->max_anisotropy > 1 ? (float)a->max_anisotropy : 0;
   /* Metal's compare codes (less 1, less_equal 2, greater 3, greater_equal 4, equal 5, not_equal 6, always 7) as
    * VkCompareOp; 0 and 8 ("never, or none stated": what an ordinary constexpr sampler carries) are no comparison.
    * 322-324 passed the code through, and every such sampler compared (the wallpaper poster's noise texture read
    * as 0/1 per texel, whose derivatives are its film grain: a coarse, grainy wallpaper). */
   static const int32_t vk_compare[9] = {-1, 1, 3, 4, 6, 2, 5, 7, -1};
   d.compare = a->compare_func < 9 ? vk_compare[a->compare_func] : -1;
   /* Metal border colour: 0 transparent black, 1 opaque black, 2 opaque white -> VkBorderColor float 0, 2, 4 */
   d.border_color = a->border_color == 1 ? 2 : a->border_color == 2 ? 4 : 0;
   d.reduction = 0;
   d.unnormalized = 0;
   return rg_sampler_create(dev, &d);
}

static void
rg_air_native_fill(rg_device *dev, const struct rg_air_meta *m, rg_air_native *out)
{
   memset(out, 0, sizeof(*out));
   for (int st = 0; st < 2; st++) {
      out->cb[st] = m->cb[st];
      out->sb[st] = m->sb[st];
      out->tex[st] = m->tex[st];
      memcpy(out->tex_from[st], m->tex_from[st], sizeof(out->tex_from[st]));
      memcpy(out->cb_from[st], m->cb_from[st], sizeof(out->cb_from[st]));
      out->smp_compare[st] = m->smp_compare[st];
      out->smp[st] = m->smp[st];
      out->img[st] = m->img[st];
      u_foreach_bit (sidx, m->inl[st])
         if (sidx < 16)
            out->fixed[st][sidx] = rg_air_make_sampler(dev, &m->inl_state[st][sidx]);
   }
   out->fbfetch = m->fbfetch;
   out->attrs = m->attrs;
   out->attrs_float = m->attrs_float;
   out->colors = m->colors;
   out->facts = m->facts;
   memcpy(out->nmembers, m->nmembers, sizeof(out->nmembers));
   memcpy(out->members, m->members, sizeof(out->members));
}

static void
rg_air_free_stage(struct rg_air_stage_copy *c)
{
   for (uint32_t i = 0; c->linked && i < c->nlinked; i++) {
      free((void *)c->linked[i].name);
      free((void *)c->linked[i].bc);
      free((void *)c->linked[i].consts);
   }
   free(c->linked);
   free(c->bc);
   free(c->consts);
   c->linked = NULL;
   c->bc = NULL;
   c->consts = NULL;
}

static void
rg_air_build_run(struct rg_air_build *bd)
{
   char why[400] = "", line[1700];
   uint64_t t0 = os_time_get_nano();
   void *mem = ralloc_context(NULL);
   struct air_shader_info vi, fi;
   char maps[900] = "";
   nir_shader *v = rg_air_build_stage(bd, 0, mem, &vi, NULL, why, sizeof(why), maps, sizeof(maps));
   nir_shader *f = v ? rg_air_build_stage(bd, 1, mem, &fi, &vi, why, sizeof(why), maps, sizeof(maps)) : NULL;
   uint64_t t1 = os_time_get_nano();
   /* the frontend's notes (what it says the runtime owes a shader): logged once per function */
   for (int k = 0; k < 2 && f; k++) {
      const struct air_shader_info *in = k ? &fi : &vi;
      for (unsigned i = 0; i < in->num_notes && i < 6; i++) {
         static char seen[64][96];
         static unsigned nseen;
         char tag[96];
         snprintf(tag, sizeof(tag), "%s#%u", bd->st[k].entry, i);
         bool dup = false;
         for (unsigned q = 0; q < nseen; q++)
            dup |= !strcmp(seen[q], tag);
         if (dup)
            continue;
         if (nseen < 64)
            snprintf(seen[nseen++], sizeof(seen[0]), "%s", tag);
         char nl[900];
         snprintf(nl, sizeof(nl), "air draw note %s: %s", bd->st[k].entry, in->notes[i]);
         relish_note_c(nl);
      }
   }
   if (v && f) {
      bd->meta.magic = RG_AIR_META_MAGIC;
      bd->meta.fbfetch = f->info.fs.uses_fbfetch_output;
      if (bd->cache) {
         rg_nir_cache_store(rg_nir_cache_dir(), bd->hex, v, f);
         rg_air_meta_store(rg_nir_cache_dir(), bd->hex, &bd->meta);
      }
      snprintf(line, sizeof(line), "air draw %s / %s: built in %.0f ms (NIR %u + %u, %u attributes; vs translate %.0f, "
               "prune %.0f in %u rounds %u -> %u, rest %.0f; fs translate %.0f, prune %.0f in %u rounds %u -> %u, rest "
               "%.0f); slots %s", bd->st[0].entry, bd->st[1].entry, (t1 - t0) / 1e6,
               rg_air_nir_instrs(v), rg_air_nir_instrs(f),
               (unsigned)util_bitcount(bd->meta.attrs), bd->ms_translate[0], bd->ms_prune[0],
               bd->prune_rounds[0], bd->nir_translated[0], bd->nir_pruned[0], bd->ms_rest[0], bd->ms_translate[1],
               bd->ms_prune[1], bd->prune_rounds[1], bd->nir_translated[1], bd->nir_pruned[1], bd->ms_rest[1], maps);
   } else {
      ralloc_free(v);
      ralloc_free(f);
      v = f = NULL;
      snprintf(line, sizeof(line), "air draw %s / %s: refused: %s", bd->st[0].entry, bd->st[1].entry, why);
      snprintf(bd->why, sizeof(bd->why), "%s", why);
   }
   relish_note_c(line);
   ralloc_free(mem);
   pthread_mutex_lock(&rg_air_lock);
   bd->out[0] = v;
   bd->out[1] = f;
   bd->state = v ? RG_AIR_BUILT : RG_AIR_FAILED;
   for (int i = 0; i < 2; i++)
      rg_air_free_stage(&bd->st[i]);
   free(bd->locs);
   bd->locs = NULL;
   pthread_cond_broadcast(&rg_air_done);
   pthread_mutex_unlock(&rg_air_lock);
}

static bool
rg_air_copy_stage(struct rg_air_stage_copy *c, const rg_air_stage_in *in)
{
   c->size = in->size;
   c->nconsts = in->nconsts;
   c->bc = malloc(in->size ? in->size : 1);
   c->entry = strdup(in->entry ? in->entry : "?");
   c->consts = calloc(in->nconsts ? in->nconsts : 1, sizeof(rg_air_const));
   c->linked = calloc(in->nlinked ? in->nlinked : 1, sizeof(rg_air_linked));
   if (!c->bc || !c->entry || !c->consts || !c->linked)
      return false;
   if (in->size)
      memcpy(c->bc, in->bc, in->size);
   if (in->nconsts)
      memcpy(c->consts, in->consts, in->nconsts * sizeof(rg_air_const));
   for (uint32_t i = 0; i < in->nlinked; i++) {
      const rg_air_linked *l = &in->linked[i];
      uint8_t *bc = malloc(l->size ? l->size : 1);
      rg_air_const *k = calloc(l->nconsts ? l->nconsts : 1, sizeof(*k));
      c->linked[c->nlinked++] = (rg_air_linked){.name = strdup(l->name ? l->name : "?"), .bc = bc, .size = l->size, .consts = k,
                                                .nconsts = l->nconsts};
      if (!bc || !k)
         return false;
      memcpy(bc, l->bc, l->size);
      if (l->nconsts)
         memcpy(k, l->consts, l->nconsts * sizeof(*k));
   }
   return true;
}

/* what a shader depends on beside its own code, name and constants, hashed into its cache name: nothing without linked functions,
 * so that names stay as they were */
static void
rg_air_hash_linked(blake3_hasher *h, const rg_air_stage_in *in)
{
   for (uint32_t i = 0; i < in->nlinked; i++) {
      const rg_air_linked *l = &in->linked[i];
      _mesa_blake3_update(h, l->name, strlen(l->name) + 1);
      _mesa_blake3_update(h, &l->size, sizeof(l->size));
      _mesa_blake3_update(h, l->bc, l->size);
      _mesa_blake3_update(h, &l->nconsts, sizeof(l->nconsts));
      for (uint32_t c = 0; c < l->nconsts; c++) {
         _mesa_blake3_update(h, &l->consts[c].index, sizeof(l->consts[c].index));
         _mesa_blake3_update(h, &l->consts[c].bits, sizeof(l->consts[c].bits));
      }
   }
}

static bool
rg_air_wrap_pair(rg_device *dev, nir_shader *v, nir_shader *f, rg_shader **vs_out, rg_shader **fs_out)
{
   *vs_out = rg_shader_wrap(dev, MESA_SHADER_VERTEX, v);
   *fs_out = rg_shader_wrap(dev, MESA_SHADER_FRAGMENT, f);
   if (!*vs_out || !*fs_out) {
      rg_shader_destroy(dev, *vs_out);
      rg_shader_destroy(dev, *fs_out);
      *vs_out = *fs_out = NULL;
      return false;
   }
   return true;
}

/* a pipeline's cache name: this build's linked-NIR id, both stages' bitcode, names, constants and linked functions, how its vertex
 * attributes are fetched, the f32 test (so relish-air-warm makes it from a recipe as well) */
static void
rg_air_hex(const rg_air_stage_in *vs, const rg_air_stage_in *fs, const uint32_t *locs, uint32_t nlocs, char hex[BLAKE3_HEX_LEN])
{
   blake3_hasher h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, "air10", 5);
   _mesa_blake3_update(&h, RELISH_NIR_CACHE_ID, strlen(RELISH_NIR_CACHE_ID));
   for (int i = 0; i < 2; i++) {
      const rg_air_stage_in *in = i ? fs : vs;
      const char *en = in->entry ? in->entry : "";
      _mesa_blake3_update(&h, &in->size, sizeof(in->size));
      _mesa_blake3_update(&h, in->bc, in->size);
      _mesa_blake3_update(&h, en, strlen(en) + 1);
      _mesa_blake3_update(&h, &in->nconsts, sizeof(in->nconsts));
      for (uint32_t c = 0; c < in->nconsts; c++) {
         _mesa_blake3_update(&h, &in->consts[c].index, sizeof(in->consts[c].index));
         _mesa_blake3_update(&h, &in->consts[c].bits, sizeof(in->consts[c].bits));
      }
      uint8_t wide = in->size ? rg_air_f32_wanted(in->entry) : 0;
      _mesa_blake3_update(&h, &wide, 1);
      rg_air_hash_linked(&h, in);
   }
   if (nlocs & RG_AIR_NO_RASTER)
      _mesa_blake3_update(&h, "noraster", 8);
   if (vs->tess)
      _mesa_blake3_update(&h, vs->tess, sizeof(*vs->tess));
   if (nlocs & RG_AIR_LOOSE)
      _mesa_blake3_update(&h, "loose", 5);
   /* 402: integer attributes the shader may read as floats (RG_AIR_LOC_CLASS) */
   for (uint32_t i = 0; i < (nlocs & RG_AIR_LOCS_MASK); i++)
      if (locs[i] >> RG_AIR_LOC_CLASS)
         _mesa_blake3_update(&h, &locs[i], sizeof(locs[i]));
   unsigned char k[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&h, k);
   _mesa_blake3_format(hex, k);
}

/* PRECOMPILE (327). Every AIR pipeline a process asks for leaves a recipe: what rg_air_prepare was given (render.rs's
 * key, the vertex attributes, both stages' entry, constants and bitcode), in
 * /var/local/relish-shader-cache/air-recipes/NAME.rcp, its bitcode in bc/HASH.bc (shared by every recipe of that
 * function). Named without the build's id, so recipes outlive builds: relish-air-warm (nmb_air_warm), run after an
 * install, builds every recipe into the linked-NIR cache before the processes come back, and the first launch of a
 * new build draws from the cache instead of building for its first minutes.
 * The bitcode is Apple's: it stays on the phone, in /var/local, and never goes into a repository.
 * /var/local/relish-nmb-air-no-recipes: none written. */
#ifndef RG_AIR_RECIPES /* (tools/offline has its own) */
#define RG_AIR_RECIPES "/var/local/relish-shader-cache/air-recipes"
#endif
#define RG_AIR_RECIPE_MAGIC 0x31524752u /* "RGR1" */
#define RG_AIR_KRECIPE_MAGIC 0x31524352u /* "RCR1", a kernel's (.crcp) */
/* 402: with linked functions after each stage; a render pipeline without a fragment function has one of no size */
#define RG_AIR_RECIPE2_MAGIC 0x32524752u /* "RGR2" */
#define RG_AIR_KRECIPE2_MAGIC 0x32524352u /* "RCR2" */

/* recipes are written unless /var/local/relish-nmb-air-no-recipes exists (read once per process); a process that
 * may not write the folder (a sandboxed one) writes none */
static bool
rg_recipes_on(void)
{
   static int on = -1;
   if (on < 0) {
      bool want = access("/var/local/relish-nmb-air-no-recipes", F_OK) != 0;
      if (want && mkdir(RG_AIR_RECIPES, 01777) == 0)
         chmod(RG_AIR_RECIPES, 01777);
      if (want && mkdir(RG_AIR_RECIPES "/bc", 01777) == 0)
         chmod(RG_AIR_RECIPES "/bc", 01777);
      on = want && access(RG_AIR_RECIPES "/bc", W_OK | X_OK) == 0;
   }
   return on;
}

static bool
rg_air_write_file(const char *path, const void *a, size_t an, const void *b, size_t bn)
{
   char tmp[700];
   snprintf(tmp, sizeof(tmp), "%s.%d.tmp", path, (int)getpid());
   FILE *fp = fopen(tmp, "wb");
   if (!fp)
      return false;
   bool ok = fwrite(a, 1, an, fp) == an && (!bn || fwrite(b, 1, bn, fp) == bn);
   ok = fclose(fp) == 0 && ok;
   if (ok && rename(tmp, path) == 0) {
      chmod(path, 0666);
      return true;
   }
   unlink(tmp);
   return false;
}

/* one function of a recipe: its name, constants, and its bitcode by hash (stored once in bc/) */
static void
rg_air_recipe_function(struct blob *b, const char *name, const rg_air_const *consts, uint32_t nconsts, const uint8_t *bc, size_t size)
{
   unsigned char bk[BLAKE3_KEY_LEN] = {0};
   if (size) {
      char bhex[BLAKE3_HEX_LEN], path[700];
      _mesa_blake3_compute(bc, size, bk);
      _mesa_blake3_format(bhex, bk);
      snprintf(path, sizeof(path), RG_AIR_RECIPES "/bc/%s.bc", bhex);
      if (access(path, F_OK) != 0)
         rg_air_write_file(path, bc, size, NULL, 0);
   }
   blob_write_string(b, name ? name : "");
   blob_write_uint32(b, nconsts);
   blob_write_bytes(b, consts, nconsts * sizeof(*consts));
   blob_write_bytes(b, bk, sizeof(bk));
   blob_write_uint64(b, size);
}

static void
rg_air_recipe_stage(struct blob *b, const rg_air_stage_in *in, bool with_linked)
{
   rg_air_recipe_function(b, in->entry, in->consts, in->nconsts, in->bc, in->size);
   if (!with_linked)
      return;
   blob_write_uint32(b, in->nlinked);
   for (uint32_t i = 0; i < in->nlinked; i++)
      rg_air_recipe_function(b, in->linked[i].name, in->linked[i].consts, in->linked[i].nconsts, in->linked[i].bc, in->linked[i].size);
}

static void
rg_air_recipe_save(struct blob *b, const char *ext)
{
   if (b->out_of_memory)
      return;
   unsigned char rk[BLAKE3_KEY_LEN];
   char rhex[BLAKE3_HEX_LEN], path[700];
   _mesa_blake3_compute(b->data, b->size, rk);
   _mesa_blake3_format(rhex, rk);
   snprintf(path, sizeof(path), RG_AIR_RECIPES "/%s.%s", rhex, ext);
   if (access(path, F_OK) != 0)
      rg_air_write_file(path, b->data, b->size, NULL, 0);
}

static void
rg_air_recipe_store(uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs, const uint32_t *locs, uint32_t nlocs)
{
   if (rg_warming || !rg_recipes_on())
      return;
   struct blob b;
   blob_init(&b);
   const bool two = vs->nlinked || fs->nlinked || !fs->size;
   blob_write_uint32(&b, two ? RG_AIR_RECIPE2_MAGIC : RG_AIR_RECIPE_MAGIC);
   blob_write_uint64(&b, key);
   blob_write_uint32(&b, 1); /* (0: with gallium slots after it, from before 384) */
   blob_write_uint32(&b, 0);
   blob_write_uint32(&b, nlocs);
   blob_write_bytes(&b, locs, (nlocs & RG_AIR_LOCS_MASK) * sizeof(*locs));
   rg_air_recipe_stage(&b, vs, two);
   rg_air_recipe_stage(&b, fs, two);
   rg_air_recipe_save(&b, "rcp");
   blob_finish(&b);
}

static uint8_t *
rg_air_read_all(const char *path, size_t *size)
{
   FILE *fp = fopen(path, "rb");
   if (!fp)
      return NULL;
   struct stat st;
   uint8_t *data = NULL;
   if (fstat(fileno(fp), &st) == 0 && st.st_size > 0 && (data = malloc(st.st_size)) &&
       fread(data, 1, st.st_size, fp) != (size_t)st.st_size) {
      free(data);
      data = NULL;
   }
   fclose(fp);
   if (data)
      *size = st.st_size;
   return data;
}

/* a recipe read back (.rcp, .crcp): what it holds points into `owned`, freed by rg_air_recipe_free */
struct rg_air_recipe {
   uint64_t key;
   bool kernel;
   const uint32_t *locs;
   uint32_t nlocs;
   rg_air_stage_in st[2]; /* a kernel: st[0] */
   void **owned;
   uint32_t nowned;
};

static void
rg_air_recipe_free(struct rg_air_recipe *r)
{
   for (uint32_t i = 0; i < r->nowned; i++)
      free(r->owned[i]);
   free(r->owned);
   memset(r, 0, sizeof(*r));
}

static void *
rg_air_recipe_own(struct rg_air_recipe *r, void *p)
{
   void **n = p ? realloc(r->owned, (r->nowned + 1) * sizeof(*n)) : NULL;
   if (!n) {
      free(p);
      return NULL;
   }
   r->owned = n;
   n[r->nowned++] = p;
   return p;
}

static bool
rg_air_recipe_read_function(struct rg_air_recipe *r, struct blob_reader *br, const char *bcdir, rg_air_linked *out)
{
   out->name = blob_read_string(br);
   out->nconsts = blob_read_uint32(br);
   out->consts = out->nconsts < 4096 ? blob_read_bytes(br, out->nconsts * sizeof(rg_air_const)) : NULL;
   const uint8_t *bk = blob_read_bytes(br, BLAKE3_KEY_LEN);
   const uint64_t size = blob_read_uint64(br);
   if (br->overrun || !out->name || (!out->consts && out->nconsts) || !bk)
      return false;
   out->bc = NULL;
   out->size = 0;
   if (!size)
      return true;
   char bhex[BLAKE3_HEX_LEN], bpath[1200];
   _mesa_blake3_format(bhex, bk);
   snprintf(bpath, sizeof(bpath), "%s/%s.bc", bcdir, bhex);
   out->bc = rg_air_recipe_own(r, rg_air_read_all(bpath, &out->size));
   return out->bc && out->size == size;
}

static bool
rg_air_recipe_read_stage(struct rg_air_recipe *r, struct blob_reader *br, const char *bcdir, bool with_linked, rg_air_stage_in *in)
{
   rg_air_linked f;
   const bool ok = rg_air_recipe_read_function(r, br, bcdir, &f);
   *in = (rg_air_stage_in){.bc = f.bc, .size = f.size, .entry = f.name, .consts = f.consts, .nconsts = f.nconsts};
   if (!ok || !with_linked)
      return ok;
   const uint32_t n = blob_read_uint32(br);
   rg_air_linked *l = n < 256 ? rg_air_recipe_own(r, calloc(n + 1, sizeof(*l))) : NULL;
   if (br->overrun || !l)
      return false;
   for (uint32_t i = 0; i < n; i++)
      if (!rg_air_recipe_read_function(r, br, bcdir, &l[i]))
         return false;
   in->linked = l;
   in->nlinked = n;
   return true;
}

/* false: not a recipe, or some of its bitcode is not in bcdir (st[].entry is set as far as it was read) */
static bool
rg_air_recipe_read(const char *path, const char *bcdir, struct rg_air_recipe *r)
{
   memset(r, 0, sizeof(*r));
   size_t size = 0;
   uint8_t *d = rg_air_recipe_own(r, rg_air_read_all(path, &size));
   if (!d)
      return false;
   struct blob_reader br;
   blob_reader_init(&br, d, size);
   const uint32_t magic = blob_read_uint32(&br);
   if (magic == RG_AIR_KRECIPE_MAGIC || magic == RG_AIR_KRECIPE2_MAGIC) {
      r->kernel = true;
      return rg_air_recipe_read_stage(r, &br, bcdir, magic == RG_AIR_KRECIPE2_MAGIC, &r->st[0]) && r->st[0].size;
   }
   if (magic != RG_AIR_RECIPE_MAGIC && magic != RG_AIR_RECIPE2_MAGIC)
      return false;
   r->key = blob_read_uint64(&br);
   (void)blob_read_uint32(&br);
   const uint32_t nslots = blob_read_uint32(&br);
   if (nslots >= 4096)
      return false;
   blob_skip_bytes(&br, nslots * 28); /* a plan's slots, before 384 */
   r->nlocs = blob_read_uint32(&br);
   const uint32_t listed = r->nlocs & RG_AIR_LOCS_MASK;
   r->locs = listed < 64 ? blob_read_bytes(&br, listed * sizeof(uint32_t)) : NULL;
   if (br.overrun || (!r->locs && listed))
      return false;
   const bool two = magic == RG_AIR_RECIPE2_MAGIC;
   return rg_air_recipe_read_stage(r, &br, bcdir, two, &r->st[0]) && rg_air_recipe_read_stage(r, &br, bcdir, two, &r->st[1]) &&
          r->st[0].size && (two || r->st[1].size);
}

/* every native recipe as pipelines are made since 384 (rg_air_prepare), those from before too: any attribute, with the fetch of
 * those the recipe names (402) */
static uint32_t
rg_air_recipe_any(const struct rg_air_recipe *r, uint32_t any[31])
{
   for (uint32_t i = 0; i < 31; i++)
      any[i] = i;
   for (uint32_t i = 0; (r->nlocs & RG_AIR_OWN_ATTRS) && i < (r->nlocs & RG_AIR_LOCS_MASK); i++)
      if ((r->locs[i] & 0xff) < 31)
         any[r->locs[i] & 0xff] = r->locs[i];
   return 31 | RG_AIR_OWN_ATTRS | (r->nlocs & RG_AIR_OWN_ATTRS ? r->nlocs & RG_AIR_NO_RASTER : 0);
}

/* relish-air-warm: the recipes, one a task for the next free thread */
struct rg_warm_pool {
   rg_device *dev;
   char (*paths)[300];
   unsigned n, next;
   unsigned cached, built, refused, unreadable, kernels, kernels_refused; /* under the lock */
   pthread_mutex_t lock;
};

/* a kernel's recipe (391): its NIR, and its code when that does not wait for a threadgroup size */
static bool
rg_warm_kernel(rg_device *dev, const struct rg_air_recipe *r)
{
   char why[300] = "";
   rg_air_kernel *k = rg_air_kernel_create(dev, &r->st[0], why, sizeof(why));
   if (!k)
      return false;
   if (!rg_air_kernel_is_sized(k)) {
      const uint32_t one[3] = {1, 1, 1};
      rg_compute_destroy(dev, rg_air_kernel_state(dev, k, one, NULL, 0, NULL));
   }
   rg_air_kernel_destroy(k);
   return true;
}

/* a render pipeline's: its linked NIR (0 built, 1 cached already, -1 refused), and each shader's initial ir3 variants */
static int
rg_warm_render(rg_device *dev, const struct rg_air_recipe *r)
{
   char hex[BLAKE3_HEX_LEN], np[700], ap[700], why[400] = "";
   uint32_t any[31];
   const uint32_t nlocs = rg_air_recipe_any(r, any);
   const char *dir = rg_nir_cache_dir();
   rg_air_hex(&r->st[0], &r->st[1], any, nlocs, hex);
   snprintf(np, sizeof(np), "%s/%s.nir", dir, hex);
   snprintf(ap, sizeof(ap), "%s/%s.air", dir, hex);
   const bool cached = access(np, F_OK) == 0 && access(ap, F_OK) == 0;
   if (!cached) {
      uint64_t key = 0;
      sscanf(hex, "%16" SCNx64, &key); /* two recipes of the same functions are one build */
      if (rg_air_prepare(dev, key, &r->st[0], &r->st[1], any, nlocs, why, sizeof(why)) != 1)
         return -1;
      /* what it made is not taken by a pipeline here: the threads below read it from the cache, as a process does */
      pthread_mutex_lock(&rg_air_lock);
      for (struct rg_air_build *e = rg_air_entries; e; e = e->next_entry)
         if (e->key == key && e->state == RG_AIR_BUILT) {
            ralloc_free(e->out[0]);
            ralloc_free(e->out[1]);
            e->out[0] = e->out[1] = NULL;
            e->state = RG_AIR_TAKEN;
         }
      pthread_mutex_unlock(&rg_air_lock);
   }
   nir_shader *v = NULL, *f = NULL;
   if (rg_nir_cache_load(dev, dir, hex, &v, &f)) {
      rg_warm_ir3(dev, v);
      rg_warm_ir3(dev, f);
   }
   return cached;
}

static void *
rg_warm_thread(void *arg)
{
   struct rg_warm_pool *p = arg;
   rg_warming = true;
   pthread_setname_np("relish-air-warm");
   for (;;) {
      pthread_mutex_lock(&p->lock);
      const unsigned k = p->next < p->n ? p->next++ : UINT32_MAX;
      pthread_mutex_unlock(&p->lock);
      if (k == UINT32_MAX)
         break;
      struct rg_air_recipe r;
      const bool ok = rg_air_recipe_read(p->paths[k], RG_AIR_RECIPES "/bc", &r);
      const int made = !ok ? 0 : r.kernel ? rg_warm_kernel(p->dev, &r) : rg_warm_render(p->dev, &r);
      pthread_mutex_lock(&p->lock);
      if (!ok)
         p->unreadable++;
      else if (r.kernel)
         made ? p->kernels++ : p->kernels_refused++;
      else
         made < 0 ? p->refused++ : made ? p->cached++ : p->built++;
      pthread_mutex_unlock(&p->lock);
      rg_air_recipe_free(&r);
      if (k % 100 == 0) {
         printf("relish-air-warm: %u of %u\n", k, p->n);
         fflush(stdout);
      }
   }
   return NULL;
}

/* relish-air-warm (tools/m5/relish_air_warm.c) calls this, after an install and before a respring: every recipe the processes left
 * (each process's render pipelines and kernels) is built into this build's linked-NIR cache, and its shaders' initial variants into
 * ir3's disk cache, `threads` at a time; returns when all are done. recipes of another kind (.lrcp, from before 404) are passed over.
 * Progress to stdout, a summary to the relish log. 0: done (refusals say why in the log); 2: no GPU device. */
int nmb_air_warm(int threads);
int
nmb_air_warm(int threads)
{
   const uint64_t t0 = os_time_get_nano();
   rg_warming = true;
   const unsigned nthreads = CLAMP(threads, 1, 8);
   rg_device *dev = rg_device_create();
   if (!dev) {
      fprintf(stderr, "relish-air-warm: no GPU device\n");
      return 2;
   }
   if (!rg_nir_cache_dir()) {
      fprintf(stderr, "relish-air-warm: the linked-NIR cache folder is not writable\n");
      return 2;
   }
   DIR *d = opendir(RG_AIR_RECIPES);
   if (!d) {
      printf("relish-air-warm: no recipes yet (%s): nothing to build\n", RG_AIR_RECIPES);
      return 0;
   }
   struct rg_warm_pool pool = {.dev = dev, .lock = PTHREAD_MUTEX_INITIALIZER};
   unsigned cap = 0;
   for (struct dirent *de; (de = readdir(d));) {
      const char *ext = strrchr(de->d_name, '.');
      if (!ext || (strcmp(ext, ".rcp") && strcmp(ext, ".crcp")))
         continue;
      if (pool.n == cap) {
         cap = cap ? cap * 2 : 1024;
         pool.paths = realloc(pool.paths, cap * sizeof(*pool.paths));
         if (!pool.paths)
            return 2;
      }
      snprintf(pool.paths[pool.n++], sizeof(pool.paths[0]), RG_AIR_RECIPES "/%s", de->d_name);
   }
   closedir(d);
   printf("relish-air-warm: %u recipes on %u threads\n", pool.n, nthreads);
   fflush(stdout);
   pthread_t th[8];
   unsigned started = 0;
   for (unsigned i = 0; i < nthreads; i++)
      if (pthread_create(&th[started], NULL, rg_warm_thread, &pool) == 0)
         started++;
   if (!started)
      rg_warm_thread(&pool);
   for (unsigned i = 0; i < started; i++)
      pthread_join(th[i], NULL);
   char line[300];
   snprintf(line, sizeof(line), "relish-air-warm: %u render pipelines cached already, %u built, %u refused; %u kernels, %u refused; %u unreadable; "
            "%.1f s on %u threads", pool.cached, pool.built, pool.refused, pool.kernels, pool.kernels_refused, pool.unreadable,
            (os_time_get_nano() - t0) / 1e9, nthreads);
   printf("%s\n", line);
   if (relish_note_c)
      relish_note_c(line);
   free(pool.paths);
   return 0;
}

/* 384: a render pipeline's shaders made ready on the calling thread, without the driver lock: built, or read from the linked-NIR
 * cache, so the pipeline's creation under the lock only wraps them (rg_air_render with the same key). 1: ready; -1: refused, *why
 * says. Several threads may call it, also for one pipeline: the second waits for the first. */
int
rg_air_prepare(rg_device *dev, uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs, const uint32_t *locs,
               uint32_t nlocs, char *why, size_t whylen)
{
   const char *dir = rg_nir_cache_dir();
   pthread_mutex_lock(&rg_air_lock);
   struct rg_air_build *e = rg_air_entries;
   while (e && e->key != key)
      e = e->next_entry;
   if (e) {
      while (e->state == RG_AIR_PENDING)
         pthread_cond_wait(&rg_air_done, &rg_air_lock);
      const int state = e->state;
      const bool again = state == RG_AIR_TAKEN && dir && e->cache;
      if (state == RG_AIR_FAILED)
         snprintf(why, whylen, "%s", e->why);
      pthread_mutex_unlock(&rg_air_lock);
      if (again) {
         /* wrapped before for another pipeline object of the same functions: read again here, not under the driver lock */
         nir_shader *cv = NULL, *cf = NULL;
         if (rg_nir_cache_load(dev, dir, e->hex, &cv, &cf)) {
            pthread_mutex_lock(&rg_air_lock);
            const bool put = e->state == RG_AIR_TAKEN;
            if (put) {
               e->out[0] = cv;
               e->out[1] = cf;
               e->state = RG_AIR_BUILT;
            }
            pthread_mutex_unlock(&rg_air_lock);
            if (!put) {
               ralloc_free(cv);
               ralloc_free(cf);
            }
         }
      }
      /* (render.rs keeps every pipeline's shaders by this key, so a second one seldom comes here) */
      return state == RG_AIR_FAILED ? -1 : 1;
   }
   e = calloc(1, sizeof(*e));
   if (!e) {
      pthread_mutex_unlock(&rg_air_lock);
      snprintf(why, whylen, "no memory");
      return -1;
   }
   e->key = key;
   e->dev = dev;
   if ((e->has_tess = vs->tess != NULL))
      e->tess = *vs->tess;
   e->cache = dir != NULL;
   e->state = RG_AIR_PENDING;
   e->next_entry = rg_air_entries;
   rg_air_entries = e;
   pthread_mutex_unlock(&rg_air_lock);

   rg_air_hex(vs, fs, locs, nlocs, e->hex);
   if (!vs->tess && !(nlocs & RG_AIR_LOOSE)) /* (a recipe has no place for a pipeline's tessellation state) */
      rg_air_recipe_store(key, vs, fs, locs, nlocs);
   nir_shader *cv = NULL, *cf = NULL;
   if (dir && rg_air_meta_load(dir, e->hex, &e->meta) && rg_nir_cache_load(dev, dir, e->hex, &cv, &cf)) {
      __atomic_fetch_add(&rg_nir_cache_stats[0], 1, __ATOMIC_RELAXED);
      pthread_mutex_lock(&rg_air_lock);
      e->out[0] = cv;
      e->out[1] = cf;
      e->state = RG_AIR_BUILT;
      pthread_cond_broadcast(&rg_air_done);
      pthread_mutex_unlock(&rg_air_lock);
      return 1;
   }
   memset(&e->meta, 0, sizeof(e->meta));
   const uint32_t listed = nlocs & RG_AIR_LOCS_MASK;
   e->locs = malloc((listed ? listed : 1) * sizeof(*locs));
   if (!e->locs || !rg_air_copy_stage(&e->st[0], vs) || !rg_air_copy_stage(&e->st[1], fs)) {
      snprintf(why, whylen, "no memory");
      pthread_mutex_lock(&rg_air_lock);
      snprintf(e->why, sizeof(e->why), "no memory");
      e->state = RG_AIR_FAILED;
      pthread_cond_broadcast(&rg_air_done);
      pthread_mutex_unlock(&rg_air_lock);
      return -1;
   }
   if (listed)
      memcpy(e->locs, locs, listed * sizeof(*locs));
   e->nlocs = nlocs;
   rg_air_build_run(e);
   pthread_mutex_lock(&rg_air_lock);
   const int state = e->state;
   if (state == RG_AIR_FAILED)
      snprintf(why, whylen, "%s", e->why);
   pthread_mutex_unlock(&rg_air_lock);
   return state == RG_AIR_FAILED ? -1 : 1;
}

/* ---- tessellation (416) ----
 * Metal has no control shader: a buffer holds each patch's factors, and one function runs for every point the tessellator makes (the domain
 * shader). Here a patch is drawn as one vertex, whose number is the patch's in the draw: so the arguments of an indirect patch draw
 * ({patches, instances, first patch, base instance}) are those of an indirect draw of vertices. Before the domain shader run a vertex shader
 * that hands on the two numbers, and a control shader that reads the factors. */
static void
rg_tess_io(rg_device *dev, nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, rg_air_type_size_vec4, (nir_lower_io_options)0);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   dev->screen->finalize_nir(dev->screen, nir, true);
}

static nir_shader *
rg_tess_vertex(rg_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, dev->screen->nir_options[MESA_SHADER_VERTEX], "relish_patch_vs");
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_uvec4_type(), "patch");
   out->data.location = VARYING_SLOT_VAR0;
   out->data.interpolation = INTERP_MODE_FLAT;
   out->data.driver_location = b.shader->num_outputs++;
   nir_def *base = nir_load_base_instance(&b);
   nir_store_var(&b, out, nir_vec4(&b, nir_load_vertex_id(&b), nir_iadd(&b, nir_load_instance_id(&b), base), base, nir_imm_int(&b, 0)), 0xf);
   rg_tess_io(dev, b.shader);
   return b.shader;
}

static nir_shader *
rg_tess_control(rg_device *dev, const rg_air_tess *t, bool quads)
{
   nir_builder nb = nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL, dev->screen->nir_options[MESA_SHADER_TESS_CTRL], "relish_patch_hs"), *b = &nb;
   nir_shader *nir = nb.shader;
   nir->info.tess.tcs_vertices_out = 1;
   nir->info.tess._primitive_mode = quads ? TESS_PRIMITIVE_QUADS : TESS_PRIMITIVE_TRIANGLES;
   nir_variable *in = nir_variable_create(nir, nir_var_shader_in, glsl_array_type(glsl_uvec4_type(), 32, 0), "patch");
   in->data.location = VARYING_SLOT_VAR0;
   in->data.interpolation = INTERP_MODE_FLAT;
   in->data.driver_location = nir->num_inputs++;
   nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_uvec4_type(), "relish_patch");
   out->data.location = VARYING_SLOT_PATCH0;
   out->data.patch = true;
   out->data.driver_location = nir->num_outputs++;
#define PARAM(f) nir_load_ubo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, RG_TESS_BLOCK + offsetof(struct air_patch_params, f)), .align_mul = 4, .range = ~0)
   nir_def *from = nir_load_array_var_imm(b, in, 0);
   nir_def *number = nir_channel(b, from, 0), *instance = nir_channel(b, from, 1);
   /* the patch index buffer names the patch whose control points and data are read, and is [[patch_id]]; the factors are the draw's n-th all the
    * same (both measured on Apple's GPU) */
   nir_if *has = nir_push_if(b, nir_ine_imm(b, PARAM(patch_indices), 0));
   nir_def *named = nir_load_ssbo(b, 1, 32, nir_imm_int(b, 1), nir_iadd(b, PARAM(patches), nir_imul_imm(b, number, 4)), .align_mul = 4);
   nir_pop_if(b, has);
   nir_def *id = nir_if_phi(b, named, number);
   nir_store_var(b, out, nir_vec4(b, id, instance, nir_channel(b, from, 2), nir_imm_int(b, 0)), 0xf);

   /* MTLQuadTessellationFactorsHalf: edge[4], inside[2]; MTLTriangleTessellationFactorsHalf: edge[3], inside */
   const unsigned words = quads ? 3 : 2, edges = quads ? 4 : 3;
   nir_def *at = PARAM(factors);
   if (t->factor_step == 1 || t->factor_step == 3)
      at = nir_iadd(b, at, nir_imul_imm(b, number, words * 4));
   if (t->factor_step == 2 || t->factor_step == 3)
      at = nir_iadd(b, at, nir_imul(b, instance, PARAM(instance_stride)));
   nir_def *raw = nir_load_ssbo(b, words, 32, nir_imm_int(b, 0), at, .align_mul = 4);
   nir_def *scale = t->scaled ? PARAM(scale) : NULL;
   for (unsigned i = 0; i < words * 2; i++) {
      nir_def *f = nir_channel(b, nir_unpack_half_2x16(b, nir_channel(b, raw, i / 2)), i % 2);
      if (scale)
         f = nir_fmul(b, f, scale);
      nir_def *some = nir_flt(b, nir_imm_float(b, 0), f); /* (false for a NaN) */
      f = nir_fmin(b, f, nir_imm_float(b, t->max_factor));
      if (t->partition == 0) {
         /* the next power of two */
         nir_def *whole = nir_f2u32(b, nir_fceil(b, nir_fmax(b, f, nir_imm_float(b, 1))));
         f = nir_u2f32(b, nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, nir_ufind_msb(b, nir_iadd_imm(b, whole, -1)), 1)));
      }
      /* an edge of 0 or less (or a NaN): the patch is not drawn */
      const bool edge = i < edges;
      f = nir_bcsel(b, some, f, nir_imm_float(b, edge ? 0 : 1));
      nir_store_output(b, f, nir_imm_int(b, 0), .base = edge ? nir->num_outputs : nir->num_outputs + 1, .component = edge ? i : i - edges, .write_mask = 1,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = edge ? VARYING_SLOT_TESS_LEVEL_OUTER : VARYING_SLOT_TESS_LEVEL_INNER, .num_slots = 1});
   }
#undef PARAM
   nir->num_outputs += 2;
   nir->info.num_ubos = 1;
   nir->info.num_ssbos = 2;
   rg_tess_io(dev, nir);
   nir->info.num_ubos = 1;
   nir->info.num_ssbos = 2;
   return nir;
}

static bool
rg_tess_stages(rg_device *dev, rg_shader *vs, const rg_air_tess *t, bool quads)
{
   struct pipe_shader_state state = {.type = PIPE_SHADER_IR_NIR, .ir.nir = rg_tess_vertex(dev)};
   vs->patch_vs = dev->ctx->create_vs_state(dev->ctx, &state);
   state.ir.nir = rg_tess_control(dev, t, quads);
   vs->patch_hs = dev->ctx->create_tcs_state(dev->ctx, &state);
   return vs->patch_vs && vs->patch_hs;
}

void
rg_set_tess(rg_device *dev, const rg_tess_draw *d)
{
#define PART(b, at) {.buffer = (b) ? (b)->res : NULL, .buffer_offset = (unsigned)(at), .buffer_size = (b) && (b)->size > (at) ? (unsigned)MIN2((b)->size - (at), UINT32_MAX) : 0}
   const struct pipe_shader_buffer hs[2] = {PART(d->factors, d->factors_at), PART(d->patches, d->patches_at)};
   const struct pipe_shader_buffer ds = PART(d->points, d->points_at);
#undef PART
   dev->ctx->set_shader_buffers(dev->ctx, MESA_SHADER_TESS_CTRL, 0, 2, hs, 0);
   dev->ctx->set_shader_buffers(dev->ctx, MESA_SHADER_TESS_EVAL, AIR_PATCH_SLOT, 1, &ds, 0);
}

/* under the driver lock: the shaders rg_air_prepare made ready under this key, as gallium's. 1: made, the caller owns them; -1: not */
int
rg_air_render(rg_device *dev, uint64_t key, rg_shader **vs_out, rg_shader **fs_out, rg_air_native *native)
{
   *vs_out = *fs_out = NULL;
   pthread_mutex_lock(&rg_air_lock);
   struct rg_air_build *e = rg_air_entries;
   while (e && e->key != key)
      e = e->next_entry;
   nir_shader *v = NULL, *f = NULL;
   const int state = e ? e->state : RG_AIR_FAILED;
   if (state == RG_AIR_BUILT) {
      v = e->out[0];
      f = e->out[1];
      e->out[0] = e->out[1] = NULL;
      e->state = RG_AIR_TAKEN;
   }
   pthread_mutex_unlock(&rg_air_lock);
   /* taken before (by another device of this process): from the cache */
   const char *dir = rg_nir_cache_dir();
   if (state == RG_AIR_TAKEN && !(dir && e->cache && rg_nir_cache_load(dev, dir, e->hex, &v, &f)))
      return -1;
   const bool quads = v && v->info.stage == MESA_SHADER_TESS_EVAL && v->info.tess._primitive_mode == TESS_PRIMITIVE_QUADS;
   if (!v || !f || !rg_air_wrap_pair(dev, v, f, vs_out, fs_out))
      return -1;
   if (e->has_tess && !rg_tess_stages(dev, *vs_out, &e->tess, quads)) {
      rg_shader_destroy(dev, *vs_out);
      rg_shader_destroy(dev, *fs_out);
      *vs_out = *fs_out = NULL;
      return -1;
   }
   rg_air_native_fill(dev, &e->meta, native);
   return 1;
}

/* ---- reflection (403) ---- */

/* the resources a translated function still names, by Metal index */
static void
rg_air_uses(nir_shader *nir, struct air_uses *u)
{
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(instr);
               if (t->texture_index < 128)
                  BITSET_SET(u->textures, t->texture_index);
               if (nir_tex_instr_need_sampler(t) && t->sampler_index < 128)
                  BITSET_SET(u->samplers, t->sampler_index);
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            const char *name = nir_intrinsic_infos[in->intrinsic].name;
            const bool image = !strncmp(name, "image_", 6);
            if (!image && !strstr(name, "ssbo") && !strstr(name, "ubo"))
               continue;
            const nir_src *s = &in->src[in->intrinsic == nir_intrinsic_store_ssbo ? 1 : 0];
            if (nir_src_is_const(*s) && nir_src_as_uint(*s) < 128)
               BITSET_SET(image ? u->textures : u->buffers, nir_src_as_uint(*s));
         }
}

char *
rg_air_reflect(const rg_air_stage_in *in, char *why, size_t whylen)
{
   static const nir_shader_compiler_options none;
   const uint8_t *bc = in->bc;
   size_t size = in->size;
   if (!rg_air_unwrap(&bc, &size)) {
      snprintf(why, whylen, "bitcode wrapper points past the module");
      return NULL;
   }
   glsl_type_singleton_init_or_ref();
   void *mem = ralloc_context(NULL);
   struct air_to_nir_options o;
   struct air_shader_info info;
   struct air_uses uses = {0};
   const char *err = NULL;
   rg_air_options(mem, &o, in->consts, in->nconsts, in->linked, in->nlinked);
   if (o.num_constants) {
      /* its constants may leave out what its metadata calls used: what is left is what counts */
      nir_shader *nir = air_to_nir(mem, bc, size, in->entry, &o, &none, &info, &err);
      if (nir) {
         NIR_PASS(_, nir, nir_lower_scratch_to_var);
         NIR_PASS(_, nir, nir_split_var_copies);
         NIR_PASS(_, nir, nir_lower_var_copies);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         for (int pass = 0; pass < 12; pass++) {
            bool progress = false;
            NIR_PASS(progress, nir, nir_opt_copy_prop);
            NIR_PASS(progress, nir, nir_opt_constant_folding);
            NIR_PASS(progress, nir, nir_opt_dead_cf);
            NIR_PASS(progress, nir, nir_opt_dce);
            if (!progress)
               break;
         }
         rg_air_uses(nir, &uses);
         o.uses = &uses;
      }
   }
   o.reflect = true;
   err = NULL;
   nir_shader *nir = air_to_nir(mem, bc, size, in->entry, &o, &none, &info, &err);
   char *out = nir && info.reflection ? strdup(info.reflection) : NULL;
   if (!out)
      snprintf(why, whylen, "%s", err ? err : "no reflection");
   ralloc_free(mem);
   glsl_type_singleton_decref();
   return out;
}

char *
rg_air_describe(const uint8_t *bc, size_t size, char *why, size_t whylen)
{
   void *mem = ralloc_context(NULL);
   const char *err = NULL;
   const char *s = rg_air_unwrap(&bc, &size) ? air_module_describe(mem, bc, size, &err) : NULL;
   char *out = s ? strdup(s) : NULL;
   if (!out)
      snprintf(why, whylen, "%s", err ? err : "not AIR");
   ralloc_free(mem);
   return out;
}

/* ---- compute from AIR (391) ---- */

struct rg_air_kernel {
   nir_shader *nir;
   rg_air_cs_info info;
   struct air_sampler_state inl[RG_AIR_CS_SMP];
   uint32_t tg_base; /* where the threadgroup argument starts in threadgroup memory */
   char *entry;
};
#define RG_AIR_KERNEL_MAGIC 0x35434152u /* "RAC5" */

static int
rg_cs_slot(uint8_t *list, uint32_t *n, uint32_t max, unsigned metal)
{
   for (uint32_t i = 0; i < *n; i++)
      if (list[i] == metal)
         return (int)i;
   if (*n >= max || metal > 0xfe)
      return -1;
   list[*n] = (uint8_t)metal;
   return (int)(*n)++;
}

static nir_def *
rg_cs_push(nir_builder *b, unsigned comps, unsigned offset)
{
   return nir_load_ubo(b, comps, 32, nir_imm_int(b, 0), nir_imm_int(b, offset), .align_mul = 16,
                       .align_offset = offset % 16, .range_base = 0, .range = sizeof(rg_air_cs_push));
}

/* the grid as Metal has it, from the push block: the hardware counts each part of a dispatch from 0 */
static bool
rg_cs_sysvals(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   b->cursor = nir_before_instr(&in->instr);
   nir_def *d;
   switch (in->intrinsic) {
   case nir_intrinsic_load_global_invocation_id: {
      nir_def *group = nir_iadd(b, nir_load_workgroup_id(b), rg_cs_push(b, 3, offsetof(rg_air_cs_push, base)));
      d = nir_iadd(b, nir_imul(b, group, rg_cs_push(b, 3, offsetof(rg_air_cs_push, size))), nir_load_local_invocation_id(b));
      break;
   }
   case nir_intrinsic_load_workgroup_id:
      d = nir_iadd(b, nir_load_workgroup_id(b), rg_cs_push(b, 3, offsetof(rg_air_cs_push, base)));
      break;
   case nir_intrinsic_load_num_workgroups:
      if (data)
         *(uint32_t *)data = 1;
      d = rg_cs_push(b, 3, offsetof(rg_air_cs_push, groups));
      break;
   case nir_intrinsic_load_global_size:
      if (data)
         *(uint32_t *)data = 1;
      d = rg_cs_push(b, 3, offsetof(rg_air_cs_push, threads));
#if RELISH_INDIRECT
      d = nir_bcsel(b, nir_ine_imm(b, rg_cs_push(b, 1, offsetof(rg_air_cs_push, threads) + 12), 0),
                    nir_imul(b, rg_cs_push(b, 3, offsetof(rg_air_cs_push, groups)), rg_cs_push(b, 3, offsetof(rg_air_cs_push, size))), d);
#endif
      break;
   case nir_intrinsic_load_base_workgroup_id: /* (the frontend's [[dispatch_threads_per_threadgroup]]) */
      d = rg_cs_push(b, 3, offsetof(rg_air_cs_push, size));
      break;
   default:
      return false;
   }
   if (d->bit_size != in->def.bit_size)
      d = nir_u2uN(b, d, in->def.bit_size);
   nir_def_replace(&in->def, d);
   return true;
}

/* the kernel's Metal resources to gallium slots, handed out as they are met; false: *why */
static bool
rg_cs_remap(nir_shader *nir, const struct air_shader_info *info, rg_air_kernel *k, char *why, size_t whylen)
{
   rg_air_cs_info *ci = &k->info;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   uint32_t as_cube = 0;
   /* the kernel's own samplers: numbered after the pipeline's, one slot for equal ones */
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs; i++) {
               nir_tex_src_type ty = t->src[i].src_type;
               if (ty == nir_tex_src_texture_offset || ty == nir_tex_src_sampler_offset || ty == nir_tex_src_texture_handle ||
                   ty == nir_tex_src_sampler_handle || ty == nir_tex_src_texture_deref || ty == nir_tex_src_sampler_deref) {
                  snprintf(why, whylen, "a texture or sampler indexed dynamically");
                  return false;
               }
            }
            const struct air_resource *own = NULL;
            bool nulltex = false;
            for (unsigned i = 0; i < info->num_resources; i++) {
               const struct air_resource *r = &info->resources[i];
               if (r->kind == AIR_RESOURCE_TEXTURE && r->index == t->texture_index)
                  nulltex |= r->null_texture;
               if (r->kind == AIR_RESOURCE_SAMPLER && r->index == t->sampler_index && r->inline_sampler)
                  own = r;
            }
            if (nulltex) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&t->def, nir_imm_zero(&b, t->def.num_components, t->def.bit_size));
               continue;
            }
            const bool samples = nir_tex_instr_need_sampler(t);
            const bool faces = t->backend_flags == AIR_TEX_FACES;
            const bool cube = t->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !nir_tex_instr_is_query(t);
            t->backend_flags = 0;
            int tx = rg_cs_slot(ci->tex, &ci->ntex, RG_AIR_CS_TEX, t->texture_index), sm = 0;
            if (samples && own) {
               sm = -1;
               for (uint32_t i = 0; i < ci->nsmp && sm < 0; i++)
                  if (ci->smp[i] == 0xff && !memcmp(&k->inl[i], &own->sampler, sizeof(own->sampler)))
                     sm = (int)i;
               if (sm < 0 && ci->nsmp < RG_AIR_CS_SMP) {
                  sm = (int)ci->nsmp++;
                  ci->smp[sm] = 0xff;
                  k->inl[sm] = own->sampler;
               }
            } else if (samples) {
               sm = rg_cs_slot(ci->smp, &ci->nsmp, RG_AIR_CS_SMP, t->sampler_index);
            }
            if (tx < 0 || sm < 0) {
               snprintf(why, whylen, "more than %u textures or %u samplers", RG_AIR_CS_TEX, RG_AIR_CS_SMP);
               return false;
            }
            /* 421 */
            ci->faces |= (uint32_t)faces << tx;
            as_cube |= (uint32_t)cube << tx;
            if (ci->faces & as_cube) {
               snprintf(why, whylen, "a cube both sampled and read texel by texel");
               return false;
            }
            t->texture_index = tx;
            t->sampler_index = sm;
            if (samples && t->is_shadow)
               ci->smp_compare |= 1u << sm;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         int src = 0, osrc = -1;
         enum { CB, SB, IMG } kind;
         switch (in->intrinsic) {
         case nir_intrinsic_load_ubo:
            osrc = 1;
            FALLTHROUGH;
         case nir_intrinsic_get_ubo_size:
            kind = CB;
            break;
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
            osrc = 1;
            kind = SB;
            break;
         case nir_intrinsic_get_ssbo_size: { /* 402: a buffer's address (nir_air.h) */
            const unsigned n = nir_src_is_const(in->src[0]) ? nir_src_as_uint(in->src[0]) : ~0u;
            if (n >= AIR_THREADGROUP_AT && n < AIR_THREADGROUP_AT + 31)
               continue; /* 407: where a threadgroup argument begins: rg_air_kernel_state */
            if (n > 30) {
               /* a member of an argument buffer, which nothing binds */
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&in->def, nir_imm_int(&b, 0));
               continue;
            }
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&in->def, rg_cs_push(&b, 1, offsetof(rg_air_cs_push, address) + 4 * n));
            ci->addresses = 1;
            continue;
         }
         case nir_intrinsic_store_ssbo:
            src = 1, osrc = 2, kind = SB;
            break;
         case nir_intrinsic_image_load:
         case nir_intrinsic_image_store:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_image_size:
         case nir_intrinsic_image_samples:
            kind = IMG;
            break;
         default: {
            const char *n = nir_intrinsic_infos[in->intrinsic].name;
            if (strstr(n, "global") && (strstr(n, "load_global") || strstr(n, "store_global") || strstr(n, "atomic")) &&
                !strstr(n, "invocation") && !strstr(n, "size")) {
               snprintf(why, whylen, "a device address (%s)", n);
               return false;
            }
            if (strstr(n, "image_deref") || strstr(n, "bindless") || strstr(n, "image_levels")) {
               snprintf(why, whylen, "%s", n);
               return false;
            }
            continue;
         }
         }
         if (!nir_src_is_const(in->src[src])) {
            snprintf(why, whylen, "%s with a dynamic index", nir_intrinsic_infos[in->intrinsic].name);
            return false;
         }
         const unsigned metal = nir_src_as_uint(in->src[src]);
         const int slot = kind == CB   ? rg_cs_slot(ci->cb, &ci->ncb, RG_AIR_CS_CB, metal)
                          : kind == SB ? rg_cs_slot(ci->sb, &ci->nsb, RG_AIR_CS_SB, metal)
                                       : rg_cs_slot(ci->img, &ci->nimg, RG_AIR_CS_IMG, metal);
         if (slot < 0) {
            snprintf(why, whylen, "too many %s", kind == CB ? "constant buffers" : kind == SB ? "device buffers" : "images");
            return false;
         }
         b.cursor = nir_before_instr(instr);
         nir_src_rewrite(&in->src[src], nir_imm_int(&b, kind == CB ? slot + 1 : slot));
         if (osrc < 0)
            continue;
         nir_def *res = rg_cs_push(&b, 1, kind == CB ? offsetof(rg_air_cs_push, cb_offset) + 4 * slot
                                                     : offsetof(rg_air_cs_push, sb_offset) + 4 * slot);
         nir_src_rewrite(&in->src[osrc], nir_iadd(&b, in->src[osrc].ssa, res));
         if (nir_intrinsic_has_align_mul(in)) {
            uint32_t al = MIN2(nir_combined_align(nir_intrinsic_align_mul(in), nir_intrinsic_align_offset(in)), 4);
            nir_intrinsic_set_align(in, al, 0);
         }
         if (nir_intrinsic_has_range_base(in)) {
            nir_intrinsic_set_range_base(in, 0);
            nir_intrinsic_set_range(in, ~0u);
         }
      }
   }
   nir->info.num_ubos = ci->ncb + 1;
   nir->info.num_ssbos = ci->nsb;
   nir->info.num_images = ci->nimg;
   nir->info.num_textures = ci->ntex;
   (void)nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

static void
rg_cs_gather(nir_shader *nir, bool *barrier, bool *simd)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   BITSET_ZERO(nir->info.textures_used);
   BITSET_ZERO(nir->info.textures_used_by_txf);
   BITSET_ZERO(nir->info.samplers_used);
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(instr);
               BITSET_SET(nir->info.textures_used, t->texture_index);
               if (t->op == nir_texop_txf || t->op == nir_texop_txf_ms)
                  BITSET_SET(nir->info.textures_used_by_txf, t->texture_index);
               if (nir_tex_instr_need_sampler(t))
                  BITSET_SET(nir->info.samplers_used, t->sampler_index);
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               const char *n = nir_intrinsic_infos[in->intrinsic].name;
               if (in->intrinsic == nir_intrinsic_barrier && nir_intrinsic_execution_scope(in) == SCOPE_WORKGROUP)
                  *barrier = true;
               *simd |= strstr(n, "subgroup") || strstr(n, "shuffle") || strstr(n, "ballot") || strstr(n, "vote") ||
                        !strcmp(n, "read_invocation") || !strcmp(n, "reduce") || strstr(n, "_scan") ||
                        !strcmp(n, "elect") || !strcmp(n, "read_first_invocation") ||
                        (in->intrinsic == nir_intrinsic_barrier && nir_intrinsic_execution_scope(in) == SCOPE_SUBGROUP);
            }
         }
}

static void
rg_air_kernel_hex(const rg_air_stage_in *in, char hex[BLAKE3_HEX_LEN])
{
   blake3_hasher h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, "airc3", 5);
   _mesa_blake3_update(&h, RELISH_NIR_CACHE_ID, strlen(RELISH_NIR_CACHE_ID));
   _mesa_blake3_update(&h, &in->size, sizeof(in->size));
   _mesa_blake3_update(&h, in->bc, in->size);
   _mesa_blake3_update(&h, in->entry, strlen(in->entry) + 1);
   for (uint32_t c = 0; c < in->nconsts; c++) {
      _mesa_blake3_update(&h, &in->consts[c].index, sizeof(in->consts[c].index));
      _mesa_blake3_update(&h, &in->consts[c].bits, sizeof(in->consts[c].bits));
   }
   rg_air_hash_linked(&h, in);
   unsigned char k[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&h, k);
   _mesa_blake3_format(hex, k);
}

static bool
rg_air_kernel_load(rg_device *dev, const char *path, rg_air_kernel *k)
{
   size_t size = 0;
   uint8_t *d = rg_air_read_all(path, &size);
   const size_t head = 8 + sizeof(k->info) + sizeof(k->inl) + 4;
   uint32_t m[2] = {0, 0};
   bool ok = false;
   if (d && size > head) {
      memcpy(m, d, 8);
      if (m[0] == RG_AIR_KERNEL_MAGIC && m[1] == size) {
         memcpy(&k->info, d + 8, sizeof(k->info));
         memcpy(k->inl, d + 8 + sizeof(k->info), sizeof(k->inl));
         memcpy(&k->tg_base, d + head - 4, 4);
         struct blob_reader r;
         blob_reader_init(&r, d + head, size - head);
         k->nir = nir_deserialize(NULL, dev->screen->nir_options[MESA_SHADER_COMPUTE], &r);
         ok = k->nir && !r.overrun;
         if (!ok) {
            ralloc_free(k->nir);
            k->nir = NULL;
            memset(&k->info, 0, sizeof(k->info));
            memset(k->inl, 0, sizeof(k->inl));
         }
      }
   }
   free(d);
   return ok;
}

static void
rg_air_kernel_save(const char *path, const rg_air_kernel *k)
{
   struct blob b;
   blob_init(&b);
   blob_write_bytes(&b, &(uint32_t[2]){RG_AIR_KERNEL_MAGIC, 0}, 8);
   blob_write_bytes(&b, &k->info, sizeof(k->info));
   blob_write_bytes(&b, k->inl, sizeof(k->inl));
   blob_write_bytes(&b, &k->tg_base, 4);
   nir_serialize(&b, k->nir, false);
   if (!b.out_of_memory) {
      const uint32_t size = (uint32_t)b.size;
      memcpy(b.data + 4, &size, 4);
      rg_air_write_file(path, b.data, b.size, NULL, 0);
   }
   blob_finish(&b);
}

static bool
rg_air_kernel_build(rg_device *dev, const rg_air_stage_in *in, rg_air_kernel *k, void *mem, char *why, size_t whylen)
{
   struct pipe_screen *screen = dev->screen;
   const uint8_t *bc = in->bc;
   size_t size = in->size;
   if (!rg_air_unwrap(&bc, &size)) {
      snprintf(why, whylen, "bitcode wrapper points past the module");
      return false;
   }
   struct air_to_nir_options options;
   rg_air_options(mem, &options, in->consts, in->nconsts, in->linked, in->nlinked);
   struct air_shader_info info;
   const char *err = NULL;
   nir_shader *nir = air_to_nir(mem, bc, size, in->entry, &options, screen->nir_options[MESA_SHADER_COMPUTE], &info, &err);
   if (!nir || nir->info.stage != MESA_SHADER_COMPUTE) {
      snprintf(why, whylen, "%s", !nir ? (err ? err : "refused") : "not a kernel");
      return false;
   }
   nir->info.name = ralloc_asprintf(nir, "air:%s", in->entry);
   for (int late = 0; late < 2; late++) {
      bool scratch = false;
      NIR_PASS(scratch, nir, nir_lower_scratch_to_var);
      if (scratch) {
         NIR_PASS(_, nir, nir_split_var_copies);
         NIR_PASS(_, nir, nir_lower_var_copies);
      }
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      for (int pass = 0; pass < 12; pass++) {
         bool progress = false;
         NIR_PASS(progress, nir, nir_opt_copy_prop);
         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_opt_dead_cf);
         NIR_PASS(progress, nir, nir_opt_dce);
         if (!progress)
            break;
      }
      if (late)
         break;
      nir_foreach_function_impl (impl, nir)
         nir_foreach_block (block, impl)
            nir_foreach_instr (instr, block)
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_printf_buffer_size) {
                  snprintf(why, whylen, "calls a visible function that is not linked");
                  return false;
               }
      unsigned pixel = 0;
      NIR_PASS(_, nir, rg_air_pixel_coords, &info, &pixel);
      if (!rg_cs_remap(nir, &info, k, why, whylen))
         return false;
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_cs_sysvals, nir_metadata_control_flow, &k->info.grid);
   }
   {
      const nir_lower_mem_access_bit_sizes_options narrow = {.callback = air_loads_32,
                                                             .modes = nir_var_mem_ssbo | nir_var_mem_ubo};
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &narrow);
   }
   const unsigned ubos = nir->info.num_ubos, ssbos = nir->info.num_ssbos, imgs = nir->info.num_images;
   bool barrier = false, simd = false;
   rg_cs_gather(nir, &barrier, &simd);
   nir->info.num_ubos = ubos;
   nir->info.num_ssbos = ssbos;
   nir->info.num_images = imgs;
   if (!rg_air_list_members(&info, rg_cs_wanted, &k->info, &k->info.nmembers, k->info.members)) {
      snprintf(why, whylen, "more than %u members of argument buffers", RG_AIR_MEMBERS);
      return false;
   }
   k->tg_base = info.has_threadgroup_arg ? info.threadgroup_arg_base : 0;
   if (info.has_threadgroup_arg)
      for (unsigned i = 0; i < info.num_resources; i++)
         if (info.resources[i].kind == AIR_RESOURCE_THREADGROUP_BUFFER && info.resources[i].index < 31)
            k->info.tg_args |= 1u << info.resources[i].index;
   k->info.ib_stride = info.imageblock_stride;
   k->info.sized = barrier || info.imageblock_stride != 0 || nir->info.shared_size != 0 || k->info.tg_args != 0;
   k->info.simd = simd;
   ralloc_steal(NULL, nir);
   k->nir = nir;
   return true;
}

/* a kernel's recipe for relish-air-warm, beside the render pipelines' (.crcp) */
static void
rg_air_kernel_recipe(const rg_air_stage_in *in)
{
   if (rg_warming || !rg_recipes_on())
      return;
   struct blob b;
   blob_init(&b);
   blob_write_uint32(&b, in->nlinked ? RG_AIR_KRECIPE2_MAGIC : RG_AIR_KRECIPE_MAGIC);
   rg_air_recipe_stage(&b, in, in->nlinked != 0);
   rg_air_recipe_save(&b, "crcp");
   blob_finish(&b);
}

rg_air_kernel *
rg_air_kernel_create(rg_device *dev, const rg_air_stage_in *in, char *why, size_t whylen)
{
   rg_air_kernel *k = calloc(1, sizeof(*k));
   if (!k)
      return NULL;
   k->entry = strdup(in->entry);
   char hex[BLAKE3_HEX_LEN], path[640];
   rg_air_kernel_hex(in, hex);
   const char *dir = rg_nir_cache_dir();
   if (dir)
      snprintf(path, sizeof(path), "%s/%s.cs", dir, hex);
   rg_air_kernel_recipe(in);
   if (dir && rg_air_kernel_load(dev, path, k))
      return k;
   void *mem = ralloc_context(NULL);
   const bool ok = rg_air_kernel_build(dev, in, k, mem, why, whylen);
   ralloc_free(mem);
   if (!ok) {
      rg_air_kernel_destroy(k);
      return NULL;
   }
   if (dir)
      rg_air_kernel_save(path, k);
   return k;
}

void
rg_air_kernel_destroy(rg_air_kernel *k)
{
   if (!k)
      return;
   ralloc_free(k->nir);
   free(k->entry);
   free(k);
}

bool
rg_air_kernel_is_sized(const rg_air_kernel *k)
{
   return k->info.sized != 0;
}

void
rg_air_kernel_info(rg_device *dev, const rg_air_kernel *k, rg_air_cs_info *out)
{
   *out = k->info;
   for (uint32_t i = 0; i < k->info.nsmp; i++)
      out->fixed[i] = k->info.smp[i] == 0xff ? rg_air_make_sampler(dev, &k->inl[i]) : NULL;
}

/* Metal encodes what a kernel writes to an sRGB texture, and decodes what it reads; the hardware's image access does not */
static bool
rg_cs_srgb(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const uint32_t mask = *(const uint32_t *)data;
   if (in->intrinsic != nir_intrinsic_image_store && in->intrinsic != nir_intrinsic_image_load)
      return false;
   if (!nir_src_is_const(in->src[0]) || !(mask & (1u << nir_src_as_uint(in->src[0]))))
      return false;
   const bool store = in->intrinsic == nir_intrinsic_image_store;
   b->cursor = store ? nir_before_instr(&in->instr) : nir_after_instr(&in->instr);
   nir_def *v = store ? in->src[3].ssa : &in->def;
   const unsigned bits = v->bit_size;
   nir_def *f = nir_f2f32(b, v);
   nir_def *rgb = store ? nir_format_linear_to_srgb(b, nir_trim_vector(b, f, 3)) : nir_format_srgb_to_linear(b, nir_trim_vector(b, f, 3));
   nir_def *o = nir_f2fN(b, nir_vec4(b, nir_channel(b, rgb, 0), nir_channel(b, rgb, 1), nir_channel(b, rgb, 2), nir_channel(b, f, 3)), bits);
   if (store)
      nir_src_rewrite(&in->src[3], o);
   else
      nir_def_rewrite_uses_after(v, o);
   return true;
}

/* 392: an imageblock's size, place in threadgroup memory and covered part (nir_air.h: imageblock_stride) */
static bool
rg_cs_imageblock(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const uint32_t *v = data;
   if (in->intrinsic == nir_intrinsic_load_ray_launch_id)
      v += 3;
   else if (in->intrinsic != nir_intrinsic_load_ray_launch_size)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def_replace(&in->def, nir_imm_ivec3(b, v[0], v[1], v[2]));
   return true;
}

/* 407: where each threadgroup argument begins, by the lengths this dispatch gives them */
static bool
rg_cs_threadgroup_at(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const uint32_t *at = data;
   if (in->intrinsic != nir_intrinsic_get_ssbo_size || !nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0]) < AIR_THREADGROUP_AT)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def_replace(&in->def, nir_imm_int(b, at[MIN2(nir_src_as_uint(in->src[0]) - AIR_THREADGROUP_AT, 30)]));
   return true;
}

rg_compute *
rg_air_kernel_state(rg_device *dev, const rg_air_kernel *k, const uint32_t size[3], const uint32_t *tg_lens, uint32_t srgb,
                    const uint32_t ib[4])
{
   nir_shader *nir = nir_shader_clone(NULL, k->nir);
   if (k->info.sized) {
      nir->info.workgroup_size_variable = false;
      for (int i = 0; i < 3; i++)
         nir->info.workgroup_size[i] = MAX2(size[i], 1);
   }
   if (k->info.tg_args) {
      uint32_t at[31], end = k->tg_base;
      for (unsigned i = 0; i < 31; i++) {
         at[i] = end;
         if (tg_lens && (k->info.tg_args & (1u << i)))
            end += tg_lens[i];
      }
      if (end > 32768) { /* all the threadgroup memory there is */
         ralloc_free(nir);
         return NULL;
      }
      nir->info.shared_size = end;
      if (util_bitcount(k->info.tg_args) > 1) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_cs_threadgroup_at, nir_metadata_control_flow, at);
         NIR_PASS(_, nir, nir_opt_constant_folding);
      }
   }
   if (k->info.ib_stride) {
      uint32_t v[6] = {ib[0], ib[1], ALIGN_POT(nir->info.shared_size, 16), ib[2], ib[3], 0};
      const uint64_t end = v[2] + (uint64_t)ib[0] * ib[1] * k->info.ib_stride;
      if (end > 32768) { /* all the threadgroup memory there is */
         ralloc_free(nir);
         return NULL;
      }
      nir->info.shared_size = (uint32_t)end;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_cs_imageblock, nir_metadata_control_flow, v);
      /* (a block as large as the group: one round of the copying loops) */
      nir->info.workgroup_size_variable = false;
   }
   if (k->info.simd)
      nir->info.max_subgroup_size = 64; /* patches/mesa/0046 */
   if (srgb)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_cs_srgb, nir_metadata_control_flow, &srgb);
   const nir_lower_compute_system_values_options csv = {.lower_local_invocation_index = true};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   dev->screen->finalize_nir(dev->screen, nir, true);
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   rg_compute *cs = rg_compute_from_nir(dev, nir, k->entry);
   if (cs && !k->info.sized)
      memset(cs->block, 0, sizeof(cs->block));
   return cs;
}

bool
rg_texture_is_srgb(rg_texture *tex)
{
   return tex && util_format_is_srgb(tex->is_view ? tex->view_format : tex->res->format);
}

void
rg_set_image_view(rg_device *dev, uint32_t index, rg_texture *tex)
{
   struct pipe_image_view iv = {0};
   if (tex) {
      iv.resource = tex->res;
      iv.format = util_format_linear(tex->is_view ? tex->view_format : tex->res->format);
      iv.access = iv.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
      iv.u.tex.level = tex->is_view ? tex->first_level : 0;
      const bool slices = tex->is_view && tex->res->target != PIPE_TEXTURE_3D;
      iv.u.tex.first_layer = slices ? tex->first_layer : 0;
      iv.u.tex.last_layer = tex->res->target == PIPE_TEXTURE_3D ? u_minify(tex->res->depth0, iv.u.tex.level) - 1
                            : slices                            ? tex->last_layer
                                                                : tex->res->array_size - 1;
   }
   FOREACH_STAGE (dev, st, si)
      dev->ctx->set_shader_images(dev->ctx, st, index, 1, 0, &iv);
}
