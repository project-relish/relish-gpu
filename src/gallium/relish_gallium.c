/*
 * relish_gallium: gallium freedreno (Darwin backend) behind the small C interface in relish_gallium.h, for the Metal
 * frontend. The shader path is M3's: metal2vulkan SPIR-V -> spirv_to_nir -> Vulkan set/binding lowered to gallium SSBO
 * and constant-buffer indices (push constants in constant buffer 0) -> ir3.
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
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "compiler/air/nir_air.h"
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
   uint8_t cbuf[3][RG_MAX_CBUF][RG_CBUF_BYTES] __attribute__((aligned(16)));
   /* which stages rg_set_* bind into (RG_STAGE_x): the compute encoder sets CS, a render encoder VS|FS */
   uint32_t stages;
   /* render state made once: no vertex elements (vertices are fetched by the shaders), depth/stencil off, the
    * rasterizer states by their Metal settings (rg_set_raster) */
   void *velems;
   void *rast[512];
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
   /* AIR shadow mode (314): Mesa's own log (mesa_loge: ir3's "compile failed!", "ir3_ra() failed!") to a file, since
    * stderr goes nowhere in these processes: /var/local/relish-gputrace/mesa-NAME-PID.log. Set before Mesa first logs. */
   if (rg_air_shadow_on()) {
      if (mkdir("/var/local/relish-gputrace", 01777) == 0)
         chmod("/var/local/relish-gputrace", 01777);
      char lf[200];
      const char *me = getprogname();
      snprintf(lf, sizeof(lf), "/var/local/relish-gputrace/mesa-%s-%d.log", me ? me : "process", (int)getpid());
      setenv("MESA_LOG_FILE", lf, 0);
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

/* Framebuffer fetch (Metal programmable blending, [[color(n)]] read in a fragment function): metal2vulkan reads it
 * from an input attachment (SubpassData) under rasterization-order attachment access. Each such read becomes a read
 * of the fragment output at FRAG_RESULT_DATA0 + n marked fb_fetch_output, which gallium freedreno implements itself
 * (nir_lower_fb_read in ir3, the fb_read GMEM/sysmem patches in fd6). The attachment is the plan's RG_BIND_ATTACHMENT
 * index for the variable's set and binding, else its InputAttachmentIndex. */
static bool
lower_input_attachments(nir_shader *nir, const rg_binding *bindings, uint32_t n)
{
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_safe (blk, impl) {
      nir_foreach_instr_safe (instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_image_deref_load)
            continue;
         enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
         if (dim != GLSL_SAMPLER_DIM_SUBPASS && dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
            continue;
         nir_variable *img = nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));
         unsigned color = img ? img->data.index : 0;
         for (uint32_t i = 0; img && i < n; i++)
            if (bindings[i].kind == RG_BIND_ATTACHMENT && bindings[i].set == img->data.descriptor_set &&
                bindings[i].binding == img->data.binding)
               color = bindings[i].index;
         nir_variable *out = nir_find_variable_with_location(nir, nir_var_shader_out, FRAG_RESULT_DATA0 + color);
         if (out && !glsl_type_is_vector_or_scalar(out->type))
            continue;
         if (!out) {
            out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "relish_fbfetch");
            out->data.location = FRAG_RESULT_DATA0 + color;
         }
         out->data.fb_fetch_output = true;
         /* raster order (Metal programmable blending: each fragment sees the ones drawn before it). On the variable,
          * not only in info: nir_gather_info recomputes info.fs.fbfetch_coherent from ACCESS_COHERENT, and without it
          * freedreno's GMEM path left overlapping fragments unordered (GRAS_SC_CNTL NO_FLUSH): RenderBox's uber path
          * draws lost their coverage sums row by row, the striped gradient icons (sysmem always orders, 2026-12-13) */
         out->data.access |= ACCESS_COHERENT;
         b.cursor = nir_before_instr(instr);
         nir_def *v = nir_load_var(&b, out);
         unsigned bits = in->def.bit_size, comps = in->def.num_components;
         if (v->bit_size != bits) {
            enum glsl_base_type bt = glsl_get_base_type(out->type);
            if (bt == GLSL_TYPE_FLOAT || bt == GLSL_TYPE_FLOAT16)
               v = nir_f2fN(&b, v, bits);
            else if (bt == GLSL_TYPE_INT || bt == GLSL_TYPE_INT16 || bt == GLSL_TYPE_INT8)
               v = nir_i2iN(&b, v, bits);
            else
               v = nir_u2uN(&b, v, bits);
         }
         if (v->num_components > comps)
            v = nir_trim_vector(&b, v, comps);
         else if (v->num_components < comps)
            v = nir_pad_vector_imm_int(&b, v, 0, comps);
         nir_def_rewrite_uses(&in->def, v);
         nir_instr_remove(instr);
         progress = true;
      }
   }
   if (progress) {
      nir->info.fs.uses_fbfetch_output = true;
      nir->info.fs.fbfetch_coherent = true; /* also ACCESS_COHERENT on the variable above, which gather_info keeps */
   }
   return nir_progress(progress, impl, nir_metadata_none);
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
      bool found = false;
      for (unsigned i = 0; i < ld->n; i++) {
         if (ld->bindings[i].set == set && ld->bindings[i].binding == binding) {
            index = ld->bindings[i].index;
            found = true;
            break;
         }
      }
      /* a buffer the binding plan does not name read slot 0 without a word: say so (relish-metal's log) */
      if (!found && relish_note_c) {
         static int told;
         if (told++ < 50) {
            char line[160];
            snprintf(line, sizeof(line), "shader buffer at set %u binding %u is not in the binding plan (%u entries): slot 0 instead",
                     set, binding, ld->n);
            relish_note_c(line);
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

/* SSBO loads narrower than 32 bits, as 32-bit loads (the bytes shifted out). ir3 reads a 16-bit SSBO element with a
 * U16 ldib, whose offset is in 16-bit units of a 16-bit (R16_UINT) descriptor: Turnip makes one, gallium freedreno makes
 * only R32_UINT buffer descriptors, through which a 16-bit load reads the wrong address. Core Animation's general
 * shader (VfxXgh / Xghc) reads its storage buffers as u16[] too, and the icon services agent's uber_fragment its
 * uniforms' 16-bit fields: green and alpha came out garbage, so Settings' icons drew black (2026-12-13, capture 733-8).
 * Stores and every other access are left as they are. */
static nir_mem_access_size_align
ssbo_loads_32(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size, uint32_t align_mul, uint32_t align_offset,
              bool offset_is_const, enum gl_access_qualifier access, const void *data)
{
   uint32_t align = nir_combined_align(align_mul, align_offset);
   if (intrin == nir_intrinsic_load_ssbo && (bit_size < 32 || align < 4))
      return (nir_mem_access_size_align){.num_components = 1, .bit_size = 32, .align = 4,
                                          .shift = nir_mem_access_shift_method_scalar};
   return (nir_mem_access_size_align){.num_components = bytes / (bit_size / 8), .bit_size = bit_size, .align = 1,
                                       .shift = nir_mem_access_shift_method_scalar};
}

/* nir_lower_explicit_io takes ir3's max_offset_shift (relish compiles with ir3's NIR options), so a 16-bit SSBO load
 * arrives with offset_shift 1: its offset counts 16-bit units. nir_lower_mem_access_bit_sizes does not handle
 * offset_shift ("TODO add support for offset_shift", an assert release builds drop) and read such a load's 32-bit
 * replacement at half its byte offset: the Dec 11 lowering then drew WindowServer black, and the uber_fragment's green
 * and alpha stayed wrong (2026-12-13). The loads ssbo_loads_32 rewrites get their offset back in bytes first; ir3's
 * lower_io_offsets picks its own units again later. */
static bool
ssbo_load_offset_in_bytes(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_ssbo)
      return false;
   unsigned shift = nir_intrinsic_offset_shift(intr);
   uint32_t align = nir_combined_align(nir_intrinsic_align_mul(intr), nir_intrinsic_align_offset(intr));
   if (!shift || (intr->def.bit_size >= 32 && align >= 4))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src *offset = nir_get_io_offset_src(intr);
   nir_src_rewrite(offset, nir_ishl_imm(b, offset->ssa, shift));
   nir_intrinsic_set_offset_shift(intr, 0);
   return true;
}

/*
 * 2026-12-19: Metal's half results without metal2vulkan's rounding. Without shaderFloat16 in its device profile,
 * metal2vulkan computes every `half` operation in f32 and rounds the result back to the half grid
 * (lower/arith/narrow.rs, QuantizeForm::Device): q = OpQuantizeToF16(x), and where q is zero an exact denormal arm,
 * select(q == 0, scaled(x), q) -- seven or more ir3 instructions after every half add or multiply. iOS 27's glass and
 * blur shaders are half throughout: glass_background_sdf_cr_lph came to 7,234 instructions, and skipping it alone took
 * Control Center's GPU time from 18 to 9 ms at the 95th percentile (skip286). This pass keeps the f32 value: the
 * select whose arms are that pattern becomes x, and any other quantize becomes its operand. Results then carry more
 * precision than Metal's half, never less; a UI shader cannot show the difference. /var/local/relish-nmb-exact-half
 * keeps metal2vulkan's rounding (a test; read when a shader is made, and it turns relish's NIR cache off).
 */
struct drop_half_state {
   unsigned count;
   bool quantizes; /* the second walk: the quantizes no select took */
   bool narrow;    /* half16: keep each quantize as a 16-bit value instead of dropping it (narrow_half below) */
   unsigned narrowed;
};

/* half16 (2026-12-19): metal2vulkan holds every Metal `half` widened in an f32 (on every profile) and rounds each
 * result back with OpQuantizeToF16, so a half shader takes full registers: Core Animation's wallpaper shader
 * (celosia, 410 instructions) ran 24 full registers, 8 waves, ~2.3 ms per full-screen draw. With the quantizes as
 * markers, a rounded result is a 16-bit value: q = fquantize2f16(x) becomes f2f32(h), h = f2f16(x), and where x is
 * an operation that rounds once (+ * fma min max neg abs sat select) on such values (or on constants a half holds
 * exactly) the operation is done in 16 bits instead (for + - * the f32 result rounded to half is the 16-bit result:
 * f32 has more than 2p+2 bits; fma rounds once instead of twice). The conversions between consecutive 16-bit
 * operations fold away, so values live in half registers. OFF by default since relish 311: on 310 it narrowed only
 * 2-12 operations a shader and the conversions it added made celosia 410 -> 758 instructions (still 24 full
 * registers, 2.3 -> 2.9 ms a draw) and the glass shaders 40-80% longer. /var/local/relish-nmb-half16: on (read per
 * compile; the NIR cache is off while the file exists). */
static bool
half16_scalar(nir_builder *b, nir_scalar s, nir_def **out, unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      if (s.def->bit_size != 32)
         return false;
      float v = nir_scalar_as_float(s);
      if (_mesa_half_to_float(_mesa_float_to_half(v)) != v && !(v != v))
         return false;
      *out = nir_imm_float16(b, v);
      return true;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_f2f32) {
      nir_scalar in = nir_scalar_chase_alu_src(s, 0);
      if (in.def->bit_size != 16)
         return false;
      *out = nir_mov_scalar(b, in);
      return true;
   }
   if ((op == nir_op_fneg || op == nir_op_fabs) && depth < 4 && s.def->bit_size == 32) {
      nir_def *h;
      if (!half16_scalar(b, nir_scalar_chase_alu_src(s, 0), &h, depth + 1))
         return false;
      *out = op == nir_op_fneg ? nir_fneg(b, h) : nir_fabs(b, h);
      return true;
   }
   return false;
}

/* one component of a quantize's operand as a 16-bit value: the operation in 16 bits where it may, else the operand
 * converted (round to nearest even, as the quantize did, half denormals kept) */
static nir_def *
half16_component(nir_builder *b, nir_scalar x, unsigned *narrowed)
{
   if (nir_scalar_is_alu(x) && x.def->bit_size == 32) {
      nir_op op = nir_scalar_alu_op(x);
      unsigned nsrc = nir_op_infos[op].num_inputs;
      bool ok = op == nir_op_fadd || op == nir_op_fmul || op == nir_op_ffma || op == nir_op_fmin ||
                op == nir_op_fmax || op == nir_op_fneg || op == nir_op_fabs || op == nir_op_fsat ||
                op == nir_op_bcsel;
      if (ok && nsrc <= 3) {
         nir_def *src[3] = {NULL, NULL, NULL};
         for (unsigned i = 0; i < nsrc && ok; i++) {
            nir_scalar si = nir_scalar_chase_alu_src(x, i);
            if (op == nir_op_bcsel && i == 0)
               src[0] = nir_mov_scalar(b, si); /* the condition stays a boolean */
            else
               ok = half16_scalar(b, si, &src[i], 0);
         }
         if (ok) {
            (*narrowed)++;
            return nir_build_alu(b, op, src[0], src[1], src[2], NULL);
         }
      }
   }
   return nir_f2f16_rtne(b, nir_mov_scalar(b, x));
}

static bool
drop_half_rounding_alu(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct drop_half_state *st = data;
   unsigned n = alu->def.num_components;
   if (!st->quantizes && alu->op == nir_op_bcsel && n <= NIR_MAX_VEC_COMPONENTS) {
      nir_scalar xs[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < n; i++) {
         nir_scalar c = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]);
         nir_scalar t = nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[i]);
         if (!nir_scalar_is_alu(c) || nir_scalar_alu_op(c) != nir_op_feq || !nir_scalar_is_alu(t) ||
             nir_scalar_alu_op(t) != nir_op_fquantize2f16)
            return false;
         nir_scalar c0 = nir_scalar_chase_alu_src(c, 0), c1 = nir_scalar_chase_alu_src(c, 1);
         bool zero0 = nir_scalar_is_const(c0) && nir_scalar_as_float(c0) == 0.0;
         bool zero1 = nir_scalar_is_const(c1) && nir_scalar_as_float(c1) == 0.0;
         if (!((zero1 && nir_scalar_equal(c0, t)) || (zero0 && nir_scalar_equal(c1, t))))
            return false;
         /* half16: the rounded value (the quantize) stands, as the marker narrow_half needs; else the operand */
         xs[i] = st->narrow ? t : nir_scalar_chase_alu_src(t, 0);
      }
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_replace(&alu->def, nir_vec_scalars(b, xs, n));
      st->count++;
      return true;
   }
   if (st->quantizes && st->narrow && alu->op == nir_op_fquantize2f16 && alu->def.bit_size == 32 &&
       n <= NIR_MAX_VEC_COMPONENTS) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_scalar hs[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < n; i++) {
         nir_scalar x = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]);
         hs[i] = nir_get_scalar(half16_component(b, x, &st->narrowed), 0);
      }
      nir_def_replace(&alu->def, nir_f2f32(b, nir_vec_scalars(b, hs, n)));
      st->count++;
      return true;
   }
   if (st->quantizes && alu->op == nir_op_fquantize2f16) {
      b->cursor = nir_before_instr(&alu->instr);
      nir_def_replace(&alu->def, nir_mov_alu(b, alu->src[0], n));
      st->count++;
      return true;
   }
   return false;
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
   if (access("/var/local/relish-nmb-exact-half", F_OK) != 0) {
      /* the selects first (their quantize comes before them, and must still be one when the select is looked at),
       * then the quantizes left */
      struct drop_half_state st = {0, false, access("/var/local/relish-nmb-half16", F_OK) == 0, 0};
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_shader_alu_pass, drop_half_rounding_alu, nir_metadata_control_flow, &st);
      st.quantizes = true;
      NIR_PASS(_, nir, nir_shader_alu_pass, drop_half_rounding_alu, nir_metadata_control_flow, &st);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      if (st.narrowed && relish_note_c) {
         static unsigned told16;
         if (told16 < 6) {
            told16++;
            char line[160];
            snprintf(line, sizeof(line), "half16: %u operations in 16 bits in a %s shader (relish-nmb-half16 on)",
                     st.narrowed, _mesa_shader_stage_to_abbrev(stage));
            relish_note_c(line);
         }
      }
      unsigned dropped = st.count;
      static unsigned told;
      if (dropped && told < 6 && relish_note_c) {
         told++;
         char line[160];
         snprintf(line, sizeof(line), "half rounding dropped: %u selects/quantizes in a %s shader (relish-nmb-exact-half keeps them)",
                  dropped, _mesa_shader_stage_to_abbrev(stage));
         relish_note_c(line);
      }
   }
   if (stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, lower_input_attachments, bindings, nbindings);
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
   /* narrow SSBO loads as 32-bit loads, their offsets in bytes first (ssbo_load_offset_in_bytes) */
   {
      const nir_lower_mem_access_bit_sizes_options ssbo32 = {.callback = ssbo_loads_32, .modes = nir_var_mem_ssbo};
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, ssbo_load_offset_in_bytes, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &ssbo32);
   }
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constants, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global, nir_address_format_64bit_global);
   /* [[point_coord]] (SPIR-V PointCoord) is a system value to spirv_to_nir and ir3 has no load_point_coord: as the
    * PNTC varying it is the a6xx's sprite-coordinate replacement (the rasterizer's sprite_coord_enable bit 8). Core
    * Animation's fragment shaders read it (WindowServer, 2026-12-11: "Unhandled intrinsic type: load_point_coord"). */
   if (stage == MESA_SHADER_FRAGMENT) {
      const nir_lower_sysvals_to_varyings_options sysvals = {.point_coord = true};
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals);
   }
   NIR_PASS(_, nir, nir_lower_system_values);
   /* after nir_lower_system_values, which is what turns SPIR-V's system-value variables into intrinsics: the
    * compute ones in terms of what ir3 has, local_invocation_index from local_invocation_id among them (ir3 has no
    * load_local_invocation_index: "Unhandled intrinsic type", iOS 27's backboardd compute kernels, 2026-12-13) */
   if (stage == MESA_SHADER_COMPUTE) {
      const nir_lower_compute_system_values_options csv = {.lower_local_invocation_index = true};
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   }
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
      case RG_BIND_ATTACHMENT:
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

static rg_compute *rg_compute_from_nir(rg_device *dev, nir_shader *nir, const char *entry);
rg_compute *
rg_compute_create(rg_device *dev, const uint32_t *words, uint32_t nwords, const char *entry, const rg_spec *spec,
                  uint32_t nspec, const rg_binding *bindings, uint32_t nbindings)
{
   struct pipe_screen *screen = dev->screen;
   nir_shader *nir = compile_nir(dev, MESA_SHADER_COMPUTE, words, nwords, entry, spec, nspec, bindings, nbindings);
   if (!nir)
      return NULL;
   screen->finalize_nir(screen, nir, true);
   /* ir3 finalization can introduce load_local_invocation_index while lowering subgroup
    * intrinsics. Lower it again after finalization; the earlier pass in compile_nir cannot
    * see those newly introduced loads. */
   {
      const nir_lower_compute_system_values_options csv = {.lower_local_invocation_index = true};
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   }
   return rg_compute_from_nir(dev, nir, entry);
}

/* a finalized kernel's compute state, its variant compiled */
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
rg_copy_buffer(rg_device *dev, rg_buffer *src, uint64_t src_offset, rg_buffer *dst, uint64_t dst_offset, uint64_t size)
{
   if (!size)
      return;
   if (src->aliased || dst->aliased)
      rg_alias_flush(dev, "buffer copy");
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
    * masks without clamping: a maxLod of 16 or more (metal2vulkan hands up to 64, or the descriptor's FLT_MAX) wrapped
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
   unsigned slot = level < 0 ? 0 : 1 + MIN2((unsigned)level, RG_MAX_VIEW_LEVELS - 1);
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

/* the optimization nir_opt_varyings runs between its steps: ir3's own loop, as Turnip's tu_link_shaders does (a
 * reduced generic set left an undefined value in Core Animation's fragment shader that read as an uninitialized
 * register, a different picture every draw) */
/* a runtime switch for the linked compile, read at each compile: /var/local/relish-nmb-NAME exists */
static bool
rg_link_switch(const char *name)
{
   char path[96];
   snprintf(path, sizeof(path), "/var/local/relish-nmb-%s", name);
   return access(path, F_OK) == 0;
}

static void
rg_link_optimize(nir_shader *s, void *data)
{
   struct ir3_optimize_options options = {0};
   ir3_optimize_loop((struct ir3_compiler *)data, &options, s);
}

/* The linked-NIR cache (2026-12-13): a render pipeline's two shaders as rg_shaders_create_linked leaves them
 * (spirv_to_nir, relish's lowering, finalize and linking done), serialized in
 * /var/local/relish-shader-cache/nir/<blake3>.nir. Every process redid that work for every pipeline it made: 20-700 ms
 * per backboardd commit after a restart, 2-3 s for one of iconservicesagent's, and each app launch again. A cached
 * pair goes to gallium as is; ir3 then finds its variants in its own disk cache (the same NIR, so the same key).
 * Keyed by RELISH_NIR_CACHE_ID, the SPIR-V, entry points, specialization values and binding table.
 * /var/local/relish-nmb-no-nir-cache: compile every time (a test). */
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

static void
rg_nir_cache_words(blake3_hasher *h, const uint32_t *words, uint32_t nwords, const char *entry)
{
   _mesa_blake3_update(h, &nwords, sizeof(nwords));
   _mesa_blake3_update(h, words, (size_t)nwords * 4);
   const char *e = entry ? entry : "";
   _mesa_blake3_update(h, e, strlen(e) + 1);
}

static void
rg_nir_cache_key(char hex[BLAKE3_HEX_LEN], const uint32_t *vs_words, uint32_t vs_nwords, const char *vs_entry,
                 const uint32_t *fs_words, uint32_t fs_nwords, const char *fs_entry, const rg_spec *spec, uint32_t nspec,
                 const rg_binding *bindings, uint32_t nbindings)
{
   blake3_hasher h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, RELISH_NIR_CACHE_ID, strlen(RELISH_NIR_CACHE_ID));
   rg_nir_cache_words(&h, vs_words, vs_nwords, vs_entry);
   rg_nir_cache_words(&h, fs_words, fs_nwords, fs_entry);
   /* field by field: rg_binding has padding after `uniform` */
   for (uint32_t i = 0; i < nspec; i++) {
      uint64_t v[3] = {spec[i].id, spec[i].size, spec[i].value};
      _mesa_blake3_update(&h, v, sizeof(v));
   }
   for (uint32_t i = 0; i < nbindings; i++) {
      uint32_t v[5] = {bindings[i].set, bindings[i].binding, bindings[i].index, bindings[i].uniform, bindings[i].kind};
      _mesa_blake3_update(&h, v, sizeof(v));
   }
   unsigned char key[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&h, key);
   _mesa_blake3_format(hex, key);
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

/* the Metal function's name on the NIR, so ir3's variants carry it (relish_ir3_variant_note, ir3's own messages). Not
 * part of any cache key: ir3's disk cache serializes the NIR stripped of names, relish's NIR cache keys the SPIR-V. */
static _Thread_local char rg_shader_label[200];

/* the Metal pipeline's "vertex / fragment" function names, for the shaders made next on this thread (render.rs sets it
 * around rg_shaders_create_linked; NULL clears it). The SPIR-V entry point is "main" for every one of them. */
void
rg_set_shader_label(const char *label)
{
   if (label)
      snprintf(rg_shader_label, sizeof(rg_shader_label), "%s", label);
   else
      rg_shader_label[0] = 0;
}

static void
rg_name_nir(nir_shader *nir, const char *entry)
{
   const char *name = rg_shader_label[0] ? rg_shader_label : entry;
   if (nir && name && name[0] && (!nir->info.name || !strcmp(nir->info.name, "main")))
      nir->info.name = ralloc_strdup(nir, name);
}

static rg_shader *
rg_shader_wrap(rg_device *dev, mesa_shader_stage st, nir_shader *nir)
{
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

/* relish-air-warm's threads (nmb_air_warm): rg_shaders_create_linked hands its NIR to rg_warm_ir3 instead of making
 * gallium shader states (the context is not to be shared between threads), and records no recipe */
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

#define RG_LINKED_RECIPE_MAGIC 0x314c4752u /* "RGL1" */
static bool rg_air_write_file(const char *path, const void *a, size_t an, const void *b, size_t bn);
static bool rg_recipes_on(void);

/* a metal2vulkan pipeline's recipe (327, as the AIR ones: see rg_air_recipe_store): both stages' SPIR-V (by hash, in
 * bc/), entry points, specialization values and binding table, field by field */
static void
rg_linked_recipe_store(const uint32_t *vs_words, uint32_t vs_nwords, const char *vs_entry, const uint32_t *fs_words,
                       uint32_t fs_nwords, const char *fs_entry, const rg_spec *spec, uint32_t nspec,
                       const rg_binding *bindings, uint32_t nbindings)
{
   if (!rg_recipes_on())
      return;
   struct blob b;
   blob_init(&b);
   blob_write_uint32(&b, RG_LINKED_RECIPE_MAGIC);
   for (int i = 0; i < 2; i++) {
      const uint32_t *w = i ? fs_words : vs_words;
      uint32_t n = i ? fs_nwords : vs_nwords;
      const char *e = (i ? fs_entry : vs_entry) ?: "";
      unsigned char bk[BLAKE3_KEY_LEN];
      char bhex[BLAKE3_HEX_LEN], path[700];
      _mesa_blake3_compute(w, (size_t)n * 4, bk);
      _mesa_blake3_format(bhex, bk);
      snprintf(path, sizeof(path), "/var/local/relish-shader-cache/air-recipes/bc/%s.spv", bhex);
      if (access(path, F_OK) != 0)
         rg_air_write_file(path, w, (size_t)n * 4, NULL, 0);
      blob_write_bytes(&b, bk, sizeof(bk));
      blob_write_uint32(&b, n);
      blob_write_string(&b, e);
   }
   blob_write_uint32(&b, nspec);
   for (uint32_t i = 0; i < nspec; i++) {
      blob_write_uint32(&b, spec[i].id);
      blob_write_uint32(&b, spec[i].size);
      blob_write_uint64(&b, spec[i].value);
   }
   blob_write_uint32(&b, nbindings);
   for (uint32_t i = 0; i < nbindings; i++) {
      blob_write_uint32(&b, bindings[i].set);
      blob_write_uint32(&b, bindings[i].binding);
      blob_write_uint32(&b, bindings[i].index);
      blob_write_uint32(&b, bindings[i].uniform);
      blob_write_uint32(&b, bindings[i].kind);
   }
   if (!b.out_of_memory) {
      unsigned char rk[BLAKE3_KEY_LEN];
      char rhex[BLAKE3_HEX_LEN], path[700];
      _mesa_blake3_compute(b.data, b.size, rk);
      _mesa_blake3_format(rhex, rk);
      snprintf(path, sizeof(path), "/var/local/relish-shader-cache/air-recipes/%s.lrcp", rhex);
      if (access(path, F_OK) != 0)
         rg_air_write_file(path, b.data, b.size, NULL, 0);
   }
   blob_finish(&b);
}

/* The vertex inputs back in the vertex elements' order (381). Element i feeds input i (fd6 VFD_DEST_CNTL), the elements are
 * metal2vulkan's fixed-function attributes by location (rg_velems_create), and a vertex shader's inputs were numbered so by
 * compile_nir. nir_opt_varyings drops the inputs whose outputs the fragment shader does not read and numbers the rest from
 * 0 again: with one missing before it, an input read its neighbour's attribute (Balatro on iOS's OpenGL, 2026-12-26: the
 * position from the color, so every corner in one place and a black screen). locs: the locations before linking. */
static bool
rg_input_base(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)b;
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   const uint32_t *locs = data; /* one bit a generic location */
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < VERT_ATTRIB_GENERIC0 || sem.location >= VERT_ATTRIB_GENERIC0 + 16)
      return false;
   uint32_t base = util_bitcount(*locs & BITFIELD_MASK(sem.location - VERT_ATTRIB_GENERIC0));
   if (nir_intrinsic_base(intr) == base)
      return false;
   nir_intrinsic_set_base(intr, base);
   return true;
}

static uint32_t
rg_input_locations(nir_shader *v)
{
   uint32_t locs = 0;
   nir_foreach_shader_in_variable (var, v) {
      if (var->data.location >= VERT_ATTRIB_GENERIC0 && var->data.location < VERT_ATTRIB_GENERIC0 + 16)
         locs |= BITFIELD_RANGE(var->data.location - VERT_ATTRIB_GENERIC0, glsl_count_attribute_slots(var->type, true));
   }
   return locs;
}

/* A render pipeline's vertex and fragment shaders compiled together and linked the way Turnip links them
 * (nir_opt_varyings_bulk after finalize). Compiled one at a time, a fragment shader that reads an output the vertex
 * shader leaves undefined for its specialization (Core Animation's fixed_vert_lph_gen with fc_vertex_layout 0 stores
 * undef to its four texture-coordinate outputs, which fixed_frag_lph_cpf still reads) interpolated whatever earlier
 * draws left in the varying slots: a different picture every draw (the black flicker and the smeared menu-bar
 * backdrop, WindowServer, 2026-12-12). Linked, those inputs become undefined in the fragment shader and fold to
 * constants exactly as on the stock driver. */
bool
rg_shaders_create_linked(rg_device *dev, const uint32_t *vs_words, uint32_t vs_nwords, const char *vs_entry,
                         const uint32_t *fs_words, uint32_t fs_nwords, const char *fs_entry, const rg_spec *spec,
                         uint32_t nspec, const rg_binding *bindings, uint32_t nbindings, rg_shader **vs_out,
                         rg_shader **fs_out)
{
   *vs_out = *fs_out = NULL;
   /* switches: no-link (each stage alone, as before), no-undef-zero, no-pntc-tex7 */
   bool nolink = rg_link_switch("no-link"), nozero = rg_link_switch("no-undef-zero"),
        nopntc = rg_link_switch("no-pntc-tex7");
   static int told_sw;
   if ((nolink || nozero || nopntc) && told_sw++ < 4 && relish_note_c) {
      char line[160];
      snprintf(line, sizeof(line), "linked compile switches: no-link %d, no-undef-zero %d, no-pntc-tex7 %d", nolink, nozero,
               nopntc);
      relish_note_c(line);
   }
   if (nolink) {
      *vs_out = rg_shader_create(dev, 0, vs_words, vs_nwords, vs_entry, spec, nspec, bindings, nbindings);
      *fs_out = rg_shader_create(dev, 1, fs_words, fs_nwords, fs_entry, spec, nspec, bindings, nbindings);
      if (!*vs_out || !*fs_out) {
         rg_shader_destroy(dev, *vs_out);
         rg_shader_destroy(dev, *fs_out);
         *vs_out = *fs_out = NULL;
         return false;
      }
      return true;
   }
   /* the linked-NIR cache (rg_nir_cache_dir): only for the default compile (no test switches) */
   const char *cdir = nozero || nopntc || rg_link_switch("no-nir-cache") || rg_link_switch("exact-half") || rg_link_switch("half16") ? NULL
                                                                                                      : rg_nir_cache_dir();
   char hex[BLAKE3_HEX_LEN];
   if (cdir && !rg_warming)
      rg_linked_recipe_store(vs_words, vs_nwords, vs_entry, fs_words, fs_nwords, fs_entry, spec, nspec, bindings,
                             nbindings);
   if (cdir) {
      rg_nir_cache_key(hex, vs_words, vs_nwords, vs_entry, fs_words, fs_nwords, fs_entry, spec, nspec, bindings,
                       nbindings);
      nir_shader *cv = NULL, *cf = NULL;
      if (rg_nir_cache_load(dev, cdir, hex, &cv, &cf)) {
         __atomic_fetch_add(&rg_nir_cache_stats[0], 1, __ATOMIC_RELAXED);
         if (rg_warming) {
            rg_warm_ir3(dev, cv);
            rg_warm_ir3(dev, cf);
            return true;
         }
         rg_name_nir(cv, vs_entry);
         rg_name_nir(cf, fs_entry);
         *vs_out = rg_shader_wrap(dev, MESA_SHADER_VERTEX, cv);
         *fs_out = rg_shader_wrap(dev, MESA_SHADER_FRAGMENT, cf);
         if (!*vs_out || !*fs_out) {
            rg_shader_destroy(dev, *vs_out);
            rg_shader_destroy(dev, *fs_out);
            *vs_out = *fs_out = NULL;
            return false;
         }
         return true;
      }
   }
   nir_shader *v = compile_nir(dev, MESA_SHADER_VERTEX, vs_words, vs_nwords, vs_entry, spec, nspec, bindings, nbindings);
   nir_shader *f = compile_nir(dev, MESA_SHADER_FRAGMENT, fs_words, fs_nwords, fs_entry, spec, nspec, bindings, nbindings);
   if (!v || !f) {
      ralloc_free(v);
      ralloc_free(f);
      return false;
   }
   uint32_t vin = rg_input_locations(v);
   dev->screen->finalize_nir(dev->screen, v, true);
   dev->screen->finalize_nir(dev->screen, f, true);
   uint64_t before = v->info.outputs_written;
   nir_shader *pair[2] = {v, f};
   nir_opt_varyings_bulk(pair, 2, true, UINT32_MAX, UINT32_MAX, rg_link_optimize, fd_screen(dev->screen)->compiler);
   NIR_PASS(_, v, nir_shader_intrinsics_pass, rg_input_base, nir_metadata_control_flow | nir_metadata_live_defs, &vin);
   v->num_inputs = util_bitcount(vin);
   static int told;
   if (v->info.outputs_written != before && told++ < 16 && relish_note_c) {
      char line[200];
      snprintf(line, sizeof(line), "linked %s -> %s: vertex outputs 0x%llx -> 0x%llx", vs_entry ? vs_entry : "?",
               fs_entry ? fs_entry : "?", (unsigned long long)before, (unsigned long long)v->info.outputs_written);
      relish_note_c(line);
   }
   /* What linking leaves undefined (Core Animation's fragment shader keeps a 1-bit undef that picks a branch) gets no
    * register write in ir3 and reads whatever the register held: still a different picture every draw. Zero it. */
   bool vz = false, fz = false;
   if (!nozero) {
      NIR_PASS(vz, v, nir_lower_undef_to_zero, NULL);
      NIR_PASS(fz, f, nir_lower_undef_to_zero, NULL);
   }
   static int told_undef;
   if ((vz || fz) && told_undef++ < 16 && relish_note_c) {
      char line[200];
      snprintf(line, sizeof(line), "linked %s -> %s: undefined values set to zero in the%s%s shader", vs_entry ? vs_entry : "?",
               fs_entry ? fs_entry : "?", vz ? " vertex" : "", fz ? " fragment" : "");
      relish_note_c(line);
   }
   /* The point coordinate (PNTC) has no vertex-shader producer: the hardware replaces it only when points are drawn,
    * and for anything else the fragment shader read the varying linked to r63 (nothing), a different value every draw
    * (Core Animation's fixed_frag_lph_cpf reads it on triangles). ir3 takes no PNTC vertex output, so the fragment
    * shader reads it from TEX7 instead, which the vertex shader writes as (0, 0) and the rasterizer's sprite
    * replacement (sprite_coord_enable bit 7: rg_set_raster) turns into the
    * sprite coordinate for point draws. Triangles read a defined zero. */
   if (!nopntc && (f->info.inputs_read & BITFIELD64_BIT(VARYING_SLOT_PNTC)) &&
       !(f->info.inputs_read & BITFIELD64_BIT(VARYING_SLOT_TEX7)) &&
       !(v->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_TEX7))) {
      nir_foreach_function_impl (fimpl, f) {
         nir_foreach_block (blk, fimpl) {
            nir_foreach_instr (instr, blk) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic != nir_intrinsic_load_input && in->intrinsic != nir_intrinsic_load_interpolated_input)
                  continue;
               nir_io_semantics sem = nir_intrinsic_io_semantics(in);
               if (sem.location != VARYING_SLOT_PNTC)
                  continue;
               sem.location = VARYING_SLOT_TEX7;
               nir_intrinsic_set_io_semantics(in, sem);
            }
         }
      }
      f->info.inputs_read &= ~BITFIELD64_BIT(VARYING_SLOT_PNTC);
      f->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_TEX7);
      NIR_PASS(_, f, nir_recompute_io_bases, nir_var_shader_in);

      nir_function_impl *impl = nir_shader_get_entrypoint(v);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_intrinsic_instr *st = nir_store_output(&b, nir_imm_vec2(&b, 0.0f, 0.0f), nir_imm_int(&b, 0));
      nir_intrinsic_set_base(st, 0);
      nir_intrinsic_set_write_mask(st, 0x3);
      nir_intrinsic_set_component(st, 0);
      nir_intrinsic_set_src_type(st, nir_type_float32);
      nir_io_semantics sem = {0};
      sem.location = VARYING_SLOT_TEX7;
      sem.num_slots = 1;
      nir_intrinsic_set_io_semantics(st, sem);
      v->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_TEX7);
      nir_progress(true, impl, nir_metadata_control_flow);
      NIR_PASS(_, v, nir_recompute_io_bases, nir_var_shader_out);
      static int told_pntc;
      if (told_pntc++ < 8 && relish_note_c) {
         char line[160];
         snprintf(line, sizeof(line), "linked %s -> %s: point coordinate read from TEX7, written as 0 (non-point draws)",
                  vs_entry ? vs_entry : "?", fs_entry ? fs_entry : "?");
         relish_note_c(line);
      }
   }
   if (cdir)
      rg_nir_cache_store(cdir, hex, v, f);
   rg_name_nir(v, vs_entry);
   rg_name_nir(f, fs_entry);
   if (rg_warming) {
      rg_warm_ir3(dev, v);
      rg_warm_ir3(dev, f);
      return true;
   }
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
   unsigned ms = dev->pass_samples > 1;
   /* OpenGL: a target stored bottom up is drawn upside down, which turns every triangle around and the point coordinate over */
   const bool inverted = dev->gl.invert != 0;
   const bool point_flip = ((dev->gl.flags & RG_GL_POINT_FLIP) != 0) != inverted, last = (dev->gl.flags & RG_GL_PROVOKING_LAST) != 0;
   winding = (winding & 1) ^ inverted;
   unsigned key = (cull & 3) | (winding & 1) << 2 | (fill & 1) << 3 | (depth_clamp & 1) << 4 | ms << 5 | point_flip << 6 | last << 7 |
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
      /* Vulkan's conventions, which metal2vulkan's shaders follow: depth 0..1, upper-left origin, pixel centers at
       * .5, the first vertex provoking */
      rs.clip_halfz = !(dev->gl.flags & RG_GL_CLIP_Z);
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
      /* bit 7: TEX7, where a linked fragment shader reads the point coordinate (rg_shaders_create_linked). Upper-left is the
       * hardware's own T, 0 at the target's first row, as Metal's is; the lower-left mode here until 378 had every point
       * upside down (seen beside an Apple GPU's: gl-test.sh points, 2026-12-26) */
      if (rg_link_switch("no-pntc-tex7")) {
         rs.sprite_coord_enable = 1u << 8;
         rs.sprite_coord_mode = point_flip ? PIPE_SPRITE_COORD_LOWER_LEFT : PIPE_SPRITE_COORD_UPPER_LEFT;
      } else {
         rs.sprite_coord_enable = (1u << 8) | (1u << 7);
         rs.sprite_coord_mode = point_flip ? PIPE_SPRITE_COORD_LOWER_LEFT : PIPE_SPRITE_COORD_UPPER_LEFT;
      }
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
   /* metal2vulkan's shaders are Vulkan's: y down in clip space; Metal's clip space is y up, so the viewport is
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
   dev->ctx->bind_vs_state(dev->ctx, vs ? vs->cso : NULL);
   dev->ctx->bind_fs_state(dev->ctx, fs ? fs->cso : NULL);
   dev->ctx->bind_blend_state(dev->ctx, rs->blend);
   dev->ctx->bind_vertex_elements_state(dev->ctx, velems ? velems->cso : dev->velems);
}

static const enum mesa_prim rg_prims[] = {MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_LINE_STRIP,
                                          MESA_PRIM_TRIANGLES, MESA_PRIM_TRIANGLE_STRIP,
                                          /* private, OpenGL's (AppleMetalGLRenderer's sPrimType) */
                                          MESA_PRIM_LINE_LOOP, MESA_PRIM_TRIANGLE_FAN};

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
      rg_index_restart(dev, &info, mode, index_size);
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

/* AIR shadow mode (2026-12-19), the first step toward compiling Metal functions without metal2vulkan: each render
 * pipeline's functions are ALSO translated straight from their AIR bitcode by the AIR frontend (src/compiler/air,
 * Darwin on redwood's, MIT) and compiled by ir3, and the shaders are thrown away -- metal2vulkan's still draw. What
 * it answers, per function: does the AIR path take it ("air ok": resources, varyings, then ir3's "shaderstats ...
 * air:NAME" line when /var/local/relish-nmb-shaderstats exists) or not ("air refused": reader / stage / interface /
 * instruction / intrinsic, with the frontend's reason).
 * /var/local/relish-nmb-air-shadow: process names, one a line ("*" for every process). Read once per process. */
bool
rg_air_shadow_on(void)
{
   static int on = -1;
   if (on >= 0)
      return on;
   on = 0;
   FILE *f = fopen("/var/local/relish-nmb-air-shadow", "r");
   if (!f)
      return false;
   const char *me = getprogname();
   char line[96];
   while (fgets(line, sizeof(line), f)) {
      line[strcspn(line, " \t\r\n")] = 0;
      if (line[0] && (!strcmp(line, "*") || (me && !strcmp(line, me))))
         on = 1;
   }
   fclose(f);
   return on;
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

/* One shadow translation (313): the pipeline thread only queues it; rg_air_worker translates and compiles it at
 * background priority (312 did it on the pipeline-creating thread: Core Animation's uber shader fixed_frag_lph_cph
 * held backboardd for ~2 s per specialization, about once every 3 s). ir3 is run directly and synchronously
 * (ir3_shader_create_variant), so every function gets its real instruction count: 312's create_fs_state + delete
 * dropped most queued compiles before they ran, and its "ir3 ms" was finalize_nir alone. Only screen-level state is
 * touched (finalize_nir, the ir3 compiler), as freedreno's own compile threads do. */
struct rg_air_build;
struct rg_air_job {
   struct rg_air_job *next;
   struct rg_air_build *build; /* a render pipeline's shaders to build for drawing (rg_air_render), else a shadow job */
   rg_device *dev;
   uint32_t stage, nconsts;
   uint8_t *bc;
   size_t size;
   char *entry;
   rg_air_const *consts;
};
static pthread_mutex_t rg_air_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t rg_air_cond = PTHREAD_COND_INITIALIZER;
static struct rg_air_job *rg_air_head, *rg_air_tail;
static bool rg_air_started;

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

static unsigned
rg_air_store_outputs(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block)
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output)
               n++;
   return n;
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

static void
rg_air_run(struct rg_air_job *j)
{
   char out[700];
   const uint8_t *bc = j->bc;
   size_t size = j->size;
   const char *tag = j->stage == 0 ? "vs" : "fs";
   /* a metallib function's module is wrapped (0x0B17C0DE: magic, version, offset, size, cputype); the reader wants
    * the bitcode inside */
   if (size >= 20 && bc[0] == 0xde && bc[1] == 0xc0 && bc[2] == 0x17 && bc[3] == 0x0b) {
      uint32_t off, len;
      memcpy(&off, bc + 8, 4);
      memcpy(&len, bc + 12, 4);
      if ((uint64_t)off + len > size) {
         snprintf(out, sizeof(out), "air shadow %s %s: refused: reader: bitcode wrapper points past the module", tag,
                  j->entry);
         relish_note_c(out);
         return;
      }
      bc += off;
      size = len;
   }
   struct pipe_screen *screen = j->dev->screen;
   struct fd_screen *fds = fd_screen(screen);
   mesa_shader_stage st = j->stage == 0 ? MESA_SHADER_VERTEX : MESA_SHADER_FRAGMENT;
   void *mem = ralloc_context(NULL);
   struct air_constant_value *fc = NULL;
   unsigned nfc = air_module_function_constants(mem, bc, size, &fc);
   unsigned supplied = 0;
   for (unsigned i = 0; i < nfc; i++) {
      for (uint32_t k = 0; k < j->nconsts; k++) {
         supplied += rg_air_const_take(&fc[i], &j->consts[k]);
      }
   }
   const struct air_to_nir_options options = {.constants = fc, .num_constants = nfc};
   struct air_shader_info info;
   const char *err = NULL;
   uint64_t t0 = os_time_get_nano();
   nir_shader *nir = air_to_nir(mem, bc, size, j->entry, &options, screen->nir_options[st], &info, &err);
   uint64_t t1 = os_time_get_nano();
   if (!nir || nir->info.stage != st) {
      snprintf(out, sizeof(out), "air shadow %s %s: refused: %s", tag, j->entry,
               !nir ? (err ? err : "(no reason)") : "stage: the module is another stage's");
      relish_note_c(out);
      ralloc_free(mem);
      return;
   }
   char name[200];
   snprintf(name, sizeof(name), "air:%s", j->entry);
   nir->info.name = ralloc_strdup(nir, name);
   unsigned nir_in = rg_air_nir_instrs(nir);
   /* what a gallium driver wants of the frontend's NIR (the passes of the frontend's own air_run harness): NIR's
    * system values lowered to the hardware's, I/O as intrinsics with interpolation (ir3 reads a plain load_input
    * as flat) */
   /* [[point_coord]]: the frontend emits load_point_coord, which ir3 has no case for ("Unhandled intrinsic type:
    * load_point_coord", fixed_frag_lph_cpf, 313); the PNTC varying as relish's SPIR-V path makes it (compile_nir) */
   if (st == MESA_SHADER_FRAGMENT) {
      const nir_lower_sysvals_to_varyings_options sysvals = {.point_coord = true};
      bool pntc = false;
      NIR_PASS(pntc, nir, nir_lower_sysvals_to_varyings, &sysvals);
      if (pntc) {
         nir_foreach_shader_in_variable (var, nir)
            if (var->data.location == VARYING_SLOT_PNTC)
               var->data.driver_location = nir->num_inputs++;
      }
   }
   NIR_PASS(_, nir, nir_lower_system_values);
   const nir_lower_compute_system_values_options csv = {0};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, rg_air_type_size_vec4,
            nir_lower_io_use_interpolated_input_intrinsics);
   /* the frontend's allocas are scratch memory (312: pvtmem 512 in celosia and Core Animation's vertex shaders);
    * back into a local variable and then values, as the frontend's harness does for softpipe. ir3 still puts an
    * indirectly indexed array it cannot keep in registers in private memory itself. */
   bool scratch = false;
   NIR_PASS(scratch, nir, nir_lower_scratch_to_var);
   if (scratch) {
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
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
   static unsigned dump_n;
   bool dump = rg_air_dump_wanted(j->entry);
   unsigned dn = dump ? ++dump_n : 0;
   if (dump)
      rg_air_dump(nir, j->entry, dn, "lowered");
   unsigned stores_in = rg_air_store_outputs(nir);
   screen->finalize_nir(screen, nir, true);
   unsigned nir_out = rg_air_nir_instrs(nir);
   unsigned stores_out = rg_air_store_outputs(nir);
   if (dump)
      rg_air_dump(nir, j->entry, dn, "final");
   uint64_t t2 = os_time_get_nano();
   /* as ir3_gallium.c's shader state does it */
   ir3_nir_lower_io_to_bindless(nir);
   enum ir3_wavesize_option ws =
      fds->info->props.supports_double_threadsize ? IR3_SINGLE_OR_DOUBLE : IR3_SINGLE_ONLY;
   ralloc_steal(NULL, nir); /* the ir3 shader owns it from here (ir3_shader_destroy frees it) */
   struct ir3_shader *sh =
      ir3_shader_from_nir(fds->compiler, nir, &(struct ir3_shader_options){.api_wavesize = ws, .real_wavesize = ws});
   struct ir3_shader_key key = {.tessellation = IR3_TESS_NONE, .msaa = true};
   struct ir3_shader_variant *v = sh ? ir3_shader_create_variant(sh, &key, false) : NULL;
   uint64_t t3 = os_time_get_nano();
   if (v) {
      snprintf(out, sizeof(out),
               "air shadow %s %s: ok: %u instrs (%u nops), regs full %d half %d, waves %d, pvtmem %u, constlen %u; "
               "%u resources, %u varyings, constants %u of %u, NIR %u -> %u, output stores %u -> %u%s%s; translate %.1f "
               "ms, finalize %.1f ms, ir3 %.1f ms",
               tag, j->entry, v->info.instrs_count, v->info.nops_count, v->info.max_reg + 1, v->info.max_half_reg + 1,
               v->info.max_waves, v->pvtmem_size, v->constlen, info.num_resources, info.num_varyings, supplied, nfc,
               nir_in, nir_out, stores_in, stores_out, scratch ? ", scratch to registers" : "", dump ? ", NIR dumped" : "",
               (t1 - t0) / 1e6, (t2 - t1) / 1e6,
               (t3 - t2) / 1e6);
      ralloc_free(v);
   } else {
      snprintf(out, sizeof(out), "air shadow %s %s: refused: ir3: the compile failed (NIR %u -> %u, output stores %u -> %u, "
               "finalize %.1f ms%s; reason: the \"ir3 compile error\" line just before, or the mesa log)",
               tag, j->entry, nir_in, nir_out, stores_in, stores_out, (t2 - t1) / 1e6, dump ? ", NIR dumped" : "");
   }
   relish_note_c(out);
   if (sh)
      ir3_shader_destroy(sh);
   else
      ralloc_free(nir);
   ralloc_free(mem);
}

static void rg_air_build_run(struct rg_air_build *b);


static void *
rg_air_worker(void *arg)
{
   (void)arg;
   pthread_setname_np("relish-air-shadow");
   /* utility, not background: the drawn AIR builds waited behind every other thread at background (2-3 s each, one
    * 17 s, while backboardd was busy: 322), and a pipeline draws on metal2vulkan until its build lands */
   pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
   for (;;) {
      pthread_mutex_lock(&rg_air_lock);
      while (!rg_air_head)
         pthread_cond_wait(&rg_air_cond, &rg_air_lock);
      struct rg_air_job *j = rg_air_head;
      rg_air_head = j->next;
      if (!rg_air_head)
         rg_air_tail = NULL;
      pthread_mutex_unlock(&rg_air_lock);
      if (j->build) {
         rg_air_build_run(j->build);
         free(j);
         continue;
      }
      rg_air_run(j);
      free(j->bc);
      free(j->entry);
      free(j->consts);
      free(j);
   }
   return NULL;
}

/* the worker threads: one in a drawing process (its builds wait behind each other rather than compete with drawing),
 * nmb_air_warm's count in the precompile tool. Called with rg_air_lock held. */
static unsigned rg_air_nworkers = 1, rg_air_nstarted;

static void
rg_air_start_workers(void)
{
   while (rg_air_nstarted < rg_air_nworkers) {
      pthread_t t;
      if (pthread_create(&t, NULL, rg_air_worker, NULL) != 0)
         break;
      pthread_detach(t);
      rg_air_nstarted++;
      rg_air_started = true;
   }
}

void
rg_air_shadow(rg_device *dev, uint32_t stage, const uint8_t *bc, size_t size, const char *entry,
              const rg_air_const *consts, uint32_t nconsts)
{
   if (!relish_note_c)
      return;
   struct rg_air_job *j = calloc(1, sizeof(*j));
   if (!j)
      return;
   j->dev = dev;
   j->stage = stage;
   j->size = size;
   j->nconsts = nconsts;
   j->bc = malloc(size ? size : 1);
   j->entry = strdup(entry);
   j->consts = calloc(nconsts ? nconsts : 1, sizeof(*consts));
   if (!j->bc || !j->entry || !j->consts) {
      free(j->bc);
      free(j->entry);
      free(j->consts);
      free(j);
      return;
   }
   memcpy(j->bc, bc, size);
   if (nconsts)
      memcpy(j->consts, consts, nconsts * sizeof(*consts));
   pthread_mutex_lock(&rg_air_lock);
   if (rg_air_tail)
      rg_air_tail->next = j;
   else
      rg_air_head = j;
   rg_air_tail = j;
   rg_air_start_workers();
   pthread_cond_signal(&rg_air_cond);
   pthread_mutex_unlock(&rg_air_lock);
}

/* ---- AIR draw (315): render pipelines drawn with the AIR frontend's shaders instead of metal2vulkan's ----------------
 * Every process since 384 (before, those /var/local/relish-nmb-air-draw named). /var/local/relish-nmb-m2v-for names the
 * processes (one a line, "*" for all) that stay with metal2vulkan for everything, as a comparison. In the plan-based form
 * (what the native layout does not take) metal2vulkan still plans every draw's
 * bindings (BindingPlan: which Metal buffer, texture and sampler goes to which gallium slot); the AIR shaders are
 * translated per plan, their Metal [[buffer(n)]] / [[texture(n)]] / [[sampler(n)]] indices rewritten to the plan's
 * gallium slots (rg_air_slot, built by render.rs from the plan's bindings and sources), vertex attributes ranked as
 * relish's vertex elements are (by location), fragment inputs linked to the vertex outputs by name. Built on the
 * background worker; the draw uses metal2vulkan's shaders until the AIR ones are ready, then the AIR ones (also kept in
 * the linked-NIR cache as air1 entries, loaded at once from then on). Whatever the AIR path cannot take (a refusal,
 * a slot the plan has no counterpart for, a neutral texture, ...) stays on metal2vulkan, logged once.
 * /var/local/relish-nmb-air-skip: Metal function names (one a line) that always stay on metal2vulkan. */
bool
rg_air_draw_on(void)
{
   static int on = -1;
   if (on >= 0)
      return on;
   on = 1;
   FILE *f = fopen("/var/local/relish-nmb-m2v-for", "r");
   if (!f)
      return true;
   const char *me = getprogname();
   char line[96];
   while (fgets(line, sizeof(line), f)) {
      line[strcspn(line, " \t\r\n")] = 0;
      if (line[0] && (!strcmp(line, "*") || (me && !strcmp(line, me))))
         on = 0;
   }
   fclose(f);
   return on;
}

static bool
rg_air_skipped(const char *entry)
{
   FILE *f = fopen("/var/local/relish-nmb-air-skip", "r");
   if (!f)
      return false;
   char line[200];
   bool hit = false;
   while (!hit && fgets(line, sizeof(line), f)) {
      line[strcspn(line, "\r\n")] = 0;
      hit = line[0] && !strcmp(line, entry);
   }
   fclose(f);
   return hit;
}

struct rg_air_stage_copy {
   uint8_t *bc;
   size_t size;
   char *entry;
   rg_air_const *consts;
   uint32_t nconsts;
};

enum { RG_AIR_PENDING, RG_AIR_BUILT, RG_AIR_FAILED, RG_AIR_TAKEN };

/* what a native-layout build learned of its shaders (rg_air_native), kept beside the cached NIR as NAME.air */
struct rg_air_meta {
   uint32_t magic; /* RG_AIR_META_MAGIC */
   uint32_t cb[2], sb[2], tex[2], smp[2], img[2], inl[2], fbfetch;
   struct air_sampler_state inl_state[2][16];
   /* 384, for a pipeline made without metal2vulkan (render.rs OwnState): the Metal vertex attributes read (the vertex
    * elements, in this order), those read as floats, the color attachments written, RG_AIR_FACT_* */
   uint32_t attrs, attrs_float, colors, facts;
   uint8_t tex_from[2][32]; /* 393: the Metal texture in each slot */
};
#define RG_AIR_META_MAGIC 0x41495234u
/* set in nlocs: locs are the attributes the vertex descriptor has, and the shader's own live ones become the vertex
 * elements, by rising index (rg_air_meta.attrs); else locs are the elements, which the shader must read exactly */
#define RG_AIR_OWN_ATTRS 0x80000000u

struct rg_air_build {
   struct rg_air_build *next_entry; /* the table (rg_air_entries) */
   bool native;
   struct rg_air_meta meta;
   uint64_t key;
   int state;
   rg_device *dev;
   struct rg_air_stage_copy st[2];
   rg_air_slot *slots;
   uint32_t nslots;
   uint32_t *locs;
   uint32_t nlocs;
   nir_shader *out[2];
   char hex[BLAKE3_HEX_LEN];
   bool cache;
   /* where a build's time went, per stage (the built line): translation, the constants' pruning (and its rounds and
    * the instructions before and after it), everything after */
   double ms_translate[2], ms_prune[2], ms_rest[2];
   unsigned prune_rounds[2], nir_translated[2], nir_pruned[2];
};
static struct rg_air_build *rg_air_entries;
/* 384: a build finished (rg_air_prepare waits for another thread's of the same pipeline) */
static pthread_cond_t rg_air_done = PTHREAD_COND_INITIALIZER;

static int
rg_air_find(const rg_air_slot *s, uint32_t n, uint32_t stage, uint32_t kind, int uniform, int a, int b)
{
   for (uint32_t i = 0; i < n; i++) {
      if (s[i].stage != stage || s[i].kind != kind)
         continue;
      if (uniform >= 0 && (int)s[i].uniform != uniform)
         continue;
      if (a != INT32_MIN && s[i].a != a)
         continue;
      if (b != INT32_MIN && s[i].b != b)
         continue;
      return (int)s[i].index;
   }
   return -1;
}

static const rg_air_slot *
rg_air_find_slot(const rg_air_slot *s, uint32_t n, uint32_t stage, uint32_t kind, int uniform, int a)
{
   for (uint32_t i = 0; i < n; i++)
      if (s[i].stage == stage && s[i].kind == kind && (uniform < 0 || (int)s[i].uniform == uniform) && s[i].a == a)
         return &s[i];
   return NULL;
}

static bool
rg_air_inline_sampler(const struct air_shader_info *info, unsigned index)
{
   for (unsigned i = 0; i < info->num_resources; i++)
      if (info->resources[i].kind == AIR_RESOURCE_SAMPLER && info->resources[i].index == index)
         return info->resources[i].inline_sampler;
   return false;
}

/* the shader's Metal resource indices to the plan's gallium slots; false with *why on anything without one */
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

static bool
rg_air_remap(nir_shader *nir, uint32_t stage, const struct air_shader_info *info, const rg_air_slot *s, uint32_t n,
             char *why, size_t whylen, char *log, size_t loglen, struct rg_air_meta *meta)
{
   char item[64];
   const char *sn = stage ? "fs" : "vs";
   int max_cb = 0, max_sb = -1, max_img = -1;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   uint8_t sampler_to[128];
   if (meta && !rg_air_inline_slots(impl, info, sampler_to)) {
      snprintf(why, whylen, "more than 16 samplers, its own included");
      return false;
   }
   const unsigned too_many = meta ? rg_air_texture_slots(impl, info, meta->tex_from[stage]) : 0;
   if (too_many) {
      snprintf(why, whylen, "%u textures read (32 is the most)", too_many);
      return false;
   }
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
            int tx = (int)t->texture_index, sm = (int)t->sampler_index, g = -1;
            /* the frontend's null texture (a reserved slot no application binds): reads zero, as Metal's does */
            bool nulltex = false;
            for (unsigned i = 0; i < info->num_resources; i++)
               if (info->resources[i].kind == AIR_RESOURCE_TEXTURE && (int)info->resources[i].index == tx &&
                   info->resources[i].null_texture)
                  nulltex = true;
            if (nulltex) {
               snprintf(item, sizeof(item), "%s:t%d(null)=0", sn, tx);
               rg_air_maplog(log, loglen, item);
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&t->def, nir_imm_zero(&b, t->def.num_components, t->def.bit_size));
               continue;
            }
            for (int i = 0; meta && tx >= 32 && i < 32; i++)
               if (meta->tex_from[stage][i] == tx)
                  t->texture_index = tx = i;
            const int slot = meta && sm >= 0 && sm < 128 && nir_tex_instr_need_sampler(t) ? sampler_to[sm] : sm;
            if (meta && (tx >= 32 || slot >= 16)) {
               snprintf(why, whylen, "texture %d / sampler %d past the native layout's 32 / 16", tx, sm);
               return false;
            }
            if (nir_tex_instr_need_sampler(t)) {
               bool inl = rg_air_inline_sampler(info, sm);
               if (meta && inl) {
                  /* native: the constexpr sampler gets its own sampler state at its AIR index (rg_air_render makes it) */
                  for (unsigned i = 0; i < info->num_resources; i++)
                     if (info->resources[i].kind == AIR_RESOURCE_SAMPLER && (int)info->resources[i].index == sm &&
                         info->resources[i].inline_sampler)
                        meta->inl_state[stage][slot] = info->resources[i].sampler;
                  meta->inl[stage] |= 1u << slot;
                  t->sampler_index = slot;
                  meta->tex[stage] |= 1u << tx;
                  snprintf(item, sizeof(item), "%s:t%d+s%di", sn, tx, sm);
                  rg_air_maplog(log, loglen, item);
                  continue; /* texture t, sampler sm: the identity */
               }
               if (meta && !inl) {
                  meta->tex[stage] |= 1u << tx;
                  meta->smp[stage] |= 1u << sm;
                  continue;
               }
               g = rg_air_find(s, n, stage, RG_BIND_COMBINED, -1, tx, inl ? -2 : sm);
               if (g >= 0) {
                  snprintf(item, sizeof(item), "%s:t%d+s%d%s->c%d", sn, tx, sm, inl ? "i" : "", g);
                  rg_air_maplog(log, loglen, item);
                  t->texture_index = t->sampler_index = g;
               } else {
                  int gt = rg_air_find(s, n, stage, RG_BIND_TEXTURE, -1, tx, INT32_MIN);
                  int gs = inl ? -1 : rg_air_find(s, n, stage, RG_BIND_SAMPLER, -1, INT32_MIN, sm);
                  if (gt < 0 || gs < 0) {
                  /* 319: a resource the plan binds nothing for is one metal2vulkan's specialized shader never
                   * reaches (the frontend leaves some constant-gated branches, and its null texture, to the draw):
                   * it reads as zero, as Metal's null texture does */
                  snprintf(item, sizeof(item), "%s:t%d+s%d=0", sn, tx, sm);
                  rg_air_maplog(log, loglen, item);
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&t->def, nir_imm_zero(&b, t->def.num_components, t->def.bit_size));
                  continue;
                  }
                  snprintf(item, sizeof(item), "%s:t%d->t%d,s%d->s%d", sn, tx, gt, sm, gs);
                  rg_air_maplog(log, loglen, item);
                  t->texture_index = gt;
                  t->sampler_index = gs;
               }
            } else {
               if (meta) {
                  meta->tex[stage] |= 1u << tx;
                  continue;
               }
               g = rg_air_find(s, n, stage, RG_BIND_TEXTURE, -1, tx, INT32_MIN);
               if (g < 0)
                  g = rg_air_find(s, n, stage, RG_BIND_COMBINED, -1, tx, INT32_MIN);
               if (g < 0) {
                  snprintf(item, sizeof(item), "%s:t%d(nosmp)=0", sn, tx);
                  rg_air_maplog(log, loglen, item);
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&t->def, nir_imm_zero(&b, t->def.num_components, t->def.bit_size));
                  continue;
               }
               snprintf(item, sizeof(item), "%s:t%d(nosmp)->%d", sn, tx, g);
               rg_air_maplog(log, loglen, item);
               t->texture_index = g;
            }
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         int src = -1, kind = RG_BIND_BUFFER, uniform = -1;
         switch (in->intrinsic) {
         case nir_intrinsic_load_ubo:
         case nir_intrinsic_get_ubo_size:
            src = 0, uniform = 1;
            break;
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
         case nir_intrinsic_get_ssbo_size:
            src = 0, uniform = 0;
            break;
         case nir_intrinsic_store_ssbo:
            src = 1, uniform = 0;
            break;
         case nir_intrinsic_image_load:
         case nir_intrinsic_image_store:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_image_size:
         case nir_intrinsic_image_samples:
            src = 0, kind = RG_BIND_IMAGE;
            break;
         case nir_intrinsic_load_global:
         case nir_intrinsic_load_global_constant:
         case nir_intrinsic_store_global:
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap:
            snprintf(why, whylen, "a device address (%s)", nir_intrinsic_infos[in->intrinsic].name);
            return false;
         case nir_intrinsic_load_point_coord:
            snprintf(why, whylen, "[[point_coord]] (metal2vulkan's path handles the sprite coordinate)");
            return false;
         default:
            if (nir_intrinsic_infos[in->intrinsic].name &&
                (strstr(nir_intrinsic_infos[in->intrinsic].name, "image_deref") ||
                 strstr(nir_intrinsic_infos[in->intrinsic].name, "bindless"))) {
               snprintf(why, whylen, "%s", nir_intrinsic_infos[in->intrinsic].name);
               return false;
            }
            continue;
         }
         if (!nir_src_is_const(in->src[src])) {
            snprintf(why, whylen, "%s with a dynamic index", nir_intrinsic_infos[in->intrinsic].name);
            return false;
         }
         int metal = (int)nir_src_as_uint(in->src[src]);
         if (meta && (metal >= (kind == RG_BIND_IMAGE ? 8 : uniform == 1 ? 15 : 16))) {
            snprintf(why, whylen, "%s %d past the native layout", kind == RG_BIND_IMAGE ? "image" : "buffer", metal);
            return false;
         }
         const rg_air_slot *slot = rg_air_find_slot(s, n, stage, kind, uniform, metal);
         if (meta && slot) {
            if (kind == RG_BIND_IMAGE)
               meta->img[stage] |= 1u << metal;
            else if (uniform == 1)
               meta->cb[stage] |= 1u << metal;
            else
               meta->sb[stage] |= 1u << metal;
         }
         int g = slot ? (int)slot->index : -1;
         if (g < 0 && stage == 0) {
            /* 320: a vertex function's buffer without a slot is one metal2vulkan fetches another way (the
             * poster's vertex buffers, read by vertex id): zero would collapse the geometry, so it stays on
             * metal2vulkan */
            snprintf(why, whylen, "vertex buffer %d (%s): no slot in the plan", metal,
                     uniform == 1 ? "constant" : "device");
            return false;
         }
         if (g < 0) {
            /* 319: as a texture without a slot above: loads read zero, stores and atomics do nothing */
            snprintf(item, sizeof(item), "%s:%s%d=0", sn, kind == RG_BIND_IMAGE ? "img" : uniform == 1 ? "cb" : "sb",
                     metal);
            rg_air_maplog(log, loglen, item);
            b.cursor = nir_before_instr(instr);
            if (nir_intrinsic_infos[in->intrinsic].has_dest)
               nir_def_replace(&in->def, nir_imm_zero(&b, in->def.num_components, in->def.bit_size));
            else
               nir_instr_remove(instr);
            continue;
         }
         snprintf(item, sizeof(item), "%s:%s%d->%s%d", sn, kind == RG_BIND_IMAGE ? "img" : uniform == 1 ? "cb" : "sb",
                  metal, kind == RG_BIND_IMAGE ? "img" : uniform == 1 ? "cb" : "sb", g);
         rg_air_maplog(log, loglen, item);
         b.cursor = nir_before_instr(instr);
         nir_src_rewrite(&in->src[src], nir_imm_int(&b, g));
         /* 318: metal2vulkan binds a buffer at its aligned descriptor base and pushes the remainder of the Metal offset
          * (PushField::SlotBindOffset); its shaders add it to every access, and so must these: 317's blur read its
          * weights and offsets from the wrong place (the backdrop came out black) */
         int osrc = -1;
         switch (in->intrinsic) {
         case nir_intrinsic_load_ubo:
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
            osrc = 1;
            break;
         case nir_intrinsic_store_ssbo:
            osrc = 2;
            break;
         default:
            break;
         }
         if (slot->bias >= 0 && osrc >= 0) {
            nir_def *res = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, slot->bias), .align_mul = 4,
                                        .align_offset = 0, .range_base = 0, .range = ~0);
            nir_src_rewrite(&in->src[osrc], nir_iadd(&b, in->src[osrc].ssa, res));
            if (nir_intrinsic_has_align_mul(in)) {
               uint32_t al = MIN2(nir_combined_align(nir_intrinsic_align_mul(in), nir_intrinsic_align_offset(in)), 4);
               nir_intrinsic_set_align(in, al, nir_intrinsic_align_offset(in) % al);
            }
            if (nir_intrinsic_has_range_base(in)) {
               nir_intrinsic_set_range_base(in, 0);
               nir_intrinsic_set_range(in, ~0u);
            }
            snprintf(item, sizeof(item), "%s:%s%d+push%d", sn, uniform == 1 ? "cb" : "sb", metal, slot->bias);
            rg_air_maplog(log, loglen, item);
         }
         if (kind == RG_BIND_IMAGE)
            max_img = MAX2(max_img, g);
         else if (uniform == 1)
            max_cb = MAX2(max_cb, g);
         else
            max_sb = MAX2(max_sb, g);
      }
   }
   nir->info.num_ubos = max_cb + 1;
   nir->info.num_ssbos = max_sb + 1;
   nir->info.num_images = max_img + 1;
   (void)nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

/* the AIR shaders' narrow buffer loads as 32-bit ones (316): the frontend keeps Metal's half and short fields at their
 * width (`16x4 load_ubo` for a blur's weights), and gallium freedreno reads a 16-bit SSBO element through its R32
 * buffer descriptors at the wrong address (ssbo_loads_32 above, the metal2vulkan path's same fix); constant buffers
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
 * an unnormalized sampler state (its air_run harness does); relish's constexpr samplers are metal2vulkan's immutable
 * ones, normalized (metal2vulkan scales in the shader), so the coordinates are divided by the level-0 size here, before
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
 * its stores, the fragment stage loads 32 bits and narrows; metal2vulkan's shaders pass 32-bit varyings too. */
static bool
rg_air_widen_varyings(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   mesa_shader_stage st = b->shader->info.stage;
   if (st == MESA_SHADER_VERTEX && in->intrinsic == nir_intrinsic_store_output) {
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

static nir_shader *
rg_air_build_stage(struct rg_air_build *bd, unsigned si, void *mem, struct air_shader_info *info,
                   const struct air_shader_info *vs_info, char *why, size_t whylen, char *log, size_t loglen)
{
   struct rg_air_stage_copy *sc = &bd->st[si];
   struct pipe_screen *screen = bd->dev->screen;
   mesa_shader_stage st = si == 0 ? MESA_SHADER_VERTEX : MESA_SHADER_FRAGMENT;
   const uint8_t *bc = sc->bc;
   size_t size = sc->size;
   if (rg_air_skipped(sc->entry)) {
      snprintf(why, whylen, "%s is in /var/local/relish-nmb-air-skip", sc->entry);
      return NULL;
   }
   if (size >= 20 && bc[0] == 0xde && bc[1] == 0xc0 && bc[2] == 0x17 && bc[3] == 0x0b) {
      uint32_t off, len;
      memcpy(&off, bc + 8, 4);
      memcpy(&len, bc + 12, 4);
      if ((uint64_t)off + len > size) {
         snprintf(why, whylen, "%s: bitcode wrapper points past the module", sc->entry);
         return NULL;
      }
      bc += off;
      size = len;
   }
   /* 388: the supplied constants are the list (constants_as_supplied) */
   struct air_constant_value *fc = rzalloc_array(mem, struct air_constant_value, MAX2(sc->nconsts, 1));
   unsigned nfc = 0;
   for (uint32_t k = 0; k < sc->nconsts; k++) {
      if (sc->consts[k].index & RG_AIR_CONST_HI)
         continue;
      fc[nfc].index = sc->consts[k].index;
      for (uint32_t h = 0; h < sc->nconsts; h++)
         rg_air_const_take(&fc[nfc], &sc->consts[h]);
      nfc++;
   }
   const struct air_to_nir_options options = {.constants = fc, .num_constants = nfc, .constants_as_supplied = true};
   const char *err = NULL;
   uint64_t tt0 = os_time_get_nano();
   nir_shader *nir = air_to_nir(mem, bc, size, sc->entry, &options, screen->nir_options[st], info, &err);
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
   /* [[point_coord]] as relish's SPIR-V path has it (rg_shaders_create_linked): the TEX7 varying, which the vertex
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
      (void)nir_progress(true, vimpl, nir_metadata_control_flow);
   }
   char r[300];
   if (!rg_air_remap(nir, si, info, bd->slots, bd->nslots, r, sizeof(r), log, loglen, bd->native ? &bd->meta : NULL)) {
      snprintf(why, whylen, "%s: %s", sc->entry, r);
      return NULL;
   }
   if (st == MESA_SHADER_VERTEX) {
      /* relish's vertex elements are metal2vulkan's fixed-function attributes in location order (its parameter order;
       * render.rs matches each to its Metal attribute by buffer and offset), element
       * i feeding the i-th input (fd6 VFD_DEST_CNTL): each live attribute's place in that list is its driver_location */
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
      const bool own = bd->nlocs & RG_AIR_OWN_ATTRS;
      const uint32_t nlocs = bd->nlocs & ~RG_AIR_OWN_ATTRS;
      if (own && !many) {
         uint32_t live = 0, as_float = 0;
         for (unsigned i = 0; i < count; i++) {
            uint32_t l = in[i]->data.location - VERT_ATTRIB_GENERIC0;
            bool has = false;
            for (uint32_t k = 0; k < nlocs; k++)
               has |= bd->locs[k] == l;
            if (l > 31 || !has) {
               snprintf(why, whylen, "%s: reads attribute %u, which the vertex descriptor does not have", sc->entry, l);
               return NULL;
            }
            live |= 1u << l;
            if (glsl_type_is_float_16_32_64(glsl_without_array(in[i]->type)))
               as_float |= 1u << l;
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
      if (many || (!own && count != nlocs)) {
         snprintf(why, whylen, "%s: reads %u vertex attributes, metal2vulkan's plan fetches %u", sc->entry, count,
                  nlocs);
         return NULL;
      }
      /* bd->locs: the Metal attribute index of each vertex element, in element order (render.rs) */
      for (unsigned i = 0; i < count && !own; i++) {
         uint32_t l = in[i]->data.location - VERT_ATTRIB_GENERIC0;
         int rank = -1;
         for (uint32_t k = 0; k < nlocs; k++)
            if (bd->locs[k] == l)
               rank = (int)k;
         if (rank < 0) {
            snprintf(why, whylen, "%s: reads attribute %u, which metal2vulkan's plan does not fetch", sc->entry, l);
            return NULL;
         }
         in[i]->data.driver_location = rank;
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
      /* raster order for framebuffer fetch, as lower_input_attachments does for metal2vulkan's */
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
   d.max_lod = a->mip_filter == AIR_SAMPLER_MIP_NONE ? 0.0f : _mesa_half_to_float(a->lod_max);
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
         if (bd->native)
            rg_air_meta_store(rg_nir_cache_dir(), bd->hex, &bd->meta);
      }
      snprintf(line, sizeof(line), "air draw %s / %s: built in %.0f ms (NIR %u + %u, %u attributes; vs translate %.0f, "
               "prune %.0f in %u rounds %u -> %u, rest %.0f; fs translate %.0f, prune %.0f in %u rounds %u -> %u, rest "
               "%.0f); drawn with it from now on; slots %s", bd->st[0].entry, bd->st[1].entry, (t1 - t0) / 1e6,
               rg_air_nir_instrs(v), rg_air_nir_instrs(f),
               bd->nlocs & RG_AIR_OWN_ATTRS ? (unsigned)util_bitcount(bd->meta.attrs) : bd->nlocs, bd->ms_translate[0], bd->ms_prune[0],
               bd->prune_rounds[0], bd->nir_translated[0], bd->nir_pruned[0], bd->ms_rest[0], bd->ms_translate[1],
               bd->ms_prune[1], bd->prune_rounds[1], bd->nir_translated[1], bd->nir_pruned[1], bd->ms_rest[1], maps);
   } else {
      ralloc_free(v);
      ralloc_free(f);
      v = f = NULL;
      snprintf(line, sizeof(line), "air draw %s / %s: stays on metal2vulkan: %s", bd->st[0].entry, bd->st[1].entry,
               why);
   }
   relish_note_c(line);
   ralloc_free(mem);
   pthread_mutex_lock(&rg_air_lock);
   bd->out[0] = v;
   bd->out[1] = f;
   bd->state = v ? RG_AIR_BUILT : RG_AIR_FAILED;
   for (int i = 0; i < 2; i++) {
      free(bd->st[i].bc);
      free(bd->st[i].consts);
      bd->st[i].bc = NULL;
      bd->st[i].consts = NULL;
   }
   free(bd->slots);
   free(bd->locs);
   bd->slots = NULL;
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
   if (!c->bc || !c->entry || !c->consts)
      return false;
   memcpy(c->bc, in->bc, in->size);
   if (in->nconsts)
      memcpy(c->consts, in->consts, in->nconsts * sizeof(rg_air_const));
   return true;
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

/* a pipeline's AIR cache name: this build's linked-NIR id, render.rs's key, both stages' bitcode, the f32 test */
static void
rg_air_hex(uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs, bool native, bool own,
           char hex[BLAKE3_HEX_LEN])
{
   /* 384: with its own attributes a build depends on the functions and their constants alone, so not on the caller's key:
    * relish-air-warm makes these from every recipe the phone has, older ones too */
   if (own)
      key = 0;
   blake3_hasher h;
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, own ? "air9o" : native ? "air8n" : "air8p", 5);
   _mesa_blake3_update(&h, RELISH_NIR_CACHE_ID, strlen(RELISH_NIR_CACHE_ID));
   _mesa_blake3_update(&h, &key, sizeof(key));
   for (int i = 0; i < 2; i++) {
      const rg_air_stage_in *in = i ? fs : vs;
      _mesa_blake3_update(&h, &in->size, sizeof(in->size));
      _mesa_blake3_update(&h, in->bc, in->size);
      if (own) {
         const char *en = in->entry ? in->entry : "";
         _mesa_blake3_update(&h, en, strlen(en) + 1);
         _mesa_blake3_update(&h, &in->nconsts, sizeof(in->nconsts));
         for (uint32_t c = 0; c < in->nconsts; c++) {
            _mesa_blake3_update(&h, &in->consts[c].index, sizeof(in->consts[c].index));
            _mesa_blake3_update(&h, &in->consts[c].bits, sizeof(in->consts[c].bits));
         }
      }
      uint8_t wide = rg_air_f32_wanted(in->entry);
      _mesa_blake3_update(&h, &wide, 1);
   }
   unsigned char k[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&h, k);
   _mesa_blake3_format(hex, k);
}

/* PRECOMPILE (327). Every AIR pipeline a process asks for leaves a recipe: what rg_air_render was given (render.rs's
 * key, native or planned, the plan's slots, the vertex attributes, both stages' entry, constants and bitcode), in
 * /var/local/relish-shader-cache/air-recipes/NAME.rcp, its bitcode in bc/HASH.bc (shared by every recipe of that
 * function). Named without the build's id, so recipes outlive builds: relish-air-warm (nmb_air_warm), run after an
 * install, builds every recipe into the linked-NIR cache before the processes come back, and the first launch of a
 * new build draws from the cache instead of building (and drawing through metal2vulkan) for its first minutes.
 * The bitcode is Apple's: it stays on the phone, in /var/local, and never goes into a repository.
 * /var/local/relish-nmb-air-no-recipes: none written. */
#define RG_AIR_RECIPES "/var/local/relish-shader-cache/air-recipes"
#define RG_AIR_RECIPE_MAGIC 0x31524752u /* "RGR1" */
#define RG_AIR_KRECIPE_MAGIC 0x31524352u /* "RCR1", a kernel's (.crcp) */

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

static void
rg_air_recipe_store(uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs, const rg_air_slot *slots,
                    uint32_t nslots, const uint32_t *locs, uint32_t nlocs, bool native)
{
   if (rg_warming || !rg_recipes_on() || !vs || !fs)
      return;
   if (native)
      nslots = 0; /* the native layout's slots are rg_air_render's own */
   struct blob b;
   blob_init(&b);
   uint32_t magic = RG_AIR_RECIPE_MAGIC, nat = native;
   const uint32_t listed = nlocs & ~RG_AIR_OWN_ATTRS;
   blob_write_uint32(&b, magic);
   blob_write_uint64(&b, key);
   blob_write_uint32(&b, nat);
   blob_write_uint32(&b, nslots);
   blob_write_bytes(&b, slots, nslots * sizeof(*slots));
   blob_write_uint32(&b, nlocs);
   blob_write_bytes(&b, locs, listed * sizeof(*locs));
   for (int i = 0; i < 2; i++) {
      const rg_air_stage_in *in = i ? fs : vs;
      unsigned char bk[BLAKE3_KEY_LEN];
      char bhex[BLAKE3_HEX_LEN], path[700];
      _mesa_blake3_compute(in->bc, in->size, bk);
      _mesa_blake3_format(bhex, bk);
      snprintf(path, sizeof(path), RG_AIR_RECIPES "/bc/%s.bc", bhex);
      if (access(path, F_OK) != 0)
         rg_air_write_file(path, in->bc, in->size, NULL, 0);
      const char *entry = in->entry ? in->entry : "";
      blob_write_string(&b, entry);
      blob_write_uint32(&b, in->nconsts);
      blob_write_bytes(&b, in->consts, in->nconsts * sizeof(*in->consts));
      blob_write_bytes(&b, bk, sizeof(bk));
      blob_write_uint64(&b, in->size);
   }
   if (!b.out_of_memory) {
      unsigned char rk[BLAKE3_KEY_LEN];
      char rhex[BLAKE3_HEX_LEN], path[700];
      _mesa_blake3_compute(b.data, b.size, rk);
      _mesa_blake3_format(rhex, rk);
      snprintf(path, sizeof(path), RG_AIR_RECIPES "/%s.rcp", rhex);
      if (access(path, F_OK) != 0)
         rg_air_write_file(path, b.data, b.size, NULL, 0);
   }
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

int
rg_air_render(rg_device *dev, uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs,
              const rg_air_slot *slots, uint32_t nslots, const uint32_t *locs, uint32_t nlocs, rg_shader **vs_out,
              rg_shader **fs_out, rg_air_native *native);

/* relish-air-warm's work after the AIR builds: each task one recipe, taken by the next free thread */
struct rg_warm_pool {
   rg_device *dev;
   char (*names)[300]; /* "a:HEX" an AIR pipeline's cached NIR (its ir3 variants), "l:FILE" a linked recipe */
   unsigned n, next, linked_ok, linked_bad, air_ir3;
   pthread_mutex_t lock;
};

static bool
rg_warm_linked(rg_device *dev, const char *path)
{
   size_t rsize = 0;
   uint8_t *r = rg_air_read_all(path, &rsize);
   if (!r)
      return false;
   struct blob_reader br;
   blob_reader_init(&br, r, rsize);
   bool ok = blob_read_uint32(&br) == RG_LINKED_RECIPE_MAGIC;
   uint32_t *words[2] = {NULL, NULL};
   uint32_t nwords[2] = {0, 0};
   const char *entry[2] = {NULL, NULL};
   for (int i = 0; i < 2 && ok; i++) {
      const uint8_t *bk = blob_read_bytes(&br, BLAKE3_KEY_LEN);
      nwords[i] = blob_read_uint32(&br);
      entry[i] = blob_read_string(&br);
      if (br.overrun || !bk || !entry[i]) {
         ok = false;
         break;
      }
      char bhex[BLAKE3_HEX_LEN], bpath[700];
      _mesa_blake3_format(bhex, bk);
      snprintf(bpath, sizeof(bpath), RG_AIR_RECIPES "/bc/%s.spv", bhex);
      size_t got = 0;
      words[i] = (uint32_t *)rg_air_read_all(bpath, &got);
      ok = words[i] && got == (size_t)nwords[i] * 4;
   }
   uint32_t nspec = ok ? blob_read_uint32(&br) : 0;
   rg_spec *spec = ok ? calloc(nspec ? nspec : 1, sizeof(*spec)) : NULL;
   for (uint32_t i = 0; ok && spec && i < nspec && !br.overrun; i++) {
      spec[i].id = blob_read_uint32(&br);
      spec[i].size = blob_read_uint32(&br);
      spec[i].value = blob_read_uint64(&br);
   }
   uint32_t nb = ok ? blob_read_uint32(&br) : 0;
   rg_binding *bind = ok ? calloc(nb ? nb : 1, sizeof(*bind)) : NULL;
   for (uint32_t i = 0; ok && bind && i < nb && !br.overrun; i++) {
      bind[i].set = blob_read_uint32(&br);
      bind[i].binding = blob_read_uint32(&br);
      bind[i].index = blob_read_uint32(&br);
      bind[i].uniform = blob_read_uint32(&br) != 0;
      bind[i].kind = blob_read_uint32(&br);
   }
   ok = ok && spec && bind && !br.overrun && nspec < 4096 && nb < 4096;
   if (ok) {
      rg_shader *vs = NULL, *fs = NULL;
      ok = rg_shaders_create_linked(dev, words[0], nwords[0], entry[0], words[1], nwords[1], entry[1], spec, nspec,
                                    bind, nb, &vs, &fs);
   }
   free(spec);
   free(bind);
   free(words[0]);
   free(words[1]);
   free(r);
   return ok;
}

/* 391: a kernel's recipe (rg_air_kernel_recipe): its NIR, and its code when that does not wait for a threadgroup size */
static void
rg_warm_kernel(rg_device *dev, const char *path)
{
   size_t rsize = 0, got = 0;
   uint8_t *r = rg_air_read_all(path, &rsize), *bc = NULL;
   if (!r)
      return;
   struct blob_reader br;
   blob_reader_init(&br, r, rsize);
   bool ok = blob_read_uint32(&br) == RG_AIR_KRECIPE_MAGIC;
   rg_air_stage_in in = {.entry = blob_read_string(&br), .nconsts = blob_read_uint32(&br)};
   in.consts = in.nconsts < 4096 ? blob_read_bytes(&br, in.nconsts * sizeof(rg_air_const)) : NULL;
   const uint8_t *bk = blob_read_bytes(&br, BLAKE3_KEY_LEN);
   const uint64_t size = blob_read_uint64(&br);
   ok = ok && !br.overrun && in.entry && bk && (in.consts || !in.nconsts);
   if (ok) {
      char bhex[BLAKE3_HEX_LEN], bpath[700], why[300] = "";
      _mesa_blake3_format(bhex, bk);
      snprintf(bpath, sizeof(bpath), RG_AIR_RECIPES "/bc/%s.bc", bhex);
      bc = rg_air_read_all(bpath, &got);
      if (bc && got == size) {
         in.bc = bc;
         in.size = got;
         rg_air_kernel *k = rg_air_kernel_create(dev, &in, why, sizeof(why));
         if (k && !rg_air_kernel_is_sized(k)) {
            const uint32_t one[3] = {1, 1, 1};
            rg_compute_destroy(dev, rg_air_kernel_state(dev, k, one, 0, 0, NULL));
         }
         rg_air_kernel_destroy(k);
      }
   }
   free(bc);
   free(r);
}

static void *
rg_warm_thread(void *arg)
{
   struct rg_warm_pool *p = arg;
   rg_warming = true;
   pthread_setname_np("relish-air-warm");
   for (;;) {
      pthread_mutex_lock(&p->lock);
      unsigned k = p->next < p->n ? p->next++ : UINT32_MAX;
      pthread_mutex_unlock(&p->lock);
      if (k == UINT32_MAX)
         break;
      const char *t = p->names[k];
      if (t[0] == 'a') {
         nir_shader *cv = NULL, *cf = NULL;
         const char *cdir = rg_nir_cache_dir();
         if (cdir && rg_nir_cache_load(p->dev, cdir, t + 2, &cv, &cf)) {
            rg_warm_ir3(p->dev, cv);
            rg_warm_ir3(p->dev, cf);
            pthread_mutex_lock(&p->lock);
            p->air_ir3++;
            pthread_mutex_unlock(&p->lock);
         }
      } else if (t[0] == 'k') {
         rg_warm_kernel(p->dev, t + 2);
      } else {
         bool ok = rg_warm_linked(p->dev, t + 2);
         pthread_mutex_lock(&p->lock);
         if (ok)
            p->linked_ok++;
         else
            p->linked_bad++;
         pthread_mutex_unlock(&p->lock);
      }
      if (k % 25 == 0) {
         printf("relish-air-warm: shaders and ir3 variants %u of %u\n", k, p->n);
         fflush(stdout);
      }
   }
   return NULL;
}

/* relish-air-warm (tools/m5/relish_air_warm.c) calls this, after an install and before a respring: every recipe the
 * processes left (AIR pipelines and metal2vulkan's linked ones, every process's) is built into this build's linked-NIR
 * cache, and each shader's initial ir3 variants into ir3's disk cache, `threads` at a time; returns when all are done.
 * Progress to stdout, a summary to the relish log. 0: done (failures say why in the log); 2: no GPU device. */
int nmb_air_warm(int threads);
int
nmb_air_warm(int threads)
{
   uint64_t t0 = os_time_get_nano();
   rg_warming = true;
   unsigned nthreads = threads < 1 ? 1 : threads > 8 ? 8 : (unsigned)threads;
   pthread_mutex_lock(&rg_air_lock);
   rg_air_nworkers = nthreads;
   pthread_mutex_unlock(&rg_air_lock);
   rg_device *dev = rg_device_create();
   if (!dev) {
      fprintf(stderr, "relish-air-warm: no GPU device\n");
      return 2;
   }
   const char *cdir = rg_nir_cache_dir();
   if (!cdir) {
      fprintf(stderr, "relish-air-warm: the linked-NIR cache folder is not writable\n");
      return 2;
   }
   DIR *d = opendir(RG_AIR_RECIPES);
   if (!d) {
      printf("relish-air-warm: no recipes yet (%s): nothing to build\n", RG_AIR_RECIPES);
      return 0;
   }
   struct rg_warm_pool pool = {.dev = dev, .lock = PTHREAD_MUTEX_INITIALIZER};
   unsigned cap = 256;
   pool.names = calloc(cap, sizeof(*pool.names));
   unsigned recipes = 0, cached = 0, queued = 0, bad = 0, linked = 0;
   struct dirent *de;
   while ((de = readdir(d))) {
      size_t nl = strlen(de->d_name);
      bool is_linked = nl > 5 && !strcmp(de->d_name + nl - 5, ".lrcp");
      bool is_air = nl > 4 && !strcmp(de->d_name + nl - 4, ".rcp");
      bool is_kernel = nl > 5 && !strcmp(de->d_name + nl - 5, ".crcp");
      if (!is_linked && !is_air && !is_kernel)
         continue;
      if (pool.n == cap) {
         cap *= 2;
         pool.names = realloc(pool.names, cap * sizeof(*pool.names));
      }
      if (!pool.names)
         return 2;
      char path[700];
      snprintf(path, sizeof(path), RG_AIR_RECIPES "/%s", de->d_name);
      if (is_kernel) {
         snprintf(pool.names[pool.n++], sizeof(pool.names[0]), "k:%s", path);
         continue;
      }
      if (is_linked) {
         snprintf(pool.names[pool.n++], sizeof(pool.names[0]), "l:%s", path);
         linked++;
         continue;
      }
      recipes++;
      size_t rsize = 0;
      uint8_t *r = rg_air_read_all(path, &rsize);
      if (!r) {
         bad++;
         continue;
      }
      struct blob_reader br;
      blob_reader_init(&br, r, rsize);
      bool ok = blob_read_uint32(&br) == RG_AIR_RECIPE_MAGIC;
      uint64_t key = blob_read_uint64(&br);
      bool native = blob_read_uint32(&br) != 0;
      uint32_t nslots = blob_read_uint32(&br);
      const rg_air_slot *slots = nslots < 4096 ? blob_read_bytes(&br, nslots * sizeof(rg_air_slot)) : NULL;
      uint32_t nlocs = blob_read_uint32(&br);
      const uint32_t listed = nlocs & ~RG_AIR_OWN_ATTRS;
      const uint32_t *locs = listed < 64 ? blob_read_bytes(&br, listed * sizeof(uint32_t)) : NULL;
      ok = ok && (slots || !nslots) && (locs || !listed);
      rg_air_stage_in in[2];
      memset(in, 0, sizeof(in));
      uint8_t *bcs[2] = {NULL, NULL};
      for (int i = 0; i < 2 && ok; i++) {
         in[i].entry = blob_read_string(&br);
         in[i].nconsts = blob_read_uint32(&br);
         in[i].consts = in[i].nconsts < 4096 ? blob_read_bytes(&br, in[i].nconsts * sizeof(rg_air_const)) : NULL;
         const uint8_t *bk = blob_read_bytes(&br, BLAKE3_KEY_LEN);
         uint64_t size = blob_read_uint64(&br);
         ok = !br.overrun && in[i].entry && (in[i].consts || !in[i].nconsts) && bk;
         if (!ok)
            break;
         char bhex[BLAKE3_HEX_LEN], bpath[700];
         _mesa_blake3_format(bhex, bk);
         snprintf(bpath, sizeof(bpath), RG_AIR_RECIPES "/bc/%s.bc", bhex);
         size_t got = 0;
         bcs[i] = rg_air_read_all(bpath, &got);
         ok = bcs[i] && got == size;
         in[i].bc = bcs[i];
         in[i].size = got;
      }
      if (ok && !br.overrun) {
         char hex[BLAKE3_HEX_LEN], np[700], ap[700];
         /* every native recipe as pipelines are made since 384 (rg_air_prepare), those from before too */
         uint32_t any[31];
         if (native) {
            for (uint32_t i = 0; i < ARRAY_SIZE(any); i++)
               any[i] = i;
            locs = any;
            nlocs = ARRAY_SIZE(any) | RG_AIR_OWN_ATTRS;
         }
         rg_air_hex(key, &in[0], &in[1], native, native, hex);
         if (native)
            sscanf(hex, "%16" SCNx64, &key); /* two recipes of the same functions are one build */
         snprintf(np, sizeof(np), "%s/%s.nir", cdir, hex);
         snprintf(ap, sizeof(ap), "%s/%s.air", cdir, hex);
         if (access(np, F_OK) == 0 && (!native || access(ap, F_OK) == 0)) {
            cached++;
         } else {
            rg_shader *vso = NULL, *fso = NULL;
            rg_air_native nat;
            memset(&nat, 0, sizeof(nat));
            if (rg_air_render(dev, key, &in[0], &in[1], native ? NULL : slots, nslots, locs, nlocs, &vso, &fso,
                              native ? &nat : NULL) == 0)
               queued++;
            else
               cached++;
         }
         /* its ir3 variants once the NIR is there (built now, or cached already) */
         snprintf(pool.names[pool.n++], sizeof(pool.names[0]), "a:%s", hex);
      } else {
         bad++;
      }
      free(bcs[0]);
      free(bcs[1]);
      free(r);
   }
   closedir(d);
   printf("relish-air-warm: %u AIR recipes (%u cached already, %u to build on %u threads, %u unreadable), %u "
          "metal2vulkan recipes\n",
          recipes, cached, queued, nthreads, bad, linked);
   fflush(stdout);
   unsigned built = 0, failed = 0;
   for (unsigned tick = 0;; tick++) {
      unsigned pending = 0;
      built = failed = 0;
      pthread_mutex_lock(&rg_air_lock);
      for (struct rg_air_build *e = rg_air_entries; e; e = e->next_entry) {
         if (e->state == RG_AIR_PENDING)
            pending++;
         else if (e->state == RG_AIR_BUILT)
            built++;
         else if (e->state == RG_AIR_FAILED)
            failed++;
      }
      pthread_mutex_unlock(&rg_air_lock);
      if (!pending)
         break;
      if (tick % 10 == 0) {
         printf("relish-air-warm: AIR %u built, %u failed, %u to go (%.0f s)\n", built, failed, pending,
                (os_time_get_nano() - t0) / 1e9);
         fflush(stdout);
      }
      usleep(500 * 1000);
   }
   uint64_t t1 = os_time_get_nano();
   printf("relish-air-warm: AIR builds done (%u built, %u failed) in %.1f s; now metal2vulkan's shaders and every "
          "shader's ir3 variants\n", built, failed, (t1 - t0) / 1e9);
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
   char line[400];
   snprintf(line, sizeof(line),
            "relish-air-warm: AIR %u recipes (%u cached already, %u built, %u failed, %u unreadable), ir3 for %u; "
            "metal2vulkan %u recipes (%u ready, %u failed); %.1f s on %u threads",
            recipes, cached, built, failed, bad, pool.air_ir3, linked, pool.linked_ok, pool.linked_bad,
            (os_time_get_nano() - t0) / 1e9, nthreads);
   printf("%s\n", line);
   relish_note_c(line);
   free(pool.names);
   return 0;
}

#define RG_AIR_NATIVE_SLOTS (2 * (15 + 16 + 16 + 16 + 8))
/* the native layout's slots: every Metal index at its fixed gallium slot (rg_air_native) */
static uint32_t
rg_air_native_slots(rg_air_slot universal[RG_AIR_NATIVE_SLOTS])
{
   uint32_t k = 0;
   {
      for (uint32_t st = 0; st < 2; st++) {
         for (int nn = 0; nn < 15; nn++)
            universal[k++] = (rg_air_slot){st, RG_BIND_BUFFER, 1, 1 + nn, nn, -1, (int32_t)(st * 128 + 4 * nn)};
         for (int nn = 0; nn < 16; nn++)
            universal[k++] = (rg_air_slot){st, RG_BIND_BUFFER, 0, nn, nn, -1, (int32_t)(st * 128 + 4 * nn)};
         for (int nn = 0; nn < 16; nn++)
            universal[k++] = (rg_air_slot){st, RG_BIND_TEXTURE, 0, nn, nn, -1, -1};
         for (int nn = 0; nn < 16; nn++)
            universal[k++] = (rg_air_slot){st, RG_BIND_SAMPLER, 0, nn, -1, nn, -1};
         for (int nn = 0; nn < 8; nn++)
            universal[k++] = (rg_air_slot){st, RG_BIND_IMAGE, 0, nn, nn, -1, -1};
      }
   }
   return k;
}

/* 384: a render pipeline's shaders in the native layout made ready on the calling thread, without the driver lock: built,
 * or read from the linked-NIR cache, so the pipeline's creation under the lock only wraps them (rg_air_render with the
 * same key answers 1). 1: ready; -1: the AIR frontend refuses it (the reason is in the log once, as for every build).
 * Several threads may call it, also for one pipeline: the second waits for the first. */
int
rg_air_prepare(rg_device *dev, uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs, const uint32_t *locs,
               uint32_t nlocs)
{
   if (!relish_note_c || !vs || !fs)
      return -1;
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
      return -1;
   }
   e->key = key;
   e->dev = dev;
   e->native = true;
   e->cache = dir != NULL;
   e->state = RG_AIR_PENDING;
   e->next_entry = rg_air_entries;
   rg_air_entries = e;
   pthread_mutex_unlock(&rg_air_lock);

   rg_air_hex(key, vs, fs, true, true, e->hex);
   rg_air_recipe_store(key, vs, fs, NULL, 0, locs, nlocs, true);
   nir_shader *cv = NULL, *cf = NULL;
   if (dir && rg_air_meta_load(dir, e->hex, &e->meta) && rg_nir_cache_load(dev, dir, e->hex, &cv, &cf)) {
      pthread_mutex_lock(&rg_air_lock);
      e->out[0] = cv;
      e->out[1] = cf;
      e->state = RG_AIR_BUILT;
      pthread_cond_broadcast(&rg_air_done);
      pthread_mutex_unlock(&rg_air_lock);
      return 1;
   }
   memset(&e->meta, 0, sizeof(e->meta));
   const uint32_t listed = nlocs & ~RG_AIR_OWN_ATTRS;
   e->slots = malloc(RG_AIR_NATIVE_SLOTS * sizeof(*e->slots));
   e->locs = malloc((listed ? listed : 1) * sizeof(*locs));
   if (!e->slots || !e->locs || !rg_air_copy_stage(&e->st[0], vs) || !rg_air_copy_stage(&e->st[1], fs)) {
      pthread_mutex_lock(&rg_air_lock);
      e->state = RG_AIR_FAILED;
      pthread_cond_broadcast(&rg_air_done);
      pthread_mutex_unlock(&rg_air_lock);
      return -1;
   }
   e->nslots = rg_air_native_slots(e->slots);
   if (listed)
      memcpy(e->locs, locs, listed * sizeof(*locs));
   e->nlocs = nlocs;
   rg_air_build_run(e);
   pthread_mutex_lock(&rg_air_lock);
   const int state = e->state;
   pthread_mutex_unlock(&rg_air_lock);
   return state == RG_AIR_FAILED ? -1 : 1;
}

int
rg_air_render(rg_device *dev, uint64_t key, const rg_air_stage_in *vs, const rg_air_stage_in *fs,
              const rg_air_slot *slots, uint32_t nslots, const uint32_t *locs, uint32_t nlocs, rg_shader **vs_out,
              rg_shader **fs_out, rg_air_native *native)
{
   *vs_out = *fs_out = NULL;
   if (!relish_note_c)
      return -1;
   rg_air_slot universal[RG_AIR_NATIVE_SLOTS];
   if (native) {
      nslots = rg_air_native_slots(universal);
      slots = universal;
   }
   pthread_mutex_lock(&rg_air_lock);
   struct rg_air_build *e = rg_air_entries;
   while (e && e->key != key)
      e = e->next_entry;
   if (e) {
      int state = e->state;
      nir_shader *v = e->out[0], *f = e->out[1];
      if (state == RG_AIR_BUILT) {
         e->out[0] = e->out[1] = NULL;
         e->state = RG_AIR_TAKEN;
      }
      pthread_mutex_unlock(&rg_air_lock);
      if (state == RG_AIR_PENDING)
         return 0;
      if (state == RG_AIR_FAILED)
         return -1;
      if (state == RG_AIR_BUILT) {
         if (!rg_air_wrap_pair(dev, v, f, vs_out, fs_out))
            return -1;
         if (native)
            rg_air_native_fill(dev, &e->meta, native);
         return 1;
      }
      /* taken before (another pipeline object with the same functions and plan): from the cache */
      const char *dir = rg_nir_cache_dir();
      nir_shader *cv = NULL, *cf = NULL;
      struct rg_air_meta m;
      if (native && e->meta.magic == RG_AIR_META_MAGIC)
         m = e->meta;
      else if (native && !(dir && rg_air_meta_load(dir, e->hex, &m)))
         return -1;
      if (dir && e->cache && rg_nir_cache_load(dev, dir, e->hex, &cv, &cf)) {
         if (!rg_air_wrap_pair(dev, cv, cf, vs_out, fs_out))
            return -1;
         if (native)
            rg_air_native_fill(dev, &m, native);
         return 1;
      }
      return -1;
   }
   pthread_mutex_unlock(&rg_air_lock);
   if (!vs || !fs)
      return -1;
   e = calloc(1, sizeof(*e));
   if (!e)
      return -1;
   e->key = key;
   e->dev = dev;
   e->native = native != NULL;
   rg_air_hex(key, vs, fs, native != NULL, native && (nlocs & RG_AIR_OWN_ATTRS), e->hex);
   rg_air_recipe_store(key, vs, fs, slots, nslots, locs, nlocs, native != NULL);
   const char *dir = rg_nir_cache_dir();
   e->cache = dir != NULL;
   int ret = 0;
   nir_shader *cv = NULL, *cf = NULL;
   struct rg_air_meta m0;
   bool meta_ok = !native || (dir && rg_air_meta_load(dir, e->hex, &m0));
   if (dir && meta_ok && rg_nir_cache_load(dev, dir, e->hex, &cv, &cf)) {
      e->state = RG_AIR_TAKEN;
      if (native)
         e->meta = m0;
      ret = rg_air_wrap_pair(dev, cv, cf, vs_out, fs_out) ? 1 : -1;
      if (ret < 0)
         e->state = RG_AIR_FAILED;
      else if (native)
         rg_air_native_fill(dev, &e->meta, native);
   } else {
      e->state = RG_AIR_PENDING;
      e->slots = malloc((nslots ? nslots : 1) * sizeof(*slots));
      const uint32_t listed = nlocs & ~RG_AIR_OWN_ATTRS;
      e->locs = malloc((listed ? listed : 1) * sizeof(*locs));
      struct rg_air_job *j = calloc(1, sizeof(*j));
      if (!e->slots || !e->locs || !j || !rg_air_copy_stage(&e->st[0], vs) || !rg_air_copy_stage(&e->st[1], fs)) {
         free(j);
         e->state = RG_AIR_FAILED;
         ret = -1;
      } else {
         memcpy(e->slots, slots, nslots * sizeof(*slots));
         if (listed)
            memcpy(e->locs, locs, listed * sizeof(*locs));
         e->nslots = nslots;
         e->nlocs = nlocs;
         j->build = e;
         j->dev = dev;
         pthread_mutex_lock(&rg_air_lock);
         if (rg_air_tail)
            rg_air_tail->next = j;
         else
            rg_air_head = j;
         rg_air_tail = j;
         rg_air_start_workers();
         pthread_cond_signal(&rg_air_cond);
         pthread_mutex_unlock(&rg_air_lock);
      }
   }
   pthread_mutex_lock(&rg_air_lock);
   e->next_entry = rg_air_entries;
   rg_air_entries = e;
   pthread_mutex_unlock(&rg_air_lock);
   return ret;
}

/* ---- compute from AIR (391) ---- */

struct rg_air_kernel {
   nir_shader *nir;
   rg_air_cs_info info;
   struct air_sampler_state inl[RG_AIR_CS_SMP];
   uint32_t tg_base; /* where the threadgroup argument starts in threadgroup memory */
   char *entry;
};
#define RG_AIR_KERNEL_MAGIC 0x33434152u /* "RAC3" */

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
      d = rg_cs_push(b, 3, offsetof(rg_air_cs_push, groups));
      break;
   case nir_intrinsic_load_global_size:
      d = rg_cs_push(b, 3, offsetof(rg_air_cs_push, threads));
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
            t->texture_index = tx;
            t->sampler_index = sm;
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
            FALLTHROUGH;
         case nir_intrinsic_get_ssbo_size:
            kind = SB;
            break;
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
   if (size >= 20 && bc[0] == 0xde && bc[1] == 0xc0 && bc[2] == 0x17 && bc[3] == 0x0b) {
      uint32_t off, len;
      memcpy(&off, bc + 8, 4);
      memcpy(&len, bc + 12, 4);
      if ((uint64_t)off + len > size) {
         snprintf(why, whylen, "bitcode wrapper points past the module");
         return false;
      }
      bc += off;
      size = len;
   }
   struct air_constant_value *fc = rzalloc_array(mem, struct air_constant_value, MAX2(in->nconsts, 1));
   unsigned nfc = 0;
   for (uint32_t i = 0; i < in->nconsts; i++) {
      if (in->consts[i].index & RG_AIR_CONST_HI)
         continue;
      fc[nfc].index = in->consts[i].index;
      for (uint32_t h = 0; h < in->nconsts; h++)
         rg_air_const_take(&fc[nfc], &in->consts[h]);
      nfc++;
   }
   const struct air_to_nir_options options = {.constants = fc, .num_constants = nfc, .constants_as_supplied = true};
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
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, rg_cs_sysvals, nir_metadata_control_flow, NULL);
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
   k->tg_base = info.has_threadgroup_arg ? info.threadgroup_arg_base : 0;
   if (info.has_threadgroup_arg)
      for (unsigned i = 0; i < info.num_resources; i++)
         if (info.resources[i].kind == AIR_RESOURCE_THREADGROUP_BUFFER)
            k->info.tg_arg = info.resources[i].index + 1;
   k->info.ib_stride = info.imageblock_stride;
   k->info.sized = barrier || info.imageblock_stride != 0 || nir->info.shared_size != 0 || k->info.tg_arg != 0;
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
   char path[700], bhex[BLAKE3_HEX_LEN];
   unsigned char bk[BLAKE3_KEY_LEN];
   _mesa_blake3_compute(in->bc, in->size, bk);
   _mesa_blake3_format(bhex, bk);
   snprintf(path, sizeof(path), RG_AIR_RECIPES "/bc/%s.bc", bhex);
   if (access(path, F_OK) != 0)
      rg_air_write_file(path, in->bc, in->size, NULL, 0);
   struct blob b;
   blob_init(&b);
   blob_write_uint32(&b, RG_AIR_KRECIPE_MAGIC);
   blob_write_string(&b, in->entry);
   blob_write_uint32(&b, in->nconsts);
   blob_write_bytes(&b, in->consts, in->nconsts * sizeof(*in->consts));
   blob_write_bytes(&b, bk, sizeof(bk));
   blob_write_uint64(&b, in->size);
   if (!b.out_of_memory) {
      unsigned char rk[BLAKE3_KEY_LEN];
      char rhex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(b.data, b.size, rk);
      _mesa_blake3_format(rhex, rk);
      snprintf(path, sizeof(path), RG_AIR_RECIPES "/%s.crcp", rhex);
      if (access(path, F_OK) != 0)
         rg_air_write_file(path, b.data, b.size, NULL, 0);
   }
   blob_finish(&b);
}

rg_air_kernel *
rg_air_kernel_create(rg_device *dev, const rg_air_stage_in *in, char *why, size_t whylen)
{
   if (rg_air_skipped(in->entry)) {
      snprintf(why, whylen, "in /var/local/relish-nmb-air-skip");
      return NULL;
   }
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

rg_compute *
rg_air_kernel_state(rg_device *dev, const rg_air_kernel *k, const uint32_t size[3], uint32_t tg_len, uint32_t srgb,
                    const uint32_t ib[4])
{
   nir_shader *nir = nir_shader_clone(NULL, k->nir);
   if (k->info.sized) {
      nir->info.workgroup_size_variable = false;
      for (int i = 0; i < 3; i++)
         nir->info.workgroup_size[i] = MAX2(size[i], 1);
   }
   if (k->info.tg_arg)
      nir->info.shared_size = k->tg_base + tg_len;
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
