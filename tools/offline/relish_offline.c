/*
 * relish-offline: the driver's shader path on a Mac, without a GPU: each recorded pipeline through the AIR frontend
 * (rg_air_prepare for .rcp, rg_air_kernel_create for .crcp) and ir3 for the Adreno 640, as on the phone.
 *   relish-offline [-j N] [-t SECONDS] [-o OUT.tsv] FILE...
 * `relish-offline warm [THREADS]`: what relish-air-warm does, over ./air-recipes into $RELISH_SHADER_CACHE_DIR.
 * `relish-offline formats`: which of Metal's vertex and pixel formats this driver takes.
 * FILE: .test (run_test), .rcp, .crcp with their bc/ folder beside them (-b names another), or a
 * .metallib: its kernels in full, its vertex and fragment functions through the frontend alone.
 * One line per item, sorted by tools/offline/compare.py: id, kind, name, built|refused|crashed|timeout, then for each
 * stage STAGE:instructions/registers/hash of the code and its immediates, then why.
 * Every item runs in a process of its own, so a crash is a line and not the end.
 * Recipes and libraries hold Apple's shader code: they and the dumps never go into a repository; names and hashes only.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#define RG_AIR_RECIPES "air-recipes" /* in the folder it runs in: only `warm` reads it, nothing writes there */
#include "relish_gallium.c"
#include <fcntl.h>
#include <signal.h>
#include <ctype.h>
#include <sys/wait.h>
#include "nir_run.h"
#include "isa/ir3-isa.h"

void
relish_note_c(const char *line)
{
   if (getenv("OFFLINE_NOTES"))
      fprintf(stderr, "%s\n", line);
}

static const char *bcdir;

static unsigned stats_tess; /* 416: the pipeline's IR3_TESS_*, part of every stage's key */
static void
stats(char *out, size_t n, const char *tag, struct ir3_shader *sh, bool binning)
{
   struct ir3_shader_key key = {.tessellation = stats_tess, .msaa = true};
   if (sh->type == MESA_SHADER_COMPUTE)
      key.msaa = false;
   else
      key.ucp_enables = BITFIELD_MASK(sh->nir->info.clip_distance_array_size);
   struct ir3_shader_variant *v = ir3_shader_variant(sh, key, binning, NULL);
   size_t at = strlen(out);
   if (!v || !v->bin) {
      snprintf(out + at, n - at, " %s:FAILED", tag);
      return;
   }
   blake3_hasher h;
   unsigned char k[BLAKE3_KEY_LEN];
   _mesa_blake3_init(&h);
   _mesa_blake3_update(&h, v->bin, v->info.sizedwords * 4);
   if (v->imm_state.values)
      _mesa_blake3_update(&h, v->imm_state.values, v->imm_state.count * 4);
   _mesa_blake3_final(&h, k);
   snprintf(out + at, n - at, " %s:%u/%d/%02x%02x%02x%02x%02x%02x", tag, v->info.instrs_count, v->info.max_reg + 1, k[0], k[1],
            k[2], k[3], k[4], k[5]);
   if (getenv("OFFLINE_DETAIL")) { /* the compiler's own counts */
      const struct ir3_info *x = &v->info;
      snprintf(out + strlen(out), n - strlen(out), "[pre=%u nop=%u mov=%u cov=%u ss=%u sy=%u sstall=%u systall=%u full=%d half=%d const=%d cat0=%u cat1=%u cat2=%u cat3=%u cat4=%u cat5=%u cat6=%u]", x->preamble_instrs_count, x->nops_count, x->mov_count, x->cov_count, x->ss,
               x->sy, x->sstall, x->systall, x->max_reg + 1, x->max_half_reg + 1, v->constlen, x->instrs_per_cat[0], x->instrs_per_cat[1], x->instrs_per_cat[2], x->instrs_per_cat[3], x->instrs_per_cat[4], x->instrs_per_cat[5],
               x->instrs_per_cat[6]);
   }
   if (getenv("OFFLINE_DISASM")) {
      printf("== %s\n", tag);
      for (unsigned i = 0; i < v->num_sampler_prefetch; i++) /* fetched before the shader starts, not in the code */
         printf("; prefetch: src %u, s#%u, t#%u -> %sr%u.%c, mask %x, cmd %u\n", v->sampler_prefetch[i].src, v->sampler_prefetch[i].samp_id, v->sampler_prefetch[i].tex_id,
                v->sampler_prefetch[i].half_precision ? "h" : "", v->sampler_prefetch[i].dst >> 2, "xyzw"[v->sampler_prefetch[i].dst & 3], v->sampler_prefetch[i].wrmask, v->sampler_prefetch[i].tex_opc);
      /* the code alone: ir3_shader_disasm wants the compiler's own form too, which is freed by now */
      ir3_isa_disasm(v->bin, v->info.sizedwords * 4, stdout, &(struct isa_decode_options){.gpu_id = 640, .show_errors = true, .branch_labels = true});
      fflush(stdout);
   }
}

static void
report(int fd, const char *id, const char *kind, const char *name, const char *how, const char *st, const char *why)
{
   char line[3000];
   int n = snprintf(line, sizeof(line), "%s\t%s\t%s\t%s\t%s\t%s", id, kind, name, how, st[0] == ' ' ? st + 1 : st, why);
   n = MIN2(n, (int)sizeof(line) - 2);
   for (int i = 0; i < n; i++)
      if (line[i] == '\n')
         line[i] = ' ';
   line[n++] = '\n';
   (void)!write(fd, line, n);
}

struct item {
   const char *path; /* the file */
   const uint8_t *bc; /* a library's function */
   size_t size;
   const char *name;
   int type;
   char id[100];
};

static void run_kernel(rg_device *dev, const struct item *it, const rg_air_stage_in *in, int fd);

/* a pair of stages as pipelines are made since 384, as relish-air-warm does */
static void
run_pair(rg_device *dev, const struct item *it, const char *kind0, rg_air_stage_in in[2], const uint32_t *locs, uint32_t nlocs, int fd)
{
   char name[500], st[600] = "", kind[60], why[400] = "";
   snprintf(name, sizeof(name), "%s / %s", in[0].entry, in[1].size ? in[1].entry : "-");
   snprintf(kind, sizeof(kind), "%s", kind0);
   uint64_t key = 1;
   int ready = rg_air_prepare(dev, key, &in[0], &in[1], locs, nlocs, why, sizeof(why));
   if (ready != 1 && strstr(why, "more than the pipeline's value has")) {
      /* a recipe from before 386 has only the first 8 bytes of a vector: the rest as 0, and the line says so (-hi0) */
      for (int i = 0; i < 2; i++) {
         rg_air_const *c = calloc(in[i].nconsts * 2 + 1, sizeof(*c));
         memcpy(c, in[i].consts, in[i].nconsts * sizeof(*c));
         for (uint32_t k = 0; k < in[i].nconsts; k++)
            c[in[i].nconsts + k] = (rg_air_const){.index = c[k].index | RG_AIR_CONST_HI, .supplied = 1};
         in[i].consts = c;
         in[i].nconsts *= 2;
      }
      snprintf(kind, sizeof(kind), "%s-hi0", kind0);
      ready = rg_air_prepare(dev, ++key, &in[0], &in[1], locs, nlocs, why, sizeof(why));
   }
   if (ready != 1) {
      report(fd, it->id, kind, name, "refused", st, why);
      return;
   }
   rg_shader *vs = NULL, *fs = NULL;
   rg_air_native nat;
   if (rg_air_render(dev, key, &vs, &fs, &nat) != 1) {
      report(fd, it->id, kind, name, "refused", st, "gallium made no shader state");
      return;
   }
   if (vs->patch_hs) {
      struct ir3_shader *ds = ir3_get_shader(vs->cso);
      stats_tess = ds->nir->info.tess._primitive_mode == TESS_PRIMITIVE_QUADS ? IR3_TESS_QUADS : IR3_TESS_TRIANGLES;
      stats(st, sizeof(st), "pv", ir3_get_shader(vs->patch_vs), false);
      stats(st, sizeof(st), "hs", ir3_get_shader(vs->patch_hs), false);
      stats(st, sizeof(st), "ds", ds, false);
   } else {
      stats(st, sizeof(st), "vs", ir3_get_shader(vs->cso), false);
      stats(st, sizeof(st), "bs", ir3_get_shader(vs->cso), true);
   }
   stats(st, sizeof(st), "fs", ir3_get_shader(fs->cso), false);
   report(fd, it->id, kind, name, strstr(st, "FAILED") ? "refused" : "built", st, strstr(st, "FAILED") ? "ir3" : "");
}

static const char *
bc_folder(const char *recipe)
{
   static char dir[1000];
   if (bcdir)
      return bcdir;
   snprintf(dir, sizeof(dir), "%s", recipe);
   char *s = strrchr(dir, '/');
   snprintf(s ? s : dir, 8, s ? "/bc" : "bc");
   return dir;
}

/* A test of our own (tools/offline/tests, run.sh): lines of
 *   vs|fs|cs FILE.metallib FUNCTION          the stages (no fs line: a pipeline without a fragment function)
 *   link vs|fs|cs SYMBOL FILE.metallib FUNCTION
 *   const vs|fs|cs INDEX HEXBITS             a function constant; constl: of the last link
 *   attr INDEX MTLVERTEXFORMAT
 *   noraster 1                               rasterizationEnabled = NO
 *   tess PARTITION INDEXBYTES                416: a pipeline of patches; attribute n from buffer 5 + n, a point's below 3, else the patch's */
static void
run_test(rg_device *dev, const struct item *it, int fd)
{
   rg_air_stage_in in[3];
   rg_air_linked link[3][8];
   rg_air_const con[3][16], lcon[3][8][16];
   memset(in, 0, sizeof(in));
   memset(link, 0, sizeof(link));
   uint32_t locs[31], nlocs = 0, flags = 0;
   rg_air_tess tess = {0};
   void *mem = ralloc_context(NULL);
   char line[2000], base[1000];
   snprintf(base, sizeof(base), "%s", it->path);
   *(strrchr(base, '/') ? strrchr(base, '/') + 1 : base) = 0;
   FILE *f = fopen(it->path, "r");
   while (f && fgets(line, sizeof(line), f)) {
      char *w[6] = {0};
      int n = 0;
      for (char *t = strtok(line, " \t\r\n"); t && n < 6; t = strtok(NULL, " \t\r\n"))
         w[n++] = strdup(t);
      if (n < 2 || w[0][0] == '#')
         continue;
      if (!strcmp(w[0], "noraster")) {
         flags = RG_AIR_NO_RASTER;
         continue;
      }
      if (!strcmp(w[0], "tess")) {
         tess.partition = atoi(w[1]), tess.index_size = atoi(w[2]), tess.factor_step = 1, tess.max_factor = 16;
         in[0].tess = &tess;
         continue;
      }
      if (!strcmp(w[0], "attr")) {
         if (atoi(w[1]) < 31)
            tess.attr[atoi(w[1])] = (rg_air_tess_attr){1, atoi(w[2]), 5 + atoi(w[1]), 4, 24, atoi(w[1]) < 3 ? 4 : 3, 1};
         const int c = rg_vertex_format_class(dev, atoi(w[2]));
         if (c < 0) {
            report(fd, it->id, "test", it->path, "refused", "", "a vertex format that cannot be fetched");
            return;
         }
         locs[nlocs++] = atoi(w[1]) | (uint32_t)c << RG_AIR_LOC_CLASS;
         continue;
      }
      const bool own = strlen(w[0]) == 2;
      const char *stage = own ? w[0] : w[1];
      const int s = stage[0] == 'v' ? 0 : stage[0] == 'f' ? 1 : 2;
      if (!strncmp(w[0], "const", 5)) {
         const rg_air_const c = {.index = strtoul(w[2], NULL, 0), .supplied = 1, .bits = strtoull(w[3], NULL, 16)};
         if (w[0][5]) {
            rg_air_linked *l = &link[s][in[s].nlinked - 1];
            lcon[s][in[s].nlinked - 1][l->nconsts++] = c;
            l->consts = lcon[s][in[s].nlinked - 1];
         } else {
            con[s][in[s].nconsts++] = c;
            in[s].consts = con[s];
         }
         continue;
      }
      char path[1200];
      const char *file = own ? w[1] : w[3], *func = own ? w[2] : w[4], *err = NULL;
      snprintf(path, sizeof(path), "%s%s", base, file);
      size_t size = 0;
      uint8_t *d = rg_air_read_all(path, &size);
      struct air_metallib lib;
      const struct air_metallib_function *fn = NULL;
      if (d && air_metallib_parse(mem, d, size, &lib, &err))
         for (unsigned i = 0; i < lib.num_functions; i++)
            if (!strcmp(lib.functions[i].name, func))
               fn = &lib.functions[i];
      if (!fn) {
         report(fd, it->id, "test", it->path, "unreadable", "", func);
         return;
      }
      if (own) {
         in[s].bc = fn->bitcode;
         in[s].size = fn->bitcode_size;
         in[s].entry = fn->name;
      } else {
         link[s][in[s].nlinked++] = (rg_air_linked){.name = w[2], .bc = fn->bitcode, .size = fn->bitcode_size};
         in[s].linked = link[s];
      }
   }
   if (f)
      fclose(f);
   if (in[2].size) {
      run_kernel(dev, it, &in[2], fd);
      return;
   }
   if (!in[1].size)
      in[1].entry = "";
   run_pair(dev, it, "test", in, locs, nlocs | RG_AIR_OWN_ATTRS | flags, fd);
}

static void
run_recipe(rg_device *dev, const struct item *it, int fd)
{
   struct rg_air_recipe r;
   const bool ok = rg_air_recipe_read(it->path, bc_folder(it->path), &r);
   const char *kind = strstr(it->path, ".crcp") ? "kernel" : "render";
   if (!ok) {
      report(fd, it->id, kind, r.st[0].entry ? r.st[0].entry : "?", "unreadable", "", "no recipe, or no bitcode here");
      return;
   }
   if (r.kernel) {
      run_kernel(dev, it, &r.st[0], fd);
      return;
   }
   uint32_t any[31];
   const uint32_t n = rg_air_recipe_any(&r, any);
   run_pair(dev, it, kind, r.st, any, n, fd);
}

/* relish-offline run TEST OUT: its kernel's NIR over 64 threads in groups of 16, with the buffers tests/values.m gives Metal */
static const char *run_out;
static int run_status = 2;
static void
run_values(const struct item *it, const rg_air_kernel *k)
{
   static const uint32_t n[4] = {64, 64, 4, 4}, at[4] = {0, 1, 2, 20};
   struct nir_run *r = calloc(1, sizeof(*r));
   rg_air_cs_push push = {.size = {16, 1, 1}, .groups = {4, 1, 1}, .threads = {64, 1, 1}};
   uint8_t *buf[31] = {0};
   uint32_t size[31] = {0};
   for (int b = 0; b < 4; b++) {
      size[at[b]] = n[b] * 16;
      float *x = calloc(n[b], 16);
      for (int i = 0; i < (int)n[b] * 4; i++)
         x[i] = b >= 2 ? 0.25f * (i + b) : (float)((i * 37 + b) % 101 - 50) / 8;
      buf[at[b]] = (uint8_t *)x;
      push.address[at[b]] = 0x1000 * (at[b] + 1);
   }
   for (uint32_t i = 0; i < k->info.ncb; i++) {
      r->ubo[i + 1] = buf[k->info.cb[i]];
      r->ubo_size[i + 1] = size[k->info.cb[i]];
   }
   for (uint32_t i = 0; i < k->info.nsb; i++) {
      r->ssbo[i] = buf[k->info.sb[i]];
      r->ssbo_size[i] = size[k->info.sb[i]];
   }
   r->ubo[0] = (uint8_t *)&push;
   r->ubo_size[0] = sizeof(push);
   memcpy(r->size, push.size, 12);
   if (strstr(it->path, "indirect")) /* (408: as an indirect dispatch leaves it) */
      push.threads[0] = push.threads[1] = push.threads[2] = 99, push.threads[3] = 1;
   nir_shader *run = nir_shader_clone(NULL, k->nir);
   uint32_t begins[31];
   for (int i = 0, end = k->tg_base; i < 31; i++) {
      begins[i] = end;
      end += k->info.tg_args & (1u << i) ? 256 : 0; /* (values.m gives each as much) */
   }
   NIR_PASS(_, run, nir_shader_intrinsics_pass, rg_cs_threadgroup_at, nir_metadata_control_flow, begins);
   if (!nir_run_grid(r, run, 64))
      fprintf(stderr, "%s: cannot run: %s\n", it->path, r->error);
   else
      run_status = rg_air_write_file(run_out, buf[0], 1024, NULL, 0) ? 0 : 4;
}

static void
run_kernel(rg_device *dev, const struct item *it, const rg_air_stage_in *in, int fd)
{
   char why[400] = "", st[300] = "";
   rg_air_kernel *k = rg_air_kernel_create(dev, in, why, sizeof(why));
   if (!k) {
      report(fd, it->id, "kernel", in->entry, "refused", st, why);
      return;
   }
   if (run_out) {
      run_values(it, k);
      return;
   }
   const uint32_t size[3] = {8, 8, 1}, ib[4] = {8, 8, 8, 8};
   uint32_t tg[31];
   for (int i = 0; i < 31; i++)
      tg[i] = 1024;
   rg_compute *cs = rg_air_kernel_state(dev, k, size, tg, 0, ib);
   if (!cs) {
      report(fd, it->id, "kernel", in->entry, "refused", st, "no compute state");
      return;
   }
   stats(st, sizeof(st), "cs", ir3_get_shader(*(struct ir3_shader_state **)cs->cso), false);
   report(fd, it->id, "kernel", in->entry, strstr(st, "FAILED") ? "refused" : "built", st, strstr(st, "FAILED") ? "ir3" : "");
}

static void
run_item(const struct item *it, int fd)
{
   setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
   setenv("RELISH_NO_SHADER_CACHE", "1", 1);
   rg_warming = true; /* no recipes written */
   rg_device *dev = rg_device_create();
   if (!dev) {
      report(fd, it->id, "?", it->name ? it->name : "?", "crashed", "", "no device");
      return;
   }
   if (it->bc) {
      rg_air_stage_in in = {.bc = it->bc, .size = it->size, .entry = it->name};
      if (it->type == 2) {
         run_kernel(dev, it, &in, fd);
         return;
      }
      const uint8_t *bc = it->bc;
      size_t size = it->size;
      if (size >= 20 && bc[0] == 0xde && bc[1] == 0xc0 && bc[2] == 0x17 && bc[3] == 0x0b) {
         uint32_t off, len;
         memcpy(&off, bc + 8, 4);
         memcpy(&len, bc + 12, 4);
         bc += off;
         size = MIN2(len, size);
      }
      const struct air_to_nir_options o = {.constants_as_supplied = true};
      struct air_shader_info info;
      const char *err = NULL;
      void *mem = ralloc_context(NULL);
      const mesa_shader_stage s = it->type == 0 ? MESA_SHADER_VERTEX : MESA_SHADER_FRAGMENT;
      nir_shader *nir = air_to_nir(mem, bc, size, it->name, &o, dev->screen->nir_options[s], &info, &err);
      char st[80] = "";
      if (nir)
         snprintf(st, sizeof(st), "nir:%u", rg_air_nir_instrs(nir));
      report(fd, it->id, it->type == 0 ? "vertex" : "fragment", it->name, nir ? "built" : "refused", st,
             nir ? "" : err ? err : "refused");
      return;
   }
   const char *ext = strrchr(it->path, '.');
   if (!strcmp(ext, ".rcp") || !strcmp(ext, ".crcp")) {
      run_recipe(dev, it, fd);
      return;
   }
   if (!strcmp(ext, ".test")) {
      run_test(dev, it, fd);
      return;
   }
   report(fd, it->id, "?", it->path, "unreadable", "", "not a kind of file this reads");
}

/* relish-offline recipes FILE.rcp ...: what each recorded pipeline is made of, for pixels.py:
 * RECIPE, then for the vertex and the fragment function HASH NAME LINKED INDEX:HEXBITS,... */
static void
list_recipe(const char *path)
{
   struct rg_air_recipe r;
   if (!rg_air_recipe_read(path, bc_folder(path), &r) || r.kernel || !r.st[1].size)
      return;
   printf("%s", path);
   for (int i = 0; i < 2; i++) {
      unsigned char k[BLAKE3_KEY_LEN];
      char hex[BLAKE3_HEX_LEN];
      _mesa_blake3_compute(r.st[i].bc, r.st[i].size, k);
      _mesa_blake3_format(hex, k);
      printf("\t%s\t%s\t%u\t", hex, r.st[i].entry, r.st[i].nlinked);
      for (uint32_t c = 0; c < r.st[i].nconsts; c++)
         if (r.st[i].consts[c].supplied)
            printf("%x:%llx,", r.st[i].consts[c].index, (unsigned long long)r.st[i].consts[c].bits);
   }
   printf("\n");
}

/* relish-offline pixels JOB ...: pixels.py's jobs, one quad a set through our fragment shader; results in JOB.ours */
struct pixel_vary { char name[200]; int slot, integer; float v[12]; };
struct pixel_job { struct pixel_vary vary[40]; int n; };

static void
pixel_set(struct nir_run *r, int pixel, void *data)
{
   const struct pixel_job *j = data;
   const float x = (pixel & 1) + 0.5f, y = (pixel >> 1) + 0.5f;
   for (int i = 0; i < j->n; i++)
      for (int c = 0; c < 4; c++) {
         const float f = j->vary[i].v[c] + x * j->vary[i].v[4 + c] + y * j->vary[i].v[8 + c];
         if (j->vary[i].slot >= 0)
            r->vary[j->vary[i].slot][c] = j->vary[i].integer ? (uint32_t)(int)j->vary[i].v[c] : fui(f);
      }
   r->at[0] = x, r->at[1] = y, r->at[2] = 0.5f, r->at[3] = 1;
}

static void
run_pixels(rg_device *dev, const char *job)
{
   char out[1200], *line = malloc(4000000);
   snprintf(out, sizeof(out), "%s.%s", job, getenv("PIXELS_WIDE") ? "wide" : getenv("PIXELS_NUDGE") ? getenv("PIXELS_NUDGE")[0] == '-' ? "less" : "more" : "ours");
   const float nudge = getenv("PIXELS_NUDGE") ? 1 + strtof(getenv("PIXELS_NUDGE"), NULL) : 1; /* every texture and varying a little off */
   FILE *f = fopen(job, "r"), *o = fopen(out, "w");
   struct rg_air_recipe rc;
   if (!f || !o || !fgets(line, 4000000, f))
      return;
   line[strcspn(line, "\n")] = 0; /* recipe PATH */
   char why[400] = "";
   uint32_t any[31];
   if (!rg_air_recipe_read(line + 7, bc_folder(line + 7), &rc))
      return;
   /* PIXELS_AT=BYTES: every buffer that much past the 64-aligned offset it is bound at, and constants loaded as ir3 loads them */
   const uint32_t shift = getenv("PIXELS_AT") ? atoi(getenv("PIXELS_AT")) : 0;
   const uint32_t n = rg_air_recipe_any(&rc, any) | (shift & 15 && !getenv("PIXELS_TIGHT") ? RG_AIR_LOOSE : 0); /* (PIXELS_TIGHT: wrong on purpose) */
   int ready = rg_air_prepare(dev, 1, &rc.st[0], &rc.st[1], any, n, why, sizeof(why));
   if (ready != 1 && strstr(why, "more than the pipeline's value has")) {
      for (int i = 0; i < 2; i++) { /* (as in run_pair) */
         rg_air_const *c = calloc(rc.st[i].nconsts * 2 + 1, sizeof(*c));
         memcpy(c, rc.st[i].consts, rc.st[i].nconsts * sizeof(*c));
         for (uint32_t k = 0; k < rc.st[i].nconsts; k++)
            c[rc.st[i].nconsts + k] = (rg_air_const){.index = c[k].index | RG_AIR_CONST_HI, .supplied = 1};
         rc.st[i].consts = c;
         rc.st[i].nconsts *= 2;
      }
      ready = rg_air_prepare(dev, 2, &rc.st[0], &rc.st[1], any, n, why, sizeof(why));
   }
   if (ready != 1) {
      fprintf(o, "refused %s\n", why);
      fclose(o);
      return;
   }
   const struct rg_air_build *e = rg_air_entries;
   nir_shader *fs = nir_shader_clone(NULL, e->out[1]);
   if (getenv("PIXELS_WIDE")) { /* the same without half precision: how much of a difference is rounding */
      NIR_PASS(_, fs, rg_air_widen_f16);
      NIR_PASS(_, fs, nir_opt_constant_folding);
   }
   if (shift)
      NIR_PASS(_, fs, nir_lower_ubo_vec4);
   const struct rg_air_meta *m = &e->meta;
   /* the names of the vertex function's outputs, by the slot they got */
   void *mem = ralloc_context(NULL);
   struct air_to_nir_options opt;
   rg_air_options(mem, &opt, rc.st[0].consts, rc.st[0].nconsts, rc.st[0].linked, rc.st[0].nlinked);
   const uint8_t *bc = rc.st[0].bc;
   size_t size = rc.st[0].size;
   struct air_shader_info vi;
   const char *err = NULL;
   rg_air_unwrap(&bc, &size);
   if (!air_to_nir(mem, bc, size, rc.st[0].entry, &opt, dev->screen->nir_options[MESA_SHADER_VERTEX], &vi, &err))
      return;
   struct nir_run *r = calloc(1, sizeof(*r));
   struct pixel_job j = {0};
   uint32_t push[128] = {0};
   for (int i = 0; i < 31; i++)
      push[32 + i] = shift;
   uint8_t *buf[31] = {0};
   uint32_t bytes[31] = {0};
   struct nr_texture tex[128] = {0};
   int set = -1;
   for (;;) {
      const bool more = fgets(line, 4000000, f) != NULL;
      char *w = more ? strtok(line, " \n") : NULL;
      if (!more || !strcmp(w, "set")) {
         if (set >= 0) {
            r->ubo[0] = (uint8_t *)push, r->ubo_size[0] = sizeof(push);
            u_foreach_bit (i, m->cb[1])
               r->ubo[i + 1] = buf[m->cb_from[1][i]], r->ubo_size[i + 1] = bytes[m->cb_from[1][i]];
            u_foreach_bit (i, m->sb[1])
               r->ssbo[i] = buf[i], r->ssbo_size[i] = bytes[i];
            u_foreach_bit (i, m->tex[1])
               r->tex[i] = tex[m->tex_from[1][i] & 127];
            for (int i = 0; i < 16; i++) {
               const struct air_sampler_state *a = &m->inl_state[1][i];
               const bool own = m->inl[1] & (1u << i);
               r->smp[i] = (struct nr_sampler){{own ? (int)a->address[0] : AIR_SAMPLER_CLAMP_TO_EDGE, own ? (int)a->address[1] : AIR_SAMPLER_CLAMP_TO_EDGE, 1},
                                               own ? a->mag_filter == AIR_SAMPLER_LINEAR : true};
            }
            const float clear[4] = {0.25f, 0.5f, 0.75f, 0.625f};
            for (int i = 0; i < 8; i++)
               memcpy(r->held[i], clear, 16);
            uint32_t px[4][8][4];
            if (!nir_run_quad(r, fs, pixel_set, &j, px)) {
               fprintf(o, "cannot %s\n", r->error);
               break;
            }
            for (int p = 0; p < 4; p++)
               for (int t = 0; t < 8; t++)
                  fprintf(o, "%d %d %d %08x %08x %08x %08x\n", set, p, t, px[p][t][0], px[p][t][1], px[p][t][2], px[p][t][3]);
         }
         if (!more)
            break;
         set++;
         j.n = 0;
      } else if (!strcmp(w, "vary")) {
         struct pixel_vary *v = &j.vary[j.n++];
         snprintf(v->name, sizeof(v->name), "%s", strtok(NULL, " \n"));
         v->integer = atoi(strtok(NULL, " \n"));
         for (int i = 0; i < 12; i++)
            v->v[i] = strtof(strtok(NULL, " \n"), NULL) * nudge;
         v->slot = -1;
         for (unsigned i = 0; i < vi.num_varyings; i++)
            if (vi.varyings[i].name && !strcmp(vi.varyings[i].name, v->name))
               v->slot = vi.varyings[i].slot;
      } else if (!strcmp(w, "buf")) {
         const int i = atoi(strtok(NULL, " \n"));
         const char *h = strtok(NULL, " \n");
         bytes[i] = strlen(h) / 2;
         buf[i] = (uint8_t *)calloc(1, bytes[i] + 16 + shift) + shift;
         for (uint32_t k = 0; k < bytes[i]; k++) {
#define HEX(c) ((c) <= '9' ? (c) - '0' : (c) - 'a' + 10)
            buf[i][k] = HEX(h[2 * k]) << 4 | HEX(h[2 * k + 1]);
         }
         buf[i] -= shift;
         bytes[i] = align(bytes[i], 16) + shift; /* (as rg_set_cbuf_bytes does, and memory goes on past a small buffer) */
      } else if (!strcmp(w, "tex")) {
         struct nr_texture *t = &tex[atoi(strtok(NULL, " \n")) & 127];
         (void)strtok(NULL, " \n");
         t->there = true;
         t->w = atoi(strtok(NULL, " \n")), t->h = atoi(strtok(NULL, " \n")), t->layers = atoi(strtok(NULL, " \n"));
         for (int i = 0; i < 16; i++)
            t->base[i] = strtof(strtok(NULL, " \n"), NULL) * nudge; /* base, gx, gy, gz */
      }
   }
   fclose(o);
}

/* relish-offline kernels JOB ...: kernels.m's jobs; NAME.ours: the buffers after, or NAME.why */
static void
run_kernels(rg_device *dev, const char *job)
{
   char name[1200], out[1300], line[70000], lib_path[1100], fn_name[600], why[400] = "";
   snprintf(name, sizeof(name), "%s", job);
   *strrchr(name, '.') = 0;
   FILE *f = fopen(job, "r");
   if (!f || !fgets(lib_path, sizeof(lib_path), f) || !fgets(fn_name, sizeof(fn_name), f))
      return;
   lib_path[strcspn(lib_path, "\n")] = fn_name[strcspn(fn_name, "\n")] = 0;
   int at[31], n = 0;
   while (n < 31 && fgets(line, sizeof(line), f))
      at[n++] = atoi(line);
   size_t size = 0, insize = 0;
   void *mem = ralloc_context(NULL);
   struct air_metallib lib;
   const struct air_metallib_function *fn = NULL;
   const char *err = NULL;
   uint8_t *d = rg_air_read_all(lib_path, &size);
   snprintf(out, sizeof(out), "%s.in", name);
   uint8_t *in = rg_air_read_all(out, &insize), *buf[31] = {0};
   if (d && air_metallib_parse(mem, d, size, &lib, &err))
      for (unsigned i = 0; i < lib.num_functions; i++)
         if (!strcmp(lib.functions[i].name, fn_name))
            fn = &lib.functions[i];
   rg_air_kernel *k = NULL;
   if (fn && in && insize == (size_t)n * 65536) {
      const rg_air_stage_in st = {.bc = fn->bitcode, .size = fn->bitcode_size, .entry = fn->name};
      k = rg_air_kernel_create(dev, &st, why, sizeof(why));
   } else
      snprintf(why, sizeof(why), "not found in the library");
   if (k && k->info.ncb < 15) {
      struct nir_run *r = calloc(1, sizeof(*r));
      rg_air_cs_push push = {.size = {16, 1, 1}, .groups = {4, 1, 1}, .threads = {64, 1, 1}};
      for (int i = 0; i < n; i++)
         buf[at[i]] = in + i * 65536, push.address[at[i]] = 0x100000ull * (at[i] + 1);
      for (uint32_t i = 0; i < k->info.ncb; i++)
         r->ubo[i + 1] = buf[k->info.cb[i]], r->ubo_size[i + 1] = buf[k->info.cb[i]] ? 65536 : 0;
      for (uint32_t i = 0; i < k->info.nsb; i++)
         r->ssbo[i] = buf[k->info.sb[i]], r->ssbo_size[i] = buf[k->info.sb[i]] ? 65536 : 0;
      r->ubo[0] = (uint8_t *)&push, r->ubo_size[0] = sizeof(push);
      memcpy(r->size, push.size, 12);
      nir_shader *run = nir_shader_clone(NULL, k->nir);
      uint32_t begins[31];
      for (int i = 0; i < 31; i++)
         begins[i] = k->tg_base;
      NIR_PASS(_, run, nir_shader_intrinsics_pass, rg_cs_threadgroup_at, nir_metadata_control_flow, begins);
      if (getenv("KERNEL_NIR"))
         nir_print_shader(run, stdout);
      if (nir_run_grid(r, run, 64)) {
         snprintf(out, sizeof(out), "%s.%s", name, getenv("NIR_BACKWARDS") ? "back" : "ours");
         rg_air_write_file(out, in, insize, NULL, 0);
         return;
      }
      snprintf(why, sizeof(why), "cannot run: %s", r->error);
   }
   snprintf(out, sizeof(out), "%s.why", name);
   rg_air_write_file(out, why, strlen(why), NULL, 0);
}

/* relish-offline vertices JOB ...: pixels.py's jobs of vertex functions; results in JOB.ours: SET VERTEX NAME four words */
static void
run_vertices(rg_device *dev, const char *job)
{
   char out[1200], why[400] = "", *line = malloc(4000000), *w[8];
   snprintf(out, sizeof(out), "%s.%s", job, getenv("PIXELS_WIDE") ? "wide" : "ours");
   FILE *f = fopen(job, "r"), *o = fopen(out, "w");
   struct rg_air_recipe rc;
   uint32_t any[31];
   if (!f || !o || !fgets(line, 4000000, f))
      return;
   line[strcspn(line, "\n")] = 0;
   if (!rg_air_recipe_read(line + 7, bc_folder(line + 7), &rc))
      return;
   const uint32_t n = rg_air_recipe_any(&rc, any);
   if (rg_air_prepare(dev, 1, &rc.st[0], &rc.st[1], any, n, why, sizeof(why)) != 1) {
      fprintf(o, "refused %s\n", why);
      fclose(o);
      return;
   }
   nir_shader *vs = nir_shader_clone(NULL, rg_air_entries->out[0]);
   if (getenv("PIXELS_WIDE")) {
      NIR_PASS(_, vs, rg_air_widen_f16);
      NIR_PASS(_, vs, nir_opt_constant_folding);
   }
   const struct rg_air_meta *m = &rg_air_entries->meta;
   void *mem = ralloc_context(NULL);
   struct air_to_nir_options opt;
   rg_air_options(mem, &opt, rc.st[0].consts, rc.st[0].nconsts, rc.st[0].linked, rc.st[0].nlinked);
   const uint8_t *bc = rc.st[0].bc;
   size_t size = rc.st[0].size;
   struct air_shader_info vi;
   const char *err = NULL;
   rg_air_unwrap(&bc, &size);
   if (!air_to_nir(mem, bc, size, rc.st[0].entry, &opt, dev->screen->nir_options[MESA_SHADER_VERTEX], &vi, &err))
      return;
   struct nir_run *r = calloc(1, sizeof(*r));
   uint32_t push[128] = {0}, bytes[31] = {0};
   uint8_t *buf[31] = {0};
   struct { int attr; char type[16]; } in[16];
   int nin = 0, set = -1;
   r->vertex = true;
   r->size[0] = 1;
   for (;;) {
      const bool more = fgets(line, 4000000, f) != NULL;
      int k = 0;
      for (char *t = more ? strtok(line, " \n") : NULL; t && k < 8; t = strtok(NULL, " \n"))
         w[k++] = t;
      if (!more || !strcmp(w[0], "set")) {
         for (int v = 0; set >= 0 && v < 4; v++) {
            r->ubo[0] = (uint8_t *)push, r->ubo_size[0] = sizeof(push);
            u_foreach_bit (i, m->cb[0])
               r->ubo[i + 1] = buf[m->cb_from[0][i]], r->ubo_size[i + 1] = bytes[m->cb_from[0][i]];
            u_foreach_bit (i, m->sb[0])
               r->ssbo[i] = buf[i], r->ssbo_size[i] = bytes[i];
            memset(r->vary, 0, sizeof(r->vary));
            r->number[0] = v, r->number[1] = set & 1;
            for (int i = 0; i < nin; i++) {
               const uint8_t *p = buf[29] + (v * 16 + i) * 16;
               const char *t = in[i].type;
               const int comps = isdigit(t[strlen(t) - 1]) ? t[strlen(t) - 1] - '0' : 1;
               for (int c = 0; c < 4 && in[i].attr >= 0; c++) {
                  uint32_t x = 0;
                  if (c >= comps)
                     x = 0;
                  else if (!strncmp(t, "half", 4))
                     x = fui(_mesa_half_to_float(((const uint16_t *)p)[c]));
                  else if (strstr(t, "short"))
                     x = t[0] == 'u' ? ((const uint16_t *)p)[c] : (uint32_t)((const int16_t *)p)[c];
                  else if (strstr(t, "char"))
                     x = t[0] == 'u' ? p[c] : (uint32_t)((const int8_t *)p)[c];
                  else
                     x = ((const uint32_t *)p)[c];
                  r->attr[in[i].attr & 31][c] = x;
               }
            }
            if (!nir_run_grid(r, vs, 1)) {
               fprintf(o, "cannot %s\n", r->error);
               fclose(o);
               return;
            }
#define PUT(name, slot) fprintf(o, "%d %d %s %08x %08x %08x %08x\n", set, v, name, r->vary[(slot) & 63][0], r->vary[(slot) & 63][1], r->vary[(slot) & 63][2], r->vary[(slot) & 63][3])
            PUT("pos", VARYING_SLOT_POS);
            for (unsigned i = 0; i < vi.num_varyings; i++)
               if (vi.varyings[i].name)
                  PUT(vi.varyings[i].name, vi.varyings[i].slot);
         }
         if (!more)
            break;
         set++;
         nin = 0;
      } else if (!strcmp(w[0], "input")) {
         const bool attr = !strcmp(w[2], "attr");
         in[nin].attr = attr ? atoi(w[3]) : -1;
         snprintf(in[nin++].type, sizeof(in[0].type), "%s", w[attr ? 4 : 3]);
      } else if (!strcmp(w[0], "buf")) {
         const int i = atoi(w[1]);
         bytes[i] = strlen(w[2]) / 2;
         buf[i] = calloc(1, bytes[i] + 16);
         for (uint32_t b = 0; b < bytes[i]; b++)
            buf[i][b] = HEX(w[2][2 * b]) << 4 | HEX(w[2][2 * b + 1]);
         bytes[i] = align(bytes[i], 16);
      }
   }
   fclose(o);
}

#if RELISH_TESS
#include "tess-cases.h"
/* relish-offline tess METALLIB OUT: tess-cases.h's draws, each patch's control shader and one run of its domain shader (tests/tess.sh).
 * Prints the cases of quads. */
static int
run_tess(const char *lib_path, const char *out)
{
   rg_device *dev = rg_device_create();
   void *mem = ralloc_context(NULL);
   size_t size = 0;
   struct air_metallib lib;
   const char *err = NULL;
   uint8_t *file = rg_air_read_all(lib_path, &size), *points[5], *records = calloc(TESS_CASES * TESS_RECORDS, 128), factors[2][4096] = {0}, idx[2][1024];
   uint32_t patches[64];
   if (!dev || !file || !air_metallib_parse(mem, file, size, &lib, &err))
      return 1;
   for (int b = 0; b < 5; b++) {
      points[b] = malloc(4096);
      for (int i = 0; i < 4096; i++)
         points[b][i] = tess_byte(b, i);
   }
   for (int i = 0; i < 256; i++) {
      for (int j = 0; j < 6; j++) {
         const uint16_t h = _mesa_float_to_half(tess_factor(i));
         if (j < 4)
            memcpy(factors[0] + (i * 4 + j) * 2, &h, 2);
         memcpy(factors[1] + (i * 6 + j) * 2, &h, 2);
      }
      ((uint16_t *)idx[0])[i] = ((uint32_t *)idx[1])[i] = tess_point_index(i);
      if (i < 64)
         patches[i] = tess_patch_index(i);
   }
   for (int k = 0; k < TESS_CASES; k++) {
      const struct tess_case c = tess_case(k);
      if (c.quad)
         printf("%d,", k);
      rg_air_tess t = {.partition = c.partition, .index_size = c.index_bytes, .factor_step = c.factor_step, .scaled = c.scale != 0, .max_factor = 16};
      const uint32_t f[5] = {c.fa, c.fu, c.fs, 31, 25};
      for (int i = 0; i < 5; i++)
         t.attr[i] = (rg_air_tess_attr){1, f[i], 5 + i, 4, 24, i < 3 ? 4 : i == 3 ? 3 : 2, i == 4 ? c.rate : 1};
      rg_air_stage_in in[2] = {{.tess = &t}, {.entry = ""}};
      for (unsigned i = 0; i < lib.num_functions; i++)
         if (!strcmp(lib.functions[i].name, c.quad ? "v_quad" : "v_tri"))
            in[0].bc = lib.functions[i].bitcode, in[0].size = lib.functions[i].bitcode_size, in[0].entry = lib.functions[i].name;
      char why[400] = "";
      if (rg_air_prepare(dev, 1000 + k, &in[0], &in[1], NULL, RG_AIR_OWN_ATTRS, why, sizeof(why)) != 1) {
         fprintf(stderr, "tess: case %d: %s\n", k, why);
         return 1;
      }
      struct rg_air_build *e = rg_air_entries;
      while (e->key != 1000 + (uint64_t)k)
         e = e->next_entry;
      nir_shader *ds = nir_shader_clone(NULL, e->out[0]), *hs = rg_tess_control(dev, &t, c.quad);
      struct nir_run *r = calloc(1, sizeof(*r));
      uint32_t push[136] = {0};
      struct air_patch_params p = {.instance_stride = c.stride, .scale = c.scale, .control_points = 3 + c.quad, .patch_indices = c.patch_indices};
      memcpy(&push[RG_TESS_BLOCK / 4], &p, sizeof(p));
      r->ubo[0] = (uint8_t *)push, r->ubo_size[0] = sizeof(push), r->size[0] = 1;
      for (int inst = c.base; inst < c.base + c.instances; inst++)
         for (int n = c.start; n < c.start + c.count; n++) {
            const uint32_t numbers[4] = {n, inst, c.base, 0};
            memcpy(r->in, numbers, 16);
            memset(r->ssbo, 0, sizeof(r->ssbo));
            r->ssbo[0] = factors[c.quad], r->ssbo_size[0] = 4096;
            r->ssbo[1] = (uint8_t *)patches, r->ssbo_size[1] = c.patch_indices ? 256 : 0;
            if (!nir_run_grid(r, hs, 1)) {
               fprintf(stderr, "tess: control shader: %s\n", r->error);
               return 1;
            }
            if (!(r->level[0][0] > 0))
               continue;
            for (int i = 0; i < 3 + c.quad; i++)
               if (r->level[0][i] != r->level[0][0] || (r->level[1][0] != r->level[0][0]) || (c.quad && r->level[1][1] != r->level[0][0])) {
                  fprintf(stderr, "tess: case %d patch %d: factors not all alike\n", k, n);
                  return 1;
               }
            memcpy(r->in, r->out, 16);
            r->ssbo[1] = NULL;
            uint8_t *mine = records + (size_t)k * TESS_RECORDS * 128;
            r->ssbo[0] = mine, r->ssbo_size[0] = TESS_RECORDS * 128;
            for (int i = 0; i < 5; i++)
               r->ssbo[5 + i] = points[i], r->ssbo_size[5 + i] = 4096;
            if (c.index_bytes)
               r->ssbo[31] = idx[c.index_bytes / 4], r->ssbo_size[31] = 1024;
            if (!nir_run_grid(r, ds, 1)) {
               fprintf(stderr, "tess: domain shader: %s\n", r->error);
               return 1;
            }
            const float level = ceilf(r->level[0][0]); /* (integer spacing: the hardware rounds up) */
            memcpy(mine + ((inst * 16 + r->out[0]) % TESS_RECORDS) * 128 + 108, &level, 4);
         }
   }
   return rg_air_write_file(out, records, (size_t)TESS_CASES * TESS_RECORDS * 128, NULL, 0) ? 0 : 1;
}
#endif

int
main(int argc, char **argv)
{
   unsigned jobs = 8, limit = 180, n = 0, cap = 0;
   const char *out = NULL, *only = getenv("OFFLINE_ONLY");
   struct item *items = NULL;
   int a = 1;
   for (; a < argc && argv[a][0] == '-' && a + 1 < argc; a += 2) {
      if (argv[a][1] == 'j')
         jobs = MAX2(atoi(argv[a + 1]), 1);
      else if (argv[a][1] == 't')
         limit = atoi(argv[a + 1]);
      else if (argv[a][1] == 'o')
         out = argv[a + 1];
      else if (argv[a][1] == 'b')
         bcdir = argv[a + 1];
   }
   if (a < argc && !strcmp(argv[a], "warm")) {
      setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
      return nmb_air_warm(a + 1 < argc ? atoi(argv[a + 1]) : 4);
   }
   if (a < argc && !strcmp(argv[a], "formats")) {
      setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
      setenv("RELISH_NO_SHADER_CACHE", "1", 1);
      rg_device *dev = rg_device_create();
      printf("MTLVertexFormat: what a fetch gives (0 floats, 1 uint, 2 int, -1 not possible)\n");
      for (unsigned f = 1; f < 56; f++)
         if (f != 43 && f != 44)
            printf(" %u:%d", f, rg_vertex_format_class(dev, f));
      printf("\nMTLPixelFormat: r drawn to, b blended, s sampled, i image\n");
      for (unsigned f = 1; f < 600; f++) {
         const enum pipe_format pf = mtl_format(f);
         if (pf == PIPE_FORMAT_NONE)
            continue;
         struct pipe_screen *sc = dev->screen;
#define CAN(b) sc->is_format_supported(sc, pf, PIPE_TEXTURE_2D, 0, 0, b)
         printf(" %u:%s%s%s%s", f, CAN(PIPE_BIND_RENDER_TARGET) ? "r" : "", CAN(PIPE_BIND_RENDER_TARGET | PIPE_BIND_BLENDABLE) ? "b" : "",
                CAN(PIPE_BIND_SAMPLER_VIEW) ? "s" : "", CAN(PIPE_BIND_SHADER_IMAGE) ? "i" : "");
      }
      printf("\n");
      return 0;
   }
   if (a + 1 < argc && !strcmp(argv[a], "reflect")) {
      /* every function's `reflection:` with all its constants 0: PATH, number, name, JSON (or ERR why) */
      for (a++; a < argc; a++) {
         void *lm = ralloc_context(NULL);
         size_t size = 0;
         uint8_t *d = rg_air_read_all(argv[a], &size);
         struct air_metallib lib;
         const char *err = NULL;
         if (!d || !air_metallib_parse(lm, d, size, &lib, &err))
            continue;
         for (unsigned i = 0; i < lib.num_functions; i++) {
            if (lib.functions[i].type < 0 || lib.functions[i].type > 2)
               continue;
            void *fm = ralloc_context(lm);
            const uint8_t *bc = lib.functions[i].bitcode;
            size_t n = lib.functions[i].bitcode_size;
            rg_air_unwrap(&bc, &n);
            struct air_constant_value *fc = NULL;
            const unsigned nfc = air_module_function_constants(fm, bc, n, &fc);
            rg_air_const *k = rzalloc_array(fm, rg_air_const, 2 * nfc + 1);
            for (unsigned c = 0; c < nfc; c++) {
               k[2 * c] = (rg_air_const){.index = fc[c].index, .supplied = 1};
               k[2 * c + 1] = (rg_air_const){.index = fc[c].index | RG_AIR_CONST_HI, .supplied = 1};
            }
            const rg_air_stage_in in = {.bc = bc, .size = n, .entry = lib.functions[i].name, .consts = k, .nconsts = 2 * nfc};
            char why[400] = "";
            char *json = rg_air_reflect(&in, why, sizeof(why));
            printf("%s\t%u\t%s\t%s%s\n", argv[a], i, lib.functions[i].name, json ? "" : "ERR ", json ? json : why);
            free(json);
            ralloc_free(fm);
         }
         ralloc_free(lm);
         free(d);
      }
      return 0;
   }
#if RELISH_TESS
   if (a + 2 < argc && !strcmp(argv[a], "tess")) {
      setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
      setenv("RELISH_NO_SHADER_CACHE", "1", 1);
      rg_warming = true;
      return run_tess(argv[a + 1], argv[a + 2]);
   }
#endif
   if (a + 1 < argc && !strcmp(argv[a], "recipes")) {
      for (a++; a < argc; a++)
         list_recipe(argv[a]);
      return 0;
   }
   if (a + 1 < argc && (!strcmp(argv[a], "pixels") || !strcmp(argv[a], "vertices") || !strcmp(argv[a], "kernels"))) {
      const bool vertices = argv[a][0] == 'v', kernels = argv[a][0] == 'k';
      setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
      setenv("RELISH_NO_SHADER_CACHE", "1", 1);
      unsigned live = 0;
      for (a++; a < argc; a++) {
         if (live == jobs) {
            wait(NULL);
            live--;
         }
         fflush(NULL);
         if (fork() == 0) {
            alarm(60);
            rg_warming = true;
            (kernels ? run_kernels : vertices ? run_vertices : run_pixels)(rg_device_create(), argv[a]);
            fflush(NULL);
            _exit(0);
         }
         live++;
      }
      while (wait(NULL) > 0)
         ;
      return 0;
   }
   if (a + 2 < argc && !strcmp(argv[a], "run")) {
      const struct item it = {.path = argv[a + 1], .id = "run"};
      run_out = argv[a + 2];
      run_item(&it, 2);
      return run_status;
   }
   void *mem = ralloc_context(NULL);
   for (; a < argc; a++) {
      const char *base = strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a], *ext = strrchr(base, '.');
      if (!ext)
         continue;
      struct air_metallib lib = {0};
      const char *err = NULL;
      const bool is_lib = !strcmp(ext, ".metallib");
      if (is_lib) {
         size_t size = 0;
         uint8_t *d = rg_air_read_all(argv[a], &size);
         if (!d || !air_metallib_parse(mem, d, size, &lib, &err)) {
            fprintf(stderr, "%s: %s\n", argv[a], err ? err : "unreadable");
            continue;
         }
      }
      for (unsigned i = 0; i < (is_lib ? lib.num_functions : 1); i++) {
         if (is_lib && (lib.functions[i].type < 0 || lib.functions[i].type > 2))
            continue;
         if (n == cap)
            items = realloc(items, (cap = cap ? cap * 2 : 1024) * sizeof(*items));
         struct item *it = &items[n];
         memset(it, 0, sizeof(*it));
         it->path = argv[a];
         if (is_lib) {
            it->bc = lib.functions[i].bitcode;
            it->size = lib.functions[i].bitcode_size;
            it->name = lib.functions[i].name;
            it->type = lib.functions[i].type;
            unsigned char k[BLAKE3_KEY_LEN];
            char hex[BLAKE3_HEX_LEN];
            _mesa_blake3_compute(it->bc, it->size, k);
            _mesa_blake3_format(hex, k);
            snprintf(it->id, sizeof(it->id), "%.24s", hex);
            bool dup = false;
            for (unsigned q = 0; q < n && !dup; q++)
               dup = items[q].bc && !strcmp(items[q].id, it->id);
            if (dup || (only && strcmp(only, it->name)))
               continue;
         } else {
            snprintf(it->id, sizeof(it->id), "%.*s", strcmp(ext, ".test") ? 24 : 60, base);
         }
         n++;
      }
   }
   int fd = out ? open(out, O_CREAT | O_TRUNC | O_WRONLY | O_APPEND, 0644) : 1;
   if (fd < 0) {
      perror(out);
      return 1;
   }
   pid_t *pid = calloc(jobs, sizeof(*pid));
   unsigned *what = calloc(jobs, sizeof(*what)), next = 0, live = 0;
   while (next < n || live) {
      while (live < jobs && next < n) {
         unsigned s = 0;
         while (pid[s])
            s++;
         fflush(NULL);
         pid_t p = fork();
         if (p == 0) {
            if (!getenv("OFFLINE_NOTES") && !getenv("OFFLINE_DISASM"))
               (void)!freopen("/dev/null", "w", stderr);
            alarm(limit);
            run_item(&items[next], fd);
            fflush(NULL);
            _exit(0);
         }
         pid[s] = p;
         what[s] = next++;
         live++;
         if (next % 500 == 0)
            fprintf(stderr, "%u of %u\n", next, n);
      }
      int status = 0;
      pid_t p = wait(&status);
      for (unsigned s = 0; s < jobs; s++) {
         if (pid[s] != p || p <= 0)
            continue;
         const struct item *it = &items[what[s]];
         if (WIFSIGNALED(status)) {
            char why[60];
            snprintf(why, sizeof(why), "signal %d", WTERMSIG(status));
            report(fd, it->id, it->bc ? "library" : "recipe", it->name ? it->name : "?",
                   WTERMSIG(status) == SIGALRM ? "timeout" : "crashed", "", why);
         }
         pid[s] = 0;
         live--;
      }
   }
   fprintf(stderr, "%u items\n", n);
   return 0;
}
