/*
 * Runs a kernel's NIR on the CPU, one thread after the other: for comparing what the AIR frontend and relish_gallium.c make of a
 * kernel with what Metal computes (relish-offline run, tools/offline/tests/values.sh). Arithmetic is NIR's own constant folding.
 * Threadgroup memory without barriers (each thread sees what those before it left), atomics on buffers.
 * No barriers, no SIMD-group functions, no textures: an instruction it does not know ends the run with its name.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#pragma once
#include "nir_constant_expressions.h"

/* a texture whose texels lie on a ramp: base + x * gx + y * gy + layer * gz (pixels.py makes the same one for Metal) */
struct nr_texture {
   bool there;
   int w, h, layers;
   float base[4], gx[4], gy[4], gz[4];
};
struct nr_sampler { /* enum air_sampler_address, linear or nearest */
   int address[3];
   bool linear;
};
/* 32 derivatives a level deep: what each asks for is kept for the four pixels of a quad, and the quad is run again until they stay the same */
#define NR_DERIVS 4096

struct nir_run {
   uint8_t *ubo[16], *ssbo[32];
   uint32_t ubo_size[16], ssbo_size[32];
   uint32_t group[3], local[3], size[3];
   uint32_t in[4], out[4]; /* 416: a patch's numbers into a control or domain shader, and out of the control shader */
   float coord[3], level[2][4];
   nir_const_value (*v)[NIR_MAX_VEC_COMPONENTS]; /* by def index */
   uint8_t scratch[65536], shared[32768];
   const uint8_t *constant;
   uint32_t constant_size;
   /* a fragment: its varyings by slot, 32 bits each; textures; samplers; what it writes */
   nir_function_impl *impl;
   nir_const_value local_memory[1024][4];
   bool fragment, gone;
   bool vertex; /* its attributes (32 bits each) by location, what it writes by slot, vertex and instance number */
   uint32_t attr[32][4], number[2];
   uint32_t vary[64][4], color[8][4], held[8][4];
   uint8_t wrote[8];
   float at[4];
   int pixel;
   struct nr_texture tex[32];
   struct nr_sampler smp[16];
   unsigned nderiv;
   float (*deriv)[4][4]; /* [occurrence][pixel][component] */
   float (*known)[4][4]; /* the round before */
   char error[200];
   enum { NR_NEXT, NR_BREAK, NR_CONTINUE, NR_HALT } jump;
};

static uint64_t
nr_uint(struct nir_run *r, nir_src s, unsigned c)
{
   return nir_const_value_as_uint(r->v[s.ssa->index][c], s.ssa->bit_size);
}

static void
nr_load(struct nir_run *r, nir_def *d, const uint8_t *from, uint64_t size, uint64_t off)
{
   for (unsigned c = 0; c < d->num_components; c++) {
      const unsigned bytes = d->bit_size / 8;
      uint64_t x = 0;
      if (from && off + (c + 1) * bytes <= size)
         memcpy(&x, from + off + c * bytes, bytes);
      r->v[d->index][c] = nir_const_value_for_raw_uint(x, d->bit_size);
   }
}

static void
nr_store(struct nir_run *r, nir_src val, unsigned mask, uint8_t *to, uint64_t size, uint64_t off)
{
   const unsigned bytes = val.ssa->bit_size / 8;
   for (unsigned c = 0; c < val.ssa->num_components; c++) {
      const uint64_t x = nr_uint(r, val, c);
      if ((mask & (1u << c)) && to && off + (c + 1) * bytes <= size)
         memcpy(to + off + c * bytes, &x, bytes);
   }
}

static int
nr_wrap(int i, int n, int mode, bool *border)
{
   if (i >= 0 && i < n)
      return i;
   switch (mode) {
   case AIR_SAMPLER_REPEAT: return ((i % n) + n) % n;
   case AIR_SAMPLER_MIRRORED_REPEAT: { const int k = ((i % (2 * n)) + 2 * n) % (2 * n); return k < n ? k : 2 * n - 1 - k; }
   case AIR_SAMPLER_CLAMP_TO_ZERO:
   case AIR_SAMPLER_CLAMP_TO_BORDER: *border = true; return 0;
   default: return i < 0 ? 0 : n - 1;
   }
}

static void
nr_texel(const struct nr_texture *t, const struct nr_sampler *s, int x, int y, int layer, float out[4])
{
   bool border = false;
   const int mode0 = s ? s->address[0] : AIR_SAMPLER_CLAMP_TO_ZERO, mode1 = s ? s->address[1] : AIR_SAMPLER_CLAMP_TO_ZERO;
   x = nr_wrap(x, t->w, mode0, &border), y = nr_wrap(y, t->h, mode1, &border);
   layer = CLAMP(layer, 0, t->layers - 1);
   for (int c = 0; c < 4; c++)
      out[c] = border || !t->there ? 0 : t->base[c] + x * t->gx[c] + y * t->gy[c] + layer * t->gz[c];
}

static bool
nr_tex(struct nir_run *r, nir_tex_instr *t)
{
   const struct nr_texture *tx = &r->tex[t->texture_index & 31];
   const struct nr_sampler *sm = &r->smp[t->sampler_index & 15];
   float at[4] = {0};
   int off[3] = {0}, whole[4] = {0};
   for (unsigned i = 0; i < t->num_srcs; i++) {
      nir_src s = t->src[i].src;
      for (unsigned c = 0; c < s.ssa->num_components && c < 4; c++) {
         const nir_const_value v = r->v[s.ssa->index][c];
         if (t->src[i].src_type == nir_tex_src_coord)
            at[c] = nir_const_value_as_float(v, s.ssa->bit_size), whole[c] = (int)nir_const_value_as_int(v, s.ssa->bit_size);
         else if (t->src[i].src_type == nir_tex_src_offset && c < 3)
            off[c] = (int)nir_const_value_as_int(v, s.ssa->bit_size);
         else if (t->src[i].src_type == nir_tex_src_comparator || t->src[i].src_type == nir_tex_src_projector) {
            snprintf(r->error, sizeof(r->error), "a depth comparison");
            return false;
         }
      }
   }
   float out[4] = {0};
   const bool three = t->sampler_dim == GLSL_SAMPLER_DIM_3D, flat = t->sampler_dim == GLSL_SAMPLER_DIM_1D;
   if (t->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      snprintf(r->error, sizeof(r->error), "a cube");
      return false;
   }
   switch (t->op) {
   case nir_texop_txs: {
      const int n[3] = {tx->w, flat ? tx->layers : tx->h, tx->layers};
      for (unsigned c = 0; c < t->def.num_components; c++)
         r->v[t->def.index][c] = nir_const_value_for_int(c < 3 ? n[c] : 0, t->def.bit_size);
      return true;
   }
   case nir_texop_query_levels:
      r->v[t->def.index][0] = nir_const_value_for_int(1, t->def.bit_size);
      return true;
   case nir_texop_txf:
      nr_texel(tx, NULL, whole[0] + off[0], flat ? 0 : whole[1] + off[1], three || t->is_array ? whole[flat ? 1 : 2] : 0, out);
      break;
   case nir_texop_tex: case nir_texop_txl: case nir_texop_txb: case nir_texop_txd: case nir_texop_tg4: {
      const float x = at[0] * tx->w + off[0], y = flat ? 0.5f : at[1] * tx->h + off[1];
      const float z = three ? at[2] * tx->layers - 0.5f : t->is_array ? floorf(at[flat ? 1 : 2] + 0.5f) : 0;
      const bool linear = sm->linear || t->op == nir_texop_tg4;
      const int ix = (int)floorf(linear ? x - 0.5f : x), iy = (int)floorf(linear ? y - 0.5f : y), iz = (int)floorf(z);
      const float fx = linear ? x - 0.5f - ix : 0, fy = linear ? y - 0.5f - iy : 0, fz = three && linear ? z - iz : 0;
      float p[2][4][4];
      for (int k = 0; k < 2; k++)
         for (int q = 0; q < 4; q++)
            nr_texel(tx, sm, ix + (q & 1), iy + (q >> 1), three && !linear ? (int)floorf(at[2] * tx->layers) : iz + k, p[k][q]);
      if (t->op == nir_texop_tg4) {
         const int order[4] = {2, 3, 1, 0};
         for (int c = 0; c < 4; c++)
            out[c] = p[0][order[c]][t->component];
      } else
         for (int c = 0; c < 4; c++) {
            float l[2];
            for (int k = 0; k < 2; k++)
               l[k] = (p[k][0][c] * (1 - fx) + p[k][1][c] * fx) * (1 - fy) + (p[k][2][c] * (1 - fx) + p[k][3][c] * fx) * fy;
            out[c] = l[0] * (1 - fz) + l[1] * fz;
         }
      break;
   }
   default:
      snprintf(r->error, sizeof(r->error), "a texture operation %u", t->op);
      return false;
   }
   const bool flt = nir_alu_type_get_base_type(t->dest_type) == nir_type_float;
   for (unsigned c = 0; c < t->def.num_components; c++)
      r->v[t->def.index][c] = flt ? nir_const_value_for_float(c < 4 ? out[c] : 0, t->def.bit_size) : nir_const_value_for_int(c < 4 ? (int)out[c] : 0, t->def.bit_size);
   return true;
}

/* what only a fragment shader has; 0: not that, -1: an error */
static int
nr_fragment(struct nir_run *r, nir_intrinsic_instr *in)
{
   nir_def *d = &in->def;
   switch (in->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_load_sample_id:
      memset(r->v[d->index], 0, sizeof(*r->v));
      return 1;
   case nir_intrinsic_load_front_face:
      r->v[d->index][0] = nir_const_value_for_raw_uint(d->bit_size == 1 ? 1 : ~0ull >> (64 - d->bit_size), d->bit_size);
      return 1;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      const unsigned loc = nir_intrinsic_io_semantics(in).location + nr_uint(r, in->src[in->intrinsic == nir_intrinsic_load_input ? 0 : 1], 0);
      for (unsigned c = 0; c < d->num_components; c++) {
         const uint32_t x = r->vary[loc & 63][(nir_intrinsic_component(in) + c) & 3];
         r->v[d->index][c] = d->bit_size == 32 ? nir_const_value_for_raw_uint(x, 32) : nir_const_value_for_float(uif(x), d->bit_size);
      }
      return 1;
   }
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_frag_coord_xy:
      for (unsigned c = 0; c < d->num_components; c++)
         r->v[d->index][c] = nir_const_value_for_float(r->at[c], d->bit_size);
      return 1;
   case nir_intrinsic_load_frag_coord_z:
   case nir_intrinsic_load_frag_coord_w:
      r->v[d->index][0] = nir_const_value_for_float(r->at[in->intrinsic == nir_intrinsic_load_frag_coord_z ? 2 : 3], d->bit_size);
      return 1;
   case nir_intrinsic_ddx: case nir_intrinsic_ddx_fine: case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy: case nir_intrinsic_ddy_fine: case nir_intrinsic_ddy_coarse: {
      if (r->nderiv == NR_DERIVS) {
         snprintf(r->error, sizeof(r->error), "too many derivatives");
         return -1;
      }
      const bool x = in->intrinsic == nir_intrinsic_ddx || in->intrinsic == nir_intrinsic_ddx_fine || in->intrinsic == nir_intrinsic_ddx_coarse;
      const unsigned k = r->nderiv++, far = x ? 1 : 2;
      for (unsigned c = 0; c < d->num_components; c++) {
         r->deriv[k][r->pixel][c] = nir_const_value_as_float(r->v[in->src[0].ssa->index][c], in->src[0].ssa->bit_size);
         r->v[d->index][c] = nir_const_value_for_float(r->known[k][r->pixel | far][c] - r->known[k][r->pixel & ~far][c], d->bit_size);
      }
      return 1;
   }
   case nir_intrinsic_demote: case nir_intrinsic_terminate:
      r->gone = true;
      return 1;
   case nir_intrinsic_demote_if: case nir_intrinsic_terminate_if:
      r->gone |= nr_uint(r, in->src[0], 0) != 0;
      return 1;
   case nir_intrinsic_load_output: {
      const int rt = nir_intrinsic_io_semantics(in).location - FRAG_RESULT_DATA0;
      for (unsigned c = 0; c < d->num_components; c++)
         r->v[d->index][c] = nir_const_value_for_float(rt >= 0 && rt < 8 ? uif(r->held[rt][(nir_intrinsic_component(in) + c) & 3]) : 0, d->bit_size);
      return 1;
   }
   case nir_intrinsic_store_output: {
      const int loc = nir_intrinsic_io_semantics(in).location, rt = loc == FRAG_RESULT_COLOR ? 0 : loc - FRAG_RESULT_DATA0;
      if (rt < 0 || rt > 7)
         return 1;
      const bool flt = nir_alu_type_get_base_type(nir_intrinsic_src_type(in)) == nir_type_float;
      for (unsigned c = 0; c < in->src[0].ssa->num_components; c++) {
         const unsigned to = (nir_intrinsic_component(in) + c) & 3;
         if (!(nir_intrinsic_write_mask(in) & (1u << c)))
            continue;
         const nir_const_value v = r->v[in->src[0].ssa->index][c];
         r->color[rt][to] = flt ? fui((float)nir_const_value_as_float(v, in->src[0].ssa->bit_size)) : (uint32_t)nir_const_value_as_uint(v, in->src[0].ssa->bit_size);
         r->wrote[rt] |= 1u << to;
      }
      return 1;
   }
   default:
      return 0;
   }
}

static bool
nr_intrinsic(struct nir_run *r, nir_intrinsic_instr *in)
{
   nir_def *d = &in->def;
   if (in->intrinsic == nir_intrinsic_load_deref || in->intrinsic == nir_intrinsic_store_deref) {
      const uint32_t at = r->v[in->src[0].ssa->index][0].u32;
      const bool load = in->intrinsic == nir_intrinsic_load_deref;
      const unsigned n = load ? d->num_components : in->src[1].ssa->num_components;
      if (at >= 1024 || n > 4) {
         snprintf(r->error, sizeof(r->error), "local memory past what there is");
         return false;
      }
      for (unsigned c = 0; c < n; c++)
         if (load)
            r->v[d->index][c] = r->local_memory[at][c];
         else if (nir_intrinsic_write_mask(in) & (1u << c))
            r->local_memory[at][c] = r->v[in->src[1].ssa->index][c];
      return true;
   }
   if (r->vertex) {
      switch (in->intrinsic) {
      case nir_intrinsic_load_input:
         for (unsigned c = 0; c < d->num_components; c++) {
            const uint32_t x = r->attr[(nir_intrinsic_io_semantics(in).location - VERT_ATTRIB_GENERIC0) & 31][(nir_intrinsic_component(in) + c) & 3];
            r->v[d->index][c] = d->bit_size == 32 ? nir_const_value_for_raw_uint(x, 32) : nir_const_value_for_float(uif(x), d->bit_size);
         }
         return true;
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_vertex_id_zero_base: r->v[d->index][0] = nir_const_value_for_raw_uint(r->number[0], d->bit_size); return true;
      case nir_intrinsic_load_instance_id: r->v[d->index][0] = nir_const_value_for_raw_uint(r->number[1], d->bit_size); return true;
      case nir_intrinsic_load_first_vertex:
      case nir_intrinsic_load_base_vertex:
      case nir_intrinsic_load_base_instance: r->v[d->index][0] = nir_const_value_for_raw_uint(0, d->bit_size); return true;
      case nir_intrinsic_store_output: {
         const unsigned loc = nir_intrinsic_io_semantics(in).location & 63;
         for (unsigned c = 0; c < in->src[0].ssa->num_components; c++)
            if (nir_intrinsic_write_mask(in) & (1u << c))
               r->vary[loc][(nir_intrinsic_component(in) + c) & 3] = in->src[0].ssa->bit_size == 32 ? (uint32_t)nr_uint(r, in->src[0], c)
                                                                       : fui((float)nir_const_value_as_float(r->v[in->src[0].ssa->index][c], in->src[0].ssa->bit_size));
         return true;
      }
      default: break;
      }
   }
   if (r->fragment) {
      const int did = nr_fragment(r, in);
      if (did)
         return did > 0;
   }
   uint32_t three[3];
   switch (in->intrinsic) {
   case nir_intrinsic_load_ubo_vec4: { /* (as ir3 has them: in vectors of four, from a component on) */
      const unsigned b = nr_uint(r, in->src[0], 0);
      nr_load(r, d, b < 16 ? r->ubo[b] : NULL, b < 16 ? r->ubo_size[b] : 0,
              16 * (uint64_t)(uint32_t)(nr_uint(r, in->src[1], 0) + nir_intrinsic_base(in)) + nir_intrinsic_component(in) * d->bit_size / 8);
      return true;
   }
   case nir_intrinsic_load_ubo: {
      const unsigned b = nr_uint(r, in->src[0], 0);
      nr_load(r, d, b < 16 ? r->ubo[b] : NULL, b < 16 ? r->ubo_size[b] : 0, nr_uint(r, in->src[1], 0));
      return true;
   }
   case nir_intrinsic_load_ssbo: {
      const unsigned b = nr_uint(r, in->src[0], 0);
      nr_load(r, d, b < 32 ? r->ssbo[b] : NULL, b < 32 ? r->ssbo_size[b] : 0, nr_uint(r, in->src[1], 0));
      return true;
   }
   case nir_intrinsic_store_ssbo: {
      const unsigned b = nr_uint(r, in->src[1], 0);
      nr_store(r, in->src[0], nir_intrinsic_write_mask(in), b < 32 ? r->ssbo[b] : NULL, b < 32 ? r->ssbo_size[b] : 0, nr_uint(r, in->src[2], 0));
      return true;
   }
   case nir_intrinsic_load_shared:
      nr_load(r, d, r->shared, sizeof(r->shared), nir_intrinsic_base(in) + nr_uint(r, in->src[0], 0));
      return true;
   case nir_intrinsic_store_shared:
      nr_store(r, in->src[0], nir_intrinsic_write_mask(in), r->shared, sizeof(r->shared), nir_intrinsic_base(in) + nr_uint(r, in->src[1], 0));
      return true;
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap: {
      const unsigned b = nr_uint(r, in->src[0], 0);
      const uint64_t off = nr_uint(r, in->src[1], 0);
      const uint32_t v = nr_uint(r, in->src[2], 0);
      uint32_t old;
      if (d->bit_size != 32 || b >= 32 || !r->ssbo[b] || off + 4 > r->ssbo_size[b])
         break;
      memcpy(&old, r->ssbo[b] + off, 4);
      uint32_t now = old;
      switch (nir_intrinsic_atomic_op(in)) {
      case nir_atomic_op_iadd: now = old + v; break;
      case nir_atomic_op_umax: now = MAX2(old, v); break;
      case nir_atomic_op_xchg: now = v; break;
      case nir_atomic_op_cmpxchg: now = old == v ? (uint32_t)nr_uint(r, in->src[3], 0) : old; break;
      default: snprintf(r->error, sizeof(r->error), "an atomic operation"); return false;
      }
      memcpy(r->ssbo[b] + off, &now, 4);
      r->v[d->index][0] = nir_const_value_for_raw_uint(old, 32);
      return true;
   }
   case nir_intrinsic_load_constant:
      nr_load(r, d, r->constant, r->constant_size, nir_intrinsic_base(in) + nr_uint(r, in->src[0], 0));
      return true;
   case nir_intrinsic_load_scratch:
      nr_load(r, d, r->scratch, sizeof(r->scratch), nr_uint(r, in->src[0], 0));
      return true;
   case nir_intrinsic_store_scratch:
      nr_store(r, in->src[0], nir_intrinsic_write_mask(in), r->scratch, sizeof(r->scratch), nr_uint(r, in->src[1], 0));
      return true;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input: {
      const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
      if (sem.location != VARYING_SLOT_PATCH0 && sem.location != VARYING_SLOT_VAR0)
         break;
      for (unsigned c = 0; c < d->num_components; c++)
         r->v[d->index][c] = nir_const_value_for_raw_uint(r->in[(nir_intrinsic_component(in) + c) & 3], 32);
      return true;
   }
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_tess_coord_xy:
      for (unsigned c = 0; c < d->num_components; c++)
         r->v[d->index][c] = nir_const_value_for_float(r->coord[c], 32);
      return true;
   case nir_intrinsic_store_output: {
      const unsigned loc = nir_intrinsic_io_semantics(in).location, at = nir_intrinsic_component(in);
      for (unsigned c = 0; c < in->src[0].ssa->num_components; c++) {
         if (!(nir_intrinsic_write_mask(in) & (1u << c)))
            continue;
         const uint32_t x = nr_uint(r, in->src[0], c);
         if (loc == VARYING_SLOT_PATCH0)
            r->out[(at + c) & 3] = x;
         else if (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER)
            memcpy(&r->level[loc == VARYING_SLOT_TESS_LEVEL_INNER][(at + c) & 3], &x, 4);
      }
      return true;
   }
   case nir_intrinsic_load_workgroup_id: memcpy(three, r->group, 12); break;
   case nir_intrinsic_load_local_invocation_id: memcpy(three, r->local, 12); break;
   case nir_intrinsic_load_workgroup_size: memcpy(three, r->size, 12); break;
   case nir_intrinsic_load_local_invocation_index:
      three[0] = r->local[0] + r->size[0] * (r->local[1] + r->size[1] * r->local[2]);
      break;
   default:
      snprintf(r->error, sizeof(r->error), "%s", nir_intrinsic_infos[in->intrinsic].name);
      return false;
   }
   for (unsigned c = 0; c < d->num_components && c < 3; c++)
      r->v[d->index][c] = nir_const_value_for_raw_uint(three[c], d->bit_size);
   return true;
}

static bool
nr_block(struct nir_run *r, nir_block *b, nir_block *from)
{
   nir_const_value (*in)[NIR_MAX_VEC_COMPONENTS] = NULL;
   unsigned n = 0;
   nir_foreach_phi (phi, b) { /* all read before any is written */
      in = realloc(in, (n + 1) * sizeof(*in));
      nir_foreach_phi_src (s, phi)
         if (s->pred == from)
            memcpy(in[n], r->v[s->src.ssa->index], sizeof(*in));
      n++;
   }
   n = 0;
   nir_foreach_phi (phi, b)
      memcpy(r->v[phi->def.index], in[n++], sizeof(*in));
   free(in);
   nir_foreach_instr (instr, b) {
      switch (instr->type) {
      case nir_instr_type_phi:
         break;
      case nir_instr_type_undef:
         memset(r->v[nir_instr_as_undef(instr)->def.index], 0, sizeof(*r->v));
         break;
      case nir_instr_type_load_const: {
         nir_load_const_instr *k = nir_instr_as_load_const(instr);
         memcpy(r->v[k->def.index], k->value, k->def.num_components * sizeof(nir_const_value));
         break;
      }
      case nir_instr_type_alu: {
         nir_alu_instr *a = nir_instr_as_alu(instr);
         const nir_op_info *oi = &nir_op_infos[a->op];
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS], *srcs[NIR_ALU_MAX_INPUTS];
         unsigned bits = 0;
         for (unsigned i = 0; i < oi->num_inputs; i++) {
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(a, i); c++)
               src[i][c] = r->v[a->src[i].src.ssa->index][a->src[i].swizzle[c]];
            srcs[i] = src[i];
            if (!nir_alu_type_get_type_size(oi->input_types[i]))
               bits = a->src[i].src.ssa->bit_size;
         }
         if (!nir_alu_type_get_type_size(oi->output_type))
            bits = bits ? bits : a->def.bit_size;
         nir_component_mask_t poison = 0;
         nir_eval_const_opcode(a->op, r->v[a->def.index], &poison, a->def.num_components, bits ? bits : 32, srcs, 0);
         break;
      }
      case nir_instr_type_intrinsic:
         if (!nr_intrinsic(r, nir_instr_as_intrinsic(instr)))
            return false;
         break;
      case nir_instr_type_deref: { /* a local array or struct: its place, in vectors of four */
         nir_deref_instr *f = nir_instr_as_deref(instr);
         uint32_t at = 0;
         if (f->deref_type == nir_deref_type_var) {
            nir_foreach_function_temp_variable (v, r->impl) {
               if (v == f->var)
                  break;
               at += glsl_count_vec4_slots(v->type, false, true);
            }
         } else {
            const nir_deref_instr *up = nir_deref_instr_parent(f);
            at = r->v[f->parent.ssa->index][0].u32;
            if (f->deref_type == nir_deref_type_array)
               at += nr_uint(r, f->arr.index, 0) * glsl_count_vec4_slots(f->type, false, true);
            else if (f->deref_type == nir_deref_type_struct)
               for (unsigned i = 0; i < f->strct.index; i++)
                  at += glsl_count_vec4_slots(glsl_get_struct_field(up->type, i), false, true);
         }
         r->v[f->def.index][0].u32 = at;
         break;
      }
      case nir_instr_type_tex:
         if (!nr_tex(r, nir_instr_as_tex(instr)))
            return false;
         break;
      case nir_instr_type_jump:
         switch (nir_instr_as_jump(instr)->type) {
         case nir_jump_break: r->jump = NR_BREAK; break;
         case nir_jump_continue: r->jump = NR_CONTINUE; break;
         default: r->jump = NR_HALT; break;
         }
         return true;
      default:
         snprintf(r->error, sizeof(r->error), "an instruction of type %u", instr->type);
         return false;
      }
   }
   return true;
}

/* *last: the block left last, which the next block's phis ask for */
static bool
nr_list(struct nir_run *r, struct exec_list *list, nir_block **last)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *b = nir_cf_node_as_block(node);
         if (!nr_block(r, b, *last))
            return false;
         *last = b;
      } else if (node->type == nir_cf_node_if) {
         nir_if *f = nir_cf_node_as_if(node);
         if (!nr_list(r, nr_uint(r, f->condition, 0) ? &f->then_list : &f->else_list, last))
            return false;
      } else {
         nir_loop *l = nir_cf_node_as_loop(node);
         for (unsigned rounds = 0;; rounds++) {
            if (rounds > 1000000 || nir_loop_has_continue_construct(l)) {
               snprintf(r->error, sizeof(r->error), "a loop that does not end");
               return false;
            }
            if (!nr_list(r, &l->body, last))
               return false;
            if (r->jump == NR_BREAK) {
               r->jump = NR_NEXT;
               break;
            }
            if (r->jump == NR_HALT)
               return true;
            r->jump = NR_NEXT;
         }
      }
      if (r->jump != NR_NEXT)
         return true;
   }
   return true;
}

/* `threads` threads in groups of size[0]; false: r->error says what it does not know */
static bool
nir_run_grid(struct nir_run *r, nir_shader *nir, uint32_t threads)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);
   r->impl = impl;
   r->v = calloc(impl->ssa_alloc + 1, sizeof(*r->v));
   r->constant = nir->constant_data;
   r->constant_size = nir->constant_data_size;
   bool ok = true;
   const bool backwards = getenv("NIR_BACKWARDS") != NULL; /* a result that changes with it depends on the order */
   for (uint32_t i = 0; i < threads && ok; i++) {
      const uint32_t t = backwards ? threads - 1 - i : i;
      r->group[0] = t / r->size[0];
      r->local[0] = t % r->size[0];
      r->jump = NR_NEXT;
      nir_block *last = NULL;
      ok = nr_list(r, &impl->body, &last);
   }
   free(r->v);
   return ok;
}

/* a quad of a fragment shader: set(r, pixel, data) gives each pixel its varyings; the colors of each to out */
static bool
nir_run_quad(struct nir_run *r, nir_shader *nir, void (*set)(struct nir_run *, int, void *), void *data, uint32_t out[4][8][4])
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);
   r->impl = impl;
   r->v = calloc(impl->ssa_alloc + 1, sizeof(*r->v));
   r->deriv = calloc(NR_DERIVS, sizeof(*r->deriv));
   r->known = calloc(NR_DERIVS, sizeof(*r->known));
   r->constant = nir->constant_data;
   r->constant_size = nir->constant_data_size;
   r->fragment = true;
   bool ok = true;
   for (int round = 0; round < 8 && ok; round++) {
      unsigned most = 0;
      for (int p = 0; p < 4 && ok; p++) {
         r->pixel = p, r->nderiv = 0, r->gone = false, r->jump = NR_NEXT;
         memcpy(r->color, r->held, sizeof(r->color));
         set(r, p, data);
         nir_block *last = NULL;
         ok = nr_list(r, &impl->body, &last);
         memcpy(out[p], r->gone ? r->held : r->color, sizeof(r->color));
         most = MAX2(most, r->nderiv);
      }
      const bool same = !memcmp(r->deriv, r->known, most * sizeof(*r->deriv));
      memcpy(r->known, r->deriv, most * sizeof(*r->deriv));
      if (same)
         break;
   }
   free(r->v), free(r->deriv), free(r->known);
   return ok;
}
