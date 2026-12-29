/*
 * (relish 403) What a pipeline's `reflection:` says of a function's arguments, from its AIR metadata, as JSON: a list with, for each
 * argument that binds something, its name, type (MTLBindingType), access (MTLBindingAccess), index, whether it is used, and its
 * buffer (with the members of its struct), texture or threadgroup memory. Included by air_to_nir.c, which has read the module, its
 * constants and what its static initialisers make of them: an argument whose [[function_constant]] is false is left out, and an
 * index computed from constants is the computed one.
 *
 * What Metal answers was compared on macOS 27.2 for every function of its own libraries (README, 403).
 * A member in air.struct_type_info is [air.struct_type_info, node,] offset, size, length (0: no array), type name, name
 * [, air.indirect_argument, node or first id]; the last only in an argument buffer.
 *
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include "util/string_buffer.h"

struct air_reflect {
   struct air_ctx *c;
   struct _mesa_string_buffer *s;
   char why[200];
};

#define RJ(...) _mesa_string_buffer_printf(r->s, __VA_ARGS__)

static bool
rj_refuse(struct air_reflect *r, const char *what, const char *name)
{
   if (!r->why[0])
      snprintf(r->why, sizeof(r->why), "reflection: %s %s", what, name ? name : "(unnamed)");
   return false;
}

static void
rj_string(struct air_reflect *r, const char *s)
{
   RJ("\"");
   for (; s && *s; s++) {
      if (*s == '"' || *s == '\\')
         RJ("\\%c", *s);
      else if ((unsigned char)*s < 32)
         RJ("\\u%04x", *s);
      else
         RJ("%c", *s);
   }
   RJ("\"");
}

/* MTLDataType of a type as Metal's compiler spells it: a scalar with 1 to 4 components, a matrix, a packed vector (its unpacked type)
 * or a pixel type; 0: none of those */
static unsigned
rj_data_type(const char *name)
{
   static const struct { const char *name; uint8_t scalar, matrix; } types[] = {
      { "float", 3, 7 }, { "half", 16, 20 }, { "int", 29 }, { "uint", 33 }, { "short", 37 }, { "ushort", 41 }, { "char", 45 },
      { "uchar", 49 }, { "bool", 53 }, { "long", 81 }, { "ulong", 85 }, { "bfloat", 121 },
   };
   static const struct { const char *name; uint8_t type; } pixels[] = {
      { "r8unorm", 62 }, { "r8snorm", 63 }, { "r16unorm", 64 }, { "r16snorm", 65 }, { "rg8unorm", 66 }, { "rg8snorm", 67 },
      { "rg16unorm", 68 }, { "rg16snorm", 69 }, { "rgba8unorm", 70 }, { "srgba8unorm", 71 }, { "rgba8snorm", 72 },
      { "rgba16unorm", 73 }, { "rgba16snorm", 74 }, { "rgb10a2", 75 }, { "rg11b10f", 76 }, { "rgb9e5", 77 },
   };
   if (!name)
      return 0;
   if (!strncmp(name, "packed_", 7))
      name += 7;
   for (unsigned i = 0; i < ARRAY_SIZE(types); i++) {
      const size_t n = strlen(types[i].name);
      if (strncmp(name, types[i].name, n))
         continue;
      const char *t = name + n;
      if (!t[0])
         return types[i].scalar;
      if (t[0] < '2' || t[0] > '4')
         continue;
      if (!t[1])
         return types[i].scalar + t[0] - '1';
      if (types[i].matrix && t[1] == 'x' && t[2] >= '2' && t[2] <= '4' && !t[3])
         return types[i].matrix + 3 * (t[0] - '2') + t[2] - '2';
   }
   for (unsigned i = 0; i < ARRAY_SIZE(pixels); i++) {
      const size_t n = strlen(pixels[i].name);
      if (!strncmp(name, pixels[i].name, n) && name[n] == '<')
         return pixels[i].type;
   }
   return 0;
}

/* "array<texture2d<half, sample>, 3>" -> its element's name; anything else as it is */
static const char *
rj_element(struct air_reflect *r, const char *name)
{
   if (!name || strncmp(name, "array<", 6))
      return name;
   const char *end = strrchr(name, ',');
   return end ? ralloc_strndup(r->c->mem_ctx, name + 6, end - name - 6) : name;
}

/* a texture's type name: MTLTextureType, the data type of its texels, whether it is a depth texture */
static bool
rj_texture_type(struct air_reflect *r, const char *name, unsigned *type, unsigned *data, bool *depth)
{
   static const struct { const char *name; uint8_t type; } kinds[] = {
      { "1d", 0 }, { "1d_array", 1 }, { "2d", 2 }, { "2d_array", 3 }, { "2d_ms", 4 }, { "cube", 5 }, { "cube_array", 6 }, { "3d", 7 },
      { "2d_ms_array", 8 }, { "_buffer", 9 },
   };
   const char *open = name ? strchr(name, '<') : NULL;
   if (!open)
      return false;
   *depth = !strncmp(name, "depth", 5);
   if (!*depth && strncmp(name, "texture", 7))
      return false;
   const char *kind = name + (*depth ? 5 : 7);
   for (unsigned i = 0; i < ARRAY_SIZE(kinds); i++) {
      if (strlen(kinds[i].name) != (size_t)(open - kind) || strncmp(kinds[i].name, kind, open - kind))
         continue;
      const size_t n = strcspn(open + 1, ",>");
      *type = kinds[i].type;
      *data = rj_data_type(ralloc_strndup(r->c->mem_ctx, open + 1, n));
      return *data != 0;
   }
   return false;
}

/* MTLBindingAccess: 0 read, 1 read and write, 2 write */
static unsigned
rj_access(const struct air_md *n)
{
   return md_key(n, "air.read_write") >= 0 ? 1 : md_key(n, "air.write") >= 0 ? 2 : 0;
}

/* a member of a struct, read */
struct rj_member {
   uint64_t offset, size, length;
   const char *type, *name;
   const struct air_md *layout;   /* its own struct */
   const struct air_md *argument; /* in an argument buffer: the resource or constant it is */
   bool nested;                   /* in an argument buffer: a struct held by value, from argument first_id on */
   uint64_t first_id;
};

static bool
rj_next_member(const struct air_md *sti, unsigned *at, struct rj_member *m)
{
   memset(m, 0, sizeof(*m));
   unsigned i = *at;
   if (i >= sti->num_ops)
      return false;
   const char *key = md_str(sti, i);
   if (key && !strcmp(key, "air.struct_type_info") && i + 1 < sti->num_ops && sti->ops[i + 1] && sti->ops[i + 1]->kind == AIR_MD_NODE) {
      m->layout = sti->ops[i + 1];
      i += 2;
   }
   if (!md_int(sti, i, &m->offset) || !md_int(sti, i + 1, &m->size) || !md_int(sti, i + 2, &m->length))
      return false;
   m->type = md_str(sti, i + 3);
   m->name = md_str(sti, i + 4);
   if (!m->type || !m->name)
      return false;
   i += 5;
   key = i < sti->num_ops ? md_str(sti, i) : NULL;
   if (key && !strcmp(key, "air.indirect_argument") && i + 1 < sti->num_ops) {
      if (sti->ops[i + 1] && sti->ops[i + 1]->kind == AIR_MD_NODE)
         m->argument = sti->ops[i + 1];
      else
         m->nested = md_int(sti, i + 1, &m->first_id);
      i += 2;
   }
   *at = i;
   return true;
}

static bool rj_struct(struct air_reflect *r, const struct air_md *sti, bool argument_buffer, unsigned depth);

/* the first argument index a member of an argument buffer takes, and how many */
static void
rj_ids(const struct rj_member *m, uint64_t *first, uint64_t *count)
{
   const int li = md_key(m->argument, "air.location_index");
   *first = 0;
   *count = 1;
   if (li >= 0) {
      md_int(m->argument, li + 1, first);
      md_int(m->argument, li + 2, count);
   }
   *count = MAX2(*count, m->length);
}

/* how many argument indices a struct in an argument buffer takes */
static uint64_t
rj_id_span(const struct air_md *sti, unsigned depth)
{
   struct rj_member m;
   uint64_t span = 0;
   for (unsigned at = 0; depth && rj_next_member(sti, &at, &m);) {
      uint64_t first = 0, count = 0;
      if (m.argument)
         rj_ids(&m, &first, &count);
      else if (m.nested && m.layout)
         first = m.first_id, count = rj_id_span(m.layout, depth - 1) * MAX2(m.length, 1);
      span = MAX2(span, first + count);
   }
   return span;
}

/* what an array of structs in an argument buffer has between its elements: 0 when they hold resources alone (measured) */
static bool
rj_holds_constant(const struct air_md *sti)
{
   struct rj_member m;
   for (unsigned at = 0; rj_next_member(sti, &at, &m);)
      if (!m.argument || md_key(m.argument, "air.indirect_constant") >= 0)
         return true;
   return false;
}

/* a pointee: its MTLDataType, and with a struct its members under "struct" */
static bool
rj_pointee(struct air_reflect *r, const struct air_md *n, unsigned *type)
{
   const char *tn = md_key_str(n, "air.arg_type_name");
   const struct air_md *sti = md_key_node(n, "air.struct_type_info");
   *type = sti ? 1 : rj_data_type(tn);
   /* (OpenGL's shaders say nothing of their uniform buffer's type: Metal answers none) */
   return *type || !tn || rj_refuse(r, "a buffer of", tn);
}

static bool
rj_pointer(struct air_reflect *r, const struct air_md *n, unsigned depth)
{
   unsigned type;
   uint64_t align = 0, size = 0;
   const bool set = md_key(n, "air.indirect_buffer") >= 0;
   const struct air_md *sti = md_key_node(n, "air.struct_type_info");
   if (!rj_pointee(r, n, &type))
      return false;
   md_key_int(n, "air.arg_type_align_size", &align);
   md_key_int(n, "air.arg_type_size", &size);
   RJ("{\"elementType\":%u,\"access\":%u,\"alignment\":%" PRIu64 ",\"size\":%" PRIu64 ",\"argumentBuffer\":%s", type, rj_access(n), align,
      size, set ? "true" : "false");
   if (sti) {
      RJ(",\"struct\":");
      if (!rj_struct(r, sti, set, depth))
         return false;
   }
   RJ("}");
   return true;
}

/* what a member's type is, after its "dataType" (or an array's "elementType"): "struct", "pointer" or "texture" */
static bool
rj_detail(struct air_reflect *r, const struct rj_member *m, bool in_set, unsigned depth)
{
   const struct air_md *a = m->argument;
   if (!a && m->layout) {
      RJ(",\"struct\":");
      return rj_struct(r, m->layout, in_set, depth);
   }
   if (a && (md_key(a, "air.buffer") >= 0 || md_key(a, "air.indirect_buffer") >= 0)) {
      RJ(",\"pointer\":");
      return rj_pointer(r, a, depth);
   }
   if (a && md_key(a, "air.texture") >= 0) {
      unsigned type, data;
      bool is_depth;
      if (!rj_texture_type(r, rj_element(r, m->type), &type, &data, &is_depth))
         return rj_refuse(r, "a texture of type", m->type);
      RJ(",\"texture\":{\"dataType\":%u,\"textureType\":%u,\"access\":%u,\"depth\":%s}", data, type, rj_access(a), is_depth ? "true" : "false");
   }
   return true;
}

static bool
rj_member(struct air_reflect *r, const struct rj_member *m, bool in_set, unsigned depth)
{
   static const struct { const char *key; uint8_t type; } handles[] = {
      { "air.texture", 58 }, { "air.sampler", 59 }, { "air.buffer", 60 }, { "air.indirect_buffer", 60 }, { "air.render_pipeline_state", 78 },
      { "air.compute_pipeline_state", 79 }, { "air.command_buffer", 80 }, { "air.visible_function_table", 115 },
   };
   const struct air_md *a = m->argument;
   unsigned type = 0;
   uint64_t index = 0, ids = 0, per = 0, stride = m->size, length = m->length;
   if (in_set && !a && !m->nested)
      return rj_refuse(r, "a member of an argument buffer without an index,", m->name);
   if (a) {
      rj_ids(m, &index, &ids);
      per = 1;
      for (unsigned i = 0; i < ARRAY_SIZE(handles) && !type; i++)
         type = md_key(a, handles[i].key) >= 0 ? handles[i].type : 0;
      if (type) {
         stride = 0;
         if (!length && !strncmp(m->type, "array<", 6))
            length = ids;
      } else if (md_key(a, "air.indirect_constant") >= 0) {
         type = rj_data_type(m->type);
      }
   } else if (m->layout) {
      type = 1;
      if (m->nested) {
         index = m->first_id;
         per = rj_id_span(m->layout, 8);
         if (!rj_holds_constant(m->layout))
            stride = 0;
      }
   } else {
      type = rj_data_type(m->type);
   }
   if (!type)
      return rj_refuse(r, "a member of type", m->type);
   RJ("{\"name\":");
   rj_string(r, m->name);
   RJ(",\"offset\":%" PRIu64 ",\"dataType\":%u,\"argumentIndex\":%" PRIu64, m->offset, length ? 2 : type, index);
   if (length)
      RJ(",\"array\":{\"elementType\":%u,\"length\":%" PRIu64 ",\"stride\":%" PRIu64 ",\"argumentIndexStride\":%" PRIu64, type, length,
         stride, per);
   if (!rj_detail(r, m, in_set && m->nested, depth))
      return false;
   RJ(length ? "}}" : "}");
   return true;
}

static bool
rj_struct(struct air_reflect *r, const struct air_md *sti, bool argument_buffer, unsigned depth)
{
   struct rj_member m;
   if (!depth)
      return rj_refuse(r, "structs nested too deep in", NULL);
   RJ("{\"members\":[");
   unsigned at = 0;
   for (bool first = true; rj_next_member(sti, &at, &m); first = false) {
      if (!first)
         RJ(",");
      if (!rj_member(r, &m, argument_buffer, depth - 1))
         return false;
   }
   if (at < sti->num_ops)
      return rj_refuse(r, "a struct whose members cannot be read,", NULL);
   RJ("]}");
   return true;
}

/* one argument; nothing for what binds nothing (stage inputs, thread positions). *n: how many are written */
static bool
rj_argument(struct air_reflect *r, const struct air_md *a, unsigned *n)
{
   static const struct { const char *key; uint8_t type; } plain[] = {
      { "air.sampler", 3 }, { "air.visible_function_table", 24 }, { "air.primitive_acceleration_structure", 25 },
      { "air.instance_acceleration_structure", 26 }, { "air.intersection_function_table", 27 }, { "air.imageblock", 17 },
      { "air.imageblock_data", 16 },
   };
   struct air_ctx *c = r->c;
   const bool buffer = md_key(a, "air.buffer") >= 0 || md_key(a, "air.indirect_buffer") >= 0, texture = md_key(a, "air.texture") >= 0;
   int kind = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(plain) && kind < 0; i++)
      kind = md_key(a, plain[i].key) >= 0 ? plain[i].type : -1;
   if (!buffer && !texture && kind < 0)
      return true;
   /* !{ptr @the predicate, "bool", "name"} */
   const struct air_md *gate = md_key_node(a, "air.function_constant");
   const int pred = gate ? md_op_global(c->m, gate, 0) : md_key_global(c->m, a, "air.function_constant");
   if (pred >= 0) {
      const struct air_global *g = c->m->globals[pred];
      const struct air_global_plan *p = folded_global(c, pred);
      bool off = p && !p->bits;
      if (g->externally_initialized) {
         const int fc = function_constant_index(c, g);
         for (unsigned i = 0; c->options && i < c->options->num_constants; i++)
            off |= (int)c->options->constants[i].index == fc && !c->options->constants[i].bits;
      }
      if (off)
         return true;
   }
   uint64_t index = 0, count = 1, space = 0, align = 0, size = 0;
   const int li = md_key(a, "air.location_index");
   if (li >= 0) {
      const int g = md_op_global(c->m, a, li + 1);
      const struct air_global_plan *p = g >= 0 ? folded_global(c, g) : NULL;
      if (p)
         index = p->bits;
      else if (g >= 0)
         return rj_refuse(r, "an index that is no constant of", md_key_str(a, "air.arg_name"));
      else
         md_int(a, li + 1, &index);
      md_int(a, li + 2, &count);
   }
   md_key_int(a, "air.address_space", &space);
   md_key_int(a, "air.arg_type_align_size", &align);
   md_key_int(a, "air.arg_type_size", &size);
   const bool threadgroup = buffer && space == 3;
   bool used = md_key(a, "air.arg_unused") < 0;
   const struct air_uses *u = c->options ? c->options->uses : NULL;
   if (u && used && !threadgroup && (buffer || texture || kind == 3)) {
      used = false;
      for (uint64_t i = index; i < index + MAX2(count, 1) && i < 128; i++)
         used |= buffer ? BITSET_TEST(u->buffers, i) : texture ? BITSET_TEST(u->textures, i) : BITSET_TEST(u->samplers, i);
   }
   RJ("%s{\"name\":", (*n)++ ? "," : "");
   rj_string(r, md_key_str(a, "air.arg_name"));
   RJ(",\"type\":%d,\"access\":%u,\"index\":%" PRIu64 ",\"used\":%s,\"argument\":true", threadgroup ? 1 : buffer ? 0 : texture ? 2 : kind,
      buffer || texture ? rj_access(a) : 0, index, used ? "true" : "false");
   if (threadgroup) {
      RJ(",\"threadgroup\":{\"alignment\":%" PRIu64 ",\"size\":%" PRIu64 "}", align, size);
   } else if (buffer) {
      unsigned type;
      const struct air_md *sti = md_key_node(a, "air.struct_type_info");
      if (!rj_pointee(r, a, &type))
         return false;
      RJ(",\"buffer\":{\"alignment\":%" PRIu64 ",\"size\":%" PRIu64 ",\"dataType\":%u", align, size, type);
      if (sti) {
         RJ(",\"struct\":");
         if (!rj_struct(r, sti, md_key(a, "air.indirect_buffer") >= 0, 16))
            return false;
      }
      RJ(",\"pointer\":");
      if (!rj_pointer(r, a, 16))
         return false;
      RJ("}");
   } else if (texture) {
      unsigned type, data;
      bool is_depth;
      const char *tn = md_key_str(a, "air.arg_type_name");
      if (!rj_texture_type(r, rj_element(r, tn), &type, &data, &is_depth))
         return rj_refuse(r, "a texture of type", tn);
      RJ(",\"texture\":{\"textureType\":%u,\"dataType\":%u,\"depth\":%s,\"arrayLength\":%" PRIu64 "}", type, data, is_depth ? "true" : "false",
         count);
   }
   RJ("}");
   return true;
}

/* the entry point's arguments; NULL: refused, with air_error saying why */
static char *
air_reflect_arguments(struct air_ctx *c, const struct air_md *inputs)
{
   struct air_reflect rr = { .c = c, .s = _mesa_string_buffer_create(c->mem_ctx, 1024) }, *r = &rr;
   unsigned n = 0;
   RJ("[");
   for (unsigned i = 0; inputs && i < inputs->num_ops; i++) {
      if (inputs->ops[i] && inputs->ops[i]->kind == AIR_MD_NODE && !rj_argument(r, inputs->ops[i], &n)) {
         air_error(c, "%s", r->why);
         return NULL;
      }
   }
   RJ("]");
   return r->s->buf;
}
#undef RJ
