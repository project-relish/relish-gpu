// Kernels whose results values.sh compares: Metal on this Mac's GPU against the AIR frontend's NIR (relish-offline run).
// Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

[[visible]] half4 effect(half4 c, float2 uv, constant float4 *args);
[[visible]] half4 blend(half4 a, half4 b);
[[visible]] float4 effectf(float4 c, float2 uv, constant float4 *args);
[[visible]] float4 blendf(float4 a, float4 b);

#define ARGS device float4 *out [[buffer(0)]], const device float4 *in [[buffer(1)]], constant float4 *args [[buffer(2)]], \
	const device float4 *none [[buffer(3)]], constant float4 *far [[buffer(20)]], uint i [[thread_position_in_grid]]

kernel void hyperbolic(ARGS) {
	float4 x = in[i];
	out[i] = float4(asinh(x.x), acosh(1 + abs(x.y)), atanh(x.z * 0.15f), asinh(x.w * 0.001f));
}
kernel void hyperbolic_half(ARGS) {
	half4 x = half4(in[i]);
	out[i] = float4(asinh(x.x), acosh(1 + abs(x.y)), atanh(x.z * 0.15h), asinh(x.w * 0.01h));
}
kernel void three(ARGS) {
	int4 a = int4(in[i] * 9), b = int4(in[i].wzyx * 7), c = int4(in[i].yxwz * 5);
	ushort4 ua = ushort4(a), ub = ushort4(b), uc = ushort4(c);
	out[i] = float4(min3(a, b, c)) + float4(max3(a, b, c)) * 3 + float4(median3(a, b, c)) * 7 + float4(min3(ua, ub, uc)) + float4(max3(ua, ub, uc)) * 0.5f;
}
kernel void nulls(ARGS) {
	float4 v = in[i];
	if (none != nullptr) v += none[i];
	if (in != nullptr) v *= 2;
	if ((const device float4 *)out == in) v = 0;
	if (args == nullptr) v = 0;
	const device float4 *p = i & 1 ? in : none;
	if (p == nullptr) v -= 1;
	out[i] = v;
}
kernel void far_buffer(ARGS) { out[i] = in[i] * far[i & 3] + args[1]; }
kernel void linked(ARGS) { out[i] = float4(effect(half4(in[i]), in[i].xy, args)); }
kernel void linked_loop(ARGS) {
	half4 c = half4(in[i] * 0.1f);
	for (uint k = 0; k < (i & 3) + 1; k++) c = blend(c, effect(c, in[i].zw + float(k), args));
	out[i] = float4(c);
}
static __attribute__((noinline)) half4 through(half4 (*f)(half4, float2, constant float4 *), half4 c, float2 uv, constant float4 *args, int n) {
	for (int k = 0; k < n; k++) c = f(c, uv, args) * 0.5h;
	return c;
}
kernel void pointer(ARGS) { out[i] = float4(through(effect, half4(in[i]), in[i].xy, args, int(i % 3) + 1)); }
// the loops again in floats: the halves' differences are their rounding, added up, if these agree
kernel void loop_f(ARGS) {
	float4 c = in[i] * 0.1f;
	for (uint k = 0; k < (i & 3) + 1; k++) c = blendf(c, effectf(c, in[i].zw + float(k), args));
	out[i] = c;
}
// 407: three threadgroup buffers and an array of the kernel's own: none may lie over another
kernel void groups3(ARGS, threadgroup float4 *a [[threadgroup(0)]], threadgroup float4 *b [[threadgroup(2)]], threadgroup float4 *c [[threadgroup(4)]],
		uint l [[thread_index_in_threadgroup]]) {
	threadgroup float4 own[16];
	own[l] = in[i] + 1; a[l] = in[i] * 2; b[l] = in[i] * 3; c[l] = in[i] * 5;
	out[i] = own[l] + a[l] * 7 + b[l] * 11 + c[l] * 13;
}
// 409: compare-exchange: an exchange that succeeds, one that does not, and what `expected` holds after each
kernel void cas(ARGS) {
	device atomic_uint *x = (device atomic_uint *)&out[i];
	atomic_store_explicit(&x[0], i, memory_order_relaxed);
	uint e = i, f = i + 1;
	bool good = false;
	for (int k = 0; k < 64 && !good; k++) { e = i; good = atomic_compare_exchange_weak_explicit(&x[0], &e, i * 3 + 1, memory_order_relaxed, memory_order_relaxed); }
	bool bad = atomic_compare_exchange_weak_explicit(&x[0], &f, 99u, memory_order_relaxed, memory_order_relaxed);
	uint v = atomic_load_explicit(&x[0], memory_order_relaxed);
	out[i] = float4(v, e, f, (good ? 1 : 0) + (bad ? 2 : 0));
}
// 408: the grid's size where only the GPU knows the number of groups (the CPU run gives the push block of an indirect dispatch)
kernel void grid_indirect(ARGS, uint g [[threadgroups_per_grid]], uint t [[threads_per_grid]]) { out[i] = float4(g, t, i, 1); }
// 422: a float that does not fit an 8 or 16 bit integer becomes the nearest one (in is -6.25 to 6.25)
kernel void convert_small(ARGS) {
	float4 x = in[i];
	out[i] = float4(uchar4(x * 60)) + 256 * float4(char4(x * 30)) + 65536 * float4(uchar4(half4(x) * 60));
	if (i & 1) out[i] = float4(ushort4(x * 15000)) + float4(short4(x.wzyx * 9000)) / 4;
	if ((i & 3) == 3) out[i] = float4(short4(half4(x) * 9000)) + float4(char4(half4(x) * 40)) / 256;
}
// 423: byte swaps, rotations by a number only known here, atomic subtraction (the parts of a word apart: a float holds 24 bits)
kernel void small_ops(ARGS) {
	uint4 u = as_type<uint4>(in[i]); uint n = i & 31;
	uint a = __builtin_bswap32(u.x), l = (u.y << n) | (u.y >> ((32 - n) & 31)), r = (u.z >> n) | (u.z << ((32 - n) & 31));
	ushort h = __builtin_bswap16(ushort(u.w >> 12));
	device atomic_uint *x = (device atomic_uint *)&out[i];
	atomic_store_explicit(&x[0], u.x, memory_order_relaxed);
	uint was = atomic_fetch_sub_explicit(&x[0], u.y >> 3, memory_order_relaxed), now = atomic_load_explicit(&x[0], memory_order_relaxed);
	out[i] = float4((a & 0xffff) + (a >> 16) * 3, (l & 0xffff) + (l >> 16) * 3 + h, (r & 0xffff) + (r >> 16) * 3, (was & 0xffff) + (now & 0xffff) * 3 + (now >> 16) * 5);
}
// 424: functions that return structs of matrices, arrays and structs (they came back undefined)
struct Inner { half2 h[2]; int n; };
struct Deep { float3x3 m; Inner in[2]; float last; };
[[gnu::noinline]] static Deep make_deep(float4 a, uint i) {
	Deep d; d.m = float3x3(a.xyz, a.yzw * 2, a.zwx * 3); for (int k = 0; k < 2; k++) { d.in[k].h[0] = half2(a.xy) + k; d.in[k].h[1] = half2(a.zw) * (k + 2); d.in[k].n = int(i) * (k + 3); }
	d.last = a.x + a.w; return d;
}
[[gnu::noinline]] static float3x3 turn(float4 a) { return float3x3(a.zyx, a.wzy, a.xwz); }
[[gnu::noinline]] static Deep twice(float4 a, uint i) { Deep d = make_deep(a, i); d.m = d.m * turn(a); if (i & 1) d.in[1] = d.in[0]; return d; }
kernel void returned(ARGS) {
	Deep d = twice(in[i], i); float3 v = d.m * float3(1, 2, 3);
	out[i] = float4(v.x + d.in[0].h[1].x, v.y + d.in[1].h[0].y * 3, v.z + d.in[1].n, d.last + d.in[1].h[1].y);
}
