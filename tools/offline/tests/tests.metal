// Shaders of our own for relish-offline's .test files: what the AIR frontend took over from metal2vulkan (README 402).
// Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

struct V { float4 pos [[position]]; float2 uv; half4 color; };
struct In { float2 pos [[attribute(0)]]; float2 uv [[attribute(1)]]; half4 color [[attribute(2)]]; };
struct Ints { float2 pos [[attribute(0)]]; ushort2 uv [[attribute(1)]]; int4 color [[attribute(2)]]; };

vertex V v_floats(In in [[stage_in]]) { return {float4(in.pos, 0, 1), in.uv, in.color}; }
vertex V v_ints(Ints in [[stage_in]]) { return {float4(in.pos, 0, 1), float2(in.uv), half4(in.color)}; }
vertex float4 v_depth(uint v [[vertex_id]], uint i [[instance_id]], uint bv [[base_vertex]], uint bi [[base_instance]],
                      const device packed_float3 *p [[buffer(0)]]) { return float4(float3(p[v]) + float(i + bv + bi), 1); }
fragment half4 f_plain(V in [[stage_in]]) { return in.color; }

[[visible]] half4 effect(half4 c, float2 uv, constant float4 *args);
[[visible]] half4 blend(half4 a, half4 b);

fragment half4 f_effect(V in [[stage_in]], constant float4 *args [[buffer(0)]]) { return effect(in.color, in.uv, args); }
fragment half4 f_effect2(V in [[stage_in]], constant float4 *args [[buffer(0)]]) {
	half4 c = in.color;
	for (int i = 0; i < int(args[1].x); i++) c = blend(c, effect(c, in.uv * float(i), args));
	return c;
}
kernel void k_effect(device float4 *out [[buffer(0)]], constant float4 *args [[buffer(1)]], uint i [[thread_position_in_grid]]) {
	out[i] = float4(effect(half4(out[i]), float2(i), args));
}
kernel void k_fill(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) {
	float4 v = out[i];
	v += simd_shuffle_and_fill_down(v, v.wzyx, 2, 8) + simd_shuffle_and_fill_up(v, v.wzyx, 16, 32);
	v += simd_shuffle_and_fill_down(v, v.wzyx, ushort(l & 1), 4) + simd_shuffle_rotate_down(v, 3) + simd_shuffle_rotate_up(v, 5);
	out[i] = v;
}
kernel void k_null(device float *out [[buffer(0)]], device float *maybe [[buffer(1)]], constant float *k [[buffer(2)]], uint i [[thread_position_in_grid]],
                   uint q [[quadgroup_index_in_threadgroup]], uint ql [[thread_index_in_quadgroup]]) {
	float v = maybe != nullptr ? maybe[i] : 1.0f;
	if (k != nullptr) v *= k[i & 3];
	if (maybe == out) v += 2;
	out[i] = v + quad_sum(v) + float(quad_max(i)) + simd_product(v) + asinh(v) + acosh(v + 1) + atanh(v * 0.01f) + float(q * 4 + ql) + float(max3(i, q, ql));
}
vertex V v_far(uint v [[vertex_id]], constant float4 *a [[buffer(30)]], device float4 *b [[buffer(29)]], constant float4 *c [[buffer(0)]]) {
	return {a[v] + c[0], b[v].xy, half4(b[v]) * (b == nullptr ? 0.0h : 1.0h)};
}
vertex void v_void(uint v [[vertex_id]], device float4 *b [[buffer(0)]]) { b[v] *= 2; }
fragment half4 f_compare(V in [[stage_in]], depth2d<float> d [[texture(0)]], sampler s [[sampler(0)]]) {
	return in.color * half(d.sample_compare(s, in.uv, in.pos.z));
}
