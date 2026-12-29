// 406: argument buffers (ours; tools/offline/tests/run.sh, plugin_smoke.mm). Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
struct Plain { texture2d<half> image [[id(0)]]; sampler smp [[id(1)]]; constant float4 *colors [[id(2)]]; device float4 *out [[id(3)]]; };
struct Mixed {
	float4 tint [[id(0)]];
	texture2d<half> image [[id(1)]];
	float scale [[id(2)]];
	array<texture2d<half>, 3> more [[id(3)]];
	sampler smp [[id(6)]];
	device float4 *out [[id(7)]];
	uint2 pick [[id(8)]];
	half3 low [[id(9)]];
};
struct V { float4 position [[position]]; float2 uv; };
vertex V v_args(uint v [[vertex_id]], constant Plain &a [[buffer(3)]]) {
	V o; o.uv = float2(v & 1, v >> 1); o.position = float4(o.uv * 2 - 1, 0, 1) + a.colors[v]; return o;
}
fragment half4 f_args(V in [[stage_in]], constant Mixed &a [[buffer(0)]], texture2d<half> own [[texture(0)]], constant float4 &k [[buffer(1)]]) {
	return a.image.sample(a.smp, in.uv) * half4(a.tint * a.scale) + a.more[1].sample(a.smp, in.uv) + own.sample(a.smp, in.uv) + half4(k) + half4(a.low, 1);
}
kernel void k_args(device Mixed &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	a.out[i] = a.tint * a.scale + float4(a.image.read(a.pick)) + float4(a.more[2].read(uint2(i, 0)));
}
kernel void k_plain(constant Plain &a [[buffer(0)]], device float4 *direct [[buffer(1)]], uint i [[thread_position_in_grid]]) {
	a.out[i] = a.colors[i] + direct[i] + float4(a.image.sample(a.smp, float2(i, 0), level(0)));
}
struct Inner { float4 a; constant float4 *b; float c; };
struct Outer { texture2d<half> image [[id(0)]]; Inner in [[id(1)]]; device float4 *out [[id(8)]]; };
kernel void k_nested(constant Outer &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.out[i] = a.in.a * a.in.c + a.in.b[i] + float4(a.image.read(uint2(i, 0))); }
// 409: clip distances (more than four), and the viewport in a fragment function
struct Clipped { float4 position [[position]]; float clip [[clip_distance]] [5]; uint viewport [[viewport_array_index]]; };
vertex Clipped v_clip(uint v [[vertex_id]], constant float4 *k [[buffer(0)]], ushort amp [[amplification_id]]) {
	Clipped o; o.position = k[v]; for (int i = 0; i < 5; i++) o.clip[i] = k[v].x * i + amp; o.viewport = v / 3; return o;
}
fragment half4 f_viewport(uint view [[viewport_array_index]], constant float4 *k [[buffer(0)]]) { return half4(k[view]); }
// 408: a kernel that reads how large its grid is
kernel void k_grid(device uint3 *out [[buffer(0)]], uint3 groups [[threadgroups_per_grid]], uint3 threads [[threads_per_grid]], uint3 i [[thread_position_in_grid]]) {
	out[i.x] = groups + threads * 2;
}
// 415: a cube written face by face, a depth texture's size, one sample of a multisampled texture
kernel void k_more(texturecube<half, access::write> cube [[texture(0)]], depth2d<float> depth [[texture(1)]], texture2d_ms<float> many [[texture(2)]],
		device uint2 *out [[buffer(0)]], uint3 i [[thread_position_in_grid]]) {
	cube.write(half4(i.x, i.y, i.z, 1), i.xy, i.z);
	out[i.x] = uint2(depth.get_width(0), depth.get_height(1)) + uint2(many.read(i.xy, i.z).xy);
}
// 421: a cube's texels, and the triangle's number
kernel void k_faces(texturecube<float> cube [[texture(0)]], device float4 *out [[buffer(0)]], uint3 i [[thread_position_in_grid]]) { out[i.x + cube.get_width() * i.y] = cube.read(i.xy, i.z, 1); }
kernel void k_faces_both(texturecube<float> cube [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]], uint3 i [[thread_position_in_grid]]) { out[i.x] = cube.read(i.xy, i.z) + cube.sample(s, float3(i)); }
fragment float4 f_primitive(uint id [[primitive_id]], constant float4 *k [[buffer(0)]]) { return k[id]; }
