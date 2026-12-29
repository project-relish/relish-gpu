// What relish-plugin-smoke's bench draws. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float2 uv; half4 color; };
struct Corner { float2 at, uv; };
vertex V v_quad(uint v [[vertex_id]], constant Corner *c [[buffer(0)]], constant float4x4 &m [[buffer(1)]]) { return {m * float4(c[v].at, 0, 1), c[v].uv, half4(m[0])}; }
fragment half4 f_solid(V in [[stage_in]], constant half4 &k [[buffer(0)]]) { return in.color * k; }
fragment half4 f_image(V in [[stage_in]], constant half4 &k [[buffer(0)]], texture2d<half> t [[texture(0)]], sampler s [[sampler(0)]]) { return t.sample(s, in.uv) * k; }
fragment half4 f_image2(V in [[stage_in]], constant half4 &k [[buffer(0)]], texture2d<half> t [[texture(0)]], texture2d<half> m [[texture(1)]], sampler s [[sampler(0)]]) {
	return t.sample(s, in.uv) * m.sample(s, in.uv).a * k; }
