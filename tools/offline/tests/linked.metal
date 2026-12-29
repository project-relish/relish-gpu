// The functions tests.metal calls and a pipeline links. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
constant int mode [[function_constant(0)]];
constant float gain [[function_constant(1)]];
constant float table[4] = {0.5, 0.25, 0.125, 1.0};
[[visible]] half4 blend(half4 a, half4 b);

[[visible]] half4 effect_tint(half4 c, float2 uv, constant float4 *args) { return c * half4(args[0]) + half(uv.x); }
[[visible]] half4 effect_mode(half4 c, float2 uv, constant float4 *args) {
	if (mode == 1) return c * half(gain);
	if (mode == 2) return half4(half3(c.rgb * half(sin(uv.x) * args[2].y)), c.a);
	return c * half(table[uint(args[0].x) & 3]);
}
[[visible]] half4 effect_nested(half4 c, float2 uv, constant float4 *args) { return blend(c, half4(args[3])) * half(uv.y); }
[[visible]] half4 blend_over(half4 a, half4 b) { return a + b * (1 - a.a); }

[[visible]] float4 blendf(float4 a, float4 b);
[[visible]] float4 effectf_tint(float4 c, float2 uv, constant float4 *args) { return c * args[0] + uv.x; }
[[visible]] float4 effectf_mode(float4 c, float2 uv, constant float4 *args) {
	if (mode == 1) return c * gain;
	if (mode == 2) return float4(c.rgb * sin(uv.x) * args[2].y, c.a);
	return c * table[uint(args[0].x) & 3];
}
[[visible]] float4 effectf_nested(float4 c, float2 uv, constant float4 *args) { return blendf(c, args[3]) * uv.y; }
[[visible]] float4 blendf_over(float4 a, float4 b) { return a + b * (1 - a.a); }
