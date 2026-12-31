// relish-loop's own draws between the captured ones (LOOP_BETWEEN): a fill and a picture. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
struct V { float4 at [[position]]; float2 uv; };
vertex V loop_vert(uint i [[vertex_id]], constant float4 &r [[buffer(0)]]) {
	float2 c = float2(i & 1, i >> 1 & 1);
	return { float4(mix(r.xy, r.zw, c), 0, 1), c };
}
fragment half4 loop_fill(V v [[stage_in]], constant half4 &c [[buffer(0)]]) { return c; }
fragment half4 loop_picture(V v [[stage_in]], texture2d<half> t [[texture(0)]], constant half4 &c [[buffer(0)]]) {
	constexpr sampler s(filter::linear);
	return t.sample(s, v.uv) * c;
}
