// 416: what a patch's function reads, written out: see tess-cases.h. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
struct P { float4 a [[attribute(0)]]; uint4 u [[attribute(1)]]; int4 s [[attribute(2)]]; };
struct In { patch_control_point<P> points; float4 patch [[attribute(3)]]; half2 instance [[attribute(4)]]; };
struct R { float4 a0, a2; uint4 u; int4 s; float4 patch; float4 instance; uint pid, iid, base, n; float4 pad; };
struct V { float4 position [[position]]; float2 uv; };
template <typename T> static V record(In in, T b, uint pid, uint iid, uint base, device R *r) {
	device R &o = r[(iid * 16 + pid) % 128];
	o.a0 = in.points[0].a; o.a2 = in.points[2].a; o.u = in.points[1].u; o.s = in.points[1].s;
	o.patch = in.patch; o.instance = float4(float2(in.instance), 0, 0); o.pid = pid; o.iid = iid; o.base = base;
	atomic_fetch_add_explicit((device atomic_uint *)&o.n, 1, memory_order_relaxed);
	return {float4(b.xy * 2 - 1, 0.5, 1), b.xy};
}
[[patch(triangle, 3)]] vertex V v_tri(In in [[stage_in]], float3 b [[position_in_patch]], uint pid [[patch_id]], uint iid [[instance_id]], uint base [[base_instance]], device R *r [[buffer(0)]]) { return record(in, b, pid, iid, base, r); }
[[patch(quad, 4)]] vertex V v_quad(In in [[stage_in]], float2 b [[position_in_patch]], uint pid [[patch_id]], uint iid [[instance_id]], uint base [[base_instance]], device R *r [[buffer(0)]]) { return record(in, b, pid, iid, base, r); }
[[patch(quad)]] vertex V v_plain(float2 b [[position_in_patch]], uint pid [[patch_id]], constant float4x4 &m [[buffer(1)]]) { return {m * float4(b, pid, 1), b}; }
fragment half4 f_patch(V in [[stage_in]]) { return half4(half2(in.uv), 0, 1); }
