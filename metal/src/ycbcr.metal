// A two-plane YCbCr surface to RGBA8, the same integers as ycbcr_to_rgba (lib.rs). Compiled into ycbcr.metallib, which the driver
// holds: sh metal/ycbcr.sh. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

struct Params {
	uint width, height;
	uint luma, luma_row; // bytes
	uint chroma, chroma_row;
	uint shift;          // log2 of a sample's bytes: its last byte is the value
	uint half_x, half_y; // 1: chroma columns, rows are halved
	int y0, ky, r_cr, g_cb, g_cr, b_cb;
	uint rest;
};

static uint byte_at(const device uint *word, uint at) { return word[at >> 2] >> ((at & 3) * 8) & 255; }

static int2 chroma_at(const device uint *word, constant Params &p, uint x, uint row) {
	uint at = row + (x << (p.shift + 1)) + (1u << p.shift) - 1;
	return int2(byte_at(word, at), byte_at(word, at + (1u << p.shift))) - 128;
}

// relish 373: any of them (420f, xf20, ...)
kernel void ycbcr(const device uint *word [[buffer(0)]], constant Params &p [[buffer(1)]], texture2d<float, access::write> rgb [[texture(0)]],
                  uint3 id [[thread_position_in_grid]]) {
	uint2 at = id.xy;
	if (at.x >= p.width || at.y >= p.height) return;
	int y = byte_at(word, p.luma + at.y * p.luma_row + (at.x << p.shift) + (1u << p.shift) - 1);
	uint row = p.chroma + (at.y >> p.half_y) * p.chroma_row, cx = at.x >> p.half_x;
	int2 c = chroma_at(word, p, cx, row);
	if (p.half_x != 0 && (at.x & 1) != 0 && cx + 1 < (p.width + 1) >> 1) c = (c + chroma_at(word, p, cx + 1, row)) >> 1;
	int v = (y - p.y0) * p.ky + 32768;
	int3 o = int3(v + c.y * p.r_cr, v - c.x * p.g_cb - c.y * p.g_cr, v + c.x * p.b_cb) >> 16;
	rgb.write(float4(float3(clamp(o, 0, 255)) / 255.0f, 1), at);
}

// relish 374: 8-bit 4:2:0 (420f, 420v) whose planes and rows begin on 4 bytes: 4x2 pixels a thread, so the surface is read a whole
// word at a time (4 loads for 8 pixels instead of 24 and more: storage buffer loads are the a6xx's slow ones)
kernel void ycbcr420(const device uint *word [[buffer(0)]], constant Params &p [[buffer(1)]], texture2d<float, access::write> rgb [[texture(0)]],
                     uint3 id [[thread_position_in_grid]]) {
	uint2 at = uint2(id.x * 4, id.y * 2);
	if (at.x >= p.width || at.y >= p.height) return;
	uint c0 = (p.chroma + id.y * p.chroma_row + at.x) >> 2, last = ((p.width + 1) >> 1) - 1, cx = at.x >> 1;
	uint a = word[c0], b = cx + 2 <= last ? word[c0 + 1] : 0;
	int2 c[3];
	c[0] = int2(a & 255, a >> 8 & 255) - 128;
	c[1] = cx + 1 <= last ? int2(a >> 16 & 255, a >> 24) - 128 : c[0];
	c[2] = cx + 2 <= last ? int2(b & 255, b >> 8 & 255) - 128 : c[1];
	int4 cb = int4(c[0].x, (c[0].x + c[1].x) >> 1, c[1].x, (c[1].x + c[2].x) >> 1);
	int4 cr = int4(c[0].y, (c[0].y + c[1].y) >> 1, c[1].y, (c[1].y + c[2].y) >> 1);
	int4 red = cr * p.r_cr, green = cb * p.g_cb + cr * p.g_cr, blue = cb * p.b_cb;
	for (uint j = 0; j < 2 && at.y + j < p.height; j++) {
		uint l = word[(p.luma + (at.y + j) * p.luma_row + at.x) >> 2];
		int4 v = (int4(l & 255, l >> 8 & 255, l >> 16 & 255, l >> 24) - p.y0) * p.ky + 32768;
		float4 r = float4(clamp((v + red) >> 16, 0, 255)) / 255.0f, g = float4(clamp((v - green) >> 16, 0, 255)) / 255.0f,
		       bl = float4(clamp((v + blue) >> 16, 0, 255)) / 255.0f;
		for (uint i = 0; i < 4; i++)
			if (at.x + i < p.width) rgb.write(float4(r[i], g[i], bl[i], 1), uint2(at.x + i, at.y + j));
	}
}
