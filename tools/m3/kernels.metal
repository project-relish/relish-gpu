// M3 test kernels (Project Relish, MIT). Built on the Mac: xcrun -sdk macosx metal -c kernels.metal -o kernels.air
#include <metal_stdlib>
using namespace metal;

kernel void fill(device uint *out [[buffer(0)]], uint id [[thread_position_in_grid]])
{
    out[id] = 0xcafe0000u + id;
}

kernel void saxpy(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant float &a [[buffer(2)]],
                  uint id [[thread_position_in_grid]])
{
    y[id] = a * x[id] + y[id];
}

// threadgroup memory and a barrier: each group reverses its 64 values
kernel void reverse64(device uint *data [[buffer(0)]], uint lid [[thread_position_in_threadgroup]],
                      uint gid [[threadgroup_position_in_grid]], threadgroup uint *tmp [[threadgroup(0)]])
{
    tmp[lid] = data[gid * 64 + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    data[gid * 64 + lid] = tmp[63 - lid];
}

// M4: metalbench's kernel (a setBytes constant), for relish-metalbench parity
kernel void fillb(device uint *out [[buffer(0)]], constant uint &base [[buffer(1)]], uint id [[thread_position_in_grid]])
{
    out[id] = base + id;
}

// M5: textures in kernels -- read(), write(), and sample() with a runtime sampler
kernel void texread(texture2d<float, access::read> t [[texture(0)]], device float4 *out [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]])
{
    out[gid.y * t.get_width() + gid.x] = t.read(gid);
}

kernel void texwrite(texture2d<float, access::write> t [[texture(0)]], uint2 gid [[thread_position_in_grid]])
{
    t.write(float4(float(gid.x) / 255.0, float(gid.y) / 255.0, 0.25, 1.0), gid);
}

kernel void texsample(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]])
{
    float2 uv = (float2(gid) + 0.5) / float2(t.get_width(), t.get_height());
    out[gid.y * t.get_width() + gid.x] = t.sample(s, uv);
}

// M5: render. Vertices fetched in the vertex function ([[vertex_id]]), a varying color, a constant color
struct RVOut {
    float4 pos [[position]];
    float4 color;
};

vertex RVOut quad_vs(uint vid [[vertex_id]], constant float4 *pos [[buffer(0)]], constant float4 *col [[buffer(1)]])
{
    RVOut o;
    o.pos = pos[vid];
    o.color = col[vid];
    return o;
}

fragment float4 color_fs(RVOut in [[stage_in]])
{
    return in.color;
}

fragment float4 solid_fs(RVOut in [[stage_in]], constant float4 &c [[buffer(0)]])
{
    return c;
}

// M5: a vertex descriptor: per-vertex float2 position and uchar4-normalized color (buffer 0, stride 12), a
// per-instance float2 offset (buffer 1)
struct AttrIn {
    float2 pos [[attribute(0)]];
    float4 color [[attribute(1)]];
    float2 off [[attribute(2)]];
};

vertex RVOut attr_vs(AttrIn in [[stage_in]])
{
    RVOut o;
    o.pos = float4(in.pos + in.off, 0.0, 1.0);
    o.color = in.color;
    return o;
}
