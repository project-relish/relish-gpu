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
