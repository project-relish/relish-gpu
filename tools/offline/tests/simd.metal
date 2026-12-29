// What SIMD-group shuffles with a window do on this Mac's GPU (simd.sh prints it). Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
kernel void info(device ushort *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]], ushort n [[threads_per_simdgroup]]) { out[i] = l | (n << 8); }
#define T(D, M) \
kernel void down_##D##_##M(device ushort *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) { out[i] = simd_shuffle_and_fill_down(ushort(l), ushort(100 + l), D, M); } \
kernel void up_##D##_##M(device ushort *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) { out[i] = simd_shuffle_and_fill_up(ushort(l), ushort(100 + l), D, M); } \
kernel void rd_##D##_##M(device ushort *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) { out[i] = simd_shuffle_rotate_down(ushort(l), D); } \
kernel void ru_##D##_##M(device ushort *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) { out[i] = simd_shuffle_rotate_up(ushort(l), D); }
T(2, 8) T(16, 32) T(1, 4) T(0, 8) T(3, 32) T(5, 16)
kernel void two_down(device ushort *out [[buffer(0)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) { out[i] = simd_shuffle_and_fill_down(ushort(l), ushort(100 + l), 3); }
kernel void run_down(device ushort *out [[buffer(0)]], constant ushort *dm [[buffer(1)]], uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]]) { out[i] = simd_shuffle_and_fill_down(ushort(l), ushort(100 + l), dm[0], ushort(8)); }
