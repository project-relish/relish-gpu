/* Patch draws that tess.m gives Metal and relish-offline (tess) gives ours; tess.py compares. SPDX-License-Identifier: MIT */
struct tess_case {
	int quad, start, count, instances, base, patch_indices, index_bytes, factor_step, rate, partition;
	unsigned stride, fa, fu, fs; /* the factors' instance stride; vertex formats read as float4, uint4, int4 */
	float scale;                 /* 0: not enabled */
};
#define TESS_CASES 80
#define TESS_RECORDS 128 /* of 128 bytes, by (instance * 16 + patch) */
static struct tess_case tess_case(int k)
{
	static const struct tess_case first[] = {
		{0, 2, 3, 1, 0, 0, 0, 1, 1, 0, 0, 31, 39, 35, 0}, {0, 2, 3, 1, 0, 1, 0, 1, 1, 0, 0, 31, 39, 35, 0},
		{0, 2, 2, 1, 0, 0, 2, 1, 1, 0, 0, 31, 39, 35, 0}, {0, 2, 2, 1, 0, 1, 2, 1, 1, 1, 0, 31, 39, 35, 0},
		{0, 1, 1, 3, 2, 0, 4, 1, 2, 0, 0, 31, 39, 35, 0}, {0, 0, 3, 2, 1, 0, 0, 2, 1, 0, 64, 31, 39, 35, 0},
		{0, 1, 2, 2, 1, 1, 4, 3, 1, 0, 64, 31, 39, 35, 0}, {0, 0, 2, 1, 0, 0, 0, 0, 1, 1, 0, 31, 39, 35, 0},
		{1, 1, 3, 1, 0, 0, 0, 1, 1, 0, 0, 31, 39, 35, 0}, {1, 1, 3, 2, 1, 1, 4, 1, 3, 1, 0, 31, 39, 35, 0},
		{0, 0, 4, 1, 0, 0, 0, 1, 1, 0, 0, 31, 39, 35, 0.5f}, {0, 0, 6, 1, 0, 0, 0, 1, 1, 1, 0, 31, 39, 35, 3},
		{1, 0, 5, 1, 0, 0, 2, 1, 1, 1, 0, 31, 39, 35, 1.7f}, {0, 6, 6, 1, 0, 0, 0, 1, 1, 1, 0, 31, 39, 35, 0},
	};
	/* every format there is, one after the other (Metal does not read 32-bit integers as floats) */
	static const unsigned char floats[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 40, 41, 42, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55},
		uints[] = {1, 2, 3, 13, 14, 15, 36, 37, 38, 39, 45, 49}, ints[] = {4, 5, 6, 16, 17, 18, 32, 33, 34, 35, 46, 50};
	const int n = sizeof first / sizeof *first;
	if (k < n) return first[k];
	struct tess_case c = first[k & 1 ? 9 : 2];
	k -= n;
	c.fa = floats[k % sizeof floats], c.fu = uints[k % sizeof uints], c.fs = ints[k % sizeof ints];
	return c;
}
/* factors: entry i is uniform, i % 13 (0 is a patch that is not drawn); -1 for entry 7 */
static float tess_factor(int i) { return i == 7 ? -1 : (float)(i % 13); }
/* the bytes a buffer holds: no pattern a wrong offset would match */
static unsigned char tess_byte(int buffer, int i) { unsigned x = (unsigned)(buffer * 7919 + i) * 2654435761u; return (unsigned char)(x >> 24); }
static unsigned tess_point_index(int i) { return (unsigned)(i * 5 + 3) % 61; }
static unsigned tess_patch_index(int i) { return (unsigned)(9 - i % 10); }
/* attribute i lies at offset 4 of buffer 5 + i, elements 24 bytes apart (a: points, u: points, s: points, 3: patches, 4: instances) */
