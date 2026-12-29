#!/usr/bin/env python3
"""tess.py METAL OURS: tess-cases.h's records compared. Metal counts the vertices of a patch in the last word but four; ours keeps the edge and
inside factor there, which say how many there are: 3 a triangle, of a triangle 1.5 n^2 (n even) or (3 n^2 - 1) / 2, of a quad 2 n^2"""
import math, struct, sys
a, b = (open(p, 'rb').read() for p in sys.argv[1:3]); N = 128; bad = 0; cases = len(a) // (N * 128); drawn = 0; refused = []
quads = set(int(x) for x in sys.argv[3].split(',') if x) if len(sys.argv) > 3 else set()
if len(a) != len(b) or not cases: print('FAIL: sizes', len(a), len(b)); sys.exit(1)
for k in range(cases):
    said = 0; any_ = False
    for r in range(N):
        o = (k * N + r) * 128; x, y = a[o:o + 112], b[o:o + 112]
        nx, = struct.unpack_from('<I', x, 108); ny, = struct.unpack_from('<f', y, 108)
        any_ |= nx > 0
        n = int(ny); want = 0 if n <= 0 else (6 * n * n if k in quads else 3 * (3 * n * n // 2 if n % 2 == 0 else (3 * n * n - 1) // 2)); drawn += nx > 0
        fx, fy = struct.unpack('<27f', x[:108]), struct.unpack('<27f', y[:108]); ix, iy = struct.unpack('<27I', x[:108]), struct.unpack('<27I', y[:108])
        floats = set(range(0, 8)) | set(range(16, 24))
        diff = [i for i in range(27) if ix[i] != iy[i] and not (i in floats and (fx[i] == fy[i] or (math.isnan(fx[i]) and math.isnan(fy[i])) or abs(fx[i] - fy[i]) <= 1e-6 * abs(fx[i])))]
        if (diff or want != nx) and said < 2:
            said += 1; print(f'FAIL case {k} instance {r // 16} patch {r % 16}: Metal {nx} vertices, ours {want} (factor {ny:g})' + ''.join(f'; word {i} {fx[i]:.8g} / {fy[i]:.8g} ({ix[i]:x} / {iy[i]:x})' for i in diff[:3]))
    bad += said > 0
    if not any_: refused.append(k)
print(f'{cases} draws, {drawn} patches drawn' + (f'; nothing drawn by Metal in {refused}' if refused else '')); print('FAIL' if bad else 'PASS'); sys.exit(bad > 0)
