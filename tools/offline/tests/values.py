#!/usr/bin/env python3
"""The results of the runs in FOLDER/runs.txt (NAME, Metal's exit, the frontend's exit) compared: the largest difference (values.sh)"""
import math, struct, sys
W = sys.argv[1]; bad = 0
for n, a, b in (l.split() for l in open(W + '/runs.txt')):
    if a != '0' or b != '0':
        print(f'{n:22} no result from', ' and '.join(x for x, p in (('Metal', a), ('the frontend', b)) if p != '0')); bad += 1; continue
    x, y = (struct.unpack('<256f', open(f'{W}/{n}.{k}.bin', 'rb').read()) for k in ('metal', 'nir'))
    eq = lambda p, q: p == q or (math.isnan(p) and math.isnan(q))
    far = [(abs(p - q) / max(abs(p), abs(q), 1e-3), i, p, q) for i, (p, q) in enumerate(zip(x, y)) if not eq(p, q)]
    w = max(far, default=(0, 0, 0, 0), key=lambda f: f[0] if f[0] == f[0] else 9e9)
    # halves: 2^-11 a step, a few steps; loops and sums that cancel lose more (their float twins, loop_f-*, must be close)
    ok = w[0] <= (1e-3 if n.startswith('loop_f') else 4e-2 if n.startswith(('linked_loop', 'pointer')) else 4e-3)
    bad += not ok
    print(f'{n:22} {"ok  " if ok else "FAIL"} {256 - len(far)} of 256 equal' + (f', furthest {w[0]:.2e} at {w[1]}: Metal {w[2]:.6g}, here {w[3]:.6g}' if far else ''))
print('FAIL' if bad else 'PASS'); sys.exit(bad != 0)
