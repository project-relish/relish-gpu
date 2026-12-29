"""kernels.py WORK: kernels.m's results against relish-offline kernels'. SPDX-License-Identifier: MIT"""
import collections, glob, math, os, struct, sys
W = sys.argv[1]; same = 0; far = []; why = collections.Counter(); wrote = 0
for j in sorted(glob.glob(W + '/*.job')):
    n = j[:-4]; L = open(j).read().split('\n'); bufs = [l.split(' ') for l in L[2:] if l]
    if not os.path.exists(n + '.ours'): why[(open(n + '.why').read()[:90] if os.path.exists(n + '.why') else 'took too long or crashed')] += 1; continue
    if os.path.exists(n + '.back') and open(n + '.back', 'rb').read() != open(n + '.ours', 'rb').read(): why['(depends on the order of the threads)'] += 1; continue
    a, b, i0 = (open(n + e, 'rb').read() for e in ('.metal', '.ours', '.in')); worst = (0, ''); wrote += a != i0
    for i, (at, stride, letters) in enumerate(bufs):
        x, y, z = a[i << 16:(i + 1) << 16], b[i << 16:(i + 1) << 16], i0[i << 16:(i + 1) << 16]
        if x == y: continue
        for o in range(0, 65536 - int(stride) + 1, int(stride)):
            if x[o:o + int(stride)] == y[o:o + int(stride)]: continue
            for k, c in enumerate(letters):
                if c == '.': continue
                s = {'f': 4, 'e': 2, 'i': 4, 'h': 2, 'b': 1}[c]; u, v = x[o + k:o + k + s], y[o + k:o + k + s]
                if u == v: continue
                p, q = (struct.unpack('<' + {'i': 'i', 'h': 'h', 'b': 'B'}.get(c, c), t)[0] for t in (u, v))
                if c in 'fe':
                    if not math.isfinite(p) and not math.isfinite(q): continue
                    e = abs(p - q) / max(1, abs(p), abs(q)) if math.isfinite(p) and math.isfinite(q) else 9
                    if e < (2e-3 if c == 'f' else 8e-3): continue
                else: e = 5
                if e > worst[0]: worst = (e, f'buffer {at} byte {o + k} {c}: before {struct.unpack("<" + {"i": "i", "h": "h", "b": "B"}.get(c, c), z[o + k:o + k + s])[0]:.6g}, Metal {p:.6g}, ours {q:.6g}')
    if worst[0]: far.append((worst[0], os.path.basename(n), L[1][:60], worst[1]))
    else: same += 1
print(same + len(far), 'kernels compared,', same, 'alike;', wrote, 'of them wrote something')
for f in sorted(far, reverse=True)[:40]: print(' ', *f)
for w, c in why.most_common(14): print(' ', c, w)
