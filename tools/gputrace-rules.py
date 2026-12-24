#!/usr/bin/env python3
"""Compare the three GMEM rules of patches/mesa/0043 in one GPU trace made with /var/local/relish-nmb-gmem-ab.

  python3 tools/gputrace-rules.py backboardd-PID.csv[.gz]

Passes into iOS's frame carry their rule in flush_batch's gmem_reason (bits 8-9, rule + 1). They are compared among
passes of the same size and draw count, weighted by how often each occurs under all rules together. Only reads the file.
"""
import collections, gzip, re, sys

NAMES = ['0 sysmem always (before 368)', '1 GMEM over 5 draws', '2 GMEM where freedreno would']
f = sys.argv[1]
KV = re.compile(r'(\w+)=([^,\s]+)')
FB = re.compile(r'gmem_reason=([0-9a-f]+), num_draws=(\d+)')
t = collections.defaultdict(lambda: ([], [], []))
modes = [collections.Counter() for _ in NAMES]
rule = draws = cur = None
read = False
mode = '?'
for line in (gzip.open(f, 'rt', errors='replace') if f.endswith('.gz') else open(f, errors='replace')):
    p = line.rstrip('\n').split(',', 4)
    if len(p) < 4 or not p[2].isdigit():
        continue
    ev, q = p[3], p[4] if len(p) > 4 else ''
    if ev == 'flush_batch':
        m = FB.search(q)
        rule = cur = None
        if m:
            r = int(m.group(1), 16)
            rule, read, draws = ((r >> 8) & 3) - 1, bool(r & 0x20), int(m.group(2))
    elif ev in ('render_gmem', 'render_sysmem'):
        mode = ev[7:]
    elif ev == 'start_render_pass':
        k = dict(KV.findall(q))
        cur = (int(p[2]), k.get('width'), k.get('height'))
    elif ev == 'end_render_pass' and cur:
        us = (int(p[2]) - cur[0]) / 1e3
        if rule is not None and rule >= 0 and 0 <= us < 1e6:
            t[(cur[1] + 'x' + cur[2], draws, read)][rule].append(us)
            modes[rule][mode] += 1
        cur = None
if not t:
    sys.exit('no passes with a rule in this trace')
total, compared = [0.0] * 3, 0
groups = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
for (size, n, rd), v in t.items():
    if min(map(len, v)) < 5:
        continue
    c = sum(map(len, v))
    compared += c
    g = groups[(size, '1' if n == 1 else '2-5' if n <= 5 else '6-15' if n <= 15 else '16+', rd)]
    g[0] += c
    for i in range(3):
        x = c * sum(v[i]) / len(v[i])
        total[i] += x
        g[1 + i] += x
every = sum(len(x) for v in t.values() for x in v)
print(f'{every} passes with a rule, {compared} compared (same size and draw count under all three)')
for i, n in enumerate(NAMES):
    print(f'  rule {n:32s} {total[i] / 1e3:8.0f} ms  {100 * total[i] / max(total[0], 1e-9):5.0f}%   {dict(modes[i])}')
print('\n  target     draws  reads the screen  passes     avg us by rule: 0, 1, 2')
for (size, n, rd), g in sorted(groups.items(), key=lambda x: -x[1][1])[:20]:
    print(f'  {size:10s} {n:5s}  {"yes" if rd else "no":16s} {g[0]:6d}  ' + ' '.join(f'{x / g[0]:9.0f}' for x in g[1:]))
