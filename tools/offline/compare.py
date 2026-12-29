#!/usr/bin/env python3
"""Two results of relish-offline: python3 compare.py REFERENCE.tsv NEW.tsv [-v]. Exit 1 if something that built no longer does."""
import collections, sys
def load(p):
    r = {}
    for l in open(p, errors='replace'):
        f = l.rstrip('\n').split('\t')
        if len(f) >= 6: r[(f[0], f[2])] = f
    return r
def code(f): return [t for t in f[4].split() if ':' in t]
def instrs(f):
    n = 0
    for t in code(f):
        a = t.split(':')[1].split('/')[0]
        n += int(a) if a.isdigit() else 0
    return n
a, b = load(sys.argv[1]), load(sys.argv[2]); v = '-v' in sys.argv
lost = [k for k in a if a[k][3] == 'built' and (k not in b or b[k][3] != 'built')]
won = [k for k in b if b[k][3] == 'built' and k in a and a[k][3] != 'built']
both = [k for k in a if k in b and a[k][3] == b[k][3] == 'built']
diff = [k for k in both if code(a[k]) != code(b[k])]
print(f'{len(a)} before, {len(b)} now: built {sum(f[3]=="built" for f in a.values())} -> {sum(f[3]=="built" for f in b.values())}; '
      f'lost {len(lost)}, new {len(won)}, same code {len(both)-len(diff)}, other code {len(diff)} '
      f'({sum(instrs(a[k]) for k in diff)} -> {sum(instrs(b[k]) for k in diff)} instructions)')
for k in lost: print('LOST', k[0], k[1], b[k][3:] if k in b else 'not in the new result')
for k in (diff if v else diff[:15]): print('CODE', k[0], k[1], a[k][4], '->', b[k][4])
if v:
    for k in won: print('NEW ', k[0], k[1], b[k][4], '  was:', a[k][5])
print('refused now:')
for w, n in collections.Counter((f[1], f[5].split(': ', 1)[-1] if f[1].startswith('render') else f[5]) for f in b.values() if f[3] != 'built').most_common(60 if v else 25):
    print(f'  {n:4} {w[0]}: {w[1][:200]}')
sys.exit(1 if lost else 0)
