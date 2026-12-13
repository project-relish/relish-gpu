#!/bin/sh
# Symbolize a kern.sweet_profile process report (leaf/incl lines "TAG COUNT 0xPC") with the Mac's unstripped binaries.
#   sh tools/symbolize-profile.sh REPORT.txt out/BINARY [out/LIBRARY@0xLOADADDRESS ...]
# The main binary's load address comes from the report ("mh 0x..."); a library's from the program itself (dladdr's
# dli_fbase; relish-mtlnative prints "image ... at 0x..."). Addresses in none of them are printed as they are.
set -e
report=${1:?report}; bin=${2:?binary}; shift 2
python3 - "$report" "$bin" "$@" <<'PY'
import re, subprocess, sys
text = open(sys.argv[1]).read()
# `sysctl -w` prints the previous report too: keep only the last one
starts = [m.start() for m in re.finditer(r'^(?:kern\.sweet_profile: )?profile \S+\[\d+\]', text, re.M)]
if starts:
    text = text[starts[-1]:]
m = re.search(r'mh 0x([0-9a-f]+)', text)
if not m:
    sys.exit('no "mh 0x..." line (the executable load address) in the report')
images = [(sys.argv[2], int(m.group(1), 16))]
for arg in sys.argv[3:]:
    path, base = arg.rsplit('@', 1)
    images.append((path, int(base, 16)))

def text_size(path):
    out = subprocess.run(['otool', '-l', path], capture_output=True, text=True).stdout
    for seg in out.split('Load command'):
        if 'segname __TEXT' in seg:
            return int(re.search(r'vmsize 0x([0-9a-f]+)', seg).group(1), 16)
    return 0
spans = [(p, b, b + text_size(p)) for p, b in images]
rows = re.findall(r'^(leaf|incl) (\d+) 0x([0-9a-f]+)', text, re.M)
names = {}
for path, lo, hi in spans:
    addrs = sorted({int(a, 16) for _, _, a in rows if lo <= int(a, 16) < hi})
    if addrs:
        out = subprocess.run(['atos', '-arch', 'arm64e', '-o', path, '-l', hex(lo)] + [hex(a) for a in addrs],
                             capture_output=True, text=True).stdout.splitlines()
        short = path.rsplit('/', 1)[-1]
        names.update({a: f'{n}  [{short}]' for a, n in zip(addrs, out)})
print(text.split('\n')[0])
for tag in ('leaf', 'incl'):
    print(f'== {tag}')
    for t, n, a in rows:
        if t == tag:
            print(f'{int(n):6d}  {names.get(int(a, 16), "0x" + a)}')
PY
