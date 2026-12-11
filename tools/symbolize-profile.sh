#!/bin/sh
# Symbolize a kern.sweet_profile process report (leaf/incl lines "TAG COUNT 0xPC") with the Mac's unstripped binary.
#   sh tools/symbolize-profile.sh REPORT.txt out/BINARY
set -e
report=${1:?report}; bin=${2:?binary}
python3 - "$report" "$bin" <<'PY'
import re, subprocess, sys
text = open(sys.argv[1]).read()
# `sysctl -w` prints the previous report too: keep only the last one
starts = [m.start() for m in re.finditer(r'^(?:kern\.sweet_profile: )?profile \S+\[\d+\]', text, re.M)]
if starts:
    text = text[starts[-1]:]
m = re.search(r'mh 0x([0-9a-f]+)', text)
if not m:
    sys.exit('no "mh 0x..." line (the executable load address) in the report')
mh = int(m.group(1), 16)
rows = re.findall(r'^(leaf|incl) (\d+) 0x([0-9a-f]+)', text, re.M)
addrs = sorted({int(a, 16) for _, _, a in rows})
out = subprocess.run(['atos', '-arch', 'arm64e', '-o', sys.argv[2], '-l', hex(mh)] + [hex(a) for a in addrs],
                     capture_output=True, text=True).stdout.splitlines()
names = dict(zip(addrs, out))
head = text.split('\n')[0]
print(head)
for tag in ('leaf', 'incl'):
    print(f'== {tag}')
    for t, n, a in rows:
        if t == tag:
            print(f'{int(n):6d}  {names.get(int(a, 16), a)}')
PY
