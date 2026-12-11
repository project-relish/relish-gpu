#!/bin/sh
# Symbolize the newest crash report of a relish-gpu tool from the phone with the Mac's unstripped binary.
#   sh tools/symbolize-crash.sh relish-m2test [host]
set -e
name=${1:?tool name}; host=${2:-guacmac}
here=$(cd "$(dirname "$0")/.." && pwd)
bin=$here/out/$name
ssh "$host" "f=\$(ls -t /Library/Logs/DiagnosticReports/$name* 2>/dev/null | head -1); cat \"\$f\"" > "$here/out/$name.ips"
python3 - "$here/out/$name.ips" "$bin" <<'PY'
import json, subprocess, sys
text = open(sys.argv[1]).read()
body = json.loads(text[text.index('\n') + 1:])
images = body['usedImages']
print(body['exception'].get('type'), body['exception'].get('subtype', ''))
for t in body['threads']:
    if not t.get('triggered'):
        continue
    for f in t['frames']:
        img = images[f['imageIndex']]
        off = f['imageOffset']
        name = img.get('name', '?')
        sym = f.get('symbol', '')
        if name == sys.argv[2].split('/')[-1]:
            out = subprocess.run(['atos', '-arch', 'arm64e', '-o', sys.argv[2], '-l', '0x100000000', hex(0x100000000 + off)],
                                 capture_output=True, text=True).stdout.strip()
            print(f'  {name}+{off:#x}  {out}')
        else:
            print(f'  {name}+{off:#x}  {sym}')
PY
