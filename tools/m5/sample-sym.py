#!/usr/bin/env python3
"""sample-sym: names for librelish_nmb.dylib frames in a macOS `sample` report, from the Mac's unstripped build.
   python3 tools/m5/sample-sym.py SAMPLE.txt [DYLIB] > SAMPLE-sym.txt
DYLIB defaults to out/librelish_nmb.dylib (the build that was installed: the bundle's copy is the same code, stripped
and PAC-lowered in place, so offsets match). Each "???  (in librelish_nmb.dylib)  load address B + 0xOFF" becomes the
function name (atos, demangled), and a per-function self/total summary is printed first."""
import collections, os, re, subprocess, sys

src = sys.argv[1]
here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
dylib = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, 'out', 'librelish_nmb.dylib')
text = open(src).read()
pat = re.compile(r'\?\?\?  \(in librelish_nmb\.dylib\)  load address (0x[0-9a-f]+) \+ (0x[0-9a-f]+)  \[(0x[0-9a-f]+)\]')
offs = sorted({m.group(2) for m in pat.finditer(text)}, key=lambda o: int(o, 16))
names = {}
if offs:
    base = 0x100000000
    out = subprocess.run(['atos', '-arch', 'arm64e', '-o', dylib, '-l', hex(base)] + [hex(base + int(o, 16)) for o in offs],
                         capture_output=True, text=True).stdout.splitlines()
    for o, n in zip(offs, out):
        n = re.sub(r' \(in librelish_nmb\.dylib\)', '', n.strip())
        n = re.sub(r'::h[0-9a-f]{16}', '', n)  # Rust hashes
        names[o] = n
text = pat.sub(lambda m: f'{names.get(m.group(2), "???")}  (relish +{m.group(2)})', text)

# per function: samples where it is the top frame (self) and where it is anywhere on the stack (total, once per stack)
lines = text.split('\n')
selfc, total = collections.Counter(), collections.Counter()
stack = []
for l in lines:
    m = re.match(r'^([ +!:|]*)(\d+) (.*?)  (?:\(in |\(relish |\[)', l)
    if not m:
        continue
    depth, n, fn = len(m.group(1)), int(m.group(2)), m.group(3).strip()
    fn = re.sub(r'\s+\+ \d+$', '', fn)
    while stack and stack[-1][0] >= depth:
        d, c, f, kids = stack.pop()
        if c - kids > 0:
            selfc[f] += c - kids
    if stack:
        stack[-1][3] += n
    stack.append([depth, n, fn, 0])
while stack:
    d, c, f, kids = stack.pop()
    if c - kids > 0:
        selfc[f] += c - kids
print('== self samples (top of stack), excluding waits')
for f, c in selfc.most_common(60):
    if re.search(r'wait|trap|kevent|workq|start_wqthread', f):
        continue
    print(f'{c:6d}  {f[:160]}')
print()
print(text)
