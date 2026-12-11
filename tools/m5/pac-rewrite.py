#!/usr/bin/env python3
"""Routes the indirect branches of the Rust code in a linked arm64e image through the rl_pac_call_xN trampolines
(tools/m5/relish_pac.c): every blr Xn / br Xn inside a function the link map gives to an object of ARCHIVE becomes
bl / b rl_pac_call_xN, in place, before the image is signed. blr/br x30 is left alone and counted.

  pac-rewrite.py IMAGE MAP ARCHIVE_NAME

Copyright 2026 Project Relish. SPDX-License-Identifier: MIT"""
import re
import struct
import sys
from pathlib import Path

if len(sys.argv) != 4:
    sys.exit(__doc__)
image, archive = Path(sys.argv[1]), sys.argv[3]
lines = Path(sys.argv[2]).read_text(errors='replace').splitlines()
data = bytearray(image.read_bytes())

objects, text, symbols, part = set(), None, [], None
for line in lines:
    if line.startswith('# Object files:'):
        part = 'objects'
    elif line.startswith('# Sections:'):
        part = 'sections'
    elif line.startswith('# Symbols:'):
        part = 'symbols'
    elif line.startswith('# Dead Stripped'):
        part = None
    elif line.startswith('#') or not line.strip():
        continue
    elif part == 'objects':
        m = re.match(r'\[\s*(\d+)\]\s+(.*)$', line)
        if m and archive in m.group(2):
            objects.add(int(m.group(1)))
    elif part == 'sections':
        f = line.split()
        if len(f) >= 4 and f[2] == '__TEXT' and f[3] == '__text':
            text = (int(f[0], 16), int(f[1], 16))
    elif part == 'symbols':
        m = re.match(r'(0x[0-9A-Fa-f]+)\s+(0x[0-9A-Fa-f]+)\s+\[\s*(\d+)\]\s+(.*)$', line)
        if m:
            symbols.append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(3)), m.group(4)))
if not objects or not text:
    sys.exit('pac-rewrite: the map names no object of %s, or no __TEXT,__text' % archive)
tramp = {int(m.group(1)): a for a, _, _, n in symbols for m in [re.fullmatch(r'_rl_pac_call_x(\d+)', n)] if m}
if sorted(tramp) != list(range(30)):
    sys.exit('pac-rewrite: trampolines missing: %s' % sorted(set(range(30)) - set(tramp)))

# __TEXT: virtual address -> file offset
ncmds, at, seg = struct.unpack_from('<I', data, 16)[0], 32, None
for _ in range(ncmds):
    cmd, size = struct.unpack_from('<II', data, at)
    if cmd == 0x19 and data[at + 8:at + 24].rstrip(b'\0') == b'__TEXT':
        seg = struct.unpack_from('<QQQ', data, at + 24)
    at += size
vmaddr, _, fileoff = seg
lo, hi = text[0], text[0] + text[1]
counts = {'blr': 0, 'br': 0, 'x30': 0}
for address, size, index, _ in symbols:
    if index not in objects or not lo <= address < hi:
        continue
    for pc in range(address, min(address + size, hi), 4):
        off = pc - vmaddr + fileoff
        word = struct.unpack_from('<I', data, off)[0]
        kind = {0xD63F0000: 'blr', 0xD61F0000: 'br'}.get(word & 0xFFFFFC1F)
        if not kind:
            continue
        reg = (word >> 5) & 31
        if reg == 30:
            counts['x30'] += 1
            continue
        delta = (tramp[reg] - pc) >> 2
        if not -(1 << 25) <= delta < (1 << 25):
            sys.exit('pac-rewrite: trampoline out of branch range at %#x' % pc)
        struct.pack_into('<I', data, off, (0x94000000 if kind == 'blr' else 0x14000000) | (delta & 0x3FFFFFF))
        counts[kind] += 1
image.write_bytes(data)
print('pac-rewrite: %d blr, %d br through the trampolines, %d x30 left (%d objects of %s)'
      % (counts['blr'], counts['br'], counts['x30'], len(objects), archive))
