#!/usr/bin/env python3
"""relish-nmb dump (1920x1080 BGRA8, rows 7680 bytes) -> PNG, without third-party modules:
python3 tools/m5/raw2png.py FILE.raw... (writes FILE.png beside each, at half size)"""
import struct, sys, zlib

for path in sys.argv[1:]:
    data = open(path, "rb").read()
    # a full dump (1920x1080, shown at half size) or a quarter-size one (480x270, shown as is)
    W, H, STEP = (480, 270, 1) if len(data) == 480 * 270 * 4 else (1920, 1080, 2)
    ROW = W * 4
    rows = []
    for y in range(0, H, STEP):
        line = data[y * ROW:(y + 1) * ROW]
        out = bytearray(b"\0")
        for x in range(0, W, STEP):
            b, g, r = line[x * 4], line[x * 4 + 1], line[x * 4 + 2]
            out += bytes((r, g, b))
        rows.append(bytes(out))
    raw = b"".join(rows)
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W // STEP, H // STEP, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    out = path[:-4] + ".png"
    open(out, "wb").write(png)
    print(out)
