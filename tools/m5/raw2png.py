#!/usr/bin/env python3
"""raw2png: a relish-replay picture (OUT-cN.raw) as a PNG, no third-party modules.
   python3 raw2png.py IN.raw WIDTH HEIGHT FORMAT OUT.png [SCALE]
FORMAT is the Metal pixel format number: 70 RGBA8, 80 BGRA8, 115 RGBA16F, 105 RG32F, 125 RGBA32F, 25 R16F, 55 R32F, 10 R8.
Colour formats are drawn over a checkerboard (premultiplied alpha); RG32F shows R as grey and G as signed red/green;
NaN/inf texels are magenta. SCALE (default 4) enlarges each texel."""
import math, struct, sys, zlib

def texels(data, w, h, fmt):
    n = w * h
    if fmt in (70, 80):
        for i in range(n):
            r, g, b, a = data[i*4:i*4+4]
            if fmt == 80: r, b = b, r
            yield (r/255, g/255, b/255, a/255)
    elif fmt == 115:
        v = struct.unpack('<%de' % (n*4), data[:n*8])
        for i in range(n): yield v[i*4:i*4+4]
    elif fmt == 125:
        v = struct.unpack('<%df' % (n*4), data[:n*16])
        for i in range(n): yield v[i*4:i*4+4]
    elif fmt == 105:
        v = struct.unpack('<%df' % (n*2), data[:n*8])
        for i in range(n): yield ('rg', v[i*2], v[i*2+1])
    elif fmt in (25, 55):
        v = struct.unpack('<%d%s' % (n, 'e' if fmt == 25 else 'f'), data[:n*(2 if fmt == 25 else 4)])
        for x in v: yield ('rg', x, 0.0)
    elif fmt == 10:
        for i in range(n): yield ('rg', data[i]/255, 0.0)
    else:
        sys.exit('raw2png: format %d not handled' % fmt)

def clamp(x): return max(0, min(255, int(round(x * 255))))

def main():
    src, w, h, fmt, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    s = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    data = open(src, 'rb').read()
    px = []
    for i, t in enumerate(texels(data, w, h, fmt)):
        x, y = i % w, i // w
        if any(isinstance(c, float) and (math.isnan(c) or math.isinf(c)) for c in t[1:] if t[0] == 'rg') or \
           (t[0] != 'rg' and any(math.isnan(c) or math.isinf(c) for c in t)):
            px.append((255, 0, 255)); continue
        if t[0] == 'rg':
            g = clamp(abs(t[1]))
            gg = t[2]
            px.append((clamp(min(1, g/255 + max(0, -gg))), clamp(min(1, g/255 + max(0, gg))), g))
        else:
            r, g, b, a = t
            bg = 0.8 if ((x // 4) + (y // 4)) % 2 else 0.6
            px.append((clamp(r + bg*(1-a)), clamp(g + bg*(1-a)), clamp(b + bg*(1-a))))
    rows = []
    for y in range(h):
        line = b''.join(bytes(px[y*w + x]) * s for x in range(w))
        rows.extend([b'\x00' + line] * s)
    def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w*s, h*s, 8, 2, 0, 0, 0)) + \
          chunk(b'IDAT', zlib.compress(b''.join(rows), 9)) + chunk(b'IEND', b'')
    open(out, 'wb').write(png)

main()
