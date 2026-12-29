#!/usr/bin/env python3
"""Recorded fragment functions, with a pipeline's own constants, on this Mac's GPU and through our compiler (its NIR, on the CPU): the same made-up
varyings, buffers and textures, a 2x2 quad each. Apple's code stays in the work folder, outside every repository.
  pixels.py modules WORK BC...        AIR modules made for iOS into libraries this Mac loads (WORK/mod)
  pixels.py jobs WORK RECIPES.txt     a job for every fragment function and set of constants (relish-offline recipes)
  pixels.py compare WORK [NAME]       WORK/job/*.metal against *.ours
SPDX-License-Identifier: MIT"""
import glob, hashlib, math, os, random, re, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SETS = 4
TYPES = {}
for base, first, size, ch in (('float', 3, 4, 'f'), ('half', 16, 2, 'e'), ('int', 29, 4, 'i'), ('uint', 33, 4, 'I'), ('short', 37, 2, 'h'), ('ushort', 41, 2, 'H'), ('char', 45, 1, 'b'), ('uchar', 49, 1, 'B'), ('bool', 53, 1, '?')):
    for n in range(1, 5): TYPES[base + (str(n) if n > 1 else '')] = (first + n - 1, size, n, ch)

def modules(work, files):
    out = work + '/mod/'; os.makedirs(out, exist_ok=True)
    tools = os.path.dirname(subprocess.run(['xcrun', '-sdk', 'macosx', '-f', 'metal'], capture_output=True, text=True).stdout.strip()) + '/'
    def one(f):
        n = os.path.basename(f)[:-3]; b = open(f, 'rb').read()
        if os.path.exists(out + n + '.metallib'): return n, ''
        if b[:4] == b'\xde\xc0\x17\x0b': o, l = struct.unpack_from('<2I', b, 8); b = b[o:o + l]
        open(out + n + '.bc', 'wb').write(b)
        t = subprocess.run(['xcrun', 'metal-opt', '-S', out + n + '.bc', '-o', '-'], capture_output=True, text=True).stdout
        if 'target triple' not in t:
            t = subprocess.run([tools + 'metal-objdump', '--disassemble', out + n + '.bc'], capture_output=True, text=True).stdout; t = t[t.find('; ModuleID'):]
        t = re.sub(r'air64[a-z0-9_]*-apple-ios[0-9.]*', 'air64-apple-macosx27.0.0', t)
        if '!air.version' not in t:  # (OpenGL's, made by AppleMetalGLRenderer)
            t += '\n!air.version = !{!990001}\n!air.language_version = !{!990002}\n!990001 = !{i32 2, i32 6, i32 0}\n!990002 = !{!"Metal", i32 3, i32 1, i32 0}\n'
        open(out + n + '.ll', 'w').write(t)
        a = subprocess.run([tools + 'metal-as', out + n + '.ll', '-o', out + n + '.air'], capture_output=True, text=True)
        c = subprocess.run([tools + 'metallib', out + n + '.air', '-o', out + n + '.metallib'], capture_output=True, text=True)
        return n, (a.stderr + c.stderr)[:150]
    with ThreadPoolExecutor(8) as p: r = list(p.map(one, files))
    bad = [x for x in r if x[1]]; print(len(r), 'modules,', len(bad), 'not made'); [print(' ', *x) for x in bad[:5]]

def split(s):
    """the parts of a metadata node's text"""
    parts, depth, quote, at = [], 0, False, 0
    for i, c in enumerate(s):
        if c == '"': quote = not quote
        elif quote: continue
        elif c in '({[<': depth += 1
        elif c in ')}]>': depth -= 1
        elif c == ',' and not depth: parts.append(s[at:i].strip()); at = i + 1
    return parts + [s[at:].strip()] if s.strip() else []

class Module:
    def __init__(self, path):
        t = open(path).read(); self.nodes = {}; self.named = {}
        for m in re.finditer(r'^!([\w.]+) = (?:distinct )?!\{(.*)\}$', t, re.M):
            (self.nodes if m[1].isdigit() else self.named)[m[1]] = split(m[2])
    def node(self, ref): return self.nodes.get(ref[1:], [])
def text(x): return x[2:-1] if x.startswith('!"') else None
def num(x): return int(x.split()[-1]) if re.match(r'i\d+ -?\d+$', x) else None
def after(n, key, k=1):
    for i, x in enumerate(n):
        if text(x) == key and i + k < len(n): return n[i + k]
def has(n, key): return any(text(x) == key for x in n)

def value(rng, base, k):
    if base in ('float', 'half'):
        r = rng.random()
        return rng.choice([0.0, 1.0, 0.5]) if r < .2 else rng.uniform(-1.5, 1.5) if r < .35 + .1 * k else rng.uniform(0.02, 1)
    if base == 'bool': return rng.random() < .5
    return rng.randrange(0, 4)
def scalar(b, at, base, ch, size, v):
    if at + size <= len(b): struct.pack_into('<' + ch, b, at, v)
def fill(rng, k, b, at, size, tname, info, mod):
    """one element of a type into b"""
    t = tname.replace('packed_', '').replace('metal::', '')
    if info is not None:
        i = 0
        while i < len(info):
            sub = None
            if text(info[i]) == 'air.struct_type_info': sub = mod.node(info[i + 1]); i += 2
            if i + 4 >= len(info) or num(info[i]) is None: i += 1; continue
            off, sz, n = num(info[i]), num(info[i + 1]), num(info[i + 2]); ty = text(info[i + 3]); i += 5
            for e in range(max(n, 1)): fill(rng, k, b, at + off + e * sz, sz, ty or '', sub, mod)
        return
    m = re.match(r'(float|half)(\d)x(\d)$', t)
    if m:
        size1 = 4 if m[1] == 'float' else 2; rows = int(m[3]); step = size1 * (4 if rows == 3 else rows)
        for c in range(int(m[2])):
            for r in range(rows): scalar(b, at + c * step + r * size1, m[1], 'f' if size1 == 4 else 'e', size1, value(rng, m[1], k))
        return
    if t in TYPES:
        _, size1, n, ch = TYPES[t]; base = t.rstrip('234')
        for c in range(n): scalar(b, at + c * size1, base, ch, size1, value(rng, base, k))
        return
    for c in range(0, size - size % 4, 4): scalar(b, at + c, 'uint', 'I', 4, rng.randrange(0, 3))  # an enum, or a type not told

KINDS = {'texture1d': 0, 'texture1d_array': 1, 'texture2d': 2, 'texture2d_array': 3, 'texture3d': 7}
def jobs(work, listing):
    os.makedirs(work + '/job', exist_ok=True); os.makedirs(work + '/vs', exist_ok=True); seen = {}; mods = {}; skipped = {}; sources = {}
    for line in open(listing):
        path, vh, vn, vl, vc, fh, fn, fl, fc = line.rstrip('\n').split('\t')
        if (fh, fc) in seen: seen[fh, fc][1] += 1; continue
        def no(why): skipped[why] = skipped.get(why, 0) + 1
        if not os.path.exists(f'{work}/mod/{fh}.metallib'): no('module not made'); continue
        if fl != '0': no('linked functions'); continue
        mod = mods.get(fh) or mods.setdefault(fh, Module(f'{work}/mod/{fh}.ll')); entry = mod.node(mod.named['air.fragment'][0])
        outs, ins = (mod.node(entry[i]) for i in (1, 2)); job = hashlib.md5((fh + fc).encode()).hexdigest()[:16]; seen[fh, fc] = [job, 1]
        half = False; head = [f'recipe {path}', f'flib {work}/mod/{fh}.metallib {fn}']; given = {}
        for c in fc.split(','):
            if c: i, b = c.split(':'); given[int(i, 16)] = int(b, 16)
        for ref in mod.named.get('air.function_constants', []):
            n = mod.node(ref); ty, idx = text(n[1]), num(n[3])
            if idx in given and ty in TYPES and TYPES[ty][1] * TYPES[ty][2] > 8 and idx | 0x80000000 not in given: half = True  # (recorded before 386)
            if idx in given and ty in TYPES:
                b = struct.pack('<QQ', given[idx], given.get(idx | 0x80000000, 0)); head.append(f'const {idx} {TYPES[ty][0]} {b[:TYPES[ty][1] * TYPES[ty][2]].hex()}')
        why = 'a recipe with half a constant' if half else None; targets = {}; vary = []; bufs = []; texs = []; smps = []
        for ref in outs:
            n = mod.node(ref); rt = after(n, 'air.render_target'); ty = text(after(n, 'air.arg_type_name') or '') or ''
            if rt and num(rt) is not None and ty in TYPES: targets[num(rt)] = TYPES[ty][2] if TYPES[ty][3] in 'fe' else 0
        for ref in ins:
            n = mod.node(ref); at = num(after(n, 'air.location_index') or ''); ty = text(after(n, 'air.arg_type_name') or '') or ''
            if has(n, 'air.fragment_input'): vary.append((text(after(n, 'air.fragment_input')), text(after(n, 'air.arg_name') or '!""'), ty, has(n, 'air.flat')))
            elif has(n, 'air.indirect_buffer') or has(n, 'air.visible_function_table') or has(n, 'air.imageblock_data'): why = 'argument buffer or table'
            elif has(n, 'air.buffer'): bufs.append((at, num(after(n, 'air.buffer_size') or '') or 0, num(after(n, 'air.arg_type_size') or '') or 16, ty, mod.node(after(n, 'air.struct_type_info')) if has(n, 'air.struct_type_info') else None))
            elif has(n, 'air.texture'):
                many = re.match(r'array<(.*), *(\d+)>$', ty); one = many[1] if many else ty
                texs += [(at + i, one.split('<')[0], one) for i in range(int(many[2]) if many else 1)]
            elif has(n, 'air.sampler'): smps.append(at)
            elif has(n, 'air.render_target'): targets.setdefault(num(after(n, 'air.render_target')) or 0, 0)
        for at, k, ty in texs:
            if k not in KINDS or not re.search('float|half', ty): why = why or 'texture of a kind not made: ' + ty.replace(' ', '')
        if not any(targets.values()): why = why or 'no color of floats'
        if why: no(why); continue
        # the vertex function that hands over the varyings
        src = '#include <metal_stdlib>\nusing namespace metal;\nstruct V { float4 position [[position]];\n'; body = ''; made = []
        for i, (link, name, ty, flat) in enumerate(vary):
            if ty not in TYPES: why = 'varying of type ' + ty; break
            made.append((link, ty, flat)); u = re.match(r'user\((.*)\)$', link); m = name if re.match(r'[A-Za-z_]\w*$', name) else f'v{i}'
            src += f'{ty} {m}{" [[user(" + u[1] + ")]]" if u else ""};\n'; comps = TYPES[ty][2]
            sw = 'xyzw'[:comps]; body += f'o.{m} = {ty}((v[{3 * i}] + p.x * v[{3 * i + 1}] + p.y * v[{3 * i + 2}]).{sw});\n'
        if why: no(why); continue
        src += '};\nvertex V relish_vertex(uint i [[vertex_id]], constant float4 *v [[buffer(0)]]) { float2 q = float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1), p = float2(q.x + 1, 1 - q.y); V o; o.position = float4(q, 0.5, 1);\n' + body + 'return o; }\n'
        vid = hashlib.md5(src.encode()).hexdigest()[:16]; sources[vid] = src; head.append(f'vlib {work}/vs/{vid}.metallib')
        head += [f'out {t} {c}' for t, c in targets.items()] + [f'smp {s}' for s in smps]; rng = random.Random(job); lines = head
        for k in range(SETS):
            lines.append('set')
            for link, ty, flat in made:
                fl32 = TYPES[ty][3] in 'fe'; v = [rng.uniform(.15, .85) if k < 2 else rng.uniform(-.2, 1.2) if k == 2 else rng.choice([0, 1, .5, .25]) for _ in range(4)] if fl32 else [float(rng.randrange(0, 3)) for _ in range(4)]
                g = [rng.uniform(-.03, .03) if fl32 and not flat and k != 3 else 0.0 for _ in range(8)]
                lines.append(f'vary {link} {int(not fl32)} ' + ' '.join('%.9g' % struct.unpack('<f', struct.pack('<f', x))[0] for x in v + g))
            for at, size, one, ty, info in bufs:
                n = size or min(max(one * 16, 256), 8192); b = bytearray(n)
                for e in range(0, n, max(one, 1)): fill(rng, k, b, e, one, ty, info, mod)
                lines.append(f'buf {at} {b.hex()}')
            for at, kind, _ in texs:
                w = 64; h = 1 if kind.startswith('texture1d') else 48; l = 8 if kind in ('texture3d', 'texture2d_array', 'texture1d_array') else 1
                r = [rng.uniform(.1, .6) for _ in range(4)] + [rng.uniform(-.1, .4) / 64 for _ in range(8)] + [rng.uniform(0, .02) for _ in range(4)]
                lines.append(f'tex {at} {KINDS[kind]} {w} {h} {l} ' + ' '.join('%.9g' % struct.unpack('<f', struct.pack('<f', x))[0] for x in r))
        open(f'{work}/job/{job}', 'w').write('\n'.join(lines) + '\n')
    def lib(vid):
        f = f'{work}/vs/{vid}'
        if os.path.exists(f + '.metallib'): return ''
        open(f + '.metal', 'w').write(sources[vid]); return subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-w', f + '.metal', '-o', f + '.metallib'], capture_output=True, text=True).stderr[:300]
    with ThreadPoolExecutor(8) as p: bad = [x for x in p.map(lib, sources) if x]
    print(len(seen), 'functions with constants,', len(glob.glob(work + '/job/' + '?' * 16)), 'jobs,', len(sources), 'vertex functions,', len(bad), 'of them not made'); print(bad[:2] or ''); print('left out:', skipped)
    open(work + '/names.txt', 'w').writelines(f'{j}\t{n}\t{r[0][:8]}\n' for r, (j, n) in seen.items())

def vertices(work, listing):
    """a kernel around each recorded vertex function: what it is given comes from a buffer (29), all it returns goes to one (30); 4 vertices a set"""
    os.makedirs(work + '/vjob', exist_ok=True); os.makedirs(work + '/vmod', exist_ok=True); seen = {}; mods = {}; skipped = {}; made = {}
    tools = os.path.dirname(subprocess.run(['xcrun', '-sdk', 'macosx', '-f', 'metal'], capture_output=True, text=True).stdout.strip()) + '/'
    for line in open(listing):
        path, h, name, linked, consts, *_ = line.rstrip('\n').split('\t')
        if (h, consts) in seen: continue
        seen[h, consts] = 1
        def no(why): skipped[why] = skipped.get(why, 0) + 1
        if not os.path.exists(f'{work}/mod/{h}.ll'): no('module not made'); continue
        if linked != '0': no('linked functions'); continue
        ll = open(f'{work}/mod/{h}.ll').read(); mod = mods.get(h) or mods.setdefault(h, Module(f'{work}/mod/{h}.ll')); entry = mod.node(mod.named['air.vertex'][0])
        m = re.match(r'(.*) \((.*)\)\* (@.*)$', entry[0])
        if not m: no('a type not read'); continue
        rt, ptypes, fn = m[1], split(m[2]), m[3]; outs, ins = mod.node(entry[1]), mod.node(entry[2]); why = None
        fields = split(rt[2:-2]) if rt.startswith('<{') else split(rt[1:-1]) if rt.startswith('{') else [rt]
        if len(fields) != len(outs) or len(ins) != len(ptypes): no('fields and metadata'); continue
        given = {int(c.split(':')[0], 16): int(c.split(':')[1], 16) for c in consts.split(',') if c}; job = hashlib.md5((h + consts).encode()).hexdigest()[:16]
        head = [f'recipe {path}', f'klib {work}/vmod/{h}.metallib relish_run']
        for ref in mod.named.get('air.function_constants', []):
            n = mod.node(ref); ty, idx = text(n[1]), num(n[3])
            if idx in given and ty in TYPES:
                if TYPES[ty][1] * TYPES[ty][2] > 8 and idx | 0x80000000 not in given: why = 'a recipe with half a constant'
                b = struct.pack('<QQ', given[idx], given.get(idx | 0x80000000, 0)); head.append(f'const {idx} {TYPES[ty][0]} {b[:TYPES[ty][1] * TYPES[ty][2]].hex()}')
        params, meta, calls, body, bufs, values = [], [], [], '', [], []
        for i, ref in enumerate(ins):
            n = mod.node(ref); ty = text(after(n, 'air.arg_type_name') or '') or ''; at = num(after(n, 'air.location_index') or '')
            if has(n, 'air.buffer') and not has(n, 'air.indirect_buffer'):
                k = len(params); params.append(f'{ptypes[i]} %b{i}'); meta.append('!{' + ', '.join([f'i32 {k}'] + n[1:]) + '}'); calls.append(f'{ptypes[i]} %b{i}')
                bufs.append((at, num(after(n, 'air.buffer_size') or '') or 0, num(after(n, 'air.arg_type_size') or '') or 16, ty, mod.node(after(n, 'air.struct_type_info')) if has(n, 'air.struct_type_info') else None))
            elif has(n, 'air.vertex_input') or has(n, 'air.vertex_id') or has(n, 'air.instance_id') or has(n, 'air.base_instance') or has(n, 'air.base_vertex') or has(n, 'air.amplification_id'):
                if ty not in TYPES: why = 'an input of type ' + ty; break
                j = len(values); values.append(('attr %d' % at if has(n, 'air.vertex_input') else 'vid' if has(n, 'air.vertex_id') else 'iid' if has(n, 'air.instance_id') else 'zero', ty))
                body += f'  %o{j} = add i32 %base, {j}\n  %p{j} = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %in, i32 %o{j}\n  %q{j} = bitcast <4 x i32> addrspace(1)* %p{j} to {ptypes[i]} addrspace(1)*\n  %v{j} = load {ptypes[i]}, {ptypes[i]} addrspace(1)* %q{j}, align 16\n'
                calls.append(f'{ptypes[i]} %v{j}')
            else: why = 'an input of a kind not made: ' + str([text(x) for x in n if text(x) and text(x).startswith('air.')][:2]); break
        names = []
        for ref in outs:
            n = mod.node(ref); ty = text(after(n, 'air.arg_type_name') or '') or ''
            if ty not in TYPES: why = why or 'an output of type ' + ty
            names.append(('pos' if has(n, 'air.position') else text(after(n, 'air.vertex_output')) if has(n, 'air.vertex_output') else '-', ty, has(n, 'air.function_constant')))
        if len(values) > 16 or len(fields) > 32: why = why or 'too many'
        if why: no(why); continue
        if h not in made:
            body2 = f'  %r = call {rt} {fn}({", ".join(calls)})\n'
            for j, f in enumerate(fields):
                val = '%r' if len(fields) == 1 and not rt.startswith(('<{', '{')) else f'%f{j}'
                if val != '%r': body2 += f'  %f{j} = extractvalue {rt} %r, {j}\n'
                body2 += f'  %a{j} = add i32 %obase, {j}\n  %w{j} = getelementptr inbounds <4 x i32>, <4 x i32> addrspace(1)* %out, i32 %a{j}\n  %x{j} = bitcast <4 x i32> addrspace(1)* %w{j} to {f} addrspace(1)*\n  store {f} {val}, {f} addrspace(1)* %x{j}, align 16\n'
            k = len(params); sig = [p.rsplit(' ', 1)[0] for p in params] + ['<4 x i32> addrspace(1)*', '<4 x i32> addrspace(1)*', 'i32']
            t = re.sub(r'^!air\.vertex = .*$', '!air.kernel = !{!980000}', ll, flags=re.M)
            t += f'\ndefine void @relish_run({", ".join(params + ["<4 x i32> addrspace(1)* %in", "<4 x i32> addrspace(1)* %out", "i32 %tid"])}) {{\n  %base = mul i32 %tid, 16\n  %obase = mul i32 %tid, 32\n{body}{body2}  ret void\n}}\n'
            arg = lambda i, at, rw, nm: '!{i32 %d, !"air.buffer", !"air.location_index", i32 %d, i32 1, !"air.%s", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"%s"}' % (i, at, rw, nm)
            meta += [arg(k, 29, 'read', 'in'), arg(k + 1, 30, 'read_write', 'out'), '!{i32 %d, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}' % (k + 2)]
            t += f'!980000 = !{{void ({", ".join(sig)})* @relish_run, !980001, !980002}}\n!980001 = !{{}}\n!980002 = !{{{", ".join("!%d" % (980010 + i) for i in range(len(meta)))}}}\n' + ''.join(f'!{980010 + i} = {x}\n' for i, x in enumerate(meta))
            b = f'{work}/vmod/{h}'; open(b + '.ll', 'w').write(t); r = subprocess.run([tools + 'metal-as', b + '.ll', '-o', b + '.air'], capture_output=True, text=True); r2 = subprocess.run([tools + 'metallib', b + '.air', '-o', b + '.metallib'], capture_output=True, text=True); made[h] = (r.stderr + r2.stderr)[:200]
            if made[h]: print(name, made[h])
        if made[h]: no('kernel not made'); continue
        rng = random.Random(job); lines = head + [f'field {j} {n} {t} {int(p)}' for j, (n, t, p) in enumerate(names)]
        for k in range(SETS):
            lines.append('set'); block = bytearray(4 * 16 * 16)
            for v in range(4):
                for j, (kind, ty) in enumerate(values):
                    _, size, n, ch = TYPES[ty]; base = ty.rstrip('234')
                    for c in range(n): scalar(block, (v * 16 + j) * 16 + c * size, base, ch, size, v if kind == 'vid' else k & 1 if kind == 'iid' else 0 if kind == 'zero' else value(rng, base, k))
            lines += [f'input {j} {kind} {ty}' for j, (kind, ty) in enumerate(values)] + [f'buf 29 {block.hex()}']
            for at, size, one, ty, info in bufs:
                n = size or min(max(one * 16, 256), 8192); b = bytearray(n)
                for e in range(0, n, max(one, 1)): fill(rng, k, b, e, one, ty, info, mod)
                lines.append(f'buf {at} {b.hex()}')
        open(f'{work}/vjob/{job}', 'w').write('\n'.join(lines) + '\n')
    print(len(seen), 'vertex functions with constants,', len(glob.glob(work + '/vjob/' + '?' * 16)), 'jobs; left out:', skipped)

def vcompare(work):
    """JOB.metal: the kernel's output buffer a set, in hex. JOB.ours: SET VERTEX SLOT-NAME four words, 32-bit floats"""
    rows = []; odd = {}; dropped = set()
    for j in sorted(glob.glob(work + '/vjob/' + '?' * 16)):
        head = open(j).read().split('\nset\n')[0].split('\n'); fields = [l.split()[1:] for l in head if l.startswith('field ')]; name = open(head[0].split()[1], 'rb') and j
        a, b = (open(j + e).read().split('\n') if os.path.exists(j + e) else [''] for e in ('.metal', '.ours'))
        bad = next((x for x in a + b if x.startswith(('refused', 'cannot'))), None if a[0] and b[0] else 'no result')
        if bad: odd[bad[:110]] = odd.get(bad[:110], 0) + 1; continue
        ours = {}; near = {}
        for d, src in ((ours, b), (near, open(j + '.wide').read().split('\n') if os.path.exists(j + '.wide') else [])):
            for l in src:
                p = l.split()
                if len(p) == 7: d[p[0], p[1], p[2]] = [struct.unpack('>f', bytes.fromhex(x))[0] for x in p[3:]]
        off = {link for i, link, ty, pred in fields if pred == '1' and not any(any(v) for k, v in ours.items() if k[2] == link)}  # (behind a constant that is off: the pipeline has no such output)
        dropped |= off; worst = (0, ''); n = 0
        for s, l in enumerate(x for x in a if x):
            buf = bytes.fromhex(l)
            for v in range(4):
                for i, link, ty, pred in fields:
                    got = ours.get((str(s), str(v), link))
                    if got is None or link == '-' or link in off: continue
                    _, size, comps, ch = TYPES[ty]; x = struct.unpack_from('<%d%s' % (comps, ch), buf, (v * 32 + int(i)) * 16)
                    for c in range(comps):
                        n += 1; y = got[c] if ch in 'fe' else struct.unpack('<i', struct.pack('<f', got[c]))[0]; w = near.get((str(s), str(v), link), got)[c]
                        if not math.isfinite(x[c]) and not math.isfinite(y): continue
                        e = abs(x[c] - y) / max(1, abs(x[c]), abs(y)) if math.isfinite(x[c]) and math.isfinite(y) else 9
                        if e > worst[0] and not abs(x[c] - w) <= 1e-3 * max(1, abs(w)): worst = (e, f'set {s} vertex {v} {link} {"xyzw"[c]}: Metal {x[c]:.6g}, ours {y:.6g}')
        rows.append((worst[0], os.path.basename(j), n, worst[1]))
    far = sorted([r for r in rows if r[0] > 4e-3], reverse=True); print(len(rows), 'vertex functions compared,', len(rows) - len(far), 'alike;', sum(r[2] for r in rows), 'numbers; outputs some pipelines switch off:', sorted(dropped)[:6])
    for r in far[:25]: print(' ', *r)
    for w, n in odd.items(): print(' ', n, w)

def compare(work, only=None):
    good = bad = 0; odd = {}; rows = []; unsteady = []; f32 = lambda h: struct.unpack('>f', bytes.fromhex(h))[0]
    for j in sorted(glob.glob(work + '/job/' + '?' * 16)):
        head = open(j).read().split('\nset\n')[0].split('\n'); name = head[1].split()[2]; comps = {int(l.split()[1]): int(l.split()[2]) for l in head if l.startswith('out ')}
        if only and only not in (name, os.path.basename(j)): continue
        try: a, b = (open(j + e).read().split('\n') for e in ('.metal', '.ours'))
        except OSError: odd.setdefault('no result', []).append(name); continue
        w = next((x for x in a[-2:] if x.startswith('refused')), None) and 'Metal: ' + a[-2 if not a[-1] else -1][:90] or next((x for x in b if x.startswith(('refused', 'cannot'))), None)
        if w or not b[0] or not a[0]: odd.setdefault(w or 'empty', []).append(name); continue
        ours = {tuple(l.split()[:3]): l.split()[3:] for l in b if l}; worst = (0, '')
        near = [{tuple(l.split()[:3]): l.split()[3:] for l in open(j + e) if len(l.split()) == 7} for e in ('.wide', '.more', '.less') if os.path.exists(j + e)]; shaky = 0
        wide = {tuple(l.split()[:3]): l.split()[3:] for l in open(j + '.wide') if len(l.split()) == 7} if os.path.exists(j + '.wide') else ours
        for l in a:
            p = l.split()
            if len(p) < 7 or not comps.get(int(p[2])): continue
            for c in range(min(comps[int(p[2])], 2 if comps[int(p[2])] == 3 else 4)):
                x, y = f32(p[3 + c]), f32(ours[tuple(p[:3])][c])
                if not math.isfinite(x) and not math.isfinite(y): continue
                e = abs(x - y) / max(1, abs(x), abs(y)) if math.isfinite(x) and math.isfinite(y) else 9
                if e > 6e-3:  # how far our own result goes when an input moves by 5e-4, a half's rounding, or without half precision
                    zs = [f32(n[tuple(p[:3])][c]) for n in near]; fin = [z for z in zs if math.isfinite(z)]; move = 9e9 if len(fin) < len(zs) else max(fin) - min(fin) if fin else 0
                    if abs(x - y) <= 3 * move or (not math.isfinite(x - y) and move > 0): shaky += 1; continue
                if e > worst[0]: worst = (e, f'set {p[0]} pixel {p[1]} target {p[2]} {"rgba"[c]}: Metal {x:.6g}, ours {y:.6g}, in full precision {f32(wide.get(tuple(p[:3]), ours[tuple(p[:3])])[c]):.6g}')
            if only: print(p[:3], [round(f32(h), 5) for h in p[3:]], [round(f32(h), 5) for h in ours[tuple(p[:3])]])
        unsteady += [name] if shaky else []
        rows.append((worst[0], name, os.path.basename(j), worst[1]))
    rows.sort(reverse=True); far = [r for r in rows if r[0] > 6e-3]
    print(len(rows), 'compared,', len(rows) - len(far), 'alike,', len(far), 'not;', len(unsteady), 'of the alike differ only where a nudge of an input by 5e-4 (what a half rounds by) does as much:', sorted(set(unsteady))[:9])
    for r in far[:60]: print(f'  {r[0]:.3g} {r[1]} {r[2]} {r[3]}')
    for w, n in sorted(odd.items(), key=lambda x: -len(x[1])): print(' ', len(n), w, sorted(set(n))[:4])
c, work, *rest = sys.argv[1:]
modules(work, rest) if c == 'modules' else vertices(work, rest[0]) if c == 'vertices' else vcompare(work) if c == 'vcompare' else jobs(work, rest[0]) if c == 'jobs' else compare(work, *rest)
