#!/usr/bin/env python3
"""Sum a relish GPU trace (freedreno u_trace, print_csv) per render pass kind.

  python3 tools/gputrace-summary.py /path/to/backboardd-PID.csv (from /var/local/relish-gputrace/) [--top N]

Made on the phone with /var/local/relish-nmb-gputrace (relish_gallium.c, rg_device_create). Each line is
"frame,batch,time_ns,event,params": start_X / end_X pairs with GPU timestamps. A render pass runs from
start_render_pass to end_render_pass; inside it binning_ib, tile_loads, draw_ib, tile_stores, clears, blit, ... are
summed for the pass. Passes are grouped by their kind (target size, format, samples, bins, sysmem or GMEM), and the
kinds are listed by total GPU time, with the share of each step. Only reads the file.
"""
import argparse, collections, re, sys

KV = re.compile(r'(\w+)=([^,\s]+)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--top', type=int, default=25)
    a = ap.parse_args()

    kinds = collections.defaultdict(lambda: {'n': 0, 'ns': 0, 'steps': collections.Counter(), 'max': 0, 'draws': 0})
    pending_draws = 0         # flush_batch's num_draws, just before its pass
    heavy = []                # the slowest passes: (ns, kind, draws, time)
    steps_all = collections.Counter()
    first_t = last_t = None
    total_pass_ns = 0
    npasses = 0
    cur = None                # the open render pass: dict
    open_steps = {}           # step name -> start time
    pending_mode = None       # render_gmem / render_sysmem seen before the pass (or inside it)
    pending_bins = ''
    bad = 0

    for line in open(a.trace, errors='replace'):
        parts = line.rstrip('\n').split(',', 4)
        if len(parts) < 4 or not parts[2].isdigit():
            continue
        t = int(parts[2])
        ev = parts[3]
        params = parts[4] if len(parts) > 4 else ''
        if t == 0 or t > (1 << 62):
            bad += 1
            continue
        first_t = t if first_t is None else min(first_t, t)
        last_t = t if last_t is None else max(last_t, t)
        if ev == 'flush_batch':
            m = re.search(r'num_draws=(\d+)', params)
            pending_draws = int(m.group(1)) if m else 0
            continue
        if ev == 'render_gmem':
            pending_mode = 'gmem'
            pending_bins = params.strip()
            if cur is not None:
                cur['mode'], cur['bins'] = 'gmem', pending_bins
            continue
        if ev == 'render_sysmem':
            pending_mode = 'sysmem'
            pending_bins = ''
            if cur is not None:
                cur['mode'], cur['bins'] = 'sysmem', ''
            continue
        if ev == 'start_render_pass':
            kv = dict(KV.findall(params))
            cur = {'t': t, 'kv': kv, 'steps': collections.Counter(), 'mode': pending_mode or '?', 'bins': pending_bins,
                   'draws': pending_draws}
            pending_mode, pending_bins = None, ''
            open_steps = {}
            continue
        if ev == 'end_render_pass':
            if cur is None:
                continue
            ns = t - cur['t']
            if ns < 0 or ns > 2_000_000_000:
                bad += 1
                cur = None
                continue
            kv = cur['kv']
            key = '{}x{} {} {}{} {}'.format(kv.get('width', '?'), kv.get('height', '?'), kv.get('cbuf0_format', '?'),
                                            ('ms' + kv['samples'] + ' ') if kv.get('samples', '1') not in ('1', '0') else '',
                                            ('mrt' + kv['mrts']) if kv.get('mrts', '1') not in ('1', '0') else '',
                                            cur['mode'] + ((' ' + cur['bins']) if cur['bins'] else ''))
            k = kinds[re.sub(r'\s+', ' ', key).strip()]
            k['n'] += 1
            k['ns'] += ns
            k['max'] = max(k['max'], ns)
            k['steps'].update(cur['steps'])
            k['draws'] += cur['draws']
            heavy.append((ns, key, cur['draws'], cur['t']))
            steps_all.update(cur['steps'])
            total_pass_ns += ns
            npasses += 1
            cur = None
            continue
        m = re.match(r'(start|end)_(.+)$', ev)
        if m and cur is not None:
            what, step = m.groups()
            if what == 'start':
                open_steps[step] = t
            elif step in open_steps:
                d = t - open_steps.pop(step)
                if 0 <= d < 2_000_000_000:
                    cur['steps'][step] += d

    if not npasses:
        sys.exit('no complete render passes in the trace (is it a relish-gputrace csv?)')
    secs = (last_t - first_t) / 1e9 if last_t and first_t and last_t > first_t else 0
    print(f'{npasses} render passes over {secs:.1f} s of GPU time line; in passes {total_pass_ns / 1e6:.0f} ms '
          f'({100 * total_pass_ns / 1e9 / secs:.0f}% of the time)' if secs else f'{npasses} render passes')
    if bad:
        print(f'({bad} events without a usable timestamp skipped)')
    print('\nsteps inside passes (all passes):')
    for s, ns in steps_all.most_common():
        print(f'  {s:22s} {ns / 1e6:9.1f} ms  {100 * ns / total_pass_ns:5.1f}%')
    print(f'\npass kinds by GPU time (top {a.top}): count, total ms, share, avg us, max us, avg draws, us/draw, biggest steps')
    for key, k in sorted(kinds.items(), key=lambda kv: -kv[1]['ns'])[:a.top]:
        top = ', '.join(f'{s} {100 * v / k["ns"]:.0f}%' for s, v in k['steps'].most_common(4))
        d = k['draws'] / k['n']
        print(f'  {k["n"]:6d} {k["ns"] / 1e6:9.1f} {100 * k["ns"] / total_pass_ns:5.1f}% {k["ns"] / k["n"] / 1e3:8.0f} '
              f'{k["max"] / 1e3:8.0f} {d:6.1f} {k["ns"] / max(k["draws"], 1) / 1e3:7.0f}  {key}  [{top}]')
    print('\nslowest passes: us, draws, us per draw, seconds into the trace, kind')
    for ns, key, draws, t in sorted(heavy, reverse=True)[:15]:
        print(f'  {ns / 1e3:8.0f} {draws:5d} {ns / max(draws, 1) / 1e3:8.0f} {(t - first_t) / 1e9:7.2f}  {key}')
    busy = collections.Counter()
    for ns, key, draws, t in heavy:
        busy[int((t - first_t) / 1e9)] += ns
    print('\nGPU ms in render passes per second of the trace:')
    print('  ' + ' '.join(f'{sec}:{busy[sec] / 1e6:.0f}' for sec in sorted(busy)))


if __name__ == '__main__':
    main()
