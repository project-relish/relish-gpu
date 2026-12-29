#!/bin/bash
# bash tools/offline/fuzz.sh [FRAMES] [FIRST_SEED]: after build-offline.sh and plugin-smoke.sh. Random bindings, and before each draw what the hardware
# would read against what was set last (plugin_smoke.mm, fuzz). Then the same with faults planted, which must be found, or the test is worth nothing.
B=$(cd "$(dirname "$0")/../../.." && pwd)/build/relish-gpu-offline; P=$B/plugin-smoke/relish-plugin-smoke; T=$B/tests; N=${1:-1500}; S=${2:-1}
O=$(mktemp -d); run() { perl -e 'alarm 100; exec @ARGV' "$P" "$T" fuzz "$1" "$2" 2>&1 | grep -v 'RELISH-NMB\|^ok'; }
for s in 0 1 2 3 4 5; do run "$N" $((S + s)) > "$O/$s" & done
for f in cbuf bytes texture; do RELISH_FAULT="$f 500" run 300 "$S" > "$O/$f" & done; wait; bad=0
for s in 0 1 2 3 4 5; do grep '^fuzz\|wanted' "$O/$s"; tail -1 "$O/$s" | grep -q '^PASS' || bad=1; done
for f in cbuf bytes texture; do echo "planted, every 500th $f call lost: $(grep '^fuzz' "$O/$f")"; grep '^fuzz' "$O/$f" | grep -q ' 0 wrong' && bad=1; grep -q '^fuzz' "$O/$f" || bad=1; done
[ $bad = 0 ] && echo "fuzz PASS" || { echo "fuzz FAIL (logs in $O)"; exit 1; }
