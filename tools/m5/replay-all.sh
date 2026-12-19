#!/bin/sh
# Replays every /tmp/relish-capture-N on the stock driver and on relish-metal and prints one line a capture: whether
# the two pictures match, and the pipeline. Re-runnable; writes only /tmp/ra-PREFIX*.
#   sh replay-all.sh [LIB_DIR [PREFIX]]   (LIB_DIR: where relish-nmb-dump-libs left the metallibs, default /tmp;
#                                         PREFIX: only the captures whose number starts so, e.g. 182- for one process)
L=${1:-/tmp}
F=${2:-}
R=$HOME/relish-replay
# only this run's own pictures (a run per process deleted the earlier runs' references, 2026-12-13)
rm -f /tmp/ra-"$F"*
for d in $(ls -d /tmp/relish-capture-* 2>/dev/null | sort -V); do
	n=${d#/tmp/relish-capture-}
	case "$n" in "$F"*) ;; *) continue ;; esac
	label=$(sed -n 's/.*"label": *"\([^"]*\)".*/\1/p' "$d/capture.json" | head -1)
	s=$(RELISH_METAL=0 "$R" "$d" "$L" /tmp/ra-$n-stock 2>&1 | grep -E "relish-replay: [0-9]+x[0-9]+ format|missing|could not|error|no vertex function|no library" | sed 's/relish-replay: //' | tr '\n' ' ')
	c=$(RELISH_METAL=1 "$R" "$d" "$L" /tmp/ra-$n-native --compare /tmp/ra-$n-stock.raw 2>&1 | grep -E "compare:|nan/inf [1-9]|missing|could not|compile error|command buffer error|no vertex function|no library" | sed -E 's/relish-replay: //; s/^[0-9]+x[0-9]+ format.*(nan\/inf [0-9]+).*/native \1;/' | tr '\n' ' ')
	echo "$n [$label] $c| stock: $s"
done
