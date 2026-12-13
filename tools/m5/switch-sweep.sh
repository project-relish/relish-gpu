#!/bin/sh
# Live sweep of relish-metal's diagnostic switches, no reboot: for each switch, turn it on (and every other one off),
# you redraw the desktop (click the desktop icon, click empty desktop, open and close a menu) and answer whether a new
# glitch appeared. Re-runnable; every switch is off again at the end. Answers go to switch-sweep.log.
#   sh tools/m5/switch-sweep.sh [SSH_HOST]      (default guacmac)
# "where-buffer" is /var/local/relish-nmb-sysmem-where holding "buffer" (render targets over a buffer skip GMEM).
H=${1:-guacmac}
SW="no-dedupe alias-sample-flush sysmem flush-passes wait-idle no-commit-flush no-complete-flush nobin"
off() { ssh "$H" "cd /var/local && rm -f relish-nmb-sysmem-where $(for s in $SW; do printf 'relish-nmb-%s ' "$s"; done)"; }
log=switch-sweep.log
: > "$log"
off
for s in none $SW where-buffer; do
	case $s in
	none) ;;
	where-buffer) ssh "$H" "echo buffer > /var/local/relish-nmb-sysmem-where" ;;
	*) ssh "$H" "touch /var/local/relish-nmb-$s" ;;
	esac
	sleep 2
	echo "== switch: $s  (on now). First drag a window over any old streak, then click the desktop icon, empty desktop, open/close a menu."
	printf "   new or remaining glitch? (y/n, anything else is noted as it is): "
	read a
	echo "$s: $a" | tee -a "$log"
	off
done
echo "all switches off. results:"; cat "$log"
