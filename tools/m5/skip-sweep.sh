#!/bin/sh
# Live sweep of the glass pipelines, no reboot: for each name, WindowServer's draws of pipelines whose function names
# contain it are skipped (/var/local/relish-nmb-skip-draws), you look at the active window's background (About This
# Mac or Settings in front; drag it a little so it redraws) and describe what changed. Re-runnable; the skip file is
# removed at the end. Answers go to skip-sweep.log, followed by the log's skip lines (which pipelines each name hit).
#   sh tools/m5/skip-sweep.sh [SSH_HOST [NAME ...]]      (default guacmac and the glass chain below)
H=${1:-guacmac}
[ $# -gt 0 ] && shift
NAMES=${*:-glass_background_cr glass_background_sdf glass_background_all narrow_blur variable_blur downsample_ sum_rgba TimgXhfu Xghfc TmuaBpld}
off() { ssh "$H" "rm -f /var/local/relish-nmb-skip-draws"; }
log=skip-sweep.log
: > "$log"
off
for n in none $NAMES; do
	[ "$n" = none ] || ssh "$H" "echo '$n' > /var/local/relish-nmb-skip-draws"
	sleep 2
	echo "== skipping: $n   Drag the front window (About This Mac / Settings) a little so it redraws, and look at its background."
	printf "   what changed? (edges / middle / whole window / nothing; anything you type is noted): "
	read a
	echo "$n: $a" | tee -a "$log"
	off
done
echo "skip file removed. results:"; cat "$log"
echo "== what each name skipped:" | tee -a "$log"
ssh "$H" "grep -h 'skip-draws' /var/local/relish-metal.log | tail -60" 2>&1 | tee -a "$log"
