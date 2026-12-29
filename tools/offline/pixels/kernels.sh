#!/bin/bash
# bash tools/offline/pixels/kernels.sh WORK LIBRARIES.txt [PER_LIBRARY]: kernels of Metal libraries, this Mac's GPU against ours (kernels.m, .py), with small
# integers and with multiples of 16 (a mismatch only with the small ones is mostly a pitch or offset that Metal does not allow). After build-offline.sh.
H=$(cd "$(dirname "$0")" && pwd); O=$H/../../../../build/relish-gpu-offline/relish-offline; W=$1; N=${3:-12}
SDKROOT=$(xcrun --sdk macosx --show-sdk-path) xcrun clang -O1 -fobjc-arc -w "$H/kernels.m" -framework Metal -framework Foundation -framework CoreGraphics -o "$W/kernels" || exit 1
for s in 1 16; do
	mkdir -p "$W/$s"
	grep -n . "$2" | xargs -P 4 -I{} bash -c 'l="{}"; echo "${l#*:}" | perl -e "alarm 15; exec @ARGV" "$0" "$1/${l%%:*}" "$2" "$3" 2>/dev/null' "$W/kernels" "$W/$s" "$N" "$s" > "$W/$s.txt"
	awk '{k+=$1; j+=$6; o+=$8; r+=$14; e+=$19} END {print k" kernels looked at, "j" jobs, "o" use more than buffers, "r" differ from run to run, "e" errors"}' "$W/$s.txt"
	ls "$W/$s"/*.job | xargs -n 200 "$O" -j 8 kernels 2>/dev/null; ls "$W/$s"/*.job | NIR_BACKWARDS=1 xargs -n 200 "$O" -j 8 kernels 2>/dev/null
	echo "== integers times $s"; python3 -I "$H/kernels.py" "$W/$s"
done
