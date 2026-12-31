#!/bin/bash
# macOS shows nothing: why? Reads over SSH, changes nothing. On the Mac:
#   bash tools/m5/macos-black.sh PHONE_IP        -> ProjectRelish/research/macos-black/MMDD-HHMM.txt (gitignored), and the first lines here
# PHONE_IP = "here": the same questions to this Mac, to see that the script works.
set -u
[ $# -eq 1 ] || { sed -n 2,4p "$0"; exit 2; }
R=$(cd "$(dirname "$0")/../../../ProjectRelish" && pwd); mkdir -p "$R/research/macos-black"; O=$R/research/macos-black/$(date +%m%d-%H%M).txt
if [ "$1" = here ]; then p() { bash -s; }; else p() { ssh -C -o LogLevel=ERROR -o ConnectTimeout=8 -o HostName="$1" guacmac 'bash -s'; }; fi
p "$1" > "$O" 2>&1 <<'PHONE'
E=/System/Library/Extensions/NativeAdrenoMetal.bundle; L=/var/local/relish-metal.log
echo "== 1 the phone: $(sysctl -n kern.version | head -c 90); up $(uptime | sed 's/.*up //; s/, *[0-9]* user.*//')"
echo "== 2 WindowServer (its age against the uptime: does it keep starting anew?)"
ps ax -o pid,etime,%cpu,rss,command | grep '[W]indowServer' || echo "NOT RUNNING"
launchctl print system/com.apple.WindowServer 2>/dev/null | grep -E 'state =|runs =|last exit|last terminating' 
echo "== 3 its last crashes"
for f in $(ls -t /Library/Logs/DiagnosticReports/WindowServer*.ips 2>/dev/null | head -2); do echo "-- $f"; python3 - "$f" 2>/dev/null <<'P' || head -c 1500 "$f"
import json, sys
j = json.loads(open(sys.argv[1]).read().split('\n', 1)[1]); im = j.get('usedImages', [])
print(j.get('captureTime'), j.get('exception'), j.get('termination', {}).get('indicator'), j.get('asi'))
for t in j.get('threads', []):
    if t.get('triggered'):
        for x in t['frames'][:14]: print('   ', im[x['imageIndex']].get('name') if x.get('imageIndex', 0) < len(im) else '?', x.get('symbol', hex(x.get('imageOffset', 0))), x.get('symbolLocation', ''))
P
done
echo "== 4 the driver on the disk"
cat $E/Contents/Resources/gpu-build.json 2>/dev/null; ls -la $E/Contents/MacOS 2>/dev/null; codesign --verify --strict $E 2>&1 && echo "signature ok"; ls -la ${E%.bundle}.publish 2>&1
echo "== 5 the driver's log: who took it, what it refused (last)"
grep -a 'WindowServer' $L 2>/dev/null | tail -15 | cut -c1-300; echo "--"; grep -aiE 'refused|error|fail|panic|lost|hang' $L 2>/dev/null | tail -25 | cut -c1-300
echo "== 6 the kernel: display"
for s in kern.sweet_fb_panel_frames kern.sweet_fb_panel_gpu kern.sweet_fb_dp_frames kern.sweet_fb_dp kern.sweet_fb_refresh; do echo "$s: $(sysctl -n $s 2>&1)"; done
echo "== 7 the kernel: GPU"
for s in kern.sweet_gpu_stuck kern.sweet_gpu_pool; do echo "$s: $(sysctl -n $s 2>&1 | tail -12)"; done
dmesg 2>/dev/null | grep -aE 'SWEET (GPU|FB|SURF)|panic|hang|smmu|fault' | tail -50 | cut -c1-220
echo "== 8 what macOS says"
log show --last 3m --style compact --predicate 'process == "WindowServer" OR (eventMessage CONTAINS[c] "metal" AND messageType >= error)' 2>/dev/null | grep -iE 'metal|gpu|display|error|fail|abort' | tail -30 | cut -c1-260
echo "== 9 where WindowServer is"
W=$(pgrep -x WindowServer | head -1); [ -z "$W" ] || { sample "$W" 1 -file /tmp/ws.txt >/dev/null 2>&1; sed -n '/Call graph/,/Total number/p' /tmp/ws.txt 2>/dev/null | head -45 | cut -c1-170; rm -f /tmp/ws.txt; }
echo "== 10 the displays (relish119: the panel, and one for the dock's monitor)"
for s in kern.sweet_pd kern.sweet_fb_dp_on kern.sweet_fb_dp_mode kern.sweet_fb_dp_want kern.sweet_try; do echo "$s: $(sysctl -n $s 2>&1 | head -4)"; done
ioreg -l -w0 -r -c AppleCLCD 2>/dev/null | grep -vE 'Metal|IOGL' | cut -c1-900 | head -120
echo "-- since the start"; dmesg 2>/dev/null | grep -aE 'SWEET (FB|HID)' | grep -avE ' 5s: |compose swap' | head -150 | cut -c1-260
echo "-- dockd"; tail -15 /var/local/dp/dockd.log 2>/dev/null | cut -c1-240
echo "== 11 reports of today: $(find /Library/Logs/DiagnosticReports /Users/*/Library/Logs/DiagnosticReports -type f -mtime -1 2>/dev/null | sed 's|.*/||' | sort | tail -30 | tr '\n' ' ')"
f=$(ls -t /Library/Logs/DiagnosticReports/WindowServer* 2>/dev/null | head -1); [ -z "$f" ] || { echo "-- $f, whole"; head -c 200000 "$f"; echo; }
echo "-- WindowServer and QuartzCore, since the start"; log show --last 15m --style compact --predicate 'process == "WindowServer"' 2>/dev/null | head -400 | cut -c1-400
PHONE
s=$?
sed -n '/^== 1 /,/^== 4/p; /^== 6/,/^== 7/p; /^== 11/p' "$O" | cut -c1-200 | head -60
echo "whole: $O ($(wc -l < "$O") lines, ssh $s)"
