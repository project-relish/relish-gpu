# Test plan (2026-12-28, evening): driver 424, relish107, helpers, app, dock tool
Everything is built. **Nothing here has run on a phone.** Go from top to bottom; two reboots in all (one into iOS, one into macOS) and one macOS restart. Steps 9b and 13b came last (HEIC, logs); they need no flash and no reboot. PHONE_IP = the phone.
Every command starts in the `ProjectRelish` folder, unless it says otherwise. When a step is not good: fetch the log it names, tell Claude the step's number, go on with the next step if the phone still works.

## A. iOS, on the kernel that is on the phone now
1. **How it is today**, to compare with later. While each runs, use the phone (home pages, App Library, Control Center; then Minecraft):
   `bash scripts/ios/hitch.sh PHONE_IP 60`
   `bash scripts/ios/app-slow.sh PHONE_IP minecraftpe`
   The glass that goes clear, while the old driver is still there: `bash scripts/ios/glass-log.sh PHONE_IP`, then App Library (g), Safari sideways and back, App Library (Return), q.
2. **Apps with the old OpenGL?** `ssh -o HostName=PHONE_IP guac "ls -d /Applications/*.app/*.pre-angle"`. Good: "No such file". For each app it names: `PHONE_IP=PHONE_IP bash scripts/ios/angle-app.sh /Applications/NAME.app --no-angle`
3. **Driver 430** (424 with the black boxes, the missing app icons, Photos and Core Image's resizing fixed), in `relish-gpu`: `sh tools/m5/install-plugin-ios.sh PHONE_IP 2>&1 | tee install-ios424.log`
   then `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-settingsd do respring"`
   Good: home pages, App Library, Control Center, Minecraft, Balatro and the camera look right (one photo in dim light, one zoomed).
   Not good: `ssh -o HostName=PHONE_IP guac "tail -200 /var/local/relish-metal.log" > ../build/native/ios424.txt` (in `relish-gpu`). Black for good: after three tries iOS draws without the GPU, slowly; SSH works.
   Which change is it? In `relish-gpu`: `BUNDLE=../build/native/09-shaders/NativeAdrenoMetal.bundle sh tools/m5/install-plugin-ios.sh PHONE_IP` and respring. Good: the fault is in 10 to 24, try `16-tess`, then halve. Bad: try `04-m2v-out`. Only to find it, not to stay there.
4. **Tests**: `ANY_DRIVER=1 bash scripts/ios/compute-test.sh PHONE_IP`, `bash scripts/ios/compute-test.sh PHONE_IP --log`, `ANY_DRIVER=1 bash scripts/ios/gl-test.sh PHONE_IP`. Good: no FAIL. Then step 1's first two again: fewer late frames than before?
5. **Helpers and the Relish app.** They run from the next boot. The first line keeps Wi-Fi on its old, slow way for that boot, so that SSH surely works:
   `ssh -o HostName=PHONE_IP guac "touch /var/local/wifi-legacy"`
   `bash scripts/ios/helpers-install.sh PHONE_IP 2>&1 | tee ../build/helpers-ios107.log`
   `bash scripts/ios/app-install.sh PHONE_IP 2>&1 | tee ../build/app-ios107.log`
   Good: both end without an error. An error: do not reboot yet, send the log.

## B. relish107, one flash
6. **Bootloader**: `ssh -o HostName=PHONE_IP guac rebootbl`
7. **Flash**, 7T Pro 5G: `fastboot flash boot_b ../../ios-hotdogg/outputs/hotdogg-boot_b-ios-macos-android-relish107.img`
   7 Pro instead: `fastboot flash boot_b ../out/guacamole-boot_b-ios-macos-android-relish107.img`
8. **Start**: `fastboot reboot`, choose iOS.
   Good: the lock screen, unlocks, SSH answers. It stops or restarts by itself: start it once more, and if it gets up, at once `sh scripts/ios/boot-fail-pull.sh PHONE_IP` (the old log is only in RAM). It never gets up: from OrangeFox `sh scripts/ios/sweet-log-pull.sh -s SERIAL ../build/relish107-boot.txt`.

## C. iOS on relish107
9. **Quick look**: touch, sound, brightness, rotation, camera, a video, Bluetooth. Good: as before. Else `bash scripts/ios/health-pull.sh PHONE_IP`.
9b. **HEIC pictures** (App Store icons and iPhone photos were black): `bash scripts/ios/heic-install.sh PHONE_IP 2>&1 | tee ../build/heic-ios.log`
   then `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-settingsd do respring"`
   Good: App Store icons and an iPhone photo (send yourself one) show, a page of them scrolls, and a video in Safari and in Photos plays as before.
   Not good: `bash scripts/ios/heic-install.sh PHONE_IP --log > ../build/heic-log.txt`. Back to before: `bash scripts/ios/heic-install.sh PHONE_IP remove` and respring.
10. **Fast Wi-Fi.** `ssh -o HostName=PHONE_IP guac "rm /var/local/wifi-legacy; nohup sh -c 'sleep 300; touch /var/local/wifi-legacy' >/dev/null 2>&1 &"`, then Wi-Fi off and on in Settings.
   Good: connected within 10 s, and `ssh -o HostName=PHONE_IP guac "tail -5 /var/local/wifi-events.log"` shows the join; a speed test well over 54 Mbit/s; still connected after 10 minutes. Then `ssh -o HostName=PHONE_IP guac "rm -f /var/local/wifi-legacy"`.
   Not good: wait 5 minutes, Wi-Fi off and on (that is the old way again), then `scp -o HostName=PHONE_IP guac:/var/local/wifi-events.log ../build/`.
   Then forget the network and join it once with a wrong password: it has to say so within about 20 s, and join with the right one. `ssh -o HostName=PHONE_IP guac "grep -c 'no answer' /var/local/wifi-events.log"` stays 0 on a network that works; send the log if not.
11. **Screen recording.** `ssh -o HostName=PHONE_IP guac "sysctl kern.sweet_capture=0"`, record 20 s of scrolling and opening apps, stop, then `ssh -o HostName=PHONE_IP guac "sysctl kern.sweet_capture; tail -40 /var/local/vtvenc.log"` and watch the recording.
   Good: no flicker, no old pictures, 30 or more pictures a second, timeouts near 0, no "frame dropped". Send the output either way: it also says which process and size the pictures have, which nobody knows yet. "refused" above 0: the size is too big for the video chip (over 2560x1440), and that is why it is slow.
   Then scroll and play a video without recording: as smooth as in step 4? (`bash scripts/ios/hitch.sh PHONE_IP 60`)
12. **GPS, 7T Pro 5G only.** `ssh -o HostName=PHONE_IP guac "sysctl kern.sweet_pcie1_rest"`: go on only when it says 1 or 2 (a minute after the start). `ssh -o HostName=PHONE_IP guac "/var/local/bin/wland gps5g look"`, then near a window `ssh -o HostName=PHONE_IP guac "/var/local/bin/wland gps5g 120"`, then Maps.
   Good: "the SDX55 is there", a position within 2 minutes, and `kern.sweet_pcie1_rest` is 1 or 2 again a minute after Maps is closed. Not good: `ssh -o HostName=PHONE_IP guac "dmesg | grep -i pcie1" > ../build/gps5g.txt`
13. **Relish app: an IPA**, then the same with its JIT switch on: `ssh -o HostName=PHONE_IP guac "dmesg | grep 'SWEET JIT'"` names the app (this never took effect before relish107). Else `bash scripts/ios/app-install.sh PHONE_IP --log`.
13b. **Logs and free space.** `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-clean status"`, then in the Relish app: Storage, "Clean up". Good: it says how much went, the free space goes up, and in the first command's lines "store" is under 130000000 afterwards.
   `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-clean now"` must not print a line that starts with "note=" (then it cannot see which files are open; send it).
   The warning: `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-clean notice"`. Good: "The phone is almost full" appears on the screen. If it does not, only the app warns: tell Claude.
   A day later: `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-clean status; grep cleaned /var/local/relish-settingsd.out | tail -5"`. Good: "store" under 450000000.
14. **Is boot_b really boot_b?** Reads only. 7T Pro 5G: `ssh -o HostName=PHONE_IP guac "sysctl kern.sweet_bootb_size; dd if=/dev/sweetbootb bs=1048576 count=35 2>/dev/null | head -c 35713024 | cksum"` and here `cksum < ../../ios-hotdogg/outputs/hotdogg-boot_b-ios-macos-android-relish107.img`
   Good: the same two numbers. **Different, or no such file: do not use "boot image" in the app's Updates**, and send `ssh -o HostName=PHONE_IP guac "dmesg | grep -E 'BOOTB|UFS'"`.
15. **Updates in the app** (needs `server/relish-server` running here and paired): the helpers first, then the driver; a boot image only when 14 was good, and do not restart before it says "Written". Good: every one ends with its version shown. Else `--log` as in 13.
16. **Sileo and tweaks, last.** Install Sileo, switch tweaks on, respring. Good: it comes back; a tweak that crashes SpringBoard four times in 15 minutes is left out by itself. By hand: `ssh -o HostName=PHONE_IP guac "touch /var/local/tweaks/safe"` and respring.

## D. macOS on relish116 with driver 441 (2026-12-29)
Steps 17 to 22 as written, with this changed: the kernel is relish116 (relish107's macOS work is in it), the driver is 441. Build it for macOS first, in `relish-gpu`:
`(sh build-m4.sh && sh build-m5-plugin.sh && echo BUILD OK) 2>&1 | tee build-mac441.log | tail -5`. iOS restarts into the boot menu with `ssh -o HostName=PHONE_IP guac "/var/local/bin/relish-settingsd do restart"` (it has no `reboot`).
Read in the code: the kernel gives macOS no frame promises (432), so WindowServer waits as before; the landscape change (436) and the game threads (437) are iOS only; the early hand-over (441) and the video fix (relish116) hold for macOS too.
17. **Start macOS** with the driver it has: `ssh -o HostName=PHONE_IP guac reboot`, choose macOS. This judges the new way to the phone's own screen alone.
   `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_fb_panel_frames=0"`, move a window and the cursor for 20 s, then `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_fb_panel_frames"`
   Good: the picture is right and the right way up, "on", most frames "gpu" or "cursor only", "wrong" 0. "gave up: ..." means it went back to the CPU by itself: send the line. Look for a cursor that is cut, doubled or left behind, and sleep and wake once.
   Only the cursor wrong: `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_fb_panel_cursor=0"`. The picture wrong: `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_fb_panel_gpu=0"`. Both say where the fault is; 1 switches it on again.
18. **Driver, helpers, dock tool**, then one restart. In `relish-gpu`: `sh tools/m5/install-plugin.sh PHONE_IP 2>&1 | tee install-macos424.log` (it may ask for the phone's password)
   `bash scripts/macos/macos27-helpers-install.sh PHONE_IP 2>&1 | tee ../build/helpers-macos107.log`
   in `relish-userland/macos/dock`: `sh install-dockd.sh guacmac PHONE_IP`
   `ssh -o HostName=PHONE_IP guacmac reboot`
   Good: desktop within two minutes, windows and Safari look right.
   **Black?** macOS cannot draw without Metal, but SSH works. In `relish-gpu`: `bash tools/m5/macos-black.sh PHONE_IP`. It only reads, prints what matters and keeps the rest in `ProjectRelish/research/macos-black/`: is WindowServer running or crashing (which file), is the driver's signature right, the driver's last lines, does the kernel still show frames.
   No SSH either: restart, then `sh scripts/ios/boot-fail-pull.sh PHONE_IP` from iOS.
19. **Helpers**: Wi-Fi, sound, microphone, Bluetooth, brightness. `bash scripts/macos/macos27-helpers-install.sh PHONE_IP --log`. Good: each works, and the clock's trap counter hardly moves.
20. **Trackpad**: scroll, let it coast and put a finger down while it does, many times. Good: it stops at once and nothing hangs (that could hang before relish107).
21. **Dock**: 1920x1080, 2560x1440@120, 3840x1080@120, chosen in Displays. For each: `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_fb_dp_frames=0"`, only the mouse for 20 s (over the middle and all four edges), then `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_fb_dp_frames"`; the same again with a window dragged.
   Good: mouse alone mostly "cursor only"; dragging "gpu" far above "cpu", average under 8300 us at 120 Hz; "wrong" 0. A rate that fails goes back to the one before. Not good: `scp -o HostName=PHONE_IP "guacmac:/var/local/dp/*.log" ../build/`
22. **Power and undocking**: `ssh -o HostName=PHONE_IP guacmac "sysctl kern.sweet_pd"` while docked. Good: it charges. Pull the dock out: the phone's screen is back within some seconds, without a cursor left on it; dock again: the monitor comes back in the mode it had.

Another day: the GPU's clock in Minecraft, `ssh -o HostName=PHONE_IP guac "sysctl kern.sweet_gpufreq_frame_us=5500"`, and 0 again: smoother?
