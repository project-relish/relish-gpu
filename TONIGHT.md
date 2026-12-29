# Tonight (state 2026-12-28 night, 402 to 421 built). Nothing below was run on the phone.
Ready: **402** what used metal2vulkan goes through our compiler, **403** own library reader, **404** metal2vulkan deleted, **405** bundle without Turnip and bridge (43 -> 16 MB).
In the terminal, in `relish-gpu`; IP = the phone. A respring is `ssh -o HostName=IP guac "/var/local/bin/relish-settingsd do respring"`.
1. With 401 as it is, in `ProjectRelish`: `bash scripts/ios/hitch.sh IP 60`, `bash scripts/ios/app-slow.sh IP minecraftpe`, then `bash scripts/ios/glass-log.sh IP`: App Library (g), Safari sideways and back, App Library (Return), q.
2. 404 straight away: `BUNDLE=../build/native/04-m2v-out/NativeAdrenoMetal.bundle sh tools/m5/install-plugin-ios.sh IP 2>&1 | tee install-ios404.log`, respring
3. One round: home pages, App Library, Control Center, Minecraft, Balatro, camera (a photo, a zoomed one). Then in `ProjectRelish`: `ANY_DRIVER=1 bash scripts/ios/compute-test.sh IP`,
   `bash scripts/ios/compute-test.sh IP --log`, `ANY_DRIVER=1 bash scripts/ios/gl-test.sh IP`
4. Something wrong? Line 2 with `03-reader`, then `02-refused`, instead of `04-m2v-out` says which step it is.
5. Only when 404 is good: `ssh -o HostName=IP guac "ls /Applications/*.app/*.pre-angle"`. Apps it names lose OpenGL with 405; for each, in `ProjectRelish`: `PHONE_IP=IP bash scripts/ios/angle-app.sh /Applications/NAME.app --no-angle`
6. 405: line 2 with `05-bundle`, respring, line 3 again. If the screen keeps going black: after three tries iOS draws without the GPU, slowly. SSH works; line 2 with `04-m2v-out` puts 404 back.
7. Only when 405 is good: 421, which has everything since (more Metal functions, tessellation, less work a draw for CPU and GPU): line 2 with `21-gaps`, respring, line 3 again. `hitch.sh` and `app-slow.sh` as in line 1: smoother than 401?
8. Something wrong with 421? Line 2 with `09-shaders` (new functions, no speed work). Good: the fault is in 10 to 21, so try `16-tess`, then halve again. Bad: in 06 to 09, so try `07-tgbufs`.
   The bundles: `06-argbuf` `07-tgbufs` `08-indirect` `09-shaders` `10-cheap` `11-interp` `12-glassmemo` `13-merge` `14-retire` `15-more` `16-tess` `17-spare` `18-tight` `19-fbread` `20-slots` `21-gaps`; each has all before it. One change left out of a new build: `RELISH_OFF="NAME"` (names in flags.sh).
   After a while with 421: does the driver's log have "no multiple of 16"? A few lines are fine, many are not (README, 418).
9. Another day, the GPU clock: relish103 (it also has the trackpad work of relish102). In Minecraft `sysctl kern.sweet_gpufreq_frame_us=5500` over ssh, and 0 again: is it smoother?
