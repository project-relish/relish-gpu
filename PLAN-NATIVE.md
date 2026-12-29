# relish-gpu: all our own, and faster (plan of 2026-12-28)

The goal: metal2vulkan gone from the driver and the bundle, and as little as possible between a Metal call and the Adreno's command stream.
PLAN.md is the plan that got the driver here (M1-M6). README.md has what each build did (401 is the last one).

## State, 2026-12-28 evening
Phase 1 is written: steps 1 (driver 402), 3 and 4 (403), 5 (404), 6 (405). All of it is checked on the Mac (offline test, comparison with metal2vulkan and Apple's GPU, the real frontend on a pretend GPU), **none on a phone**. README has an entry each,
`../build/native/NOTES.md` the decisions, TONIGHT.md the order of testing. Phase 0 is still to do. Phase 2: item 1 is in the kernel (relish103), off until measured; item 4 is designed in PLAN-DIRECT.md. The glass: GLASS.md, which corrects the section below.
What follows is the plan as it was made.

## Where it stands
What the numbers say, so that effort goes where it counts:
- **Almost nothing drawn uses metal2vulkan's shaders any more** (394, 2026-12-26): 2 of backboardd's pipelines, 4 of 920 compute pipelines of the camera service. So taking it out will hardly change frame times.
  What it does bring: no code path that is rarely run and draws subtly differently, a smaller library in every process, faster first starts, a simpler build, and a driver that is MIT as a whole
  (metal2vulkan's AIR reader is GPL-2.0+ or LGPL-3.0+; README, "Licences").
- **Late frames** (hitch 1226-130900, driver 388): 297 of 3541. SpringBoard's and the apps' own main threads are the largest part. Ours: backboardd's render thread, 2.0 s of CPU in them (Core Animation, malloc and
  madvise, IOKit calls, librelish_nmb). 389 then took waits off it; there is no recording since. **Take a new one before optimizing anything.**
- GPU: 7.5 ms a frame (median), 15.2 (p95) against the 11.1 ms of 90 Hz.
- The clock: during Minecraft (research/slow/minecraftpe-1226-1113) the GPU was seen at 257 MHz, its lowest, while 47-61 % busy. The governor is in the kernel (`bsd/dev/sweet_gpu*.c`, `kern.sweet_gpufreq_stats`). Possibly the cheapest gain of all.

## What metal2vulkan still does
In relish itself (`metal/src`: lib.rs, render.rs, nmb.rs):
1. **Reads libraries**: metallib container, function list, function constants and their specialization, linked functions, function properties (`Library`, `FunctionDescriptor`, `LinkedFunctions`). `src/compiler/air` already reads
   metallibs and bitcode by itself (air_metallib.c, air_bitcode.c, air_module.c, air_stitch.c).
2. **Reflection** of render and compute pipelines (nmb.rs rj_*).
3. **Tables**: vertex formats, blend factors, write masks, sampler descriptions, the sRGB write table, `vk::` types as currency.
4. **What the device says it can do** (`MetalDeviceProperties`, from a Vulkan 1.2 profile): simdgroup functions, argument buffer tier, read-write textures.
5. **The compiler and binding plans of the pipelines the AIR frontend refuses** ("pipeline through metal2vulkan: WHY" in /var/local/relish-metal.log), and the path that draws with them: BindShape, BindingPlan, StageTable, neutral
   textures, variants, spirv_to_nir, `m2v_cache`, `M2vPart`, `M2vKernel`. Known reasons:
   - no fragment function (depth-only and vertex-only pipelines)
   - signed and converted integer vertex formats (Minecraft's UShort2 read as floats), constant attributes (OpenGL)
   - linked functions and dynamic libraries (custom effects)
   - indirect draws and dispatches; a draw that reads past its index buffer
   - colour attachment format 43
   - three camera kernels (windowed SIMD shuffles x2, constants in an argument buffer), colorCubeFragment2D (a pointer phi round a loop)
   - offline: about 300 of 3,100 library kernels (MPS's neural networks, tile shaders, argument buffers), 16-odd camera fusion shaders

In the bundle: the whole stock driver as well. `build-m5-plugin.sh` links UniXNU's metal2vulkan bridge (renamed `m2v_nmb_*`) and ships its Turnip (`libvulkan_freedreno.dylib`, 17.5 MB); `tools/nmbdispatch.py` chooses per process
(`/var/local/relish-metal-clients`, with a crash guard for backboardd and SpringBoard that falls back to it).

## Working without the phone (2026-12-28)
The phone is away today. No ssh, no install, no respring, no question that needs it. Phase 0 waits for tonight; everything below can be written, built and checked on the Mac.

**How to work alone**
- Nobody is there to answer quickly. Take the sensible reading, write down what was decided, go on. If one thing is stuck, leave a note and take the next.
- No git changes, and no `rm`: both ask first and would stop the work. Move files aside instead. Before and after each step keep a copy of the state: `git diff HEAD > ../build/native/NN-NAME.diff` in relish-gpu (new files listed beside it).
- One step, one build that compiles for ios27 (macos27 too where shared code changed), one README entry marked "not tested on the phone". Keep each step's finished bundle under `../build/native/NN-NAME/` (about 50 MB), so that a fault found
  tonight can be put to one step. Keep 5 GB of the disk free.
- What was not run on the phone is not "works". Say what was checked and how.

**The offline test comes first**, because every other step leans on it. A command-line tool on this Mac that takes each recorded pipeline through the AIR frontend (`rg_air_prepare` for .rcp, the kernel path for .crcp) and ir3 for the Adreno 640, without a GPU, and
reports per recipe: built or refused and why, instruction count, a hash of the code. Material (Apple's shader code: never into a repository): `ProjectRelish/research/recipes/air-recipes.tar` (1,067 render recipes, 682 of metal2vulkan's linked ones
from before 384), `ProjectRelish/research/kernels/recipes.tar` and `bc.tar`. Run it on the code as it is now and keep the result: that is the reference. After each change nothing that built may be refused, and code that changes needs a reason.
ir3 needs no device for this (Mesa's ir3 compiler can be made from the device table alone). `../build/native/offline-probe.tgz` has the small probe used before on Linux, for how relish_gallium.c is driven on its own: Mesa for the host with gallium-drivers=freedreno,
freedreno-kmds=msm, tools=drm-shim, and run with FD_GPU_ID=640 under the no-op drm shim. It takes SPIR-V, not recipes; it is a start, not the tool.
The AIR interpreter (`src/compiler/air/air_run.c`) can also run a kernel on the CPU: compare its results with Metal's own on this Mac for the functions added.

**Then, in this order:**
1. Phase 1 step 1: the refused cases (no fragment function; vertex formats; indirect draws and dispatches; reads past the index buffer; linked functions; the camera's kernels; colorCubeFragment2D; format 43).
2. Phase 1 step 3 and 4: our own library reader, reflection, tables, device answers. Check them against metal2vulkan on this Mac, both in one test tool, over every library at hand: same functions, constants, reflection, answers.
3. Phase 1 step 5: delete metal2vulkan from relish. A build of its own.
4. Phase 1 step 6: the bundle without bridge, Turnip and dispatch. Prepare and build it; it goes onto the phone last, after 1-3 are proven there.
5. The glass bug by reading: what in backboardd's process outlives a landscape turn and is used by the texture-shape fills and not by the computed ones. Follow pipeline choice, front keys, shared shader copies, constants, samplers and texture views through the code. Write
   down suspects with file and line and what 401's log would show for each. No fix on a guess alone.
6. Phase 2 preparation: read the GPU clock governor and write the change; design the direct render path (4) as a document with the first draws it would take. Do not start optimizing without phase 0's numbers.

**For tonight, leave `relish-gpu/TONIGHT.md`:** at most 15 lines he can follow on the phone screen: which build first, the exact install and respring commands with IP as the only thing to fill in, one test round that covers the most (home pages, App Library, Control
Center, Minecraft, Balatro, camera, compute-test, gl-test), which logs are fetched, and what comes next if it is good.

## Phase 0: a baseline (first)
One number for each, written down here, with driver 401 or its successor:
- `ProjectRelish/scripts/ios/hitch.sh IP 60` in ordinary use (home pages, App Library, Control Center, an app opened and closed)
- `scripts/ios/app-slow.sh IP minecraftpe`
- the frametimes line (`/var/local/relish-nmb-frametimes`), pipelines by relish and by metal2vulkan
- `scripts/ios/compute-test.sh IP`, `scripts/ios/gl-test.sh IP`: all pass now and must go on passing
- size of librelish_nmb.dylib and the bundle, memory of backboardd and SpringBoard
- `scripts/ios/compute-test.sh IP --log`: which pipelines went through metal2vulkan, and why

## Phase 1: metal2vulkan out
Each step is a build of its own that can be tested; both paths may exist while it lasts, the end state has one.
1. **Every refused case above into the AIR frontend.** Most common first, by the log. Work offline with the recipes and kernels in `ProjectRelish/research/recipes` and `research/kernels` (air2nir, rg_air_prepare, ir3; no phone needed).
   Pictures and results are checked against Apple's: `gl-reference.sh` and `glass-replay.sh` make references on the Mac's GPU.
2. **What stays unsupported** (tile shaders and such, which Apple2-family devices do not have either) is refused the way Metal refuses it: pipeline creation returns nil with an NSError. MPS and others may abort on that: check what asks.
3. **Our own library reader**: metallib, function list, constants, specialization, linking, from `src/compiler/air`, behind a small C or Rust interface. Function hashes and shader cache keys must not depend on metal2vulkan's digest any more; expect every
   cache to be new once, and let relish-air-warm fill it at install.
4. **Our own reflection**, tables and device answers. Answers must stay the same as today's: apps choose code paths by them. Dump them before and after and compare (`tools/m5/relish_devinfo.m`).
5. **Delete** M2vPart, M2vKernel, m2v_cache, the binding plan path, spirv_to_nir use, `/var/local/relish-nmb-m2v-for`; the dependency in `metal/Cargo.toml` (sha2 becomes our own dependency); the patch notes in build-m4.sh.
6. **The bundle**: no bridge archive, no Turnip, no dispatch. The frontend calls relish directly. Before that: find everything the frontend and plugin still get from the bridge archive or `AdrenoPM4.o`, `RustPacBoundary.o`, and the
   METAL2VULKAN_* settings in NativeAdrenoMetalPlugin.mm. The crash guard loses the driver it fell back to: it needs something else that leaves a usable screen, or backboardd's crash loop can only be fixed over SSH (which still works then).
   macOS uses the same scripts (TARGET=macos27) and has an older driver installed: build it, and test it on macOS once.
Done when: `grep -ri 'metal2vulkan\|m2v'` finds only history, credits and docs; the bundle has no Vulkan library; all tests pass; no "not implemented" lines in a day's log.

## Phase 2: less between Metal and the GPU
Measure, change one thing, measure again; keep only what gains. In the order I expect it to pay, to be corrected by phase 0:
1. **GPU clock governor** (kernel): why it stays at 257 MHz while busy; ramp up on queued work and deadlines, not on averages.
2. **The driver lock**: what still holds it on the thread that draws (README 385, 389). One lock per context or queue where gallium allows it.
3. **Allocation in a frame**: malloc and madvise show up in backboardd's render thread. Arenas per command buffer, no heap traffic in a steady frame.
4. **A direct path for render encoders**: gallium's state objects are looked up and re-emitted for every draw. Bake a pipeline's a6xx state once into a command stream object and point at it per draw (as Turnip does with its
   draw states), descriptors written straight from Metal's bindings, encode as recorded. Start with the draws Core Animation makes most. gallium stays for blits, clears and rare cases. This is the big one: put it behind a switch and compare every
   frame with the gallium path (skip-sweep, replay) until it is the only one.
5. **Submission**: fewer kernel calls a frame, no wait on the CPU that a GPU fence could do.
6. **GPU time**: fewer resolves and flushes (GMEM against sysmem by pass), UBWC wherever the display takes it, half precision, fewer passes for glass.
7. **App starts**: pipelines built off the thread that needs them; caches warm after an install.
Not worth doing (looked at 2026-12-15): replacing ir3, which already is a native compiler for this GPU; copying Apple's encoder design one to one.

Target: the interface at a steady 90 Hz, that is late frames in `hitch.sh` below 2 % and none of the causes ours; games at 60.

## Open bug: Liquid Glass loses its frosting after landscape (paused 2026-12-28)
Phases 1 and 2 touch the same code, so do this early: it is a wrong picture whose cause is not known.
- **To reproduce:** any app turned to landscape once (Safari is enough) and back. The glass in the App Library, Dock and widgets stays clear until a respring. Rare frames are right in between.
- **Known:** in landscape backboardd draws into its own 2868x1320 images (`rotatedTextureOnSurface`, NativeBridgeMetalFrontend.mm) which are turned onto the surface; upright again, passes are as before. Fills that read their shape from a
  picture (`glass_background_cr`) come out 8-9 levels darker on all channels from then on; those that compute it (`glass_background_sdf_cr`) stay right. ~~iOS's settings for them are the same as before.~~ (Never shown: no wrong fill's settings were logged; GLASS.md.) The recorded inputs replay right in a fresh process.
- **Ruled out:** app load or memory, stale blur or shape pictures, a uniform buffer changed too early, NaN, GPU resets, texture state numbers (398), aliasable marks (399), and by `glass-probe.sh`: draw culling, skipped re-binds, overlapping passes, GMEM or
  sysmem, the texture pool, parked heap textures.
- **So it is state that lives in backboardd's process.** Not looked at yet: which pipeline or shader variant is chosen before and after (the front keys, OwnAsk's shared copies), the shape picture's view and format, samplers, constants kept per pipeline.
- **Next:** 401 is made for this. It is installed on the phone (2026-12-28; the script resprings, which loads it), not tested. `bash scripts/ios/glass-log.sh IP` gives, for each fill, pipeline, shaders and uniforms, and the pictures it reads and leaves. Compare a right and a wrong one: the first difference
  is the lead. The owner has to turn the phone and say when the glass is wrong.
