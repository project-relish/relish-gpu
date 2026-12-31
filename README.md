# relish-gpu

A native Metal driver for the Adreno 640 (SM8150) built from Mesa parts, to replace today's
NativeAdrenoMetal → metal2vulkan → Vulkan (Turnip) stack. Goal: fewer layers per Metal call (less CPU
per draw), fewer translation bugs, no Vulkan in between.

    Metal API (ObjC frontend, kept from NativeAdrenoMetal)
      -> relish Metal state tracker (Rust, gallium frontend, modelled on Mesa's Rusticl)
      -> gallium freedreno a6xx (Mesa, MIT)          shaders: AIR -> NIR -> ir3
      -> freedreno drm "darwin" backend (new, MIT) -> NativeAdreno IOKit user client (kernel)

See PLAN.md for how it began. Status: **M1 passed 2026-12-11** on hotdogg (macOS 27.2): freedreno's drm layer opens the a640 through
NativeAdreno (ABI 2), allocates/maps/places BOs and submits; the CP wrote 16/16 words (kernel fence 932).
**M2 passed 2026-12-11**: gallium freedreno (FD640) on the darwin backend; a NIR compute shader compiled by ir3 wrote
4096/4096 values (15.4 ms including the first compile).
**M3 passed 2026-12-11**: real Metal kernels (fill, saxpy with a `constant` argument, reverse64 with threadgroup memory and
a barrier) translated by metal2vulkan, through spirv_to_nir and gallium freedreno: 4096/4096 each.
**M4 compute frontend running 2026-12-11**: `relish-metal` (Rust) on gallium passes its self-test, and against today's stack
(metalbench) on the same loop: 100 dispatches per command buffer 17.8 µs encode / 46 µs commit / 39,833 dispatches/s
(was 60.7 / 637 / 12,449, 3.2×); 1 per command buffer 82.6 µs encode / 46 µs commit / 39 µs wait / 5,782/s (was
158 / 288 / 268 / 1,175, 4.9×). Blit encoder (buffer copies and fills) passes copy, fill and dispatch→blit→dispatch ordering; latest 100-per-buffer run 14.4 µs encode, 45,964 dispatches/s (3.7×). Per-batch tuning (patches 0008-0010): 1 dispatch per command buffer now 68.1 µs encode / 33.8 µs commit / 6,926/s
(5.9× today's stack); 100 per buffer 13-18 µs encode, 40-49k dispatches/s over three runs (it varies run to run).
**M5 (macOS 27 desktop on relish-metal), 2026-12-13**: every process draws through relish-metal
(`/var/local/relish-metal-clients` `*`); WindowServer's desktop, menu bar, Dock and windows draw in GMEM without the
earlier streaks (deferred BO frees, eager submission, patches/mesa/0021-0022), and the device answers what the stock
plugin answers except argument buffers tier 2, 128 textures, 2 GB buffers and the linear alignments. Open: the active
window's glass background (see-through edges around an opaque middle where the stock plugin frosts it all over; being
narrowed down with skip-sweep.sh), the battery icon (a solid cyan block) and iconservicesagent's Core Image refusals.

**metal2vulkan, Turnip and the bridge are gone (404 and 405, built 2026-12-28, not yet run on a phone)**: AIR -> NIR -> ir3 is the only way, every process uses relish, and what is said further down about `relish-metal-clients`,
`RELISH_METAL` and the stock path holds up to 404. Plans and findings: PLAN-NATIVE.md, PLAN-DIRECT.md (a shorter way for draws, a design), GLASS.md (the glass without its tint), TONIGHT.md (what to test next).
Without a phone: `sh build-offline.sh`, then `sh tools/offline/tests/run.sh` and `sh tools/offline/plugin-smoke.sh`.

## The frontend's local changes (`patches/frontend/`)
The Metal frontend (UniXNU's `drivers/AdrenoMetal`, a submodule tracking upstream `UniXNU/AdrenoMetal`) is changed
locally for this driver (NativeBridgeMetalFrontend.mm, NativeAdrenoMetalPlugin.mm, PrimeShaders.h, the bridge). Those
changes cannot be pushed upstream, so they are kept here as one diff against the submodule's checked-out commit:
`patches/frontend/adrenometal-local-YYYY-MM-DD.diff` (the newest is the current state; the earlier ones up to
2026-11-29 are in ios-guacamole's `xnu/ios27/adrenometal-*.diff`). Apply to a fresh checkout of that commit with
`git apply`.

## M1: freedreno's drm layer on Darwin

- `src/freedreno/drm/darwin/`: the backend (device, BOs, pipe, submits) on the NativeAdreno IOKit user client
  - Deferred BO frees (2026-12-13): the kernel's BoFree unmaps the GPU address and unwires an import (or hands pool
    pages back) at once, and its submits hold no BO references (msm keeps the GEM object alive until the job retires).
    A BO freed while earlier GPU work could still use it (gallium drops a transient or replaced resource right after
    flushing) let that work write into pages and addresses already given to someone else: blocks of another
    surface's pixels with the wrong pitch on screen. `darwin_bo_close_handle` now queues the BoFree and the address
    with the newest fence this client was given; `darwin_reap` frees them once it has passed (after each submit,
    before each allocation; an allocation that fails waits for all of them and tries once more). relish-metal's log
    gets "darwin: N BO frees deferred..." every 4096th one. `RELISH_DARWIN_FREE_NOW=1` is the old behaviour
    (diagnostic only).
- `src/freedreno/drm/darwin/compat/xf86drm.h`: stand-in for libdrm (no DRM on Darwin; those paths are never taken)
- `patches/mesa/0001-freedreno-drm-darwin-device.patch`: fd_device_new() opens the darwin backend
- `tools/m1test.c`: the CP writes words into a BO, the CPU checks them

Build on the Mac (reads an existing Mesa macOS build; Mesa's tree is not modified): `sh build-m1.sh` → `out/m1test`.
On the phone: `./m1test` (the IOAcceleratorES service, as Turnip opens it; prints PASS/FAIL; re-runnable).

Licences: Mesa parts MIT; our new code MIT. metal2vulkan-air (AIR reader) is GPL-2.0+ OR LGPL-3.0+:
fine in userland, and the driver as a whole is then LGPL-3.0 if we link it. Nothing here goes in the kernel.

## M2: gallium freedreno on Darwin

- `patches/mesa/0002-relish-meson-darwin-gallium-freedreno.patch`: meson builds freedreno's drm layer with the darwin
  backend (no msm, no libdrm) and adds `src/gallium/targets/relish` (the test tools)
- `patches/mesa/0003-u_trace-init-flush-fence.patch`: a Mesa bug on platforms without futexes (macOS): u_trace's
  flush fence was never initialized (zero means signalled only with futexes); worth sending upstream
- `tools/symbolize-crash.sh`: the newest crash report of a tool from the phone, symbolized with the Mac's binary
- `tools/m2test.c`: a6xx pipe_screen + context, a NIR compute shader writes 0xcafe0000+i into an SSBO (launch_grid)
- `build-m2.sh`: private Mesa copy under `../build/relish-gpu/mesa` (Turnip's tree + our patches), meson + ninja,
  `out/relish-m2test`. `FRESH=1` remakes the copy after a patch change.

## M3: Metal compute kernels through gallium

- `tools/m3/kernels.metal`: test kernels (fill, saxpy, reverse64 with threadgroup memory and a barrier)
- `m3prep/` (Rust, on the Mac): metal2vulkan compiles a kernel for a device profile, plans and instantiates one dispatch,
  writes `out/m3/KERNEL.bundle` + `.spv` + buffer contents and expected results
- `tools/m3run.c` (on the phone): spirv_to_nir, Vulkan set/binding -> gallium SSBO/constant-buffer slots, push constants
  -> constant buffer 0, ir3, launch_grid, checks every expected buffer
- `build-m3.sh`: all of the above; `patches/mesa/0004-relish-m3run-target.patch` adds the m3run target

**M5 started 2026-12-11**: textures, samplers, kernels on textures, and the first render passes: a cleared pass and
two quads (constant and varying color) are pixel-exact on the a640, all 15 self-tests pass. Later the same day: all 24
self-tests pass, render side included (blending, depth/stencil, cull, scissor, indexed and indirect draws, vertex
descriptors, 2 color attachments with a texture sampled in the fragment function, 4x MSAA with resolve). IOSurface-backed
textures (no-copy buffer over the surface, linear texture over the buffer): sampled, rendered into and blitted into,
27/27 self-tests.

## M4: the Metal frontend on gallium (compute + buffer blits)

- `tools/m4/metalbench.m` (`build-metalbench.sh`): today's stack through the system Metal API, the baseline
- `tools/m4/galliumbench.c`: the same loop straight on gallium, the floor (`GB_DEDUPE=1`: state bound once)
- `patches/mesa/0006-util-futex-darwin-os_sync.patch`: futexes on Darwin (os_sync_wait_on_address), so Mesa's
  mutexes and fences stop going through pthread
- `patches/mesa/0008-freedreno-u_trace-flush-only-when-tracing.patch`: freedreno queued an (empty) u_trace flush record
  to the trace thread for every batch with tracing off: a calloc and a thread wakeup per submit (1 dispatch per flush:
  flush 44 -> 34.5 µs, 6,653 -> 7,011/s). Worth sending upstream
- `patches/mesa/0009-freedreno-submit-bo-tables-lazy.patch`: a submit's BO lookups by linear scan until it holds more than
  32 BOs; its two hash tables are only built then (was: created, filled and destroyed for every submit)
- `patches/mesa/0010-freedreno-ring-heap-spares.patch`: idle command-ring BOs kept whole (up to 16) and handed out again
  instead of freed and re-suballocated for every batch
- `patches/mesa/0011-freedreno-a6xx-sampler-views-start-index.patch`: fd6_set_sampler_views read `views[i + start]`
  where the array holds the views from `start` on: any bind at a non-zero first slot read past the array (crash).
  A Mesa bug; worth sending upstream
- `patches/mesa/0012-freedreno-a6xx-rg-debug-tex-state.patch`: debug only. With `RG_DEBUG=1`, every draw and dispatch
  prints each stage's texture/sampler counts and the first seven words of each texture descriptor
- Found on the way to fragment textures (both fixed in relish_gallium.c, not Mesa):
  - `pipe_blend_state.max_rt` has to be the last color attachment: fd6_blend configures RTs 0..max_rt only, so
    every attachment after the first was never written
  - `nir_shader_gather_info` does not fill `textures_used` / `samplers_used` (each frontend does: GL's linker,
    tgsi_to_nir, turnip). ir3 sets the stage's NTEX/NSAMP from `textures_used`; empty, a fragment shader's
    getsize/getinfo/isam/sam all return 0 (compute ignores the count, so kernels worked). compile_nir now fills them
    from the shader's texture instructions
- `patches/mesa/0013-freedreno-user-memory-and-linear-texture-over-buffer.patch`: `fd_bo_new_user_memory()` (the
  darwin backend's BoImport: the caller's own pages as a BO), freedreno `resource_from_user_memory` for buffers, and
  `relish_fd_texture_over_buffer()`: a linear texture sharing a buffer's BO at an offset and row pitch (rows 64-byte
  aligned for 1-4 byte texels on the a6xx). relish-metal: `Device::new_buffer_no_copy`, `Buffer::new_texture`,
  `cpu_cache_flush` (imported pages are non-cacheable for the GPU and cacheable for the CPU: dc civac around GPU use;
  64-byte lines, as this kernel does not let EL0 read CTR_EL0)
- `patches/mesa/0014-relish-metalbench-iosurface.patch`: links IOSurface/CoreFoundation for the surface self-tests
  (helpers in tools/m4/relish_metalbench.c). surfread / surfdraw / surfblit: a real IOSurface (64x48 BGRA, IOSurface
  picks 256-byte rows, 64-byte row alignment) sampled by the GPU, drawn into as a render target, and blitted into
- M5, the Objective-C frontend on relish-metal: `metal/src/nmb.rs` implements the `nmb_*` C interface of UniXNU's
  Metal frontend (drivers/AdrenoMetal/bridge/NativeMetalObjects.h; all 234 entry points: heaps (an allocation the client released is let go at the next allocation), events and shared events,
  fences, function constants and specialization, texture views and swizzles, buffer-texture blits, mipmaps; explicit
  refusals for tessellation, tile shading, occlusion queries, indirect compute and pipeline reflection; empty answers
  for the stock bridge's statistics and Turnip hooks; device queries (`nmb_device_answer`: texture, buffer and
  threadgroup limits, sample counts, GPU families) answered from gallium's caps (`rg_device_limits`), every feature
  relish-metal lacks answered no; every uncompressed Metal color format with a gallium equal, and anisotropic filtering
  up to 16. `patches/mesa/0017`: a linear texture over another process's surface (IOSurface, no-copy buffer) needs
  only its own rows (freedreno pads the last level to 4 rows for GMEM resolves); one that lacks them is rendered to
  in sysmem only. `tools/nmbstubs.py` makes `metal/src/nmb_stubs.rs` for any the
  header gains later). Universal (fat) metallibs load their AIR64 slice. Stubs, refusals and panics are noted once each
  in `/var/local/relish-metal.log` (and stderr). Command buffers record and replay at commit, draws and blits in recorded order (freedreno `inorder`: textures over
  one IOSurface are separate gallium resources, which reordering cannot see alias; `RELISH_REORDER=1` keeps it). Test switches read
  at run time (a file in /var/local, looked at once a second): `relish-nmb-wait-idle`, `-submit-now`, `-no-dedupe`,
  `-sysmem` (patch 0018), `-no-commit-flush`, `-no-complete-flush`, `-trace` (every debug line past the 20000), `-dump` (a
  timeline of the framebuffer-sized surfaces at quarter size, one per surface per 500 ms, to /tmp/relish-dump-*.raw;
  `tools/m5/raw2png.py` makes PNGs), `-dump-libs` (each Metal library to /tmp/relish-lib-*.metallib with its
  function names in the log; render shaders over 100k words of SPIR-V go to /tmp/relish-spirv-* with debug on; local
  files for metal2vulkan's CLI, never for a repository). A shader buffer the binding plan does not name is logged (it
  reads slot 0). Storage-buffer loads narrower than 32 bits become 32-bit loads (always on since 2026-12-13): ir3 reads
  a 16-bit element through a 16-bit buffer descriptor, which Turnip makes and gallium freedreno does not, so such a
  load read the wrong address. The offsets of those loads go back to bytes first: nir_lower_explicit_io gives them
  ir3's `offset_shift` (16-bit units) and `nir_lower_mem_access_bit_sizes` ignores it in release builds, which is why
  the Dec 11 version drew WindowServer black. The icon services agent's `uber_fragment` reads 16-bit uniform fields:
  green and alpha were garbage and Settings' icons drew black (capture 733-8: shader-switch sweep identical, input
  sweep pointed at fragment buffer 0). 16-bit storage-buffer stores still go through 32-bit descriptors. Indexed strip draws (line and triangle strips, direct and indirect) restart at the all-ones index (0xffff / 0xffffffff), as Metal always does (since 2026-12-13): without it freedreno drew 0xffff as a vertex and joined each strip to the next, and RenderBox's `path_exterior` strips smeared signed coverage across every vector glyph (the streaked Dock / Apps icons). Framebuffer-fetch outputs are marked `ACCESS_COHERENT` on the variable (since 2026-12-13): `nir_gather_info` recomputes `fbfetch_coherent` from it, so setting only the shader info was undone, and freedreno's GMEM path drew overlapping programmable-blending fragments unordered (sysmem orders them always). RenderBox's `uber` coverage draws lost their sums row by row (striped gradient icons: Apps, Safari, Finder); found by replaying a captured pass with `--draws N` in GMEM against `FD_MESA_DEBUG=sysmem`. Constant bytes past the 4 KB inline blocks go through the
  stream uploader (they were dropped); a buffer binding without a range from the binder binds the rest of the buffer.
  A render pipeline's vertex and fragment shaders are compiled together and linked as Turnip links them
  (`rg_shaders_create_linked`, `nir_opt_varyings_bulk`): compiled one at a time, a fragment shader reading an output
  the vertex shader leaves undefined (Core Animation's `fixed_vert_lph_gen` with `fc_vertex_layout` 0 leaves its four
  texture-coordinate outputs undefined) interpolated whatever earlier draws left in the varying slots, a different
  picture every draw (the black flicker and smeared backdrops). What linking still leaves undefined is set to zero
  (an undefined value gets no register write in ir3 and reads a stale register).
  When the fragment shader reads the point coordinate, it reads it from TEX7 instead, which the vertex shader writes
  as (0, 0) and sprite replacement (bit 7) turns into the point coordinate for point draws: anything but points read
  the varying linked to r63 (nothing). ir3 takes no PNTC vertex output.
  Samplers are always made with normalized coordinates: metal2vulkan handles Metal's pixel-coordinate samplers in the
  shader (setting the hardware's unnormalized mode too sampled texel 0,0 everywhere). A buffer-texture copy whose rows
  the a6xx cannot take as a linear image (rows not 64/128/256-byte aligned) goes through a staging buffer with aligned
  rows instead of failing the command buffer. A texture over a buffer and the buffer are two gallium resources on one
  BO, which freedreno does not order against each other: a copy or fill touching either one first submits whatever
  is pending (and a copy into a texture over a buffer submits after itself), so a 2D-engine copy no longer runs ahead
  of the draw that writes its source (unaligned-width WindowServer captures differed in full, replay 51; glitching
  small layers).
  `/var/local/relish-nmb-flush-passes` (diagnostic): every render pass is flushed to the GPU on its own.
  `/var/local/relish-nmb-nobin` (diagnostic): GMEM without hardware binning (every bin drawn in full).
  `/var/local/relish-nmb-sysmem-where` (diagnostic): its text picks which render passes skip GMEM (fb, notfb, load, mrt (more than one color attachment), nomrt, `MODE@PROCESS` for one process only,
  noload, buffer, nobuffer, odd, even, all), each such pass flushed on its own: to find which passes GMEM breaks.
  **Eager submission (2026-12-13)**: freedreno's drm layer holds a flushed batch until its fence is first waited on,
  and the completion thread waits on one command buffer at a time, so a command buffer reached the kernel only after
  the one before it had finished on the GPU and its handlers had run. Another process (WindowServer) meanwhile
  sampled the surface it draws into with its own job already ahead in the ring: half-drawn layers and blocks of stale
  bins, persistent wherever the layer was not redrawn. A submit thread (`relish-nmb-submit`) now hands each command
  buffer to the kernel right after commit, in commit order, then passes it to the completion thread. The old
  `submit_now` (fence wait with timeout 0) never flushed anything: `fd_pipe_wait_timeout` returns at once for 0; both
  use 1 ns now. `/var/local/relish-nmb-lazy-submit` (diagnostic): the old way.
  **Render targets over a buffer in sysmem (2026-12-13)**: by default a render pass whose first color attachment is a
  texture over a buffer (WindowServer's framebuffers and layer surfaces) renders straight to memory, and every pass is
  flushed on its own (`pass_mode`: the sysmem-where file when present, else "buffer"). GMEM tiles into those targets
  left lasting streaks and blocks in WindowServer that single-draw replays never showed; in the switch sweep only this
  configuration left the desktop clean. Superseded the same day by patches/mesa/0021-0022 (the real cause, framebuffer
  fetch in GMEM): GMEM is the default again; `/var/local/relish-nmb-sysmem-buffer` (diagnostic) brings "buffer" back.
  `/var/local/relish-nmb-gmem-check` (diagnostic; those targets use GMEM by default): a render
  pass into a texture over a buffer is drawn twice, as it is (GMEM) and into a copy of the target as it was before the
  pass in sysmem; once the GPU is done the results are compared and a GMEM result that differs is logged ("gmem check:
  DIFFER ...": pixels, bounding box, target, load action, scissors, pipelines) with both images in
  `/tmp/relish-gmemcheck-*.raw`. At most 4 passes a second; live, no reboot.
  `/var/local/relish-nmb-alias-sample-flush` (diagnostic): pending work flushed before a texture over a buffer is
  sampled (an earlier pass may have written its BO through another gallium resource). `tools/m5/switch-sweep.sh
  [HOST]`: every diagnostic switch on in turn, live, with a y/n answer each (switch-sweep.log), all off at the end.
  `/var/local/relish-nmb-dump` (diagnostic): the screen-sized imported surfaces (8 MB, and 33 MB blocks read as
  1920x4320) at quarter size to `/tmp/relish-dump-MSEC-ADDR-480xROWS.raw`, at most every 500 ms each; when the file
  holds texture sizes ("1920x128 1920x30") every render target of those sizes too, full size, to
  `/tmp/relish-tex-MSEC-ID-WxH-fFORMAT-bBPP.raw` (ID as in the render pass log lines), at most every 250 ms each;
  "src:WxH" in it: every texture sampled by a render pass into a WxH target, once per texture, 300 MB a process at
  most, to `/tmp/relish-src-...raw` (the log line says when it is over a buffer, and whether a shadow texture).
  **Framebuffer fetch and per-attachment blending**: the device profile gives metal2vulkan IndependentBlend and
  RasterizationOrderColorAttachmentAccess; its input-attachment reads ([[color(n)]] in a fragment function) become
  freedreno's own framebuffer fetch (`lower_input_attachments`: reads of the output marked fb_fetch_output), the plan's
  attachment writes bind nothing (`RG_BIND_ATTACHMENT`), and `isFramebufferReadSupported` answers 1 as on the stock
  plugin. Answered 0, Core Animation drew its opaque reduced-transparency look. metal2vulkan's neutral images (a slot the
  shader declares and nothing is bound at) bind a zero 1x1 texture of the right numeric type (`neutral_texture`);
  RG32Float renders with blending; 24 storage buffers a stage. 1D (and 1D array) textures are 2D (array) textures of
  height 1, which is how ir3 samples them.
  A texture over a buffer whose rows the a6xx cannot take as a linear image (`newTextureWithDescriptor:offset:bytesPerRow:`
  with rows not 64/128/256-byte aligned) is a **shadow texture**: an ordinary texture whose buffer rows the GPU copies
  in at the start of each command buffer that uses it and back out at the end of each that may write it (a render-pass
  attachment, a blit's destination, mipmaps, or shader-writable usage), through a staging buffer with aligned rows, in
  the queue's order (since 2026-12-13). Before, the CPU copied them in at commit and out at completion: a texture over
  the same rows sampled in the next command buffer took them before the GPU had drawn them, and the app grid's and the
  Dock's icons came out streaked with older content (iconservicesagent renders each into one texture over a buffer and
  reads it through another). `/var/local/relish-nmb-shadow-cpu` (a test): the CPU copies, as before.
  **`DontCare` loads as Metal gives them** (2026-12-13): in a pass with a draw call, a `DontCare` color attachment that
  a pipeline of the pass writes or reads starts at zero, and depth/stencil at the clear value; in a pass without one
  the texels stay (`Load`). Metal measures so on Apple GPUs (metal2vulkan's `clear_reach.rs`, which the stock driver
  follows); relish passed `DontCare` to gallium, whose tiles held what the last bin left. RenderBox's programmable-
  blending pipelines keep two accumulators in colors 1 and 2 (RG32Float, RGBA16Float, `DontCare`) and read them back by
  framebuffer fetch: they started as garbage, turned NaN, and the app grid's and the Dock's icons came out streaked
  (the NaN check showed color 2 going from 0 to thousands of NaN in every such pass). Every `DontCare` color of a pass
  with a draw call clears (the stock driver keeps `DontCare` only for memoryless attachments). `/var/local/relish-nmb-dont-care-raw` (a test): `DontCare` passed as it is.
  **NaN check** (`/var/local/relish-nmb-nan-check`, a diagnostic read live): every render pass's float color targets
  are copied on the GPU right after the pass and checked once the GPU is done; the first pass that leaves NaN or
  infinity in a target that was clean is logged ("nan check: pass N into ...") with its pipelines and the textures it
  sampled, marked clean or NaN.
  **Render pipeline variants**: a binding shape that needs the pipeline compiled under a metal2vulkan variant key
  (`BindingPlan::variant`) gets that variant compiled on first need from the pipeline's kept description
  (`compile_render_variant`), cached per key and per shape, and draws with it.
  **Linked functions** (`MTLLinkedFunctions`, render and compute) are passed to metal2vulkan, which links and inlines
  them.
  **Compute pipeline variants**: a dispatch whose binding shape needs a variant gets the kernel compiled under the
  key's lowering inputs (`VariantKey::lowering_inputs(Stage::Kernel)`) and linked as a compiled stage, cached per key
  and per shape (refused before: every Core Image kernel of iconservicesagent, so System Settings' icons were missing).
  The device profile gives compute 1024 threads a group and 32 KB of shared memory (gallium freedreno's a6xx).
  **metal2vulkan fix** (a local edit of `metal-work/metal2vulkan`, in m2v-local-2026-12-13.patch, metal2vulkan-air `canon/static_init.rs` and `canon/fold.rs`):
  an OR with all ones or an AND with zero against a function constant nobody supplied folds to that constant. Without
  it, Core Animation's `fixed_vert_lph_gen` lost its texture coordinates (buffer slots 3 and 4 read nowhere, OpUndef in
  their place): the glass pass's edges came out zero and showed stale wallpaper and streaks (2026-12-12).
  **Framebuffer fetch after GMEM loads** (patches/mesa/0021): in GMEM a framebuffer fetch reads the bin through the
  texture pipe (UCHE) while the bin's contents arrive by event blits (restore, fast clears); freedreno emitted no blit
  cache clean or UCHE invalidate between them, so a fetch could read what an earlier bin left at the same GMEM
  addresses. Found with relish-nmb-gmem-check: WindowServer's plus-darker draws (Core Animation's TmuaBpld* fragment
  shaders) blended with another part of the screen, the slanted streaks under the menu bar. Each bin of a batch that
  reads the framebuffer now gets CCU_CLEAN_BLIT_CACHE + CACHE_INVALIDATE + WFI after its loads and clears (Turnip makes
  the same dependency explicit).
  Debug log: "compute pipeline ID NAME" when a compute pipeline is made and "compute dispatch NAME: threads|groups
  [grid] per group [size]" (4000 a process). `maxTotalComputeThreadsPerThreadgroup` answers at most 1024, as every
  compute pipeline does (gallium says 2048 for the a640).
  **32-bit float filtering** (2026-12-13): `supports32BitFloatFiltering` answers yes and the device profile filters
  R32/RG32/RGBA32 float linearly, as the stock plugin reports (tools/m5/relish_devinfo.m compares every device answer
  of the two drivers). `/var/local/relish-nmb-no-float-filter` (diagnostic): no.
  **Device features to match the stock plugin** (2026-12-13), each answered from what relish-metal now does:
  read-write textures tier 2 (`readWriteTextureSupport` 2: add_a6xx_formats lists both tiers' formats as storage
  images and metal2vulkan derives the tier); simdgroup functions (`supportsSIMDGroup`, `supportsSIMDReduction`,
  `supportsSIMDShuffleAndFill`: kernels' simdgroups on metal2vulkan's emulated tier, derived from
  `MetalDeviceProperties::simd`); 2D multisample array textures (`supportsTexture2DMultisampleArray`, MTLTextureType 8 as
  a gallium 2D array with samples, `TextureType::D2MultisampleArray`); 16 viewports and scissors (`maxViewportCount`,
  `setViewports:count:` / `setScissorRects:count:` through `rg_set_viewport_index` / `rg_set_scissor_index`, every
  index the whole pass at the pass's start, multiViewport and shaderOutputViewportIndex in the profile);
  `supportsTextureWriteRoundingMode:` 0 to 2; `minConstantBufferAlignmentBytes` 4; `maxComputeLocalMemorySizes` 31 (the
  threadgroup memory table's entries; it answered a size, 32768). Still different from the stock plugin:
  `argumentBuffersSupport` stays Tier1 (tier 2 needs device addresses, which relish-metal lacks;
  `/var/local/relish-nmb-argument-buffers-tier2` answers Tier2 anyway, a diagnostic that can break draws), the texture
  limit (gallium's 16, stock 128), `maxBufferLength` (the kernel's 256 MB buffers) and the linear alignments (relish's
  are smaller, which is allowed).
  **Skipping draws by pipeline** (2026-12-13, a diagnostic): `/var/local/relish-nmb-skip-draws` holds one name part a
  line; draws whose pipeline's "vertex / fragment" function names contain one are not drawn, so a pipeline's share of
  the screen shows by its absence. Read once a second (no reboot); the log says "switch skip-draws: …" and
  "skip-draws: N draws of NAME skipped". `tools/m5/skip-sweep.sh [SSH_HOST [NAME ...]]` steps through the glass
  pipelines one at a time with a prompt each (re-runnable, answers in skip-sweep.log).
  `tools/m5/pass-chain.sh NAME_PART [PROCESS [LAST_N]]` (on the phone, from the debug log): the passes using
  matching pipelines with their target, load action, scissors, sampled textures (and which pass rendered each) and
  pipelines. Found with it and skip-sweep (2026-12-13): the active window's see-through glass comes from
  glass_background_all and the downsample_4 pass feeding it (skipping either leaves the window opaque).
  **Captures read textures as the draw saw them** (2026-12-13): the captured draw's textures are copied (every level
  and slice) by a blit just before its render pass, and the capture writes those copies, not the textures as the whole
  command buffer left them (later passes may rewrite them: a glass capture whose inputs were read afterwards replayed
  opaque while the screen showed it see-through). `/var/local/relish-nmb-capture-late` (diagnostic): read after, as
  before. A name filter that matches nothing logs "capture: no draw matches [...]; pipelines seen: ..." (every 2 s).
  The capture limit counts the process's earlier captures too (`NAME:N` must be above the number already taken).
  **metal2vulkan stays at 720ef1c (Oct 14) with local patches** (2026-12-13): newer metal2vulkan (the stock plugin's
  87a869f and the development branch's edfe6ca) made its binding plans (`BindingPlan`, `BindState`, `WriteSource`,
  `sampler_desc`) internal: a consumer binds buffers by GPU address and textures by `gpuResourceID`. relish keeps the
  older tree, since metal2vulkan is to be replaced, with its local edits (`metal-work/m2v-local-2026-12-13.patch`) and
  one backported from upstream (`metal-work/m2v-specialized-name.patch`): a linked function links under its
  `specializedName` (`LinkedFunction::with_specialized_name`; `LinkedName`/`LinkedKey` keep the definition's own name
  apart). relish passes it as the stock bridge does: Core Image names its linked function `custom_fn`, and
  com.apple.dock.extra's Apps grid was refused "needs pipeline input: LinkedFunction { symbol: "custom_fn" }" without
  it. A third backport (`metal-work/m2v-linked-specialize.patch`): a linked function whose module declares function
  constants or has a static initializer is imported from a specialized copy of the module (values bound, initializers
  evaluated, the kept bodies run through SCCP), as the newer linker does; the old one refused it ("Linking (custom_fn);
  needs NotImplemented", iconservicesagent's Core Image effects, so System Settings drew no icons). A fourth
  (`metal-work/m2v-core-image-library.patch`; `m2v-opengl.patch` is 375's): Core Image kernel libraries (metallib file type 1, `metallib -cikernel`)
  load: their kernels are extern functions (`TYPE` 5, `FunctionStage::Extern`, function type 4 to the frontend) over one
  shared module, their `HASH` is kept raw and the content key computed (Apple's tool writes another value), and their
  functions may share one empty metadata record; refused before as `LibraryKind(1)`, so Core Image's own kernels
  (`_asgDownH`, `_asgDownV`, ...) were missing. The patches stay outside this repository (metal2vulkan's license).
  **Sampler level limits clamped (2026-12-13), the active-window glass fix**: freedreno packs a sampler's
  `min_lod`/`max_lod` (and the LOD bias) into 4.8 fixed-point fields and masks without clamping, so a limit of 16 or
  more wrapped (16, 32, 64 and half's 65504 all became 0) and every mipmapped
  sample through such a sampler read level 0. `rg_sampler_create` now clamps as Turnip does (0..4095/256, bias
  -16..4095/256). Found with the capture/replay: Core Animation's `glass_background_all` reads its backdrop blur
  (`variable_blur_downsample`'s mip chain) at explicit levels through a constexpr sampler; with level 0 only, the
  backdrop's sharp copy (the window's own earlier frame as a dark rectangle, the desktop around it) showed through
  instead of the blurred levels: see-through edges around an opaque middle. A replay with each level a solid colour
  showed stock reading levels 1-3 and relish level 0; switching the bound samplers' mip filter changed nothing on
  either driver (the blur's sampler is the shader's own).
  **Heap textures keep their contents like Apple's** (2026-12-13): an aliasable heap texture the client releases is
  parked (`nmb_heap_cache_aliasable_texture`, 64 a heap) and a new one of the same descriptor at the same place gets
  it back with its contents, as the stock bridge does; on a placement heap the same offset and descriptor is the same
  texture (a texture overlapping it with another descriptor ends that place). Core Animation re-creates its transient
  layer textures every frame and finds them filled; each one new and empty left window backgrounds (the behind-window
  material) unblurred and see-through. `/var/local/relish-nmb-no-heap-alias` (diagnostic): every heap texture new.
  **Framebuffer fetch barrier between draws**: before a draw whose fragment function reads the color attachment, when
  an earlier draw of the pass may have written it, relish-metal calls texture_barrier(FRAMEBUFFER) (CCU clean, UCHE
  invalidate, WFI: `rg_fb_fetch_barrier`). FLUSH_PER_OVERLAP alone left app window edges see-through: their edge
  pixels blended with the desktop instead of the shadow drawn under them. `/var/local/relish-nmb-no-fb-barrier`
  (diagnostic): without.
  patches/mesa/0022: coherent framebuffer fetch in GMEM uses FLUSH_PER_OVERLAP_AND_OVERWRITE (as sysmem does), not
  FLUSH_PER_OVERLAP: the gmem check still showed antialiased window-corner pixels a fetch read before an earlier
  draw's write had landed.
  **A refused GPU buffer fails instead of crashing** (patches/mesa/0023): `fd_bo_heap_alloc` did not check the 4 MB
  heap block it asks the kernel for; WindowServer died on the NULL (SIGSEGV at 0x18 in `fd_bo_mark_for_dump`, under
  `fd_submit_new_ringbuffer`) when NativeAdreno's pool policy refused it (2026-12-13). The darwin backend now logs every
  refusal to `/var/local/relish-metal.log` ("darwin: BoAlloc of N KB refused ..."); before, only stderr had it. The
  cause was the kernel treating WindowServer like an app (relish-xnu-sm8150: it is the compositor now).
  **Fewer kernel calls on the commit path** (2026-12-13, from a `sample` of WindowServer: half its main thread waited
  on the encode thread, a third of whose commit was BO allocation and freeing): small GPU-read-only BOs (a6xx
  texture/sampler descriptor sets) come from Mesa's sub-allocation heap (patches/mesa/0024) instead of being a kernel
  BoAlloc + BoMap each and a BoFree + unmap when the BO cache expires them; the darwin backend remembers the newest
  fence known to have passed and frees a BO whose fence it does not know about through the deferred list (one
  WaitFence per submit in `darwin_reap`) instead of a WaitFence call per freed BO.
  Fence waits are 100 ms kernel waits (were 1 ms): the kernel spins up to 2 ms for a fence about to land, then
  sleeps until the GPU's fence interrupt, so 1 ms slices kept the completion thread spinning while the GPU worked
  (20% of backboardd in an iOS kern.sweet_profile, 2026-12-13). `runtime_flag` reads the clock every 64th call.
  **metal2vulkan's compiled pipelines are kept** (`m2v_cache` in lib.rs, 2026-12-13): in memory for the process and on
  disk in `/var/local/relish-shader-cache/m2v` (every process, across restarts), under metal2vulkan's own pipeline key
  and artifact encoding (its decode checks versions, key, device and a checksum; any mismatch compiles again). The AIR
  to SPIR-V translation ran for every pipeline object before, even identical ones: iOS backboardd spent ~400 ms on each
  of six identical glass pipelines and ~360 ms on each uber variant with ir3's cache already warm.
  `/var/local/relish-nmb-no-m2v-cache` compiles every time (a diagnostic).
  **Linked shaders are kept too** (`rg_nir_cache_*` in relish_gallium.c, 2026-12-13): a render pipeline's vertex and
  fragment NIR as `rg_shaders_create_linked` leaves them (spirv_to_nir, relish's lowering, finalize, linking) go to
  `/var/local/relish-shader-cache/nir/<blake3>.nir` (nir_serialize), keyed by the SPIR-V, entry points, specialization
  values, binding table and `RELISH_NIR_CACHE_ID`. That work ran in every process for every pipeline: 20-700 ms per
  backboardd commit after a restart and 2-3 s for one of iconservicesagent's. `/var/local/relish-nmb-no-nir-cache`
  compiles every time (a diagnostic).
  **ir3's disk cache survives rebuilds** (patches/mesa/0027): its identity was the plugin's LC_UUID, which every change
  to the Rust frontend renewed, so every install compiled every shader from scratch again (15-18 s commits in
  iconservicesagent and SpringBoard right after an install). build-m2.sh now writes `relish_ir3_cache_id.h`, a hash of
  Mesa's commit, its local changes, our Mesa patches and the build type, and `relish_nir_cache_id.h` (that plus
  relish_gallium.c), each only when it changes. 0027 also counts ir3's variants, disk cache hits, compile time and the
  time draws waited for a shader's first variants (`ir3_relish_stats`, read through `rg_shader_stats`).
  **Frame times** (`/var/local/relish-nmb-frametimes`, read live, no debug needed): each process logs one line every
  10 s with its command buffers' pacing and cost: frame gaps (commit to commit; over 12 / 25 / 50 ms), CPU (commit to
  submit) and GPU (submit to fence) medians, 95th percentiles and maxima, and the five worst frames as gap/cpu/gpu. A
  long gap with a fast CPU and GPU is the client not asking in time, not relish.
  Since 2026-12-19 the CPU figure also says how much of it the committing thread actually ran ("of it running"; the
  rest it was blocked in the kernel or waiting for a core), and a second line ("frametimes kernel calls") gives each
  GPU kernel call's count, total and longest wall time over the same 10 s (the darwin backend's call stats, on when
  the switch exists as the process opens the GPU, or with FD_DARWIN_STATS=1).
  **macOS renders every pass straight to memory** (`force_sysmem` in nmb.rs, 2026-12-13): WindowServer's frames are ~65
  mostly full-screen passes with few draws, and GMEM tiles cost more than they save there: docked, its GPU time per
  frame fell from ~9 ms to ~4.3 ms (median, dragging a window). `/var/local/relish-nmb-gmem` tiles as freedreno
  chooses again; iOS keeps GMEM (`/var/local/relish-nmb-sysmem` for every pass).
  The same switch logs every commit whose CPU part took over 30 ms ("frametimes slow commit"): time before the replay
  (mirrors, shadow textures, the commit flush), the replay phases (render pass, binds, pipelines, draws, other, end
  encoding, compute+blit, commit), the draw steps (binder, vertex layout, vertex buffers, shaders, bindings, push
  constants, bind render, gallium draw), and the compiles inside it (shaders, render and compute pipeline variants,
  metal2vulkan binding plans: count and ms). The switch turns on the phase clock, a kernel call per step on the phone,
  so leave it off when not measuring. Each slow-commit line ends with the linked-NIR cache's hits and stores and ir3's
  variants (from disk), compile ms and draw wait ms during that commit.
  **GPU time per render pass** (`/var/local/relish-nmb-gputrace`, 2026-12-19): freedreno's own GPU tracepoints (Mesa
  u_trace, GPU timestamps) for every render pass and its binning, tile loads, draws, tile stores, clears and blits, to
  `/var/local/relish-gputrace/NAME-PID.csv` (a folder with mode 1777). Read when a process starts (respring after making or removing the file);
  the file may hold one process name (`backboardd`). `python3 tools/gputrace-summary.py FILE` sums it per kind of pass.
  Since relish22 a clock read is no kernel call on iOS (audio off), so the frame-time switch above costs little there.
  **Half precision without the rounding** (2026-12-19): metal2vulkan, without shaderFloat16 in our profile, computes
  Metal `half` in f32 and rounds every result back to the half grid (a quantize, a compare, a denormal arm and a
  select). relish_gallium.c drops that rounding (`drop_half_rounding_alu`): the f32 value is kept. iOS 27's glass and
  blur shaders are half throughout (glass_background_sdf_cr_lph: 7,234 ir3 instructions; skipping it alone halved
  Control Center's GPU time at the 95th percentile). `/var/local/relish-nmb-exact-half` keeps the rounding (a test; it
  turns the linked-NIR cache off). The first run after this change compiles every shader again (new NIR).
  **CPU per draw** (2026-12-19): each binding goes to the one stage that reads it (its plan source's stage) instead of
  both, so freedreno stops rebuilding vertex-stage texture/sampler/buffer state nobody reads
  (`/var/local/relish-nmb-bind-both-stages`: both, as before). The cache flush keeps its `mach_vm_region` walk: a
  `mincore` shortcut (292-304) crashed backboardd, as an imported range can span a no-access guard region.
  **Draw culling** (2026-12-19, after ios-redfin's HM_CULL=3 in hakios-metal, MIT): in a render pass, a draw that a
  later opaque rectangle (Core Animation's quads: iOS 16's `fixed_vert_lph_spc`, and iOS 27's generated `Vfx*` vertex
  functions assumed of the same layout, the box checks refusing any that is not; one axis-aligned rectangle, blending off,
  full write mask, no discard / sample mask / framebuffer read / memory writes) covers completely is neither replayed
  nor drawn, unless a draw in between reads an attachment there (nmb.rs `cull_pass`; pipeline facts in render.rs
  `CullInfo`, from the SPIR-V and the color attachments). Passes with depth, several viewports or MSAA are left
  alone. `/var/local/relish-nmb-no-cull`: every draw drawn (read per pass); the frametimes kernel-calls line counts
  the draws culled, and a "frametimes cull" line why quad boxes could not be worked out (the first 16 such draws are
  logged as data, "cull sample"). Viewports and scissors equal to the last ones given are no longer set again.
  **Replay step times** (2026-12-19): the frametimes switch logs "frametimes replay 10 s (ms)", every replay step's
  total over 10 s (eager encoders included) and the draw steps inside, plus the culling analysis. 307 measured
  backboardd's Control Center: render pass ~1.4 s, draws ~2.9 s (binder ~1.0, bindings ~0.55, gallium draw ~1.0),
  cull analysis ~0.5 s a 10 s; sysmem and GMEM the same. 308: culling skips passes with no opaque quad pipeline and
  borrows instead of copying, and a draw reuses the last draw's variant and binding plan when the pipeline and the
  binding shape are the same (one shape comparison instead of two shape hashes).
  **half16** (2026-12-19): metal2vulkan holds every `half` widened in an f32 and rounds each result with
  OpQuantizeToF16; relish now keeps each quantize as a 16-bit value (f2f32(f2f16(x))) and does the operations that
  round once (+ * fma min max neg abs sat select) on such values in 16 bits, so half shaders use half registers
  (more waves) instead of full ones. Exact for + - *; fma rounds once instead of twice. The log says how many
  operations went to 16 bits per shader (first few). Off by default since 311: on 310 it narrowed only 2-12
  operations a shader and its added conversions made the shaders longer (celosia 410 -> 758 instructions, still 24
  full registers; glass 40-80% longer). `/var/local/relish-nmb-half16` turns it on (NIR cache off while it exists).
  **AIR shadow mode** (2026-12-19): `src/compiler/air` is Darwin on redwood's AIR (Metal bitcode) to NIR frontend
  (MIT, from ios-redfin, ported to Mesa 26.2: `src/compiler/air/README.relish.md`), copied into the Mesa tree by
  build-m2.sh and built by patches/mesa/0030. With `/var/local/relish-nmb-air-shadow` holding process names (one a
  line, `*` for all), every render pipeline's vertex and fragment functions are ALSO translated from their AIR
  (`Function::air_bitcode`, metal-work/m2v-air-bitcode.patch) with the pipeline's function constants and compiled by
  ir3, then thrown away; metal2vulkan's shaders still draw. The work is queued to a background-priority thread
  (relish-air-shadow) and ir3 is run directly (`ir3_shader_create_variant`), so pipeline creation never waits for it
  and every function is really compiled. The frontend's allocas (scratch) go back to registers first. One log line per
  function and constant set: `air shadow vs|fs NAME: ok: N instrs (N nops), regs full N, waves N, pvtmem N, constlen
  N; ... NIR a -> b; translate, finalize, ir3 ms` or `...: refused: CATEGORY: reason` (reader, stage, interface,
  instruction, intrinsic, ir3). Compare with metal2vulkan's `shaderstats` line for the same function. First results
  (312): every backboardd and poster function taken; celosia's fragment shader 248 instructions / 6 registers / 16
  waves against metal2vulkan's 410 / 24 / 8. Diagnostics (314): `/var/local/relish-nmb-air-dump` lists Metal function names (`*` for all)
  whose NIR is written to `/var/local/relish-gputrace/air-NAME-PID-N-lowered|final.nir` (Apple-derived: never into
  a repo); shadow-mode processes send Mesa's own log (ir3's `compile failed!`, RA failures) to
  `/var/local/relish-gputrace/mesa-NAME-PID.log`; each line counts output stores before and after finalize. Fixes from 313's refusals: `[[point_coord]]` becomes the PNTC varying (as in the SPIR-V path),
  and the frontend's `nir_ffma` is `nir_ffma_weak` (Mesa 26's `ffma` is strictly fused; ir3 has none: "Unhandled ALU
  op: ffma" in every glass and downsample shader).
  **AIR draw** (2026-12-19, 315): `/var/local/relish-nmb-air-draw` (process names, `*` for all) draws render pipelines
  with the AIR frontend's shaders instead of metal2vulkan's. metal2vulkan still plans each draw's bindings; render.rs
  hands the plan's gallium slots (`rg_air_slot`: stage, kind, gallium index, Metal buffer/texture/image and sampler
  index) to `rg_air_render`, which translates both functions on the background worker with the pipeline's constants,
  rewrites their Metal indices to those slots (constexpr samplers to the plan's fixed-sampler slot), ranks the vertex
  attributes as relish's vertex elements are (sorted by location), links fragment inputs to vertex outputs by AIR
  name, marks framebuffer fetch coherent, and finalizes. Until then the draw uses metal2vulkan's shaders; then the AIR
  ones, also stored in the linked-NIR cache (air1 entries) and loaded at once from then on. Stays on metal2vulkan,
  logged once (`air draw V / F: stays on metal2vulkan: why`): a refusal, a resource without a slot in the plan, a
  neutral texture or the sRGB write table, a device address, `[[point_coord]]`, a vertex descriptor that does not match
  the attributes read, a pipeline variant, or a function listed in `/var/local/relish-nmb-air-skip`. 316: the
  branches the pipeline's constants switch off are removed first (copy-prop, constant folding, dead control flow and
  code), so the live vertex attributes are the ones metal2vulkan's plan fetches, ranked by Metal attribute index (its
  locations are compacted); narrow UBO/SSBO loads become 32-bit ones (gallium freedreno's R32 buffer descriptors; 315
  drew the blur and glass with missing textures); each `built` line lists the slot rewrites (`fs:t3+s0->c2`: Metal
  texture 3 with sampler 0 to combined slot 2; `cb`/`sb`/`img` buffers and images). 317: `[[point_coord]]` as the
  SPIR-V path has it (the TEX7 varying, written 0 by the vertex stage, sprite-replaced for points), so Core Animation's
  general fragment shader can be drawn with AIR; coord::pixel constexpr samplers divide by the texture size (relish's
  constexpr samplers are metal2vulkan's normalized ones); the frontend's notes are logged (`air draw note`); functions
  in `/var/local/relish-nmb-air-dump` get their drawn NIR written (`air-NAME-PID-N-draw.nir`). 318: metal2vulkan
  binds each buffer at its aligned descriptor base and pushes the rest of the Metal offset (PushField::SlotBindOffset,
  push block = constant buffer 0); the AIR shaders now add that residual to every access of the buffer (`cb1+push16` in
  the slot log), without which 317's blur read its parameters from the wrong place and the backdrop came out black;
  a residual spilled to the argument table stays on metal2vulkan. 319: a buffer, texture or image the AIR shader
  reaches that the plan binds nothing for (a branch metal2vulkan's specialization removed and the frontend leaves, or
  the frontend's null texture, slot 15) reads zero (`fs:cb1=0`, `fs:t15+s4=0` in the slot log) instead of refusing the
  pipeline, so Core Animation's general shader is taken; neutral textures and metal2vulkan's sRGB write table (exact
  Metal codes; the attachment converts either way) no longer refuse it either, so the poster is taken; the push fields
  metal2vulkan's shaders read and the AIR ones do not are named once per pipeline. 320: vertex attributes are matched to
  relish's vertex elements through the Metal vertex descriptor (each metal2vulkan attribute's buffer and offset name
  one Metal attribute index): metal2vulkan numbers its locations in the function's parameter order, so 319's ranking by
  attribute index fed Core Animation's colors from its positions (saturated green and red fills); a vertex function's
  buffer without a slot (the poster's, read by vertex id) keeps the pipeline on metal2vulkan. 321: 16-bit varyings
  (Core Animation's `color_lin` is an f16vec4) are passed as 32-bit ones, the vertex stage widening its stores and the
  fragment stage narrowing its loads, as metal2vulkan's shaders pass them: gallium freedreno's varying linking is fed
  only 32-bit varyings by its other frontends, and 319/320 drew every vertex-coloured fill in saturated garbage colours
  (GMEM and sysmem alike); cache entries `air7`.
  **AIR native layout** (2026-12-20, 322): AIR pipelines no longer go through metal2vulkan's binding plan at all. One
  build per pipeline (not per binding shape) gives each Metal resource a fixed gallium slot: constant buffer n at
  constant buffer 1 + n (n < 15), device buffer n at SSBO n, texture t at sampler view t, sampler s at sampler state s
  (t, s < 16), image n at image n; each buffer is bound at its offset rounded down to 64 bytes (a constant buffer's
  window capped at 64 KiB) and the remainder goes in the push block (constant buffer 0, stage * 128 + 4 * n), which the
  shaders add. `render.rs draw_native` binds straight from the encoder's tables: no binding shape, no plan lookup, no
  `instantiate_draw` (the binder was ~1.1 s of every 10 s of Control Center in 321). Bound samplers are made as Metal
  states them (`SamplerState::air_cso`, pixel coordinates by the hardware's unnormalized mode); the shaders' constexpr
  samplers become sampler states of their own (`rg_air_make_sampler`); the frontend's null texture reads zero. What the
  shaders read is kept beside the cached NIR (`NAME.air`, `rg_air_meta`); cache entries `air8n`/`air8p`. Indirect and
  patch draws, and an index range past its buffer, take the planned path; a pipeline the native layout refuses (a
  texture or sampler index past 15, a buffer past the layout, pulled or per-bind-stride vertex input) uses the plan-based
  AIR shaders, then metal2vulkan's. `/var/local/relish-nmb-air-plan`: never native (321's behaviour).
  A slot the shaders read with nothing bound gets zeros (a null texture view or image, 256 zero bytes for a buffer) and a
  one-time `air native: ... read with nothing bound` note; 322 left such a slot alone, and the wallpaper poster's
  texture 11 sampled an earlier draw's texture (a grainy wallpaper; 323). The build thread runs at utility QoS (at
  background, builds took 2-3 s each while backboardd was busy), the `applied` map hashes with a small multiply-rotate
  hasher instead of SipHash, and the frametimes `draws:` list times the native path's textures, samplers and images
  apart (`native textures`; `bindings` is then its buffers).
  `/var/local/relish-nmb-air-f32` (a test, 324): functions listed there (one a line) do their 16-bit float arithmetic
  at 32 bits (`rg_air_widen_f16`: each half ALU result and the moves, vectors and selects carrying one are rebuilt at
  32 bits, and only what still wants 16 bits gets a conversion back), as metal2vulkan's SPIR-V computed it; part of the
  AIR cache key, noted as `air draw NAME: half arithmetic at 32 bits`. The built line now says where a build's time went
  per stage: translation, the constants' pruning (rounds, instructions before and after) and the rest. The AIR cache is
  keyed by relish_gallium.c's hash too (build-m2.sh's linked-NIR id), so a build that changes that file builds every
  AIR pipeline once again.
  Constexpr samplers' compare codes are Metal's (less 1 ... always 7; 0 and 8, "never or none stated", are no
  comparison) and go to gallium as VkCompareOp order; 322-324 passed them through, so every ordinary constexpr sampler
  compared (325). 16-bit derivatives (ddx/ddy, fine and coarse) are taken at 32 bits (`rg_air_derivs_32`): ir3 emits
  dsx/dsy typed f32 whatever the value's size, which GLSL and SPIR-V never reach with a half but Metal's half code
  does, and the wallpaper poster's film grain (ddx + ddy of a noise texture) came out as per-pixel garbage (326).

- **Precompile** (2026-12-20, 327): every pipeline a relish process creates leaves a recipe in
  `/var/local/relish-shader-cache/air-recipes` (`NAME.rcp`: an AIR pipeline as `rg_air_render` was given it;
  `NAME.lrcp`: a metal2vulkan linked pipeline as `rg_shaders_create_linked` was; the bitcode and SPIR-V once each in
  `bc/`), named without the build's id so it outlives builds. `relish-air-warm` (tools/m5/relish_air_warm.c, in the
  bundle beside librelish_nmb.dylib; `nmb_air_warm`) builds every recipe into the installed build's linked-NIR cache
  and every shader's initial ir3 variants (ir3_gallium.c's create_initial_variants keys, the vertex binning one too)
  into ir3's disk cache, on several threads, and returns when done:
  `ssh guac /System/Library/Extensions/NativeAdrenoMetal.bundle/relish-air-warm [THREADS]` after the install and
  before the respring. Why: each install's new cache id made every process compile on first use (backboardd drew
  through metal2vulkan meanwhile), and iconservicesagent, which iOS quits whenever it is idle, compiled or loaded its
  shaders again every time the App Library or a folder asked for icons. The recipes hold Apple's shader code (AIR
  bitcode, metal2vulkan's SPIR-V of it): they stay on the phone and never go into a repository.
  `/var/local/relish-nmb-air-no-recipes`: none written. A drawing process builds AIR pipelines on one worker thread;
  the tool on THREADS (default 4, at most 8).
  328: AIR shaders get `nir_lower_undef_to_zero` after finalize, as the linked metal2vulkan path always has (an
  undefined value reads whatever its register held: the glass flickered in 327); the built line's slots say
  `fs:undef=0` / `vs:undef=0` where it found any. The frontend takes `air.get_read_sampler` (src/compiler/air,
  air_intrinsics.c): the iOS 27 sampler-less `read()` passes that handle and an offset (`air.read_texture_2d(tex,
  read sampler, coord, offset, lod, access)`); a read fetches and addresses nothing through it, and the offset is
  added (txf's offset source, or to an image load's coordinate). Another sampler there (Metal 4.1's
  `read(sampler, ...)`) is refused. brim_jump_lph and brim_outline_lph build on AIR with it.
- **Imported-memory flushes, 329**: a profile of backboardd in the app switcher (kern.sweet_profile, 2026-12-20) had
  CPU cache maintenance of imported memory (`rg_cpu_cache_flush_mapped`) as its largest item, 1269 of 17018 samples:
  on Core Animation's render thread at every commit (`flush_ranges_for_commit`) and on the completion thread before
  every completion handler. `imported_ranges` now also says which ranges the GPU may write (attachments, blit
  destinations, bound buffers, textures with MTLTextureUsageShaderWrite, anything a compute pass binds) and reads the
  surface seed of those over IOSurfaces (the frontend's `nmb_buffer_set_surface_seed_source` reader, kept on the
  Buffer). The completion flush covers only what the GPU may have written; the commit flush skips a read-only surface
  whose seed has not changed since relish last cleaned it (`SEED_CLEAN`; IOSurface CPU access is through
  IOSurfaceLock/Unlock, which moves the seed; a released buffer's entry is forgotten).
  `/var/local/relish-nmb-flush-read`: as before (every range at completion, no seeds), a diagnostic.
  330: the `frametimes replay` line ends with what the flushes did in those 10 s (`flush MB`: commit, split into
  GPU-written, no seed and seed moved; skipped by seed and by ATTACHMENTS_CLEAN; completion flushed and skipped) and
  the render pipelines the process made (`pipelines N made (M made before), T ms`: M counts descriptors, by their bytes,
  this process had made before). The profile after 329 still had the flush at 1018 samples and pipeline creation
  (metal2vulkan's specialize_dynamic / render_variant_key on Core Animation's thread) at ~515.
  331 (from 330's counters, flush330.txt: 5-8 GB of commit flush and ~3 GB of completion flush per 10 s in the
  switcher; 22-52 new pipelines per 10 s at ~20 ms each, none made before): (1) a GPU-written surface keeps its seed in
  `SEED_CLEAN` (a GPU write does not move it; before, it was forgotten and the next frame sampling it flushed it again
  as "first", as many bytes as were written), and its own commit flush is skipped while the seed is unchanged;
  (2) the completion flush of a render attachment over a buffer, loaded (Load) and drawn only in some rows, covers only
  those rows (`drawn_rows`: the union of each draw's viewport within its scissor, 8 rows of margin; Clear, DontCare,
  views, resolves and several viewports keep the whole range; `/var/local/relish-nmb-flush-rows-off`: whole ranges);
  (3) render pipelines get a front key (`front_key`: SHA-256 of the stage functions' content hashes, names and
  constants, formats, blending, vertex descriptor, samples, and the dylib's build), kept on disk in
  `/var/local/relish-shader-cache/m2v/front` as front key -> metal2vulkan pipeline key, so a pipeline made before in
  any process skips `render_variant_key` (`/var/local/relish-nmb-no-front-key`: off). The frametimes line adds
  `written skipped seed`, `rows not drawn` and `front keys N (found F, new M)`.
  332: 331 took the commit flush from 5-8 GB to 0.05-0.9 GB and the completion flush from ~3 GB to mostly under 0.3 GB
  per 10 s (flush331.txt), but its row limiting left out nearly the whole range of almost every attachment (1.9-3.4 GB
  "rows not drawn", 4-50 completion flushes per 10 s), more than the switcher's redraws should allow. Notes to check
  it: `drawn rows Y0..Y1 of WxH` (the first 40 passes per process not drawn in every row: draws, the viewports and
  scissors they had, each color's load action and format), `completion rows` (the first 20 shortened flushes), and
  `no-seed commit flush` (the first 30 ranges flushed for having no surface seed: the remaining 0.7-0.9 GB).
  332 also times where relish blocks, toward a locked 90 fps (the long frame gaps, 117-232 ms with almost no CPU or GPU
  in them, are waits the kernel profiler cannot see): the `frametimes replay` line ends with `waits:` (count, total
  and longest per 10 s) for the driver lock on other threads and on the completion thread, entries over 2 ms (the
  longest named), command buffer waits, event waits, the kernel submit, commit to handlers done, and the completion
  handlers; and a `frame gap N ms:` note (first 30 per process) lists the waits over 5 ms that ended inside each gap
  over 50 ms, or says none did (the app or Core Animation waited outside relish).
  333 (from waits332.txt and rows332.txt): (1) 331's row limiting took Texture::rows_in_backing's offsets for addresses
  and subtracted the range's address, so every loaded attachment over a buffer got an empty span and no completion
  flush ("flushed only bytes 0..0" for backboardd's two 828x1792 surfaces); the span is now the offsets, and the
  drawn-rows notes show the rows themselves were right (e.g. rows 258..1051 of 1792 for the switcher card).
  (2) A new render pipeline's metal2vulkan work (key, cache lookup, compile on a miss) runs before the driver lock is
  taken (`prewarm_render_pipeline`: the descriptor is read under the lock, metal2vulkan's shared immutable objects are
  used without it), then the pipeline is made under the lock from metal2vulkan's cache. In backboardd, pipeline
  creation under the lock (40-76 ms each) was the longest wait inside the long frame gaps, with Core Animation's
  encoder calls waiting behind it (lock waits 2.2 s per 10 s). `/var/local/relish-nmb-pipeline-under-lock`: as before.
  334 (waits333.txt): pipeline creation left the long gaps, but `nmb_encoder_end` (the early replay of an encoder, under
  the driver lock) still held it for up to 86 ms, with Core Animation's other calls waiting behind (lock waits 1.8 s per
  10 s in the switcher), and some command buffers took 90-280 ms from submit to done. The row limiting found every
  command buffer drawing full height into backboardd's surfaces somewhere ("rows not drawn 0"), so it saves nothing
  there. Notes to find the cause: `slow entry NAME N ms: kernel fence waits M ms` (entries over 20 ms, first 60 a
  process; `darwin_thread_wait_ns`, a per-thread total in the darwin backend); `slow: darwin fence` waits now from 20 ms
  (first 60 a process, the completion thread's still from 100 ms) with the thread's name and its return addresses
  (`+OFFSET` in librelish_nmb.dylib, symbolized against out/ios27/librelish_nmb.dylib); `slow GPU job N ms` (command
  buffers over 40 ms from submit to done, first 40 a process: each encoder's target, load action, draws and pipelines).
  From those notes (slow334.txt, celosia334.txt): the system-wide freezes were MercuryPosterExtension's wallpaper
  (celosia, one 828x1792 pass of 6 draws) taking 183-312 ms of GPU in sysmem while every other process's frame queued
  behind it on the one ring; `/var/local/relish-nmb-gmem-for` (GMEM per process, 2026-12-19) was no longer on the phone.
  With it back the wallpaper's slow jobs stopped and backboardd's worst GPU job went from 196-268 ms to 20-51 ms
  (gmem334.txt). `tools/m5/install-plugin-ios.sh` now puts MercuryPosterExtension in that file at every install.
  335: (1) a texture pool (`TexturePool` in lib.rs): a texture made by Device::new_texture (its own memory, not a view
  or over a buffer) that nothing holds any more is kept, at most 48 or 96 MB, 3 s, and the next texture of the same
  description takes it instead of a new kernel allocation (backboardd: 729 BoAlloc per 10 s in the switcher, up to
  38 ms; new_texture 218 and freedreno's sampler-view teardown ~320 of its profile samples, prof334-switcher.txt). A new
  texture's contents are undefined in Metal. `/var/local/relish-nmb-no-texture-pool`: as before. The frametimes replay
  line adds `texture pool: reused N, new M, put back K`. (2) `slow entry` notes for nmb_encoder_end and
  nmb_command_buffer_commit add the thread's CPU time in them (`on the CPU N ms`): whether a 20-139 ms encoder end
  with no fence waits ran or was off the CPU.
  336 (pool335.txt: the texture pool reused 1-40%, Core Animation's textures change size every frame of an animation;
  kernel BoAlloc still 400-800 per 10 s although freedreno's BO cache rounds sizes into buckets; 1.2-2.7 s of lock
  waits per 10 s, the long ones heap queries behind an encoder end; 15-48 gaps over 50 ms with nothing in relish):
  (1) patch 0031 counts what freedreno's BO cache does (`fd_bo_cache_stats_take`: hits; misses with the bucket's oldest
  BO busy, with no flags match, with no bucket; frees kept and refused; expired) and the last fence it saw not passed
  against the pipe's completed fence (`pipe->control->fence`): if that one never moves, every cached BO looks busy and
  the cache can never hand one back (patch 0032 declares the counters in freedreno_priv.h). On the frametimes replay
  line as `bo cache: ...`. (2) `nmb_heap_size`,
  `nmb_heap_allocated_size`, `nmb_heap_set_purgeable_state` (now an atomic) and the heap texture size queries run
  without the driver lock (`entry_unlocked`; `/var/local/relish-nmb-heap-queries-locked`: as before). (3) A `frame
  gap` note adds how many kernel submits other processes made during the gap (`darwin_others_between`: the kernel's
  fences are one sequence for every process, so the ones between two of this process's own are other processes'):
  many means another process's frames, none means the whole system was idle.
  337 (bocache336.txt, compiles336.txt): the BO cache works (6-15 k hits per 10 s, almost no busy misses; the pipe's
  completed fence keeps up), its misses were BOs of the right size with the other buffer/image hint: patch 0033 matches
  regardless of the hints (`_FD_BO_HINTS`), which change nothing a BO can do here. The 170-976 ms nmb_encoder_end of 336
  were ir3 compiling every shader at its first draw, under the driver lock: patches 0031/0032 (counters only) had
  changed both shader cache ids, so every cached shader was stale, and the AIR builds of Core Animation's uber shader
  took 4.6 and 10.2 s again. 0031-0033 now carry `X-Relish-Cache-Id: same` (the cache ids are back to 330's), and
  `tools/m5/install-plugin-ios.sh` runs relish-air-warm after every install (`RELISH_NO_WARM=1`: not). The idle
  periodic gaps (84-94 ms with ~2 submits anywhere) are not stutters.
  338 (pull337.txt: no shader compiled at a draw any more, nmb_encoder_end's longest down from 976 to 75-85 ms and the
  lock's longest mostly 2-14 ms; the BO cache still missed 167-913 a 10 s on flags): patch 0034 also ignores
  FD_BO_NOMAP when matching (it only stops freedreno mapping a BO; every darwin BO can be mapped), giving the reused BO
  the asker's hints and NOMAP, and keeps the flags of the last flags miss (`last flags miss`, cached << 32 | asked) on
  the frametimes replay line, should other flags (GPU read-only, cached-coherent) be the rest.
  339 (prof338-switcher.txt, the first clean profile since the shader caches were fixed; pull338.txt: the last flags
  miss was a GPU-read-only cached BO against a writable ask): (1) the per-entry thread CPU time of 335 is off unless
  `/var/local/relish-nmb-entry-cpu` exists when the process starts: it was a kernel call twice per encoder end and
  commit, under the driver lock (~3% of samples); the unlocked heap queries' switch is read once too. (2) Patch 0035:
  freedreno's a6xx texture-state cache is emptied past 512 states (every sampler-view invalidate, i.e. every texture
  view made or destroyed, walks it whole comparing 16 seqnos per state: ~2% of samples with Core Animation's texture
  churn); and the BO cache serves a GPU-read-only ask with a writable BO (it stays writable; the reverse cannot be).
  340: the replay thread. For the processes named in `/var/local/relish-nmb-replay-thread-for` (one a line, read when
  the process starts), an ended encoder is replayed onto gallium, and a committed command buffer launched, on a thread
  of relish's own (`relish-nmb-replay`, user-interactive), in the order the client ended and committed them
  (`ReplayJob`: Encoder, Commit, Forget for one released uncommitted), instead of on the client's thread: backboardd
  spent ~4 ms of each 11.1 ms frame on Core Animation's thread in eager replay (pull339.txt). Every job runs under the
  driver lock; waitUntilCompleted waits for the completion as before, which comes only after the replay thread
  submitted; a command buffer waiting on events goes to an event-wait thread from there, as commit did. Encoders with
  mirrored no-copy buffers or shadow textures still stop early replay (they replay at commit, now on the replay
  thread). Off with debug on, and for every process not in the file. Result (pull340.txt, backboardd on it): no failures, but
  the driver lock's waits went from 0.8-1.1 s to 3.2-4.2 s per 10 s (14-18 k waits) and the median frame gap from
  11.8-12.2 to 12.1-16.4 ms. Correction (341): Core Animation does not call relish while recording -- in the render
  server the frontend already runs the runtime half of every encoder call (and eager replay, and commit) on its own
  encode thread (native-metal-encode); the replay thread was a third thread taking the lock against it. Left off (not
  in the file).
  341: Core Animation's waitUntilScheduled no longer takes the driver lock (nmb_command_buffer_wait_scheduled and
  nmb_command_buffer_wait look the command buffer up without it; it waited up to 29 ms behind the encode thread's
  replays, 130-180 slow ones per 10 s, pull340.txt; `/var/local/relish-nmb-heap-queries-locked` puts it back with the
  heap queries). Eager replay walks an encoder's imported ranges once instead of three times (mirror check, flush, and
  again at commit for the completion ranges: the early encoders' answers are kept and merged, `merge_imported`;
  `/var/local/relish-nmb-eager-imp-off` walks them again at commit), and drawn_rows makes its note strings only while
  it still notes. Texture pool 160 textures / 192 MB (was 48 / 96 MB: 1,939 put back and 133 reused per 10 s).
  Measurements on the frametimes replay line: the lock's waits by thread (encode thread, completion, other threads),
  the lock's holders (`lock held`: the 8 entries holding it longest in total), pipeline creation's phases (outside the
  lock, lock wait, under it, longest: 67 new pipelines cost 1.17 s in one 10 s window of 340), texture pool misses
  whose description was evicted for room before; and from the frontend, a `FRONTEND[...]: waitUntilScheduled` line
  each 10 s: Core Animation's wait for the encode thread (drain, scheduling group) and the encode thread's busy time
  and queue wait. Result (pull341.txt): Core Animation lost ~2 ms a frame waiting for the encode thread at waitUntilScheduled
  (drain 0.8-1.2 s per 10 s) and as much again waiting for the lock (lock (other threads) 0.7-1.2 s, 7,000 waits),
  behind the encode thread's encoder ends (2.0-2.6 s of lock per 10 s, ~24 encoders a frame), nearly all of it in
  texture creation from its heaps (10,000 nmb_heap_new_texture and as many nmb_heap_cache_aliasable_texture per 10 s);
  pipeline creation after an install 2.3 s in the first 10 s (front keys all new), 0.1 s once they are found.
  342: an encoder's replay lends the lock out between its commands when a *polite* entry waits for it
  (`replay_yield`; polite: nmb_texture_new, nmb_heap_new_texture, nmb_heap_cache_aliasable_texture -- relish's objects
  and the gallium screen only, never the context): any other entry that gets the lock meanwhile gives it back until
  the replay has it again. `/var/local/relish-nmb-no-replay-yield`: no yield. The lock is tried in a short spin
  (~10-20 us, no clock reads) before a thread sleeps on it (`/var/local/relish-nmb-lock-spin-off`: none). The
  metal2vulkan front keys no longer depend on the dylib's size and time (every install made them all new): their
  build id is metal2vulkan's source digest, a digest of render.rs (relish's descriptor conversion) and FRONT_VERSION.
  The lock-held figures time every 8th entry (a clock read is a kernel trap on the phone). The frametimes line adds
  the spin's catches and the replay's yields. Result (pull342.txt): Core Animation's lock waits fell from 0.7-1.2 to 0.27-0.48 s per 10 s, but the
  encode thread took the difference (encoder ends 3.1-3.8 s of lock per 10 s, busy 3.5-4.5 s) and Core Animation's
  wait for it at waitUntilScheduled rose to 1.7-2.3 s: the encode thread is now the frame's longest wait.
  343: the encode thread's own overhead. The per-command phase clock (a clock read per replayed command and ~10 per
  draw, each a kernel trap here) runs only under `/var/local/relish-nmb-frametimes-phases`, no longer with every
  frametimes run (the frame and wait lines stay; the slow-commit phase lines need the new switch); the encoder setters
  (`*_set_*`: 78,000 nmb_encoder_set_buffer per 10 s) are no longer timed as entries (their lock waits still are).
  The front-key build id hashes only render.rs's `// relish-front-key {` ... `}` regions (front_key, m2v_desc), so
  other edits there keep the keys. Result (pull343.txt, prof343-switcher.txt): frame gaps as 342; the profile (16,638 samples, 15 s of the switcher):
  the replay's yield and the impolite holders kept off by it spun on sched_yield (replay_yield 445 samples on the
  encode thread, unyielded 485, a third of those on Core Animation's thread in nmb_texture_release /
  nmb_buffer_new_no_copy_releasing / nmb_texture_replace); texture creation reached the kernel's BoAlloc through BO
  cache misses (darwin_bo_new ~270); cache flushes ~660 (mostly the completion thread); pass begins flush freedreno's
  previous batch (fd_set_framebuffer_state -> fd_batch_flush ~210).
  344: the yield sleeps instead of spinning: the replay waits on a condition of the lock (`YIELD_CV`; the lock is
  given up meanwhile) until the polite waiters have had it (each notifies when its entry ends, at most 2 ms), and an
  impolite holder that gets the lock meanwhile sleeps on it until the replay has it back. Every darwin BO is mapped
  GPU-writable (FD_BO_GPUREADONLY made freedreno's texture-state and command BOs read-only for the GPU) and the BO cache
  ignores that flag (patch 0036, `X-Relish-Cache-Id: same`): the read-only BOs were the cache's remaining misses
  (330-960 kernel BoAllocs per 10 s). Result (pull344.txt, prof344-switcher.txt): the spinning is gone (replay_yield 97 samples); medians 10.5-15.0 ms
  (one 10 s window at 10.5 ms, 87 frames a second); the flag misses are gone (the BO cache's misses now find their
  bucket empty), but BoAlloc still 234-970 per 10 s, with 300-700 BOs expired from the cache; 4,900-6,850 kernel
  submits per 10 s, ~8 a frame, inside the replay (fd_set_framebuffer_state -> fd_batch_flush ->
  flush_deferred_submits: batches touching a shared BO, an IOSurface, were never deferred).
  345 (patch 0037, `X-Relish-Cache-Id: same`): on darwin a batch touching a shared BO is deferred like the rest, to
  relish's submit thread right after the commit (`/var/local/relish-nmb-flush-shared`: at once, as before); the BO
  cache keeps an idle BO 4-5 s instead of 1-2 s. Entries are timed 1 in 4 (the slow-entry figures are of that sample). Result: flicker across everything. The scheduled state comes from commit, before the submit thread got the
  deferred work to the kernel, so an app's waitUntilScheduled promised the render server surface contents that could
  reach the GPU after the render server's own job sampling them.
  346: with the shared batches deferred, launch takes the command buffer's work to the kernel itself (the submit
  thread's 1 ns fence wait, `presubmitted`), before commit returns and the scheduled handlers run: one merged submit
  per command buffer on the encode thread instead of one per pass into a surface. Result (prof346-switcher.txt): the encode thread's encoder ends fell from 1,507 to 1,112 samples (pass begins
  no longer flush and submit: render_command_encoder 99 from ~390, flush_deferred_submits 66 from 257); left there:
  draws (~690), the commit flush of no-copy buffers (~150 plus its region walks), the yield's and entries' clock reads
  (Timespec::now 181); Core Animation's heap texture creation still reached the kernel's BoAlloc (~200).
  347: the yield waits on its condition without a timeout (no clock reads; every counted polite waiter notifies once
  it has had the lock, at most 8 waits a yield; the yields' off-lock time is no longer measured), and the BO cache
  serves an ask from the next bucket up when its own is empty (patch 0038, `X-Relish-Cache-Id: same`). Result (pull347.txt, prof347-switcher.txt): kernel submits fell to 480-1,190 per 10 s, but the GPU now waited for
  the whole frame: GPU time per command buffer 2.7-6.0 ms median (0.5-2.4 in 344), WaitFence 1.2-1.9 ms average,
  commit to handlers done 3.1-4.5 s per 10 s, and the merged submit at commit waited up to 17 ms on the encode thread
  for a free kernel job slot; frame gap medians 11.8-14.5 ms.
  348: freedreno's threaded submit on darwin (`util_queue` "relish-sq", as virtio's backend; its thread at the
  user-interactive QoS): a flushed batch goes to the kernel from that thread, so the flushing thread never waits on a
  kernel submit or a job slot; fence waits wait for the queue to catch up first (fd_pipe_flush). Passes into surfaces
  are flushed at once again (patch 0039: deferred only under `/var/local/relish-nmb-defer-shared`), so the GPU starts
  on them during the replay; launch still waits for the queue to have the command buffer's work in the kernel before
  commit returns. `/var/local/relish-nmb-sync-submit`: submits on the flushing thread, as before. Result (pull348.txt): submits back at 4,500-6,100 per 10 s (now from relish-sq), GPU 1.6-3.6 ms a command buffer,
  frame gap medians 11.3-14.5 ms in use: no better than 344. Core Animation still waited 1.2-1.8 s per 10 s for the
  encode thread at waitUntilScheduled (the drain).
  349 (UniXNU frontend): in the render server waitUntilScheduled returns at once (`rsEarlyScheduled`): the encode
  thread keeps the commit order and relish's launch puts each command buffer's work in the kernel before its scheduled
  handlers run, so Core Animation records its next frame while the encode thread replays the last. The GPU scanout's
  copy of an offered frame (NBWaitInFlight) drains the encode thread first. The FRONTEND line counts the waits that
  returned at once and the scanout's drains. `/var/local/g10-rs-wait-scheduled`: waits as before (read once). Result: flicker across everything; "scanout waits 0" (pull349-scanout.txt): this display path takes the surface at
  the swap without the GPU scanout copy, so the frame has to be in the kernel by waitUntilScheduled. Next build: the
  early return only under `/var/local/g10-rs-early-scheduled`.
  350: recording and replay on two threads. relish's shared objects are counted atomically (`Arc`, imported under the
  old `Rc` name in lib.rs and render.rs; their other state is still only touched under the driver lock). For the
  processes in `/var/local/relish-nmb-replay-thread-for` (the install script lists backboardd) the encoder entries --
  encoder creation, every recorded command, the encoder's end (with its imported-ranges walk) and the commit -- run
  without the driver lock on the encode thread (`entry_split`: they touch only the encoder and its command buffer, and
  clone what the commands name, which the frontend keeps alive until completion), and the 340 replay thread
  (`relish-nmb-replay`) replays each ended encoder and launches each commit under the lock, holding it as an entry
  does so the replay still lends it to Core Animation's texture creation. Core Animation's waitUntilScheduled waits for
  the replay thread's launch through the frontend's scheduling group, as before. `/var/local/relish-nmb-replay-thread-off`:
  everything on the encode thread under the lock, as before; `/var/local/relish-nmb-recording-locked`: the replay thread
  with the recording under the lock (the 340 arrangement, a test). The lock's waits by the replay thread count under
  "lock (encode/replay thread)"; its holds as "replay thread: encoder" and "replay thread: commit". Also in this build:
  the frontend's early waitUntilScheduled return is opt-in only (349). Result (pull350.txt): the encode thread's busy time fell from 2.4-3.9 s to 0.8-1.2 s per 10 s and its drain to
  0.5-0.9 s, but Core Animation now also waited 0.5-0.9 s for the replay thread's launch (the scheduling group), the
  replay thread waited 0.5-0.9 s for the lock (taken again for every encoder, behind Core Animation's texture
  creation), and the encode thread's commit waited up to 22 ms for the lock in nmb_command_buffer_on_scheduled; medians
  11.7-15.6 ms, felt worse.
  351: nmb_command_buffer_on_completed / on_scheduled / new are recording entries too (entry_split: the command buffer
  is the encode thread's own); the replay thread does the jobs waiting when it takes the lock under that one holding
  (at most 32; a commit ends it, so its scheduled handlers do not wait for the next frame's encoders), still lending
  the lock between an encoder's commands; its holds count as "replay thread". Result (pull351.txt): the encode thread's drain fell to ~0.03 s per 10 s and its busy time to 0.3-0.4 s; the replay
  thread waits only 8-17 ms per 10 s for the lock but holds it 2.9-3.2 s; Core Animation now waits for the replay
  thread's launch (scheduling group 1.2-1.5 s); medians 11.9-13.5 ms, felt the same as 348. The replay itself (~5 ms a
  frame on one thread) is the limit.
  352: the commit flush is a clean (dc cvac) instead of a clean and invalidate, over each range's readable spans
  remembered while its buffer lives (`clean_ranges`, `SPANS`, forgotten when the buffer is dropped) instead of a
  mach_vm_region walk of every range at every commit (4,000-15,000 ranges per 10 s on the replay thread). What the GPU
  writes is still cleaned and invalidated at completion, which still walks every time. `/var/local/relish-nmb-commit-civac`:
  as before. Result (pull352.txt, prof352-switcher.txt): Core Animation's wait for the replay thread 1.1-1.3 s per 10 s in use
  (1.2-1.5 in 351); medians 11.7-14.4 ms. In the replay thread's ~1,700 samples: draws ~900, the commit clean ~150,
  and every pass into a surface queuing its own submit, each waking the submit thread (util_queue_add_job ->
  cnd_signal ~270, flush_deferred_submits ~265).
  353: batches touching shared BOs are deferred again (patch 0040: unless `/var/local/relish-nmb-flush-shared`), and the
  replay pushes the deferred submits to the submit queue after every 4th encoder of a command buffer
  (`darwin_flush_pending` -> `fd_submit_sp_flush_deferred`, which does not wait for them; `/var/local/relish-nmb-flush-every`
  holds another number) and at the commit (launch, before the scheduled handlers): a few merged submits a frame
  instead of one per pass into a surface, the GPU still starting during the replay.
  Results (pull353): scheduling group 1.2-1.5 s per 10 s, medians 10.3-11.8 ms; 10-15k encoders replayed per 10 s at
  0.2-0.35 ms each, so a pass's fixed cost is most of the replay. 354: fewer per-draw and per-encoder costs on the
  replay thread: the AIR native draw keeps its vertex stride and vertex buffer lists between draws (no allocation a
  draw), the encoder replay reads the clock only with frametimes on, the flush counters are atomics instead of a
  mutex per range, and the runtime switches are found by address before by name.
  Results (pull354/prof354): the replay thread still holds the lock 3.0-3.9 s per 10 s, and ~240 of its ~1,600
  samples were spent lending the lock to Core Animation's heap-texture creations (8,000-9,000 yields per 10 s) and
  waiting them out: each new texture without a pooled one made its gallium resource under the lock, a kernel BoAlloc
  (~300 us) when the BO cache had no idle BO of its size (400-700 per 10 s). 355: `nmb_heap_new_texture` makes the
  gallium resource without the driver lock (`create_raw_texture`: only screen calls, which gallium makes thread-safe)
  between two locked steps (the parked/placed/pool lookups, then the texture and the heap's records), so a replay no
  longer waits for a kernel allocation. `/var/local/relish-nmb-heap-locked-create`: all of it under the lock, as before.
  Results (pull355): the heap-texture entries' lock time fell from 250-470 to 15-42 ms per 10 s and the replay's
  yields from 8,700 to 5,000; the replay thread holds the lock 2.7-3.0 s per 10 s. prof355 with the frontend's
  symbols (its dSYM) showed Core Animation's render thread in `__ulock_wake` 560-620 of 17,500 samples, from
  `encodeFlush` waking the frontend's encode thread for each of ~23 batches a frame, and the encode thread in
  `__ulock_wait` ~570. 356 (frontend, UniXNU NativeBridgeMetalFrontend.mm): the encode thread polls 1500 us (was 60)
  before it sleeps, so it stays awake through a frame's batches; `/var/local/relish-nmb-encode-spin-us` still sets
  the budget (0-2000, read when the process starts).
  Results (pull356/prof356): no flicker; `__ulock_wake` on Core Animation's thread from 560-620 samples to ~30, the
  scheduling-group wait 0.57-1.2 s per 10 s (0.98-1.5 in 355). The encode thread now polls instead of sleeping
  (~2,800 samples of its own core). Core Animation's thread still makes kernel BoAllocs for new heap textures
  (`NBHeap textureWithDescriptor:offset:` ~430 samples, 600-850 BoAllocs per 10 s at 175-350 us in busy windows,
  200-300 cached BOs expiring per 10 s). 357 (patch 0041): the BO cache keeps a freed BO 12 s (was 4) and also
  serves an ask from the bucket two up (at most 1.5x the size asked, buckets of 16 KB and up).
  Results (pull357): cached BOs no longer expire in busy windows (0-142 per 10 s, was ~300); kernel BoAllocs about
  the same (190-800): most misses are sizes Core Animation has not freed lately.
  **358 (game features + UI)** (2026-12-20), from the games' refusals (minecraftpe, Cut the Rope):
  - cube and cube-array textures (MTLTextureType 5 / 6): `TextureType::Cube` / `CubeArray`, gallium
    `PIPE_TEXTURE_CUBE[_ARRAY]` (6 layers a cube, Metal's slice the layer), views sampled as their own type where a cube
    is involved (`rg_pipe_target`); the AIR path already samples cubes.
  - pipeline reflection: `nmb_render_pipeline_reflection` / `nmb_compute_pipeline_reflection` answer metal2vulkan's
    reflection (`RenderPipelineDescriptor::reflection`) as the frontend's JSON (arguments with buffer struct layouts,
    textures, threadgroup memory).
  - visibility result buffers (occlusion queries): accepted and answered "visible" (Boolean 1, Counting the pass's
    area), written when the mode is set, so culling by them draws everything.
  - RG11B10Float as a color attachment (blendable on the a6xx), stencil-only views (X32_Stencil8 / X24_Stencil8 of
    a depth/stencil texture), and render passes into textures made without renderTarget usage (drawn, noted once).
  - UI: the replay thread polls for its next job (~4096 polls, `/var/local/relish-nmb-replay-spin`) before parking,
    so an encoder end no longer wakes it with a kernel call (SyncWaker::notify ~220 samples on the encode thread,
    prof357); the frontend's encode thread reads the clock every 512 polls (was 32).
  Results (pull358): backboardd's medians 11.1-11.7 ms in every busy window, Core Animation's scheduling-group wait
  0.25-0.8 s per 10 s (0.6-1.6 before). Cut the Rope draws. minecraftpe stayed black (a frame on rotation only): its
  main pipelines were refused for vertex attributes the shader fetches itself, and it asked for them again ~400 times
  a second. 359: those pipelines are made (render.rs build_render no longer refuses `vertex_input.pulled`: the plan
  already binds the vertex buffers as vertex-stage storage buffers and the binder writes their strides); noted once.
  Results (pull359): minecraftpe's pipelines are made and it compiles its world shaders, but it commits nothing after
  its first frames (one frame per screen rotation). 360: (frontend) `presentDrawable:atTime:` and
  `presentDrawable:afterMinimumDuration:` present plainly (Core Animation times those from presentation feedback this
  scanout does not give; `/var/local/relish-keep-present-timing` keeps them timed); (relish) a stall watchdog in apps:
  after 30 commits, 2.5 s without one notes every thread's stack ("stall thread ..." lines; each thread suspended only
  while its registers and frame chain are read; `/var/local/relish-nmb-no-stall-watch` off).
  Results (pull360): minecraftpe still commits only a few command buffers, fewer than the watchdog's 30, so it never
  watched; the phone has /var/local/NativeAdrenoMetal.rotation, sweet-rotate-ccw and sweet-rotate-flip (the
  frontend's rotated-drawable shadows are on). 361: the watchdog starts after an app's 2nd commit. Also 361 (frontend):
  the rotated drawable's shadow is turned into its surface when a blit (copyFromTexture / copyFromBuffer into it) or a
  compute shader (a ShaderWrite texture of a compute encoder) writes it, not only when it is a render pass attachment:
  Minecraft copies its finished frame into the drawable, so the turn never ran and the surface kept its first frame
  until a rotation made new drawables (the 2026-11-19 landscape notes, test 7, found the same).
- 362 (frontend): a presented drawable that is a rotated shadow is always turned into its surface in the command buffer
  that presents it (presentDrawable, atTime and afterMinimumDuration), however the app wrote it; Minecraft stayed black
  from launch with 361. Rotated-drawable lines (presents, turns, skipped turns, refused shadows) also go to
  /var/local/relish-metal.log as "FRONTEND[pid name]: rotation ...".
- 363 (frontend): 362's log showed Minecraft's presented drawables are rotated shadows but no turn was ever encoded:
  its command buffers were already committed (a present after commit) or refused when the turn was due. The turn now
  runs in a command buffer of its own on the same queue in those cases, and the drawable is presented when that turn
  completes; a refused command buffer's noted shadows are turned the same way at -commit. A missing turn pipeline,
  an unavailable encoder and a refused turn pass now also log. Switch: /var/local/relish-no-own-turn (turn only at
  -commit, as before).
- 364: depth bias (setDepthBias:slopeScale:clamp:) is drawn, as gallium's polygon offset (constant, slope and clamp,
  rasterizer states with a bias made as asked, the last 32 kept per device; a pass starts with none). It was refused
  unless zero, which refused whole command buffers: 363's log showed Minecraft's first frames refused for it. Builds turn scratch into SSA values before the constants' pruning, which otherwise stopped at half of Core
  Animation's uber shader. Next step: use
  the AIR shader for the pipelines it takes, with Metal's slots mapped straight to gallium's.
- 365: fewer kernel calls and waits on Core Animation's render thread, from the kernel's slow-frame recorder
  (ProjectRelish `scripts/ios/hitch.sh`, run 1224-071450: 13% of that thread's samples in late frames were the condition
  broadcast after a texture creation). A replay that lends the lock out watches for the waiters for up to ~60 us before
  it sleeps, and a texture creation wakes it only if it does (`/var/local/relish-nmb-yield-sleep`: asleep at once, as
  before). Frontend: a command buffer the render server ends in the middle of a frame, drawn only into its own textures,
  is not waited for in commitAndWaitUntilSubmitted (the frame's last one writes the surface and still waits, for all
  before it; `/var/local/relish-mid-frame-wait`: every time, as before; counted on the FRONTEND line); the
  supportsFamily: caller cache has 1024 slots instead of 32 (its misses ran dladdr on that thread).
- 366 (patch 0042): the CS instruction-length workaround (freedreno and Turnip only use it for kernels longer than the
  instruction cache, 64 units, marked TODO for this GPU) goes with every dispatch, with Turnip's second event after it. A
  guess at the GPU hangs of Metal Performance Shaders' D8F18V/D8F18H (the lock screen's Now Playing background): it did not
  stop them. Those kernels have no loop and no barrier. `tools/m5/relish_chain.m` replays captured draws and dispatches in one command
  buffer and says whether the GPU was reset (ProjectRelish `scripts/ios/player-replay.sh`).
- 367: a barrier before every compute dispatch (`rg_dispatch_barrier`). Dispatches share one freedreno batch, which waits
  for nothing between them unless gallium's memory_barrier asks, and relish never asked: a kernel could sample a texture
  the one before was still writing. With UBWC that hung the GPU (366's hangs were this: `relish_chain.m` hung in 2 frames
  whenever the blur's steps read each other's output, never with `noubwc` or `notile`).
- 368 (patch 0043, measured slower, off again in 369): iOS's frame could never use tile memory. Patch 0020 keeps a texture over a buffer in sysmem when
  it lacks the rows a tile resolve writes past its height, but it compared total sizes, so the padding at the end of each row
  counted as missing rows: the 828x1792 frame (3312 bytes of pixels in 3328-byte rows) was always in sysmem, 77-84% of
  backboardd's GPU time in the traces of 2026-12-19 (passes of 34-70 draws at 6-26 ms). 0043 looks at the height and at the
  padding's width; the frame's passes of more than 5 draws go to GMEM, smaller ones stay in sysmem. A test switch,
  `/var/local/relish-nmb-gmem-ab` (read when a process starts), goes through three rules every 250 ms (always sysmem, over 5
  draws, wherever freedreno would); with the GPU trace on, `python3 tools/gputrace-rules.py FILE` compares them.
  ProjectRelish's `scripts/ios/control-center.sh` records and compares in one go.
  Result (Control Center, 12,100 passes of the frame, ProjectRelish research/control/1224-1149): against always sysmem,
  "over 5 draws" took 30% more GPU time and "wherever freedreno would" 56% more: the frame's many short passes pay for tile
  loads and stores (about 30% of a tiled pass) and gain little. The guess behind 368 was wrong.
- 369 (patch 0044): the frame always goes to sysmem again, as up to 367; the test switch stays. In the same recording, with
  that rule: 7.5 ms of GPU a frame (median), 12.6 (p90), 15.2 (p95) against the 11.1 ms of 90 Hz. Before the December GPU
  work it was ~10 and 18.
- 442 (works on macOS, 2026-12-30: the sidebar's glass in 41 of 41 redraws, 9 of 51 before; iOS: built, not installed; patches/mesa/0056): **a prefetched texture gets its own sampler.** ir3's emit_tex gave the sampler prefetch (SP_PS_INITIAL_TEX_LOAD_CMD) the texture's index as the sampler's. `glass_background_cr_lph` (texture 4, sampler 1) read sampler 4 of two: the memory behind the sampler list, usually another draw's texture descriptors, whose width with bit 5 set means unnormalized coordinates. 352 of 880 recorded glass draws came out empty on the phone, 0 now. 139 of 255 recorded pixel shaders with a prefetch were affected. The line is upstream Mesa's as well, not reported yet.
  Tools: `tools/m5/relish_loop.m` (captured draws again and again among others, each compared with itself alone: LOOP_BETWEEN with `relish_loop.metal`, LOOP_CHURN found this), `relish-offline`'s OFFLINE_DISASM works again and lists the prefetches. Ruled out on the way: buffer contents, their addresses, stale caches, the preamble, unset constants.
- 441 (works, 2026-12-29: the owner's games all seem to work, Balatro not tried; heat seems ok; NativeBridgeMetalFrontend.mm presentWith, own:, buffer:/texture:/sampler:): **the early hand-over is the default for apps** (440's test: Minecraft 48-55 -> 66-73 frames a second, no gap over 32 ms, the wait for a drawable 33 -> 19% of the drawing thread; `/var/local/relish-late-present` for the old way). Binding a buffer, texture or sampler no longer retains and releases what the caller holds.
- 440 (works, 2026-12-29; NativeBridgeMetalFrontend.mm scheduled, submit): **a command buffer that completes at once no longer goes while its scheduled handlers run.** The runtime hands the work to the completion thread first and calls the scheduled handlers after; the frontend's callback held no reference. Any app could crash by it now and then; with `relish-early-present`, which presents in such a handler, Minecraft did at once. That switch can be tried again.
- 439 (works, 2026-12-29: Minecraft 33-45 -> 44-57 frames a second, the driver 49 -> 26% of its drawing thread, minecraftpe-1229-0946; early-present crashes, stays off; NativeBridgeMetalFrontend.mm backdropResourceAccess, presentWith, patches/frontend/adrenometal-local-2026-12-29b.diff): **a buffer's contents without the log's inputs.** Minecraft asks for `contents` before every object it draws; each call read the clock twice and fetched the label, length and storage mode for a log that is off: 36% of its drawing thread. Nothing of it is worked out now unless the log is on. Also, off: `/var/local/relish-early-present` hands an app's frame to Core Animation when its work is in the GPU's queue, as Metal does, not when it is done.
- 438 (works, no clear gain, 2026-12-29: the replay thread 6.4 -> 2.9 s, 33-45 frames a second in the same world, minecraftpe-1229-0940; nmb.rs replayer): **the replay thread polls ~100 us for its next job in apps**, not 1-2 ms. After each encoder it spun that long on a big core: most of its 6.4 s in 22 s of Minecraft. The render server keeps the long poll. `/var/local/relish-nmb-replay-spin` still sets it.
- 437 (works, 2026-12-29: Minecraft 24 -> 39, 41, 45 frames a second, frames over 50 ms from ~70 to 2-4 in 10 s, minecraftpe-1229-0930; NativeBridgeMetalFrontend.mm noteFrameThread, patches/frontend/adrenometal-local-2026-12-29b.diff): **a game's drawing thread goes to a big core.** Minecraft sets its own thread priorities: 7 for the main, rendering and server thread, 5 for loading the world. Our scheduler takes 5 to 20 for background work (A55 first, moved off the A76s), so the rendering thread was on an A55 in 7 of 10 looks: 24 frames a second, the GPU 20% busy. After 30 presents the presenting thread gets a fixed priority of 50, which the kernel keeps on the A76s, and a main thread below 21 gets 47. An app whose Info.plist says it is a game (category, Game Mode): also a presenting thread at the usual 31; others only below 21. The log says "game threads: ...". `/var/local/relish-game-threads-off` turns it off.
- 436 (works, 2026-12-29: landscape drawn correctly; 435 did nothing: backboardd may not make files in /var/local, so the install script makes `relish-rotation-try`; NativeAdrenoMetalPlugin.mm keepLandscapeUpright, patches/frontend/adrenometal-local-2026-12-29b.diff): **landscape is drawn into the upright screen, no more turned picture.** Core Animation asks for the landscape screen with Metal's private texture rotation: Apple's GPU turns the picture as it stores it, so what Core Animation reads back later (the blur behind Liquid Glass) is upright, and it reads it that way. Ours was a landscape picture turned at the end, so each such read got the screen on its side: sideways, sharp pieces of other places in the glass of every landscape app. Core Animation leaves the rotation alone when it compresses its framebuffer; one instruction of QuartzCore's MetalContext::get_surface (iOS 27.2, 24B119, 0x18434f310) is made a NOP in backboardd's memory so that it always does. It also saves a full-screen pass a frame in landscape. Other instructions there: left alone. A start that did not live 20 s with it: the next one goes without. `/var/local/relish-keep-rotation` turns it off; `/var/local/relish-metal.log` says which ("rotated framebuffer: ..."). An app's own landscape drawables (games) are turned as before.
- 434 (2026-12-29, taken out again): the landscape picture drawn in sysmem instead of GMEM. No change to the glass: tiles were not the cause.
- 433 (patches/mesa/0055; measured on the phone, 2026-12-29): **fewer buffers made in the middle of a frame.** The BO cache gives an idle one of up to twice the size (64 KB and more) before it asks the kernel, and backboardd may keep 512 MB idle on a phone with more than 8 GB. In 10 s of swipes 171 were made
  for 116 ms before (one up to 5.8 ms, on Core Animation's thread), 95 for 56 ms now. Left: idle ones go after 12 s, so the first swipe after a pause makes them anew. Offline tests pass; bundle `build/native/33-bocache`.
- 432 (works, 2026-12-29: page swipes better by feel; needs relish109; NativeBridgeMetalFrontend.mm promiseFrame, darwin_device.c, patches/frontend/adrenometal-local-2026-12-29.diff): **the render server does not wait for its frame to be put together.** It waited in commitAndWaitUntilSubmitted for the replay before every swap: a quarter of its render thread's samples in short late frames (hitch 1229-023648, page swipes). It promises the frame to the kernel's display now, which holds the swap until the work is on the GPU's ring (349 went on without telling anyone: flicker). Only for surfaces the display showed in the last second; screen recordings wait as before. `sysctl kern.sweet_fb_promise` (1; 0: waits as before) and `kern.sweet_fb_promise_stats`.
- 431 (**not tested on the phone**, 2026-12-29; patches/mesa/0054, rg_copy_run, darwin_bo.c): **Dune (Unity) crashed while loading: its GPU address range (1 GB an app) was full.** Each buffer copy had a batch of its own, with 64 KB of rings and a kernel submission: 128 MB in 0.15 s, about 500 submissions. Copies that follow each other in a blit encoder share a batch now (256 at most); so do the rows of a buffer-texture copy through a staging buffer. When the range is full, the idle buffers in the cache are given up first. relish108 makes the range 4 GB.
- 430 (works, 2026-12-29; air_to_nir.c local_kind_of, slot_number): **app icons without their pictures, again.** A local that holds a texture that is used as well as numbers in a loop: the numbers go to memory, the texture stays a slot. 429 did only the ones whose texture is never used.
- 429 (built, not enough: the phone refused another version of the shader, 2026-12-29; air_to_nir.c local_is_numbers): **app icons without their pictures.** RenderBox draws an icon's layers with custom_effect_fragment and the linked clampToEdges_v1, which was refused ("a store at an offset computed at run time into a local that holds a pointer"): Photos had no petals, Health no heart, whenever iOS drew the icons anew (426's looked right because they came from iOS's icon cache; spoiled ones stay there too: ProjectRelish/scripts/ios/icons-fresh.sh). That local's texture is never used, so it is plain memory now.
- 428 (**not tested on the phone**, 2026-12-29; air_to_nir.c ptr_outlives_call, emit_return): **pointers in a returned struct reach the caller.** Core Image's _ci_sampler_builder returns a texture, a sampler and the address of a matrix; they were dropped at the return and the next call was refused ("a call passing a pointer inside a value"): iconservicesagent's image resizing (ci_asgDownH/V) and mediaanalysisd. Where they point is known while translating, so nothing is passed at run time. Two returns with different pointers, and a computed offset, are still refused.
- 427 (Photos works on the phone, 2026-12-28; air_to_nir.c air_copy_handles): **Photos quit at once (424 to 426).** Its fragment_main copies two arrays of three textures into a local struct with memcpy, which was refused ("a load through a texture or sampler
  pointer"); metal2vulkan had done it. Which texture is where is copied now. Still refused: iconservicesagent's custom_effect_fragment with the linked clampToEdges_v1 (a loop writes numbers into a local that holds a texture as well).
- 426 (works, 2026-12-28, 2026-12-28; metal/src/tables.rs, air_to_nir.c slot_at_const): **no app icons, App Library frozen (424, 425).** A sampler with the bicubic filter (2) was refused since 403; RenderBox aborts without one, iconservicesagent
  crashed at every icon until launchd let it be, and SpringBoard's main thread waited. Bicubic is taken as linear. Also: a place in a local that holds pointers may be a sum of constants; it did not help iconservicesagent's custom_effect_fragment.
- 425 (works for the black boxes, 2026-12-28, 2026-12-28; patches/mesa/0053): **419's mistake fixed.** Seen on the phone with 424: black behind labels, at rounded corners and wherever a shader blends over its target. 419 took `load_frag_coord_unscaled_ir3` for
  sixteenths of a pixel; ir3's get_frag_coord has made it a float in pixels already, so the read went far outside the target and gave 0. The offline tests run NIR before that pass and could not see it. The reads in halves stay.
- 424 is built for macOS too (the last one there was 421); the offline tests pass, not tested on the phone. `tools/m5/install-plugin.sh IP` installs it, `tools/m5/macos-black.sh IP` reads over SSH why macOS shows nothing (it only reads).
- 424 (**not tested on the phone**, 2026-12-28; air_to_nir.c ret_leaves; flag NESTED): **a wrong result fixed.** A function of the shader that returns a struct handed back only its plain numbers and vectors; members that are arrays, matrices or
  structs came back undefined, without a word. They are returned now, and so are plain arrays. In iOS's recorded shaders it was in two camera kernels (postDemosaicProcStage_directionalLowpass: 101 instructions, now 1,324, and 1,934, now 2,324).
- 423 (**not tested on the phone**, 2026-12-28; air_intrinsics.c; flag SMALL): atomic subtraction, llvm.bswap, llvm.fshl and fshr (refused before, a few library kernels).
- 422 (**not tested on the phone**, 2026-12-28; air_intrinsics.c convert; flag CLAMP): **a wrong result fixed.** A float too large (or negative) for an 8 or 16 bit integer becomes the nearest one, as Metal does it. ir3 converts to 16 bits and cuts off the
  rest: 300 became 44. Seen in the code for 8 bits; what the hardware does for 16 is not known, so both are clamped. 82 of 1,067 recorded pipelines change (gradients, paths, uber_fragment), 7 instructions or so each.
  422 to 424 together: 21,636 of 25,326 library functions compile (21,566 with 421), none lost, 606 come out as other code. Bundles `22-clamp`, `23-small`, `24-nested`.
- 421 (**not tested on the phone**, 2026-12-28; air_intrinsics.c, rg_cs_remap; flag GAPS): a kernel reads single texels of a cube (bound as the array of its faces; a fragment function not yet), `[[primitive_id]]` in a fragment function.
  21,566 of the 25,326 library functions, none lost. Left out on purpose: tile shaders (7 kernels and 12 fragment functions in all of the Mac's libraries, and every pass with one would have to be split).
- 420 (**not tested on the phone**, 2026-12-28; render.rs Slots; flag SLOTS): a pass's bindings in short lists instead of trees: about 1 % less CPU time a draw on the Mac (3215 -> 3181 ns, medians of 9).
- 419 (**not tested on the phone**, 2026-12-28; patches/mesa/0052; flag FBREAD): a shader that reads its target (blending of its own) gets there with a shift instead of six instructions and reads halves: 4 to 7 of 30 to 60 instructions
  a pixel less in the small ones. In 58 of 251 the wait slots grew by more than that.
- 418 (**not tested on the phone**, 2026-12-28; rg_air_remap, render.rs loose; flag TIGHT): **a fifth of the setup a draw.** Constant buffers were taken to begin at any multiple of 4, and at the start of every draw each of the three shaders
  (vertex, binning, fragment) picked its constants apart: 646 instructions together for Core Animation's usual pair, 456 for RenderBox's images. Now a multiple of 16 is expected: 102 and 107. A draw at another offset gets other shaders,
  made then, with the line "a constant buffer at an offset that is no multiple of 16" in the log: **if that line is frequent, this is a loss.** What it brings in GPU time is not known; it counts most in passes of many small draws.
- 417 (**not tested on the phone**, 2026-12-28; darwin_bo.c spare_take, darwin_memory_ready; flag SPARE): GPU memory refused for good ended the process at the next small buffer. 384 KB a process are kept back for that; work under way ends on them,
  and new work is refused (a failed command buffer, no pipeline) until they are whole again. Tried with a pretend kernel that refuses from the n-th allocation on (`FAKE_REFUSE=N,COUNT`). A process refused while it opens the GPU still crashes.
- **Vertex functions, kernels and bindings, compared too** (2026-12-28, this found 422 to 424). `tools/offline/pixels/run.sh` also runs 69 recorded iOS vertex functions: every number they write is the same (4 leave some unwritten).
  `tools/offline/pixels/kernels.sh WORK LIBRARIES.txt`: kernels of the Mac's own libraries that use only buffers, 276 of 289 alike with small integers, 266 of 285 with large ones. Looked at: threads that write the same place, pitches Metal does not allow,
  numbers Apple's code leaves undefined, rounding at an edge. **Not explained yet: GridSample3DForward, composeTileGaussians, compute_cs, and two of a library with coded names.** Kernels with textures, barriers or SIMD-group functions are not run.
  `tools/offline/fuzz.sh`: random bindings, 282,000 draws, what the hardware's state holds against what was set last: no fault, and planted ones are found. It ends where freedreno writes its commands.
- **iOS's shaders compute what they should** (2026-12-28; tools/offline/pixels, `bash tools/offline/pixels/run.sh WORK RECIPES`): 506 recorded fragment functions with their pipelines' constants, on this Mac's GPU and through our compiler (its
  NIR, before ir3), four made-up sets of inputs each: 482 alike. The other 24: noise made of rounding, outputs Apple's code leaves undefined, the camera's merging with weights of zero, two small differences (colorCubeFragment2D, one variant of
  glass_background_sdf_re by 2/255). No fault of ours found. Not covered: vertex functions, kernels, ir3 itself, 90 recipes from before 386. Known gap: bicubic samplers (camera) are linear here; the Adreno 640 has no such filter.
- 416 (**not tested on the phone**, 2026-12-28; air_to_nir.c patch_attribute, relish_gallium.c rg_tess_*, render.rs draw_patches; flag TESS): **tessellation**: `drawPatches:`, `drawIndexedPatches:`, both indirect, triangles and quads, all
  partition modes, factor scale, instances. A patch is drawn as one vertex; the post-tessellation vertex function is a domain shader that reads the vertex buffers itself (every MTLVertexFormat); a control shader of ours reads the factor
  buffer. Checked against this Mac's GPU (`tools/offline/tests/tess.sh`, 80 draws, 313 patches): attributes, indices, instances, numbers of patches and factors alike. That runs the shaders on the CPU: the Adreno's own tessellator, the
  winding and the picture have not been seen. Measured on Apple's GPU: the factors are those of the draw's n-th patch, also with a patch index buffer, which only names the control points, the patch's data and `[[patch_id]]`.
  21,549 of the 25,326 library functions. A tessellation pipeline leaves no recipe for relish-air-warm, so its first use after an install builds it.
- 408 to 415, rebuilt with 416: relish_gallium.c did not include relish_flags.h, so `[[threads_per_grid]]` in an indirect dispatch was wrong. flags.sh now stops a build where a file uses a flag without the header.
- 415 (**not tested on the phone**, 2026-12-28; nmb.rs, air_intrinsics.c; flag MORE): render passes without attachments (into a hidden target of a byte a pixel), writes to a cube, a depth texture's size, reads of a multisampled texture
  through a sampler. 21,313 of the 25,326 library functions, none lost. Still refused: ray tracing and 8x8 SIMD-group matrices (Apple7 and later),
  reading a cube texel by texel, `[[primitive_id]]` in a fragment function, tile shaders.
- 410 to 414 (**not tested on the phone**, 2026-12-28; nmb.rs, render.rs, patches/mesa/0051, darwin_pipe.c, NativeBridgeMetalFrontend.mm = patches/frontend/adrenometal-local-2026-12-28c.diff): **less CPU time a draw**, one bundle and one flag (flags.sh) each. 410 CHEAP: fewer clock
  reads, switches looked up without a lock, lists of commands used again, the completion thread sleeps for the driver lock instead of spinning. 411 INTERP: the interpolation state with point sprites, which relish sets for every draw,
  made once a program. 412 GLASSMEMO: the frontend cleared 10 KB at every pipeline change. 413 MERGE: buffer lists of batches sent together are no longer copied into one. 414 RETIRE: resources in flight counted in the resource, not
  in a locked table. Measured on the Mac with a pretend GPU (`relish-plugin-smoke DIR bench`, `build/native/bench.sh`; 83 draws in 10 passes): 3513 -> 3115 ns a draw over all threads, 2925 -> 2596 on the drawing thread (medians of 5
  runs). What it is on the phone is not known, and it says nothing of the GPU's own time. PLAN-DIRECT step 3 (texture state without its hash) is about 1 % in that profile: not done.
- 409 (**not tested on the phone**, 2026-12-28; air_to_nir.c, air_intrinsics.c, relish_gallium.c; flag SHADERS): clip distances (they did not clip before, one or several), compare-exchange (same values as this Mac's GPU), the viewport and
  layer in a fragment function, the amplification id (always 0: one view).
- 408 (**not tested on the phone**, 2026-12-28; nmb.rs, lib.rs, rg_dispatch_indirect; flag INDIRECT): `dispatchThreadgroupsWithIndirectBuffer:`. A kernel that reads its grid's size gets it by a copy on the GPU.
- 407 (**not tested on the phone**, 2026-12-28; air_to_nir.c, rg_air_kernel_state; flag TGBUFS): more than one threadgroup buffer a kernel (same values as this Mac's GPU).
- 406 (**not tested on the phone**, 2026-12-28; air_to_nir.c, argbuf.rs, tools/m5/relish_argbuf.m; flag ARGBUF): **argument buffers**: buffers, textures, samplers, numbers, arrays and nested structs, with the encoders and
  `gpuResourceID`; the layout is byte for byte that of Apple's encoders on this Mac. A member is looked up when the draw is recorded, so a buffer the GPU itself fills with handles does not work, nor do arrays of buffers chosen at run time.
  Of the Mac's 25,326 library functions 21,250 are translated with 409 (19,885 with 405), none lost; the 1,058 recorded render pipelines come out as the same code.
- 405 (**not tested on the phone**, 2026-12-28; build-m5-plugin.sh, tools/m5/relish_plugin.c, patches/frontend/adrenometal-local-2026-12-28b.diff): **the bundle is ours alone.** No metal2vulkan bridge, no Turnip, no
  dispatch: the frontend is linked to librelish_nmb.dylib and calls it directly (it took nothing else from the bridge but a self-test). NativeAdrenoMetal.bundle: 43 -> 15.8 MB. `/var/local/relish-metal-clients` and
  RELISH_METAL have no meaning any more: every process uses relish. Turnip's and the bridge's settings are not read at a process's start (about 25 fewer looks at /var/local/gpu-args). UniXNU's own plugin build is not needed for ours.
  **The crash guard** has no other driver to fall back to: after three starts of backboardd or SpringBoard in a row that die within 30 s, the next gets no Metal device and iOS draws on the CPU, as with the boot option
  No Metal; the respring after it tries the driver again. Not on macOS, where WindowServer cannot do without Metal.
  **An app still patched with ANGLE (angle-app.sh) loses OpenGL with it**, since ANGLE needs Turnip: `--no-angle` first. Checked on the Mac: `tools/offline/plugin-smoke.sh`, UniXNU's real frontend linked this way on the fake
  device (library, pipelines, a pass, a blit, a dispatch, completion, a refusal); the bundles for ios27 and macos27 build. The library is named by its installed path, so that dyld needs no @loader_path.
- 404 (**not tested on the phone**, 2026-12-28; metal/src, relish_gallium.c, build-m4.sh): **metal2vulkan is out of the driver.** Gone: its Rust crates, the binding plans and variants, its pipeline cache, SPIR-V, the AIR
  shadow mode, the background compile queue, and the test files relish-nmb-m2v-for, -air-skip, -air-draw, -air-shadow, -half16, -exact-half, -no-pntc-tex7. The driver is MIT as a whole now. librelish_nmb.dylib in the bundle: 25.0 -> 14.8 MB.
  **What the AIR frontend refuses is refused**: newRenderPipelineState / newComputePipelineState return nil with an error that says why (and "refused" in /var/local/relish-metal.log). One exception: a kernel refused for an
  argument buffer gets a pipeline whose dispatches fail, since nothing on this device could fill the buffer and its owner may not expect nil. The YCbCr kernels are Metal's now (metal/src/ycbcr.metal, made by metal/ycbcr.sh).
  relish-air-warm builds each recipe on the thread that then compiles it; metal2vulkan's old recipes (.lrcp) are passed over. The frametimes line says "N made, N refused; compute N / N".
  Checked on the Mac: the offline test, nothing lost and **the same code for all 1,058 render recipes and 19,885 library functions** that the reference builds; relish-smoke 33 steps; values.sh; the warm pass over 1,067 recipes
  (806 built, a second time all from the cache; 257 of the 261 refused are from before 386 and lack the upper half of a constant). Builds for ios27 and macos27.
- 403 (**not tested on the phone**, 2026-12-28; metal/src/airlib.rs, tables.rs, src/compiler/air/air_reflect.h, relish_gallium.c rg_air_reflect): **libraries, reflection and tables of our own**
  (PLAN-NATIVE phase 1 steps 3 and 4). airlib.rs reads the `.metallib` container (functions, their constants and attributes from the tags Metal itself answers from); the AIR frontend writes a pipeline's reflection and
  describes a bare AIR module (OpenGL ES's); tables.rs has blending, write masks and samplers; the device's answers are constants. metal2vulkan is only asked for a pipeline that the AIR frontend refuses, and
  the paths that drew our shaders with its binding plans are gone. Checked on the Mac against metal2vulkan over every library at hand (macOS's 366 and those from the phone, 51,199 functions): the same names,
  kinds, constants, attributes and bitcode; the same tables over every value; 28,534 of 31,819 reflections identical. Where they differ it is which arguments count as used once constants left code
  out; of 403 such kernels asked of Metal itself (M1 Pro), ours is right for 327, metal2vulkan's for 195.
  Found on the way, by reading, **never seen on the phone**: (1) a sampler an app made with a compare function was bound without one to shaders that sample with a comparison, since 322: such a
  shadow lookup always failed. Each stage now says which samplers it compares with. (2) A shader's own sampler without mipmaps never used its minification filter (its greatest level of detail was 0; 0.25 now).
  New: dual-source blending and mirrored clamping, which metal2vulkan's profile refused.
- 402 (**not tested on the phone**, 2026-12-28; air_to_nir.c link_prepare, ptr_equal, air_intrinsics.c, relish_gallium.c, render.rs AskStage, OwnAsk, patches/mesa/0050): **what still went to metal2vulkan
  now goes through the AIR frontend** (PLAN-NATIVE phase 1 step 1). Pipelines: no fragment function (a fragment shader that does nothing), rasterizationEnabled = NO and vertex functions without a
  position (every primitive clipped away), color formats 40 to 44 (43 was backboardd's most common refusal, 73 times in the logs kept here), linked functions with their own constants and a function handed on as a
  pointer (Core Image, RenderBox), every vertex format but FloatRGB9E5, integers read as floats (Minecraft's UShort2), step function "constant", any stride and alignment, constant buffers at index 15 to 30.
  Draws: indirect ones, with an index buffer offset too, and those that read past their index buffer (the indices that are there). Kernels: SIMD shuffles with a window (the camera's two) and rotations, comparisons of
  buffer pointers with nil or each other (the push block gets 32 bits of each bound buffer's address when a shader asks), min3 / max3 of integers, SIMD and quad products and sums, quad-group indices, asinh, acosh, atanh.
  A draw after an indirect one sends its first vertex and instance again (0050; Turnip does, not seen going wrong here).
  Checked on the Mac only, with the offline test below: 1,059 of 1,067 recorded render pipelines build (the other 8 call a linked function the recipe does not have; recipes hold them from now on), 20,929 of 25,326
  functions of macOS's own libraries (19,885 before), and the code of all that built before is the same, byte for byte. What the new functions compute was compared with Metal on an M1 Pro.
  Still refused: argument buffers with anything but buffers, textures and samplers (nothing here can fill an argument buffer anyway: the frontend has no encoder), ray tracing, tessellation, tile shaders, 64-wide vectors.
- **The offline test** (2026-12-28): `sh build-offline.sh` makes `../build/relish-gpu-offline/relish-offline`, the driver's own shader path (relish_gallium.c, AIR frontend, ir3 for the Adreno 640, the darwin backend with
  tools/offline/fake_iokit.c in place of the kernel) as a program for this Mac: recipes, kernels or whole metallibs in, a line each out: built or why not, instructions, registers, a hash of the code.
  `tools/offline/compare.py REFERENCE NEW` says what was lost, won or changed. `tools/offline/tests/run.sh`: our own shaders for each case above. `values.sh`: what kernels compute (tools/offline/nir_run.h runs their
  NIR) against Metal on this Mac. `simd.sh`: what Metal's SIMD shuffles do. `relish-smoke` (metal/src/smoke.rs, feature "offline"; run.sh starts it): the Rust side on the same device, every form of
  pipeline, draw and dispatch made, encoded and committed, down to freedreno's command streams, which nothing executes.
- 401 (not tested yet, 2026-12-28; nmb.rs glass_snap, render.rs path): with the glass log on, the picture of a settled App Library and dock and the two images their glass read
  (/tmp/relish-glass-*), and for each fill its pipeline, shaders and where its uniforms are.
- 400 (works, 2026-12-28; nmb.rs glass_fills, glass_after): the glass log gives each frosted fill's uniforms, whether they changed before the GPU was done, what colour the surface
  has there afterwards, and what Core Animation reads back: iOS asking for clear glass, a uniform buffer used again too early, or the same draw coming out different.
- 399 (works: backboardd 1.0-1.3 GB instead of 3.3, free memory 44 % with Minecraft instead of 26; the glass still flickers, 2026-12-28; nmb.rs, lib.rs, patch 0049): **textures wrongly "aliasable".** Metal's makeAliasable was kept in a list of addresses that nothing was ever taken out of: each
  new texture at an address used before said its contents may be gone, and was parked instead of reused, more of them the longer and busier the process, until a respring. It is a mark on
  the texture now, gone when the heap gives it out again; an aliasable one no longer counts in its heap's usedSize. And memory: 398's log showed backboardd at 3336 MB of buffers 17 s after
  it started. Parked textures: at most 128 MB a heap (were 64 of any size); idle buffers in freedreno's cache: at most 384 MB a process (had only an age, 12 s).
- 398 (works, the glass still goes clear, 2026-12-28; patch 0048, nmb.rs glass_reads, darwin_bo.c note_um): the numbers that name a texture's descriptors in freedreno's state cache are never used twice.
  They came from an allocator without a lock that gives numbers again at once: two live views with one number make a draw read the other's texture until the process ends, which would fit
  the glass that stays clear until a respring (not proven). A texture whose memory was exchanged after it was bound is brought up to date. Both are logged ("texture state put right").
  The glass log names what the fill reads and when that was drawn; each process logs what it holds of system memory every 128 MB.
- 397 (works, 2026-12-28; nmb.rs glass_log): `/var/local/relish-nmb-glass-log`, a line a frame saying whether Liquid Glass's frosted fill was drawn
  (ProjectRelish `scripts/ios/glass-log.sh`). The fill itself is right: 14 recorded draws gave the same picture on the phone and on a Mac's GPU.
- 396 (installed 2026-12-27, draws everything; works: 3014 of the pool's 3015 MB stay free; darwin_bo.c um_bo_new): **unified memory.** Buffers come from the system's own memory (a write-combined memory object, imported
  like an app's surface) instead of the kernel's 3 GB GPU pool, which is the fallback now. `/var/local/relish-nmb-pool-first`: the pool first, as before. Each process
  logs the first one: "buffers from system memory". Needs a kernel from relish73 on.
- 395 (works, 2026-12-27: 1179x2556 no longer freezes; darwin_device.c note_slow_wait, darwin_bo.c darwin_bo_new): **a frozen SpringBoard at larger resolutions.** With
  all 8 kernel job slots taken, submit_chunk waits for the oldest job with submit_lock held; when that took over 20 ms, note_slow_wait took the same
  lock for its log line, so the submit thread waited for itself, and everything that finished GPU work waited for it. It reads without the lock now.
  A refused buffer of up to 1 MB is asked again for up to a second: freedreno does not check those and crashed.
- 394 (installed 2026-12-26: the camera service's metal2vulkan pipelines are 4 of 920 compute and, of drawing, two that it makes later; `many` is right, photos look normal; patches/mesa/0047, relish_gallium.c rg_air_texture_slots, RG_AIR_CS_TEX): **32 textures a stage, and a wrong texture past the
  16th.** freedreno finds the texture state of a draw it made before by a key with 16 places, while a stage can bind 32: the 17th texture's place
  was the first sampler's, so a draw that differed from an earlier one only in its 17th or 18th texture took that one's state, old texture
  included. The camera's photo fusion reads 17 and 18 in 16 of its 56 recorded shaders, on metal2vulkan's path as well. The key has 32 places now,
  and the walks over the cached states stop at the textures in use (they compared 16 whatever a state had). With that the shaders from the AIR
  frontend may read 32 too: all 56 of the fusion's pairs compile. Also median3. Test: `many` in `compute-test.sh`, three dispatches that
  differ in textures 16 and 17 alone.
- 393 (works, 2026-12-26: of the camera service's pipelines 10 of 1,632 compute and 130 of 1,398 drawing still through metal2vulkan; air_to_nir.c lower_handle_choices, load_handle, translate_handles, air_intrinsics.c tex_handle): **textures and samplers
  chosen at run time**, 14 of the 17 camera kernels 392 left: picked out of an argument that is an array of them (`array<texture2d<half>, 8>`), by a
  condition, or round a loop. The frontend keeps such a pointer as a choice between the bindings it can be, as it did for buffers; each use becomes a
  branch for each (a fragment shader's implicit-level sample takes all and picks one). Offline, with the bitcode from the phone: 88 of the
  camera service's 91 recipes that metal2vulkan had compile; 2,795 of the 3,100 other kernels (2,790 with 392, those unchanged), the 1,067
  interface shader pairs that compiled unchanged. Left: the raw demosaic's SIMD shuffles with a window (2 kernels), one with
  constants in an argument buffer, and some of the camera's fusion below. The phone's first run of the test for this (`pick`) was refused: the compiler
  copies a handle as a 64-bit number (a load of i64, ptrtoint, inttoptr); it stays the handle now, which RawDFSyntheticReference needed too.
  Also (rg_air_texture_slots, rg_air_native.tex_from): the camera's photo fusion draws with textures numbered up to 31, past the 16 slots a stage
  has, though most of its specialized shaders read 16 or fewer: those past the end go to free slots now. 40 of its 56 recorded shader pairs
  compile; the other 16 read 17 or 18 textures and stay.
- 392 (works in `compute-test.sh`, 2026-12-26: 424 of the camera service's 446 compute pipelines; air_to_nir.c lower_imageblock_writes, air_intrinsics.c imageblock_op, relish_gallium.c rg_cs_imageblock): **kernels with an
  imageblock**, the last thing in a day's log that still used metal2vulkan, nearly all of them the camera's (`compute-test.sh --log`). An explicit
  imageblock is a struct for each pixel that a threadgroup shares: threadgroup memory here, past the kernel's own, as large as the
  group or what setImageblockWidth:height: said (UniXNU's encoder has no such method and dropped the call: tools/nmbdispatch.py adds it to
  the class). A kernel fills it, waits at a barrier, and one thread copies the block to a texture. Done literally the others
  would wait for up to a thousand writes in a row, so that thread only passes on where the copy goes and every thread writes its own pixel.
  Also: pack_float_to_unorm10a2 and back (10-bit video), llvm.maxnum/minnum, the kernel attributes as functions
  (get_local_size, get_group_id, get_simdgroup_size and so on). Tile shaders stay refused: nothing asks for them while the device says Apple2.
  Offline: 2,790 of the 3,100 kernels compile (2,687 before), 103 of the 112 with an imageblock; the camera's own library was not among them.
  The log keeps 400 reasons a process now instead of 64: the camera's list had been cut off there.
- 391 (works, 2026-12-26; relish_gallium.c rg_air_kernel_*, lib.rs KernelReady / AirKernel / dispatch_air, patches/mesa/0046): **compute without metal2vulkan.**
  A kernel is translated from its AIR and compiled when its pipeline is made, outside the driver lock, once for every threadgroup size (NIR's
  variable size; a kernel with a barrier or threadgroup memory still gets one state per size). Before, ir3 compiled it at the first dispatch of
  every size, on the thread that replays (first dispatches of 100 to 690 ms in the logs). Its buffers, textures and images get gallium slots in
  the order it uses them; constant buffer 0 (rg_air_cs_push) has each buffer's offset below 64 bytes and the grid. A grid that ends inside a
  threadgroup (dispatchThreads) runs as up to 8 dispatches of the one state. Images are bound as the view they are (format, level, slices: the
  old path took level 0 of the whole texture), and sRGB ones are encoded in the shader. Kernels with SIMD-group functions run 64 wide, what
  threadExecutionWidth says (0046). Offline: 2,687 of the 3,100 kernels in the libraries seen on the phone compile, all of MPS's image filters;
  the rest (mostly MPS's neural networks, tile shaders, argument buffers) stays with metal2vulkan, "pipeline through metal2vulkan: kernel NAME: why"
  in the log. relish-air-warm builds kernels too (.crcp). `/var/local/relish-nmb-m2v-for` keeps a process on metal2vulkan for these as well.
  Test: ProjectRelish's `scripts/ios/compute-test.sh`. It found one bug older than 391 (rg_set_ssbo): a storage buffer's descriptor counts
  whole words, rounded down, so the last short of a buffer with an odd number of them read as 0; the size is rounded up now.
- 390 (works; patches/mesa/0045): **triangles missing from every tile: Geometry Dash black, Minecraft without most of its picture, flicker.** Before
  a pass is drawn in GMEM tiles, a cut-down copy of each vertex shader (ir3's binning variant) sorts the triangles into the tiles. It
  drops the varyings but keeps their places in outputs[], empty, with slot 0, and slot 0 is the position's own number. ir3_find_output took
  the first match, so a vertex shader whose position is not its first output had no position there, and its triangles were in no tile.
  metal2vulkan writes the position first; the AIR frontend keeps Metal's order, so games got this with 384. Passes in sysmem are right:
  the interface's always are, and freedreno's autotune sends a game's pass there now and then (the flicker). The lookup now takes
  an output that has a register. Offline: 12 of 710 shader pairs were affected (Geometry Dash's, and pairs made with Minecraft's), none now.
- 389 (to test; nmb.rs, lib.rs, UniXNU's NativeBridgeMetalFrontend.mm): **Core Animation's thread waits less for the driver.** Of the render
  thread's 717 samples in 388's late frames (hitch 1226-130900) 240 waited for the replay thread (waitUntilScheduled) and ~115 for the
  driver lock, mostly in nmb_heap_new_texture.
  1. The frontend's encode thread is not used where relish replays on a thread of its own (backboardd). Since 350 it only recorded, and
     polled 1.5 ms after every batch at the render thread's priority: 2.26 s of big-core time, more than the render thread.
     `/var/local/relish-nmb-encode-thread-too` keeps it.
  2. The replay and completion threads take the client's fixed scheduling (54 for the render thread). They ran at 37, 39 % on big
     cores (CLIENT_SCHED, adopt_client_sched; the log has a line for each).
  3. Heap textures without the driver lock: the heap's lists and the texture pool have locks of their own. A texture whose last
     handle goes is left to a holder of the driver lock (give_up, end_textures). Command buffer enqueue, events and release too.
  4. A texture with a swizzle never goes back into the texture pool: the next one made from it read through the old swizzle.
  5. Games (render.rs note_applied): since 384 an app's passes mix pipelines of the AIR frontend with ones of metal2vulkan. A draw of the
     latter with an unbound texture slot puts the neutral texture there for both stages, and the native path, which notes one stage at a
     time, went on believing its texture was bound: the draws after it sampled nothing. Reported with 388: OpenGL games flicker.
     Works: Balatro, Cut the Rope. Not the cause of Geometry Dash (black) and Minecraft (no title screen). And pipelines share shaders by the bitcode itself,
     no longer by the hash the library states.
  The frontend changed: the stock plugin first (`python3 scripts/build-adreno-metal-plugin.py --target ios27` in UniXNU).
- 370 (to test; metal/src/lib.rs): texel offsets a shader works out (sample and gather), writable RG16, RG8, R16, RG32, RG11B10 and
  RGB10A2 textures, and 16 written textures a stage. metal2vulkan refused such shaders; Metal Performance Shaders aborts when one of
  its own does not build, so cameracaptured crashed and began again every minute once the camera was installed (2026-12-24). Still
  refused: more than 16 sampled textures a stage, imageblocks (until 392), pointers loaded from buffers.
- 379 (works; nmb.rs forget_spans): a released surface's range stayed in ATTACHMENTS_CLEAN, so a new surface mapped at the
  same address was drawn without the commit's cache clean, and lines the CPU still held could land on the GPU's pixels. Seen as
  16 wrong pixels in a row (64 bytes) once in gl-test.sh; its `repeated` line draws 300 new surfaces: 231 damaged with 378, none with 379.
- 388 (works: the compositor's longest pipeline 24 ms after 1,038; air_to_nir.c known_store / known_load, decided_phi, translate_callee, plan_global_folding): **pipelines the phone has not cached,
  about 20 times faster to build**. 387's log had backboardd at 0.8-1.0 s for one new variant of Core Animation's uber shader (fixed_frag_lph_cph),
  on the thread that draws: since 384 a new pipeline is built when it is made. Its static initialiser copies ~60 function constants into a
  struct all its branches read; the frontend wrote the struct to scratch and read it back unknown, so 79,000 NIR instructions were made and
  all but a few hundred folded away. The initialisers' constant stores are remembered now (constant address space, written nowhere else),
  known arguments go into callees, phis with one way in are resolved, and the module is read once instead of twice. The 681 recipes: 160 s
  -> 8 s on a server core, that shader 300 ms -> 8 ms; the fragment code is bit for bit 387's in 631 of them, in the other 50 without a false
  framebuffer read and discard (no flush for each overlapping primitive), and vertex outputs whose predicate is false are gone.
- 387 (works: iconservicesagent 403 pipelines alone and 20 by metal2vulkan (custom effects, no fragment function), WidgetRenderer 69 and 0,
  backboardd 235 and 2; gl-test all right; air_to_nir.c air_phi_ptr, relish_gallium.c rg_air_inline_slots): the reasons 386's log had left for icons, widgets and SwiftUI
  (RenderBox), worked through offline with the phone's own recipes (its air-recipes folder run through rg_air_prepare and ir3): of the 740
  current native ones 681 build, 56 of the rest are the camera's fusion shaders. Phis of pointers that name several buffers or are choices
  themselves: which buffer and the offset in a register each. A call of a [[visible]] function nothing links: a marked value, and the
  shader is refused only if the mark is still read once the constants are folded (one of 87). A visible function table as an argument.
  A shader's own samplers past slot 15 (uber_fragment has 16 of them) in free slots. Recipes from before 386 lack half of a uint4
  constant: relish-air-warm counts about 180 as failed; harmless.
- 386 (works: backboardd 241 pipelines alone, 2 by metal2vulkan, 45 before; gl-test all right; icons and widgets still need the two below; render.rs air_consts, relish_gallium.c rg_air_const_take, air_to_nir.c color_input / resolve_computed_colors): what the log of a
  day's use (2026-12-26, 294 refusals) gave as reasons to go to metal2vulkan, the first two of them RenderBox's (icons, widgets, SwiftUI):
  function constants of 16 bytes (a uint4; the second half in an entry of its own), and a `[[color(n)]]` whose n the shader computes from its
  constants. An output with such an n went to attachment 0 without a word before. And pipelines for color formats no texture here can
  have (XR10, two-plane; 45 in backboardd) are no longer compiled by metal2vulkan: they never draw. Still there (log of 386): calls of RenderBox's `custom_blend`,
  a visible function no pipeline links (127), phis of pointers chosen at run time (84), pointers loaded from argument
  buffers (camera fusion), a choice between pointers (RenderBox's uber shader), linked functions, compute, the reflection.
- 385 (works; air_to_nir.c fit_float, nmb.rs): two OpenGL pictures 384 broke. OpenGL ES's mediump gl_FragCoord and gl_PointCoord are halves,
  and the AIR frontend turned the 32-bit value into one as if it were an integer; until 384 metal2vulkan drew those shaders. And making a
  buffer no longer waits for a whole encoder's replay (the lock is lent to it, as to texture creation since 342).
- 384 (works but for 385's two pictures; render.rs OwnAsk, build_own, relish_gallium.c rg_air_prepare): **render pipelines without metal2vulkan's compiler**. Until now
  every pipeline was compiled by metal2vulkan when it was made, and again by the AIR frontend, whose shaders then drew. Now the AIR frontend builds
  it first, on the thread that makes it and without the driver lock; the vertex elements, blend state and culling facts come from the Metal
  descriptor and the shader itself (metal2vulkan's tables of formats and blend factors are still read). metal2vulkan compiles only what the
  AIR frontend refuses or build_own does not do yet: no fragment function, linked functions, signed or converted integer vertex formats, constant
  attributes (OpenGL), unusual color formats ("pipeline through metal2vulkan: WHY" in the log), and a pipeline whose draw is indirect or reads
  past its index buffer, at that draw. Compute and pipeline reflection are still metal2vulkan's. Pipelines of the same functions share one
  compiled copy. Every process now, not the ones in relish-nmb-air-draw (that file is no longer read): `/var/local/relish-nmb-m2v-for` names
  processes (one a line, `*` for all) that stay with metal2vulkan for everything. The frametimes line counts pipelines by either.
  The AIR reader takes LLVM 3.x's records (old metadata nodes, getelementptr, store), which iOS's OpenGL ES converter writes: every OpenGL
  shader was refused for them. The 19 pairs of gl-reference.sh all build (0.6-2 ms each in the container).
- 383 (not installed yet): 382 without its line check. Nothing else changed.
- 382 (works, with kernel relish73 or later; nmb.rs replay_early): a plain no-copy buffer (up to 2 MB) is cleaned from the CPU's caches for every
  encoder that uses it. It was cleaned once per command buffer, so what an app wrote into it for a later encoder could stay in the caches, unseen
  by the GPU; OpenGL fills one upload buffer all frame long. A line check in this build (gone in 383) found Balatro's missing letters: its vertex
  pages are uncached memory (16 KB read in 26 us), and the zeros the kernel had filled them with at import were still dirty in the CPU's caches;
  every clean pushed them onto the data. Fixed in the kernel (pmap_batch_set_cache_attributes, relish73).
- 381 (works; rg_shaders_create_linked): metal2vulkan's linked shaders could read the wrong vertex attribute. Linking drops the vertex inputs
  the fragment shader has no use for and numbers the rest from 0 again, but the vertex elements stay in the vertex descriptor's order: with an
  unused one before it, an input read its neighbour's data. Balatro on iOS's OpenGL (color, texture coordinate, position) had its position from
  the color wherever the color is not used: all corners in one place, black screen. Each input gets its element's number back. Any Metal app
  whose shaders are metal2vulkan's could have had this; the AIR frontend's are numbered by its own list. Test: `gltest -b DIR 9`.
- 380 (works): a pass with a stencil and no depth cleared one plane, so freedreno loaded the other, never written, into every tile and stored it
  again: that plane is cleared with the stencil now and not stored (rg_begin_render). Not what kept Balatro black: that was the kernel's scaler
  (relish71). After a GPU stop (500 ms) the log has, once a process, "GPU stall: buffers"/"freed" with every BO's address, to match with the
  kernel's "smmu CB1 ... FAR" (darwin_device.c); an address in none of them is another client's or the kernel's own job. `gltest -b`: nine
  passes of a game's size (tiles, stencil, windows), run by ProjectRelish `scripts/ios/gl-test.sh PHONE_IP big`.
- 378 (works; rg_set_raster): `[[point_coord]]` was upside down, in Metal as in OpenGL: the a6xx's own T is 0 at the
  target's first row, as Metal's is, and the rasterizer state turned it over. Seen when 377's points came out beside an Apple GPU's.
- 377 (works; OpenGL ES, 2026-12-26: every gl-test.sh picture but the points' direction, and multisampling exact with it on): what 376's run showed (fans, stencil buffers, RGBX, ES 1's textured drawing work).
  Points: the pipeline reflection's private `-usageFlags` was a constant 0; bit 7 says the vertex function writes a point size, and
  AppleMetalGLRenderer skips point draws without it (that, more than 376's half, is why there were none). Depth: OpenGL's clip space
  has z from -w to w and its viewport the range 0.5..1, so with Metal's near plane at 0 everything in the nearer half was cut away
  (`RG_GL_CLIP_Z`, from the pass's openGLModeEnabled). Drawing from client memory, OpenGL writes gl_InstanceID into the vertices and makes
  one draw an instance: the draw's first instance is read from there (`glFirstInstance`). A1BGR5 textures in metal2vulkan's device
  description; a Depth32Float view of a texture that has a stencil plane. `RELISH_MULTISAMPLE=1` (tests): multisampling on for a process.
- 376 (run 2026-12-26, see 377; OpenGL ES): what 375's first run on the phone showed (9 of the first 17 pictures right).
  Points: OpenGL's mediump gl_PointSize is a half in AIR and the rasterizer reads a 32-bit one, so none was drawn (air_to_nir.c
  `make_io_var`: position, point size and depth are always floats). Stencil8 (253) as a render target was refused: freedreno knows
  stencil only as a second plane; without a depth attachment it gets a depth plane of its own (`begin_stencil_only`). Private formats
  and primitives, numbered as AppleMetalGLRenderer's tables have them: RGBX (300-304, 315), BGRA4 (44), and the public ABGR4 and
  A1BGR5; line loops (5) and triangle fans (6); the vertex formats of gl_VertexID and gl_InstanceID are 43 and 44, not above 55.
  iOS's ES 1 vertex shaders give their outputs' interpolation, which the Mac's do not (metal2vulkan refused them: `m2v-opengl.patch`).
- 375 (first run 2026-12-26, see 376; OpenGL ES, 2026-12-25): iOS's OpenGL ES draws through Metal (AppleMetalGLRenderer) and asks the driver for
  private Metal. `-newFunctionWithGLESIR:inputsDescription:functionType:` was missing, so every shader was a "foreign function". The
  shader comes in OpenGLES's own serialized form; the frontend has iOS's libGLVMPlugin make AIR of it (`OpenGLShaderAir.h`), as Metal's
  compiler service does for Apple's drivers. What such AIR has that Metal's has not is done in both compilers: `air.mad`, `air.mod`
  (GLSL's: the divisor's sign), `air.projective_coordinates` (metal2vulkan: `metal-work/m2v-opengl.patch`; air_intrinsics.c).
  Render state: `nmb_gl_state` and `nmb_gl_resolve` (nmb.rs), which the frontend finds with `relish_nmb_symbol` (tools/nmbdispatch.py),
  -> `rg_set_gl`: alpha test, point coordinate flip, last provoking vertex, no primitive restart, a target stored bottom up (`yInvert`:
  viewport, scissor and winding turned over; not gl_FragCoord or dFdy). A stencil attachment that is a texture of its own is the
  depth texture's second plane (`pair_stencil`); it was dropped before. Blits give corners in pixels (viewport transform off): made clip
  positions in `setVertexBytes`. Unanswered SPI that returned 0 and misled the renderer: readsDepth and its three siblings,
  isComplete, deviceLinearTextureAlignmentBytes; waitUntilComplete really waits in a process that uses OpenGL.
  Test: ProjectRelish `scripts/ios/gl-reference.sh` (Mac), then `gl-test.sh PHONE_IP`.
- 374 (works; ycbcr420.comp): 8-bit 4:2:0 pictures (the camera's preview) are converted 4x2 pixels a thread from whole words of the
  surface: 4 storage reads for 8 pixels instead of 3 for each. The same integers as ycbcr.comp (checked on lavapipe), which still does
  the other formats and planes that do not begin on whole words.
- 373 (works; ycbcr.comp, Texture::ycbcr_gpu): the two-plane YCbCr pictures of 372 are converted by the GPU, in the queue just before
  the encoder that samples them, instead of by the CPU on the thread that replays the compositor's frame (every frame of the camera's
  preview). The kernel (`metal/src/ycbcr.spv`, made from `ycbcr.comp` by glslangValidator) gives the CPU's integers exactly (checked on
  lavapipe for every format); sRGB ones and unimportable memory stay with the CPU. A texture is converted when a command buffer first binds it.
- 372 (works; nmb_encoder_set_buffer, YCbCr in lib.rs): a nil buffer bound to a slot empties it, as in Metal. It was refused, which
  drops the command buffer: Photos binds nil in every frame but its first, so it submitted one frame of about 1,600 and stayed on it,
  black, whatever its textures held (2026-12-24). And a surface with two planes: each plane in a format of its own is a linear
  texture, and both in one of Metal's YCbCr formats (YCBCR8 / YCBCR10 4xx 2P, also as sRGB) an RGB picture the CPU converts, again
  when the surface's seed changes (about 20 ms for a 4 MP photo on a server core). Not done: packed, PQ and extended-range YCbCr.
- 371 (CompressedCopy in nmb.rs, copy_compressed in lib.rs, rg_buffer_cpu_sync): copies between a buffer and an ASTC or
  ETC2 texture. They were refused; Photos copies its small thumbnails (ASTC 4x4, 124x124) into an atlas, by this way when the texture
  is shareable (it was not what made the photos black: 372). The a6xx has no linear image of a compressed texture, so the CPU hands the blocks to gallium, as replaceRegion does;
  bytes in the caller's own pages are read when the copy is encoded (it may unmap them after the commit).
- `build-m5.sh`: `relish-mtltest` (system Metal: today's plugin) and `relish-mtlnative` (UniXNU's frontend linked to
  librelish_nmb.dylib, nothing installed changes), the same program (`tools/m5/relish_mtltest.m`): textured quad, blit,
  completed handler, a quad drawn into an IOSurface, 200 small command buffers. 2026-12-11: native PASS 6/6 (the
  installed Turnip stack fails the IOSurface draw: rows from 6 on come back as zeros, varying run to run). Third
  argument: draws per command buffer (fresh vertex bytes before each). After lowering (below) native is ahead of the
  installed Turnip stack: 1 draw a command buffer 231 us vs 375 us, 50 draws 11.7 us a draw vs 18.7 us.
- PAC lowering: the Kryo 485 has no pointer authentication, so every arm64e PAC branch/return (braa, blraaz, retab, ...)
  in a binary we build traps into the kernel's emulation (osfmk/arm64/sleh.c). build-m4.sh and build-m5.sh run
  relish-shim's `tools/pac/lower-macho.py` on everything they produce, as the system's code and the installed plugin
  were (ProjectRelish docs/arm64e-lowering.md; `LOWER_MACHO=` overrides the path). 2026-12-11: mutex lock+unlock
  765 -> 20 ns, malloc+free 817 -> 30 ns, relish-metalbench 67.4 -> 18.1 ms (2000 dispatches).
- Render encoder dedupe (`metal/src/render.rs`): a draw sends gallium only the bindings, vertex buffers, push
  constants and shader/blend/vertex-layout bind that changed since the encoder's last draw (`RELISH_NO_DEDUPE=1`
  sends everything); the binder reads the encoder's own binding tables (no copy per draw).
- `RELISH_NMB_TIMING=1`: every 200 command buffers, average microseconds of each step from commit to the last
  completion handler, of the replay (render pass, binds, draws, end, commit) and of a draw (binder, vertex layout and
  buffers, shaders, bindings, push constants, bind, gallium draw). Clock reads are kernel calls on the phone (~0.45 us:
  no EL0 timer access with the 24 MHz timebase), so it is off unless set.
- `build-m5.sh` also builds `relish-ubench`: what a clock read, mutex, malloc/free and syscall cost on this kernel.
- `tools/m5/relish_devinfo.m` (`out/m5/relish-devinfo`, build-m5.sh): what the default Metal device answers, one line a
  selector (public and private: limits, features, families, linear alignments, sample counts), for comparing the stock
  driver (`RELISH_METAL=0`) with relish-metal (`RELISH_METAL=1`) on the phone.
- `build-m5-plugin.sh`, `tools/nmbdispatch.py`: `out/m5-plugin/NativeAdrenoMetal.bundle`, UniXNU's plugin with both
  drivers, chosen per process (`RELISH_METAL=1`/`0`, else `/var/local/relish-metal-clients`: one process name a line,
  `*` all, `-NAME` never; an empty list is the stock plugin). A name runs to the end of its line, spaces included
  (`-System Settings`; 2026-12-13: the list used to stop at the first blank, so such a line excluded nothing). Needs a stock UniXNU build of the same frontend sources
  first (`python3 scripts/build-adreno-metal-plugin.py --target macos27`); everything in the bundle is PAC-lowered.
  `tools/m5/install-plugin.sh [PHONE_IP]` puts it on the running phone over SSH (the old bundle is moved to
  /var/local); each process logs the driver it took to `/var/local/relish-metal.log`
- **iOS 27** (2026-12-13): the same driver for the iOS root. `TARGET=ios27` on build-m2.sh, build-m4.sh and
  build-m5-plugin.sh builds for arm64e-apple-ios (UniXNU's `mesa-tu-ios27.cross`, Rust `arm64e-apple-ios`) into their
  own folders (`../build/relish-gpu-ios27`, `out/ios27`, `out/m5-plugin-ios27`), so the macOS build is untouched:
  ```
  cd UNIXNU && python3 scripts/build-adreno-metal-plugin.py --target ios27     # the stock iOS plugin it relinks
  TARGET=ios27 sh build-m4.sh && TARGET=ios27 sh build-m5-plugin.sh
  sh tools/m5/install-plugin-ios.sh [PHONE_IP]                                  # the running iOS root (guac alias)
  ```
  The bundle is the flat iOS layout with the stock build's prime list; the dispatch, client list
  (`/var/local/relish-metal-clients`), switches, shader cache and log are the same files as on macOS. The iOS
  compositor is backboardd (the kernel already treats it as the GPU pool's compositor). For a new root image,
  ProjectRelish `scripts/ios/mkios27root-mac.sh` takes the bundle with `METAL_BUNDLE=.../out/m5-plugin-ios27/NativeAdrenoMetal.bundle`
  and the client list with `RELISH_CLIENTS` (default none).
  A client entry `?NAME` puts NAME on relish-metal with a crash guard (tools/nmbdispatch.py): three starts in a row
  that die within 30 s send it to the stock path, logged, until `/var/local/relish-metal-guard-NAME` is deleted. For
  the iOS compositor (backboardd) and SpringBoard, whose crash loop would leave a dead screen and no way in.
- `tools/m5/relish_sysctl.c` (`relish-sysctl NAME [VALUE]`): reads a sysctl of any size (the iOS root's sysctl(8)
  answers "Cannot allocate memory" for values past its buffer, e.g. kern.sweet_profile's report) and sets string
  ones. Built for the phone's iOS: `xcrun -sdk iphoneos clang -arch arm64e -mios-version-min=27.0 -O2
  tools/m5/relish_sysctl.c -o out/ios27/relish-sysctl && codesign -f -s - out/ios27/relish-sysctl`
- `FD_DARWIN_STATS=1`: per-method call counts and time of the darwin backend, printed at exit
- `tools/symbolize-profile.sh`: the kernel profiler's report (`kern.sweet_profile`) symbolized with the Mac's binary
- `metal/` (Rust, `relish-metal`): the Metal-shaped API (Device, Library, ComputePipelineState, Buffer, CommandQueue,
  CommandBuffer, ComputeCommandEncoder) on metal2vulkan's translator and binder. Plans memoized per binding shape,
  one gallium compute state per specialization, the last instantiation reused while nothing it reads changed, only
  changed bindings sent to gallium
- `BlitCommandEncoder`: copyFromBuffer and fillBuffer on gallium's resource_copy_region / clear_buffer (the a6xx 2D
  engine), range-checked like Metal's validation; texture blits come with textures (M5)
- M5 groundwork, textures: `Texture` (2D, 2D array, 3D; mipmaps; 16 MTLPixelFormats mapped to gallium formats in
  relish_gallium.c), `replace_region` / `get_bytes` through gallium transfers (they wait for GPU work on the texture),
  and the blit encoder's `copy_from_texture`. Kernels on textures: `set_texture` / `set_sampler_state` and
  `SamplerState` (metal2vulkan's sampler mapping -> gallium sampler states, one per way a plan uses it); the plan's
  sampled images, storage images, samplers and combined image samplers become gallium sampler views, shader images
  and sampler states, and relish_gallium.c lowers the shader's texture/sampler/image derefs to those slots
- M5 render, first cut (`metal/src/render.rs`): `RenderPipelineState` from metal2vulkan's vertex and fragment SPIR-V
  (gallium vertex/fragment shaders per plan and specialization, fixed-function state from the pipeline's graphics
  state), `RenderCommandEncoder` on one color attachment (clear or load), vertex/fragment buffers, bytes, textures
  and samplers, `set_viewport` (Metal's y-up clip space flipped as a Vulkan consumer does), `draw_primitives`.
  Then: blending (pipeline color attachments), depth/stencil attachments and `DepthStencilState`, cull mode and
  front-face winding, triangle fill mode, depth clamp, scissor, blend color, stencil reference, indexed draws.
  Vertex descriptors: fixed-function vertex fetch (gallium vertex elements from metal2vulkan's vertex input state,
  per-vertex and per-instance, strides static or per bind; buffers or setVertexBytes).
  Up to 8 color attachments (each its own clear), textures and samplers in fragment functions, indirect draws
  (plain and indexed; the GPU reads the arguments), MSAA (2/4-sample render targets, resolve at the end of the pass).
  Next: IOSurface-backed textures and drawables, then the ObjC Metal frontend on relish-metal (sweetmtl=native)
- `src/gallium/relish_gallium.{h,c}`: the C interface it drives (buffers, SPIR-V compute states, bindings, dispatch,
  buffer copy/fill, flush/fence), M3's lowering
- `tools/m4/relish_metalbench.c` + `metal/src/bench.rs`: self-test (fill, saxpy with setBytes, reverse64, fillb, blit copy, blit fill,
  dispatch -> blit -> dispatch ordering in one command buffer, texture round trips per format and mip, array and 3D
  textures, texture copies, kernels that read(), write() and sample() textures, a cleared render pass, two quads drawn with a constant
  and a varying color, blending, depth testing, culling, an indexed draw, a scissor, a vertex descriptor with instancing, two color
  attachments with a sampled texture, indirect draws, 4x MSAA with resolve) and
  the metalbench loop; `patches/mesa/0007-relish-metalbench-target.patch` adds the target
- `build-m4.sh`: kernels.air, the Rust library for arm64e (cargo +1.98.0 -Z build-std), and
  `out/relish-metalbench-release`
