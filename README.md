# relish-gpu

A native Metal driver for the Adreno 640 (SM8150) built from Mesa parts, to replace today's
NativeAdrenoMetal → metal2vulkan → Vulkan (Turnip) stack. Goal: fewer layers per Metal call (less CPU
per draw), fewer translation bugs, no Vulkan in between.

    Metal API (ObjC frontend, kept from NativeAdrenoMetal)
      -> relish Metal state tracker (Rust, gallium frontend, modelled on Mesa's Rusticl)
      -> gallium freedreno a6xx (Mesa, MIT)          shaders: AIR -> NIR -> ir3
      -> freedreno drm "darwin" backend (new, MIT) -> NativeAdreno IOKit user client (kernel)

See PLAN.md. Status: **M1 passed 2026-12-11** on hotdogg (macOS 27.2): freedreno's drm layer opens the a640 through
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
  reads slot 0). `/var/local/relish-nmb-ssbo32`: storage-buffer loads narrower than 32 bits become 32-bit loads
  (a test; on by default WindowServer drew only black). Constant bytes past the 4 KB inline blocks go through the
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
  `/var/local/relish-nmb-sysmem-where` (diagnostic): its text picks which render passes skip GMEM (fb, notfb, load,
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
  with rows not 64/128/256-byte aligned) is a **shadow texture**: an ordinary texture, the buffer's rows copied in at
  each commit that uses it when the CPU changed them (a hash of the rows), and copied back once the GPU is done when the
  command buffer writes it: a render-pass attachment, a blit's destination (`copyFromTexture:toBuffer:` with such rows
  lands in one), mipmaps, or shader-writable usage.
  **Render pipeline variants**: a binding shape that needs the pipeline compiled under a metal2vulkan variant key
  (`BindingPlan::variant`) gets that variant compiled on first need from the pipeline's kept description
  (`compile_render_variant`), cached per key and per shape, and draws with it.
  **Linked functions** (`MTLLinkedFunctions`, render and compute) are passed to metal2vulkan, which links and inlines
  them.
  **Compute pipeline variants**: a dispatch whose binding shape needs a variant gets the kernel compiled under the
  key's lowering inputs (`VariantKey::lowering_inputs(Stage::Kernel)`) and linked as a compiled stage, cached per key
  and per shape (refused before: every Core Image kernel of iconservicesagent, so System Settings' icons were missing).
  The device profile gives compute 1024 threads a group and 32 KB of shared memory (gallium freedreno's a6xx).
  **metal2vulkan fix needed** (in `metal-work/metal2vulkan`, metal2vulkan-air `canon/static_init.rs` and `canon/fold.rs`):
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
  **Textures over buffers render in sysmem when the tile padding would spill** (patches/mesa/0020): the linear layout
  pads to a multiple of 4 rows for GMEM's 16x4 resolves, and over a buffer those rows are the next bytes, often another
  layer's. The menu bar's 1920x30 strip (a render target over a buffer) had its resolve write 2 rows into its
  neighbour: streaks and stale bands under the menu bar, gone in sysmem. Such a target is now rendered in sysmem only.
  **Shader cache**: ir3's disk cache (Mesa built with `-Dshader-cache=enabled`) in `/var/local/relish-shader-cache`
  (world-writable, made by install-plugin.sh), shared by every process: Core Animation's glass shader (Xghfc, 395k
  words of SPIR-V) took ~13 s in each process, and Safari's GPU process was killed as unresponsive every time.
  Every process shares it: install-plugin.sh makes its index world-writable and its 256 entry folders sticky, and
  Mesa's refusal of a process whose uid and euid differ (WindowServer: 0 and 88) is lifted for this folder
  (patches/mesa/0019).
  It replaces the front end's per-process `~/Library/Caches/org.unixnu.metal/ir3` wherever the process may write the
  shared folder (`RELISH_SHADER_CACHE_DIR` names another); `RELISH_NO_SHADER_CACHE=1` turns it off.
  **Mirrored no-copy buffers**: `newBufferWithBytesNoCopy:` over memory the kernel cannot import (not 4K aligned) is a
  buffer of the GPU's own, the caller's bytes copied in at each commit that uses it and back once the GPU is done;
  `contents` stays the caller's pointer.
  Switches for these, read at each compile (restart WindowServer to apply): `/var/local/relish-nmb-no-link` (each
  stage compiled alone, as before), `relish-nmb-no-undef-zero`, `relish-nmb-no-pntc-tex7`.
  `RELISH_NMB_BINDINGS=1` (a process's environment, e.g. relish-replay's) logs each render plan's gallium slots and
  each buffer applied (slot, constant or storage buffer, index, offset, range).
  **Capture and replay** (debug): `all` in `/var/local/relish-nmb-capture` captures the first draw of every distinct
  pipeline (up to 32 captures and 512 MB a process, in /tmp/relish-capture-PID-N), `wide[:N]` the first draw of every pipeline, target size and scissor (up to N, default 128, and 1 GB), a name filter `a|b|c[:N]` the draws whose pipeline names any of them (with `:N`, the first of each pipeline, target size and scissor, up to N), and `tools/m5/replay-all.sh [LIB_DIR [PREFIX]]` on the phone replays each (or those of one process, PREFIX `182-`) on both drivers and
  prints whether the pictures match (`relish-replay --compare OTHER.raw`). with `/var/local/relish-nmb-capture` present (its text a fragment-function name to
  match, empty for `Xghc`), the first matching draws (up to 3 a process) are written to /tmp/relish-capture-N
  (pipeline, every binding's contents, viewport, scissor, raster state, the draw); `tools/m5/relish_replay.m`
  (`out/m5/relish-replay`, build-m5.sh) draws one again through the Metal API on either driver (`RELISH_METAL=1` or
  `0`) into a cleared target (`--load-pattern`: the target starts as a known pattern and the pass loads it, so a lossy tile restore/resolve shows outside the draw; `--linear-target`: the target is a texture over a shared buffer, as WindowServer's framebuffers are; (a capture that names no library file, made with dump-libs off, takes the first relish-lib-*.metallib in LIB_DIR that has the function; every other color attachment and the depth-stencil the pipeline declares get cleared textures of their own, as Metal requires; only color 0 is read back) and writes it as a PPM with statistics. The library comes from `-dump-libs`. (the kernel gets the work at the completion thread's first fence wait;
  `RELISH_NMB_SUBMIT_NOW=1` or `/var/local/relish-nmb-submit-now` submits before commit returns)
  (one gallium context, Metal's any-thread encoding); a completion thread waits on the fences and runs the handlers
  outside the driver lock; imported memory (IOSurfaces, no-copy buffers) is flushed from the CPU caches at commit and
  completion; compiled render shaders are shared device-wide by every pipeline of the same code (WindowServer remakes
  pipelines; one 1.5 MB fragment shader cost ~15 s of compile each time) (only the pages still mapped: memory its owner unmapped first is skipped and noted, not a crash). `patches/mesa/0015-relish-nmb-dylib.patch`: librelish_nmb.dylib (only nmb_* exported). Its Rust is made
  safe for arm64e platform processes by `tools/m5/relish_pac.c` (PAC trampolines and signing wrappers),
  `tools/m5/pac-rewrite.py` and the import renames in build-m4.sh. `RELISH_NMB_DEBUG=1`: passes, textures, refusals.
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
  `*` all, `-NAME` never; an empty list is the stock plugin). Needs a stock UniXNU build of the same frontend sources
  first (`python3 scripts/build-adreno-metal-plugin.py --target macos27`); everything in the bundle is PAC-lowered.
  `tools/m5/install-plugin.sh [PHONE_IP]` puts it on the running phone over SSH (the old bundle is moved to
  /var/local); each process logs the driver it took to `/var/local/relish-metal.log`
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
