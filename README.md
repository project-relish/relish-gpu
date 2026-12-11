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

## M1: freedreno's drm layer on Darwin

- `src/freedreno/drm/darwin/`: the backend (device, BOs, pipe, submits) on the NativeAdreno IOKit user client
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
  Metal frontend (drivers/AdrenoMetal/bridge/NativeMetalObjects.h; 111 of its 234 entry points, the rest refuse and say
  so once: `metal/src/nmb_stubs.rs`, generated by `tools/nmbstubs.py`). Command buffers record and replay at commit
  (one gallium context, Metal's any-thread encoding); a completion thread waits on the fences and runs the handlers
  outside the driver lock; imported memory (IOSurfaces, no-copy buffers) is flushed from the CPU caches at commit and
  completion. `patches/mesa/0015-relish-nmb-dylib.patch`: librelish_nmb.dylib (only nmb_* exported). Its Rust is made
  safe for arm64e platform processes by `tools/m5/relish_pac.c` (PAC trampolines and signing wrappers),
  `tools/m5/pac-rewrite.py` and the import renames in build-m4.sh. `RELISH_NMB_DEBUG=1`: passes, textures, refusals.
- `build-m5.sh`: `relish-mtltest` (system Metal: today's plugin) and `relish-mtlnative` (UniXNU's frontend linked to
  librelish_nmb.dylib, nothing installed changes), the same program (`tools/m5/relish_mtltest.m`): textured quad, blit,
  completed handler, a quad drawn into an IOSurface, 200 small command buffers. 2026-12-11: native PASS 6/6 (the
  installed Turnip stack fails the IOSurface draw: rows from 6 on come back as zeros, varying run to run). Native
  ~945 us a command buffer against Turnip's ~420-550 (not tuned yet).
- `build-m5-plugin.sh`, `tools/nmbdispatch.py`: a NativeAdrenoMetal.bundle with both drivers, chosen per process
  (`/var/local/relish-metal-clients`, `RELISH_METAL=1`); needs a stock UniXNU build of the same frontend sources (the
  installed Nov 23 build has no matching commit), so not built yet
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
