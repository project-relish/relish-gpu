# Native Metal driver: plan (2026-12-11)

## Why gallium freedreno
- Mesa's gallium freedreno a6xx is a complete driver without Vulkan: state emission, resources, UBWC, blits,
  compute, queries, all on ir3. Turnip shares the same lower layers but wraps them in Vulkan objects.
- A new API on gallium is a known pattern: Rusticl (OpenCL, Rust, ~11k lines core) is the model.
- Mesa tree: metal-work/turnip/mesa (26.2.0-devel 85fda3b, our ir3 patches) so shader output matches Turnip's.

## What we already have
- AIR reader: metal2vulkan-air (metallib container, bitcode, typed IR, AIR metadata, intrinsics)
- Kernel interface + a working userland client for it: Turnip's tu_knl_darwin.cc (1110 lines, MIT, BO alloc/map/
  import, submit, fences, the 'NTNL' tunnel for sandboxed processes)
- The ObjC Metal frontend and IOSurface/display glue: NativeAdrenoMetal (NativeBridgeMetalFrontend.mm)

## Milestones (each one testable on its own; the current stack keeps running until M5)
- M1  freedreno drm "darwin" backend: src/freedreno/drm/darwin/ (fd_device/fd_bo/fd_pipe/fd_submit on the
      NativeAdreno user client; modelled on drm/virtio (client-chosen GPU addresses) and tu_knl_darwin.cc).
      Test: a command-line tool on the phone opens the GPU, allocates/maps a BO, submits a CP_MEM_WRITE and waits.
      DONE 2026-12-11 (tools/m1test: PASS, 16/16 words; ABI 2 accepted, as macOS boots with sweetmtl=3).
- M2  gallium freedreno screen on the darwin backend, built for macOS arm64 (-Dgallium-drivers=freedreno
      -Dfreedreno-kmds=darwin). Test: pipe_screen create, resource_create, a compute shader built with nir_builder
      fills a buffer (launch_grid), map and check. First real GPU work through gallium.
      DONE 2026-12-11 (relish-m2test: PASS, 4096/4096; needed driconf options, the glsl type singleton, and a u_trace
      fence fix for non-futex platforms).
- M3  Metal compute kernels through gallium, shaders via metal2vulkan's AIR -> SPIR-V and Mesa's spirv_to_nir (the
      same path lavapipe uses for Vulkan on gallium). metal2vulkan already handles Metal's semantics (argument tables,
      precision, refusals) and its binding plan; the native driver's CPU win is in the API layers, not the one-time
      shader translation, so a direct AIR -> NIR front end is later and optional. m3prep (Rust, on the Mac) writes a
      bundle per kernel (SPIR-V, set/binding -> Metal buffer slot, push constants, specialization, group counts);
      m3run (on the phone) lowers it to gallium's model and checks the results.
      DONE 2026-12-11 (fill, saxpy, reverse64: PASS).
- M4  [compute + buffer blits running 2026-12-11; textures with M5] Metal state tracker, compute + blit: MTLDevice/queue/command buffer/compute + blit encoders/buffers/textures
      on pipe_context. Test tool runs Metal compute programs on it.
- M5  [render encoder passing 2026-12-11: pipelines, blending, depth/stencil, MRT, FS textures, indirect, MSAA; IOSurface textures passing; UniXNU's Objective-C frontend runs on relish-metal through the nmb_* interface (relish-mtlnative 6/6, IOSurface draw included); next: per-command-buffer cost, the plugin with both drivers per process, then WindowServer] Render: render pipelines (vertex/fragment AIR -> NIR), render encoders, IOSurface textures, drawables.
      Plug into NativeAdrenoMetal's frontend behind a switch (sweetmtl=native) so WindowServer can try it.
- M6  Argument buffers, heaps, events/fences, indirect commands, tessellation as needed; iOS apps and games.

## First measurements to keep
- CPU per draw today (kernel profiler on WindowServer, `kern.sweet_profile`), to compare at M5.

## Risks
- Gallium's GL-shaped state vs Metal (argument buffers, heaps, explicit memory): Rusticl shows compute is fine;
  render needs care (Zink and d3d12 drivers show the other direction works).
- freedreno assumes Linux in places (dma-buf, sync_file, os_* helpers); the Turnip darwin port already solved
  most of these (mesa-darwin-os-misc-sysctl.patch etc.).

## Per-command-buffer cost (profile 2026-12-11, relish-metalbench, 1 dispatch per command buffer, after 0008)

CPU of one command buffer, by share of samples: freedreno batch creation 25% (submit object, two ring BOs from the
ring heap, resource set and BO hash tables, subpass); first launch_grid in the batch 12% (full a6xx compute state
emitted again) + resource tracking 5%; flush 15% (render_sysmem: sysmem prep and state restore, ring finalize, BO
list building through the submit's hash tables); kernel Submit 11% (~12 µs); fence wait 19%; the Rust frontend ~1%.
Next, as freedreno patches, each measured on its own:
1. reuse ring BOs per context (a small free list checked against the last fence) instead of heap alloc/free per batch
2. size the submit's BO and suballoc hash tables once and clear them (no create/destroy per submit)
3. compute-only batches: skip the sysmem render prep that only draws need (keep the state restore: the GPU is shared
   with WindowServer's Turnip contexts, so state is not preserved between our submits)
4. see whether the fence wait spins (fd_pipe_fence_finish samples while the GPU runs): wait in the kernel instead

Done: 1 = patch 0010, 2 = patch 0009. 3: already so upstream (fd6_emit_sysmem_prep returns before the draw-only setup
for nondraw batches; what remains is the state restore, which stays). 4: no spin. The "wait" samples are freedreno's
deferred submit: submits are held for merging and the kernel Submit runs when the fence is first waited on, so the
fence wait carries the flush_submit_list + Submit cost, and darwin_wait_kfence sleeps in the kernel.

## Device profile

relish-metal compiles for metal2vulkan's Vulkan 1.2 floor profile (vk12-floor.json, embedded), which lists no
depth/stencil attachment formats; `add_a6xx_formats` adds the depth/stencil formats freedreno supports. To do: an
Adreno 640 profile of its own (the real format table and limits, from gallium's is_format_supported / caps, or a
Turnip vulkaninfo profile captured once), so metal2vulkan plans for what the a640 actually has.

## Draw cost (relish-mtlnative, 2026-12-11)

Before: native 190 us a draw at 50 draws a command buffer, Turnip 20.7. Three steps, each measured:
1. render encoder dedupe (only changed state to gallium): 209.5 -> 101.4 us a draw
2. no per-draw copy of the binding tables, no getenv per draw: 101.4 -> 95.0
3. RELISH_NMB_TIMING showed every step of a draw costing microseconds, even a 4-number compare; relish-ubench showed
   every libsystem call from our binaries costing ~0.75 us: they were never PAC-lowered (the plugin and Turnip were),
   so each stub branch and return trapped into the kernel's emulation. Lowered in build-m4/m5: 95.0 -> 11.7 us a
   draw (Turnip 18.7); 1 draw a command buffer 231 us (Turnip 375); relish-metalbench 3.7x faster.
Still a kernel call: clock reads (mach_absolute_time ~0.45 us; EL0 has no timer access with the 24 MHz timebase).
