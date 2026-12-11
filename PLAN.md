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
- M3  AIR -> NIR for compute kernels (Rust, on metal2vulkan-air's typed IR, through a small C shim over
      nir_builder). Test: real metallib compute kernels, results compared with the current stack.
- M4  Metal state tracker, compute + blit: MTLDevice/queue/command buffer/compute + blit encoders/buffers/textures
      on pipe_context. Test tool runs Metal compute programs on it.
- M5  Render: render pipelines (vertex/fragment AIR -> NIR), render encoders, IOSurface textures, drawables.
      Plug into NativeAdrenoMetal's frontend behind a switch (sweetmtl=native) so WindowServer can try it.
- M6  Argument buffers, heaps, events/fences, indirect commands, tessellation as needed; iOS apps and games.

## First measurements to keep
- CPU per draw today (kernel profiler on WindowServer, `kern.sweet_profile`), to compare at M5.

## Risks
- Gallium's GL-shaped state vs Metal (argument buffers, heaps, explicit memory): Rusticl shows compute is fine;
  render needs care (Zink and d3d12 drivers show the other direction works).
- freedreno assumes Linux in places (dma-buf, sync_file, os_* helpers); the Turnip darwin port already solved
  most of these (mesa-darwin-os-misc-sysctl.patch etc.).
