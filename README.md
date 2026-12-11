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
a barrier) translated by metal2vulkan, through spirv_to_nir and gallium freedreno: 4096/4096 each. Next: M4.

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
