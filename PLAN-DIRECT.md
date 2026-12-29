# A direct path for render encoders (design, 2026-12-28; nothing of it is built)

PLAN-NATIVE phase 2, item 4. **Do not start before phase 0 says how much of backboardd's render thread is spent in our draws.** What is known now: that thread spent 2.0 s of CPU in 261 late frames (hitch 1226-130900), and the
functions named most are Core Animation's own, malloc and madvise, and IOKit calls. How much of it is per draw is **not known**. Rule: under 15 % of the thread, the lock and the allocations (items 2 and 3) come first.

## What a draw costs today
1. metal/src/render.rs `draw` (1200): finds what changed since the last draw, for each buffer, texture and sampler, and binds it through gallium.
2. freedreno_draw.c `fd_draw_vbo` (296), `batch_draw_tracking` (217): notes every resource of the draw under the screen lock when anything bound has changed, which is nearly every draw of Core Animation's.
3. a6xx/fd6_draw.cc `draw_vbos` (312): the shader variant looked up by a hash of its key (`ir3_cache_lookup`, 286).
4. a6xx/fd6_emit.cc `fd6_emit_3d_state` (571): a new command object for each changed group (vertex buffers, constants, scissor, viewport), and `fd6_texture_state` (fd6_texture.cc 836): a hash over all 32 texture and sampler
   numbers of a stage (264 bytes since 0047 and 0048), under the screen lock.
Pipeline, blend, rasterizer, depth and vertex layout are already baked command objects in gallium. The gain is in 2, 3 and the texture part of 4, not in "baking the pipeline".

## The idea
Our own draw function inside freedreno's batch, not beside it. Batches, tiling, the binning pass, loads, stores, resolves, submits and fences stay freedreno's; only what goes into the batch's draw ring for one draw is ours. A pass can then
mix both kinds of draws, any draw can go the old way, and nothing about ordering or GMEM is new.

- **Per pipeline, once** (and per target format, sample count and raster state: the shader key): the variant and its state groups, kept in our RenderInner. No lookup per draw.
- **Per texture, once:** its 16-dword descriptor, made with the Metal texture view and thrown away when its memory changes (fd_resource seqno). Per draw the descriptors of its textures are copied into one small block. No cache, no hash, no lock.
- **Per draw:** vertex buffer addresses, uniform buffer addresses and the push block, the texture block, scissor if changed, the draw packet. Written straight into a ring, as CP_SET_DRAW_STATE groups, so that the binning pass skips what it skips now.
- **Per pass:** each resource noted for the batch once, by a mark on our own object (batch number), instead of at every change.

## Which draws first
Core Animation's draws in 21,084 passes of backboardd into screen-sized targets (glass logs of 2026-12-28, passes without glass fills):

| fragment function | share | adds up to |
|---|---|---|
| TimgXhfn_Isrc | 18 % | 18 % |
| TimgXhf_Ialp | 10 % | 28 % |
| Xhf (a colour) | 7.5 % | 35 % |
| TimgBvcmXhf_Ialp | 7 % | 43 % |
| TcimXhf_Ialp, TvcmXhf_Isrc, TcimXhfn_Isrc | 14 % | 56 % |

The path takes a draw when all of this holds, else the old way: indexed or plain triangles, one instance, no depth or stencil, one colour target without MSAA, no framebuffer fetch, no storage buffers or images, at most 4 textures, no OpenGL
state, no query. That is all of the table but the ones that read the target back. 39 % of these passes have one or two draws: for them the pass itself costs more than its draws, and this path does not help.

## Steps, each a build of its own
1. **Measure** (phase 0): `/var/local/relish-nmb-frametimes-phases` in backboardd while scrolling the Home Screen; the share of `gallium draw`, `bindings` and `native textures`.
2. **Compare first, draw later.** On the Mac: the offline tool's fake device (tools/offline/fake_iokit.c) receives the finished command streams. A checker follows CP_SET_DRAW_STATE and register writes and prints the state each draw really has.
   Both paths over the same passes (relish-smoke, plugin-smoke, captured draws) must give the same registers and descriptors. This finds most mistakes without a phone.
3. Descriptors kept on our textures, used by the old path too (`fd6_texture_state` replaced). Small, and useful alone.
4. The pipeline's groups kept in RenderInner; the path for Xhf (no texture), then for one texture.
5. The rest of the table. Switch: `/var/local/relish-nmb-no-direct`. On the phone each step is compared with the old path by drawing a pass twice (as `gmem-check` does) before it is the only one.
6. Encode as recorded: today commands are kept in a list and replayed. With 3 to 5 in place the recording thread can write them itself; that is a change of its own (locks: PLAN-NATIVE phase 2, 2).

Stop after any step whose recording shows no gain. What could go wrong: a texture written in the pass before it is sampled (the per-pass mark must still order the batches), a memory swap under a kept descriptor (aliased heaps, shadows:
nmb.rs), and the shader key's hidden inputs (point size, clip planes, sRGB).
