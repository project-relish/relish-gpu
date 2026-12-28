# AIR frontend (src/compiler/air)

Darwin on redwood's AIR (Metal bitcode) → NIR frontend, MIT ("Copyright © 2026 Darwin on redwood
contributors", SPDX headers kept in every file), from ios-redfin `phone/hmetal/mesa/air` at
96c45b3b67bb770dd0600f481a922e99138027d7. It was written against Mesa 25.0.7; relish builds Mesa 26.2.

Ported to Mesa 26.2 (the whole change is `PORTING-mesa26.diff`, against the files as copied):
- `gl_shader_stage` → `mesa_shader_stage`, `gl_shader_stage_name` → `mesa_shader_stage_name`
- `def->parent_instr` → `nir_def_instr(def)`
- `nir_eval_const_opcode` takes a poison mask (NULL here)
- `nir_shader_create` has no `si` argument
- `nir_block_create` takes the function impl
- `nir_builder.exact` → `fp_math_ctrl` (`nir_fp_exact` / `nir_fp_fast_math`)
- `nir_ffma` → `nir_ffma_weak`: in Mesa 26 `ffma` is a strictly fused multiply-add, which ir3 has no instruction for
  ("Unhandled ALU op: ffma"); `ffma_weak` is what `ffma` meant in 25.0.7 (fused or not, the backend's choice)

build-m2.sh copies this folder to `$TREE/src/compiler/air`; patches/mesa/0030 adds `subdir('air')` and links
`idep_air` into relish-metalbench and relish_nmb. air2nir.c and air_run.c are the upstream tools, not built.

## relish additions

- 376 (air_to_nir.c): a position, point size or depth output is a 32-bit float whatever AIR's type (OpenGL ES's mediump gl_PointSize
  is a half; the rasterizer read it as a float and drew no points).
- 375 (air_intrinsics.c): `air.mod` is GLSL's `mod` (only OpenGL ES's shaders have it; it was taken for Metal's `fmod`, which differs
  for operands of unlike sign), `air.projective_coordinates` divides by the last component.
- 327 (air_intrinsics.c, air_private.h): `air.get_read_sampler` returns a marker sampler (`AIR_READ_SAMPLER`), and a
  texture read whose third operand is a sampler takes the iOS 27 shape (texture, read sampler, coordinate[, layer],
  offset, level or sample, access); a non-zero offset is added to the fetch. Another sampler in that place is refused.
