# Liquid Glass loses its frosting after landscape: suspects (2026-12-28, by reading and replaying on the Mac; no phone)

**What is wrong in the picture: the tint is missing.** The wrong fills are 8 to 11 steps darker on every channel, evenly. Capture 1228-0648 was replayed on this Mac's GPU with one input changed at a time:

| changed | dock (capture 15), mean b g r |
|---|---|
| `face_opacity` (half at byte 182 of fragment buffer 1) 1 -> 0 | -11.7 -12.4 -12.4, even over the whole area |
| the rest of buffer 1, buffer 9, one field at a time | the tint's matrix (face_cm0-2) apart, 0 to -0.7 |
| shape picture: distances x0.33 to x3, cut off, shifted by 4; directions 0 or reversed | -2 to +17, at the edges only |
| shape picture: opacity below 1 | the glass shows what is behind it, no even darkening |
| the blurred background black | other colours, no even darkening |

Computed for the folders' colours, a tint left out gives 7.9 / 8.5 / 8.7 steps; the log has 9 / 8 / 8 (74 60 55 -> 65 52 47). So the shape picture, long suspected, is not it.

**A correction.** "iOS sends the same settings before and after" (TODO, from 400's log) was never shown. 400 stopped recording settings after 1,500 (13:24:58.738); the first wrong fill is of 13:24:59.627. No wrong fill's settings are in any log.
401 records 6,000. `glass-log.sh` now prints, for every large piece of glass, what was asked and what was drawn.

## Suspects, and what the log would show for each
1. **iOS asks for clear glass** (`face_opacity` 0 comes from the layer's settings, SpringBoard's side): `asked opacity 0.00`, drawn dark. Then the driver draws what it is told, and the question is what SpringBoard or Core Animation learned in
   landscape: the answers of our device and of the display (NativeBridgeMetalFrontend.mm rotatedTextureOnSurface, 2263), not the shaders. A respring restarts both processes, so it fits all that is known.
2. **The driver reads another place** (metal/src/render.rs, the constant buffers: base rounded down to 64 bytes, the rest in the push block; relish_gallium.c rg_set_cbuf, rg_air_remap): `asked opacity 1.00`, drawn dark. Then compare `glass-draw`'s
   `f1:ADDRESS+OFFSET` of right and wrong ones: offset mod 64, and whether the buffer is another. Against it: the computed fills use the same path and stay right.
3. **The settings change after the draw was encoded** (Core Animation reuses its buffer too early, a completion told too soon): `CHANGED` in the glass-end lines.
4. **Another pipeline** (render.rs OwnAsk's key, shared shader copies): `asked opacity 1.00`, drawn dark, and another `pipe` in glass-draw than while it was right.
5. **The two images** (glass-snap's tex3, tex4): only if 1 to 4 show nothing. Compare the pictures of a right and a wrong one.

No fix was made: with 1 and 2 the fix is in different programs.

## 2026-12-28, night: the shaders are cleared
The recorded glass_background, glass_foreground and blur functions, with the constants iOS made them with, give the same colors as on this Mac's GPU for the same inputs (tools/offline/pixels; README, above 416). One variant (sdf_re) is off by 2/255 in one of four
sets. So the missing tint is not made by our compiler's front half. What is left: what the shaders are given (uniforms, the textures and their contents, which variant is asked for), blending and the target's format, and ir3's last step.

**Also cleared, the same night:** the vertex functions (69 recorded ones, same numbers as Metal's), and the binding of buffers, offsets, setBytes and textures up to freedreno's state (tools/offline/fuzz.sh, 282,000 random draws; suspect 2 above). 422's
clamping is in uber_fragment but in none of the glass functions, so it is not expected to change the tint. Left: suspects 1 and 3 to 5, and freedreno's own command writing. The log of a wrong fill (`glass-log.sh`) decides between them.

# Glass wrong while in landscape (2026-12-29, photos of three apps)
Another bug than the missing tint above: that one stays after landscape, this one is there during it.
- **Seen:** Minecraft's network alert: the panel is blurred, its buttons show a sharp strip of the game. Control Center: the AirPlay button has dark square corners, Not Playing a sharp piece of the background. Geometry Dash's alert: a sharp piece of another button in "Remind Me Later".
- **434** (sysmem instead of GMEM for the landscape picture): no change. Tiles are not the cause.
- **Safari's photo with 434 decided it:** its top bar shows "Suggestions" turned by 90 degrees. The blur reads the screen on its side.
- **Cause** (QuartzCore 27.2, 24B119): MetalContext::get_surface asks for the screen's texture with rotation 3 when the display is turned (surface flag 0x400). update_projection_matrix then swaps x and y, so drawing comes out landscape, while the surface's own bounds,
  and with them every texture coordinate for reading it, stay upright. On Apple's GPU the stored picture is upright. Ours (rotatedTextureOnSurface) is landscape until the turning pass at the end, so each read in between is sideways.
- **436**: get_surface never asks for the rotation (what it does with framebuffer compression). README, above 433.
- **436 works** (owner, 2026-12-29). Open: is the missing tint after landscape gone too?
