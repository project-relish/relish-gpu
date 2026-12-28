//! relish-metalbench: the M4 check and benchmark of this crate on the phone.
//!   relish-metalbench KERNELS.air [dispatches] [per-command-buffer]      (re-runnable)
//! First a self-test through the Metal-shaped API (tools/m3/kernels.metal: fill, saxpy with setBytes, reverse64 with
//! threadgroup memory, fillb), then the same loop as tools/m4/metalbench.m (per dispatch: setComputePipelineState +
//! setBuffer + setBytes + dispatchThreads; commit and wait per command buffer) so the numbers compare line for line.
use std::ffi::{c_char, c_int, CStr};
use std::time::Instant;

use crate::{pixel_format as pf, VertexAttribute, VertexDescriptor, VertexLayout, Blend, CullMode, DepthAttachment, DepthStencilDescriptor, IndexType, ColorAttachment, LoadAction, PrimitiveType, RenderPassDescriptor, RenderPipelineDescriptor, SamplerDescriptor, USAGE_RENDER_TARGET, USAGE_SHADER_READ, USAGE_SHADER_WRITE, Buffer, CommandBufferStatus, Device, Library, Region, Result, TextureDescriptor, TextureType};

fn u32s(b: &Buffer) -> Vec<u32> {
    b.as_slice().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn f32s(b: &Buffer) -> Vec<f32> {
    b.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn write<T: Copy>(b: &Buffer, v: &[T]) {
    let n = std::mem::size_of_val(v).min(b.length() as usize);
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.contents(), n) }
}

/// Distinct texel contents for a w x h image of `fmt`: integers for the normalized formats, finite values for the
/// float ones (so no copy path can canonicalize a NaN and fail the comparison for the wrong reason).
fn texels(fmt: u32, w: u32, h: u32, salt: u32) -> Vec<u8> {
    let n = (w * h) as usize;
    let mut out = Vec::new();
    for i in 0..n {
        let k = (i as u32).wrapping_mul(2654435761).wrapping_add(salt.wrapping_mul(97));
        match fmt {
            pf::R32_FLOAT => out.extend_from_slice(&((k % 100000) as f32 * 0.25).to_le_bytes()),
            pf::RGBA32_FLOAT => {
                for c in 0..4 {
                    out.extend_from_slice(&(((k >> c) % 4096) as f32 - 2048.0).to_le_bytes());
                }
            }
            pf::RGBA16_FLOAT => {
                for c in 0..4u32 {
                    // halves in [1, 2): exponent 15, a 10-bit mantissa
                    out.extend_from_slice(&(0x3c00u16 | ((k >> (c * 3)) & 0x3ff) as u16).to_le_bytes());
                }
            }
            pf::R8_UNORM => out.push(k as u8),
            _ => out.extend_from_slice(&k.to_le_bytes()),
        }
    }
    out
}

fn selftest(dev: &Device, lib: &Library) -> Result<bool> {
    const N: u32 = 4096;
    let queue = dev.new_command_queue();
    let mut all = true;
    let mut report = |name: &str, good: usize, total: usize, ms: f64| {
        println!("relish-metalbench: selftest {name:<9} {good}/{total} right ({ms:.1} ms with pipeline): {}",
                 if good == total { "PASS" } else { "FAIL" });
        all &= good == total;
    };

    // fill: one storage buffer
    let t = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "fill")?;
    let out = dev.new_buffer(N as u64 * 4)?;
    let mut cb = queue.command_buffer();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(&out, 0, 0);
    enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let good = u32s(&out).iter().enumerate().filter(|(i, &v)| v == 0xcafe0000 + *i as u32).count();
    report("fill", good, N as usize, t.elapsed().as_secs_f64() * 1e3);

    // saxpy: a = 3 by setBytes (a constant buffer from inline bytes)
    let t = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "saxpy")?;
    let x = dev.new_buffer(N as u64 * 4)?;
    let y = dev.new_buffer(N as u64 * 4)?;
    let (xs, ys): (Vec<f32>, Vec<f32>) = ((0..N).map(|i| i as f32).collect(), (0..N).map(|i| 2.0 * i as f32).collect());
    write(&x, &xs[..]);
    write(&y, &ys[..]);
    let mut cb = queue.command_buffer();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(&x, 0, 0);
    enc.set_buffer(&y, 0, 1);
    enc.set_bytes(&3.0f32.to_le_bytes(), 2);
    enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let good = f32s(&y).iter().enumerate().filter(|(i, &v)| v == 5.0 * *i as f32).count();
    report("saxpy", good, N as usize, t.elapsed().as_secs_f64() * 1e3);

    // reverse64: threadgroup memory and a barrier
    let t = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "reverse64")?;
    let data = dev.new_buffer(N as u64 * 4)?;
    let ds: Vec<u32> = (0..N).collect();
    write(&data, &ds[..]);
    let mut cb = queue.command_buffer();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(&data, 0, 0);
    enc.set_threadgroup_memory_length(64 * 4, 0);
    enc.dispatch_threadgroups([N / 64, 1, 1], [64, 1, 1]);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let good = u32s(&data).iter().enumerate().filter(|(i, &v)| v == (*i as u32 / 64) * 64 + 63 - *i as u32 % 64).count();
    report("reverse64", good, N as usize, t.elapsed().as_secs_f64() * 1e3);

    // fillb: two dispatches in one encoder, the setBytes value changed between them (same length: no re-plan)
    let t = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "fillb")?;
    let a = dev.new_buffer(N as u64 * 4)?;
    let b = dev.new_buffer(N as u64 * 4)?;
    let mut cb = queue.command_buffer();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(&a, 0, 0);
    enc.set_bytes(&0x1000_0000u32.to_le_bytes(), 1);
    enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
    enc.set_buffer(&b, 0, 0);
    enc.set_bytes(&0x2000_0000u32.to_le_bytes(), 1);
    enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let good = u32s(&a).iter().enumerate().filter(|(i, &v)| v == 0x1000_0000 + *i as u32).count()
        + u32s(&b).iter().enumerate().filter(|(i, &v)| v == 0x2000_0000 + *i as u32).count();
    report("fillb", good, 2 * N as usize, t.elapsed().as_secs_f64() * 1e3);

    // blit copy: a window of one buffer into another at other offsets; the bytes around it stay as they were
    let t = Instant::now();
    let src = dev.new_buffer(64 * 1024)?;
    let dst = dev.new_buffer(64 * 1024)?;
    let pattern: Vec<u8> = (0..64 * 1024u32).map(|i| (i * 7 + 3) as u8).collect();
    write(&src, &pattern[..]);
    write(&dst, &vec![0x5au8; 64 * 1024][..]);
    let (so, d_o, len) = (256usize, 1024usize, 40_000usize);
    let mut cb = queue.command_buffer();
    let mut blit = cb.blit_command_encoder();
    blit.copy_from_buffer(&src, so as u64, &dst, d_o as u64, len as u64);
    blit.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let d = dst.as_slice();
    let good = (0..d.len())
        .filter(|&i| d[i] == if i >= d_o && i < d_o + len { pattern[i - d_o + so] } else { 0x5a })
        .count();
    report("blitcopy", good, d.len(), t.elapsed().as_secs_f64() * 1e3);

    // blit fill: an aligned range (the 2D engine) and an odd one (freedreno's fallback)
    let t = Instant::now();
    let buf = dev.new_buffer(16 * 1024)?;
    let mut cb = queue.command_buffer();
    let mut blit = cb.blit_command_encoder();
    blit.fill_buffer(&buf, 4096..12288, 0xab);
    blit.fill_buffer(&buf, 13..1001, 0xcd);
    blit.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let d = buf.as_slice();
    let good = (0..d.len())
        .filter(|&i| d[i] == if (4096..12288).contains(&i) { 0xab } else if (13..1001).contains(&i) { 0xcd } else { 0 })
        .count();
    report("blitfill", good, d.len(), t.elapsed().as_secs_f64() * 1e3);

    // ordering in one command buffer: dispatch writes A, blit copies A to B, dispatch overwrites A. B must hold the
    // first values (the copy waits for the dispatch) and A the second (the dispatch waits for the copy)
    let t = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "fillb")?;
    let a = dev.new_buffer(N as u64 * 4)?;
    let b = dev.new_buffer(N as u64 * 4)?;
    let mut cb = queue.command_buffer();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(&a, 0, 0);
    enc.set_bytes(&0x3000_0000u32.to_le_bytes(), 1);
    enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
    enc.end_encoding();
    let mut blit = cb.blit_command_encoder();
    blit.copy_from_buffer(&a, 0, &b, 0, N as u64 * 4);
    blit.end_encoding();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(&a, 0, 0);
    enc.set_bytes(&0x4000_0000u32.to_le_bytes(), 1);
    enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let good = u32s(&b).iter().enumerate().filter(|(i, &v)| v == 0x3000_0000 + *i as u32).count()
        + u32s(&a).iter().enumerate().filter(|(i, &v)| v == 0x4000_0000 + *i as u32).count();
    report("ordering", good, 2 * N as usize, t.elapsed().as_secs_f64() * 1e3);

    // textures (M5 groundwork): replaceRegion / getBytes round trips, per format, odd sizes (row pitch) and mips
    let t = Instant::now();
    let (mut good, mut total) = (0usize, 0usize);
    for &fmt in &[pf::RGBA8_UNORM, pf::BGRA8_UNORM, pf::R32_FLOAT, pf::RGBA16_FLOAT, pf::R8_UNORM, pf::RGBA32_FLOAT] {
        let tex = dev.new_texture(&TextureDescriptor::new_2d(fmt, 67, 45, true))?;
        let bpp = tex.bytes_per_pixel() as usize;
        for level in 0..3u32 {
            let [w, h, _] = tex.level_size(level);
            let data = texels(fmt, w, h, level);
            let row = w as usize * bpp;
            tex.replace_region(Region::new_2d(0, 0, w, h), level, 0, &data, row as u32, 0)?;
            let mut back = vec![0u8; data.len()];
            tex.get_bytes(&mut back, row as u32, 0, Region::new_2d(0, 0, w, h), level, 0)?;
            good += back.iter().zip(&data).filter(|(a, b)| a == b).count();
            total += data.len();
        }
        // a sub-region of level 0, from a source with a wider row pitch than the region
        let (sx, sy, sw, sh) = (5u32, 7u32, 20u32, 11u32);
        let pitch = (sw as usize + 3) * bpp;
        let mut sub = vec![0u8; pitch * sh as usize];
        for y in 0..sh as usize {
            for x in 0..sw as usize {
                let v = texels(fmt, 1, 1, 100 + (y * 31 + x) as u32);
                sub[y * pitch + x * bpp..][..bpp].copy_from_slice(&v);
            }
        }
        tex.replace_region(Region::new_2d(sx, sy, sw, sh), 0, 0, &sub, pitch as u32, 0)?;
        let mut back = vec![0u8; pitch * sh as usize];
        tex.get_bytes(&mut back, pitch as u32, 0, Region::new_2d(sx, sy, sw, sh), 0, 0)?;
        for y in 0..sh as usize {
            let a = &back[y * pitch..][..sw as usize * bpp];
            let b = &sub[y * pitch..][..sw as usize * bpp];
            good += a.iter().zip(b).filter(|(p, q)| p == q).count();
            total += a.len();
        }
    }
    report("texrw", good, total, t.elapsed().as_secs_f64() * 1e3);

    // a 2D array (each slice its own contents) and a 3D texture (bytesPerImage)
    let t = Instant::now();
    let (mut good, mut total) = (0usize, 0usize);
    let mut d = TextureDescriptor::new_2d(pf::RGBA8_UNORM, 33, 17, false);
    d.texture_type = TextureType::D2Array;
    d.array_length = 3;
    let arr = dev.new_texture(&d)?;
    let slices: Vec<Vec<u8>> = (0..3).map(|s| texels(pf::RGBA8_UNORM, 33, 17, 50 + s)).collect();
    for (i, data) in slices.iter().enumerate() {
        arr.replace_region(Region::new_2d(0, 0, 33, 17), 0, i as u32, data, 33 * 4, 0)?;
    }
    for (i, data) in slices.iter().enumerate() {
        let mut back = vec![0u8; data.len()];
        arr.get_bytes(&mut back, 33 * 4, 0, Region::new_2d(0, 0, 33, 17), 0, i as u32)?;
        good += back.iter().zip(data).filter(|(a, b)| a == b).count();
        total += data.len();
    }
    let mut d = TextureDescriptor::new_2d(pf::R32_FLOAT, 19, 13, false);
    d.texture_type = TextureType::D3;
    d.depth = 5;
    let vol = dev.new_texture(&d)?;
    let data = texels(pf::R32_FLOAT, 19, 13 * 5, 77);
    let region = Region { origin: [0, 0, 0], size: [19, 13, 5] };
    vol.replace_region(region, 0, 0, &data, 19 * 4, 19 * 13 * 4)?;
    let mut back = vec![0u8; data.len()];
    vol.get_bytes(&mut back, 19 * 4, 19 * 13 * 4, region, 0, 0)?;
    good += back.iter().zip(&data).filter(|(a, b)| a == b).count();
    total += data.len();
    report("texlayers", good, total, t.elapsed().as_secs_f64() * 1e3);

    // blit copyFromTexture: a region of A's level 0 into B at another origin, and A's level 1 into B's level 1; the
    // rest of B keeps what it had
    let t = Instant::now();
    let (mut good, mut total) = (0usize, 0usize);
    for &fmt in &[pf::RGBA8_UNORM, pf::R32_FLOAT] {
        let a = dev.new_texture(&TextureDescriptor::new_2d(fmt, 64, 64, true))?;
        let b = dev.new_texture(&TextureDescriptor::new_2d(fmt, 64, 64, true))?;
        let bpp = a.bytes_per_pixel() as usize;
        let mut want = Vec::new();
        for level in 0..2u32 {
            let [w, h, _] = a.level_size(level);
            let da = texels(fmt, w, h, 10 + level);
            let db = texels(fmt, w, h, 20 + level);
            a.replace_region(Region::new_2d(0, 0, w, h), level, 0, &da, w * bpp as u32, 0)?;
            b.replace_region(Region::new_2d(0, 0, w, h), level, 0, &db, w * bpp as u32, 0)?;
            want.push((da, db, w, h));
        }
        let mut cb = queue.command_buffer();
        let mut blit = cb.blit_command_encoder();
        blit.copy_from_texture(&a, 0, 0, [9, 4, 0], [30, 21, 1], &b, 0, 0, [17, 30, 0]);
        blit.copy_from_texture(&a, 0, 1, [0, 0, 0], [32, 32, 1], &b, 0, 1, [0, 0, 0]);
        blit.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        if let Some(e) = cb.error() {
            return Err(e.to_string().into());
        }
        for (level, (da, db, w, h)) in want.iter().enumerate() {
            let mut back = vec![0u8; da.len()];
            b.get_bytes(&mut back, w * bpp as u32, 0, Region::new_2d(0, 0, *w, *h), level as u32, 0)?;
            for y in 0..*h as usize {
                for x in 0..*w as usize {
                    let at = (y * *w as usize + x) * bpp;
                    let expect = if level == 1 {
                        &da[at..at + bpp]
                    } else if (17..47).contains(&x) && (30..51).contains(&y) {
                        let s = ((y - 30 + 4) * *w as usize + (x - 17 + 9)) * bpp;
                        &da[s..s + bpp]
                    } else {
                        &db[at..at + bpp]
                    };
                    good += (back[at..at + bpp] == *expect) as usize;
                    total += 1;
                }
            }
        }
    }
    report("texcopy", good, total, t.elapsed().as_secs_f64() * 1e3);

    // kernels on textures: read() of an RGBA8 texture into floats, write() into one, sample() with a nearest sampler
    let (w, h) = (40u32, 24u32);
    let src = dev.new_texture(&TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false))?;
    let data = texels(pf::RGBA8_UNORM, w, h, 5);
    src.replace_region(Region::new_2d(0, 0, w, h), 0, 0, &data, w * 4, 0)?;
    let unorm = |b: u8| b as f32 / 255.0;
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-6;
    for (name, kernel) in [("texread", "texread"), ("texsample", "texsample")] {
        let t = Instant::now();
        let pso = dev.new_compute_pipeline_state(lib, kernel)?;
        let out = dev.new_buffer((w * h * 16) as u64)?;
        let smp = dev.new_sampler_state(SamplerDescriptor::new());
        let mut cb = queue.command_buffer();
        let mut enc = cb.compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_texture(&src, 0);
        enc.set_sampler_state(&smp, 0);
        enc.set_buffer(&out, 0, 0);
        enc.dispatch_threads([w, h, 1], [8, 8, 1]);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        if let Some(e) = cb.error() {
            return Err(format!("{name}: {e}").into());
        }
        let got = f32s(&out);
        let good = (0..(w * h * 4) as usize).filter(|&i| close(got[i], unorm(data[i]))).count();
        report(name, good, (w * h * 4) as usize, t.elapsed().as_secs_f64() * 1e3);
    }
    let t = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "texwrite")?;
    let mut d = TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false);
    d.usage = USAGE_SHADER_READ | USAGE_SHADER_WRITE;
    let dst = dev.new_texture(&d)?;
    let mut cb = queue.command_buffer();
    let mut enc = cb.compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_texture(&dst, 0);
    enc.dispatch_threads([w, h, 1], [8, 8, 1]);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("texwrite: {e}").into());
    }
    let mut back = vec![0u8; (w * h * 4) as usize];
    dst.get_bytes(&mut back, w * 4, 0, Region::new_2d(0, 0, w, h), 0, 0)?;
    let mut good = 0;
    for y in 0..h as usize {
        for x in 0..w as usize {
            let p = &back[(y * w as usize + x) * 4..][..4];
            // 0.25 * 255 = 63.75: 64 by round-to-nearest
            good += (p[0] as usize == x && p[1] as usize == y && p[2] == 64 && p[3] == 255) as usize;
        }
    }
    report("texwrite", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // render: a cleared pass, then two quads: the top-left quadrant in a constant red (setFragmentBytes), the
    // bottom-right in a per-vertex green (a varying). Metal's y is up: y in [0, 1] is the top half of the target
    let (w, h) = (64u32, 48u32);
    let mut d = TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false);
    d.usage = USAGE_RENDER_TARGET | USAGE_SHADER_READ;
    let target = dev.new_texture(&d)?;
    let pass = |load_action, clear_color| RenderPassDescriptor {
        colors: vec![Some(ColorAttachment::new(&target, load_action, clear_color))],
        depth: None,
    };
    let read = |t: &crate::Texture| -> Result<Vec<u8>> {
        let mut back = vec![0u8; (w * h * 4) as usize];
        t.get_bytes(&mut back, w * 4, 0, Region::new_2d(0, 0, w, h), 0, 0)?;
        Ok(back)
    };

    let t = Instant::now();
    let mut cb = queue.command_buffer();
    let enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.25, 0.5, 0.75, 1.0]))?;
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let back = read(&target)?;
    let good = back.chunks_exact(4).filter(|p| *p == [64, 128, 191, 255]).count();
    report("rclear", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    let t = Instant::now();
    let mut rd = RenderPipelineDescriptor { vertex_function: "quad_vs".into(), ..Default::default() };
    rd.color_formats[0] = Some(pf::RGBA8_UNORM);
    rd.fragment_function = Some("solid_fs".into());
    let solid = dev.new_render_pipeline_state(lib, &rd)?;
    rd.fragment_function = Some("color_fs".into());
    let varying = dev.new_render_pipeline_state(lib, &rd)?;
    let quad = |x0: f32, y0: f32, x1: f32, y1: f32| -> Vec<u8> {
        [[x0, y0], [x1, y0], [x0, y1], [x0, y1], [x1, y0], [x1, y1]]
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0.0f32, 1.0f32])
            .flat_map(|v| v.to_le_bytes())
            .collect()
    };
    let colors = |c: [f32; 4]| -> Vec<u8> { (0..6).flat_map(|_| c).flat_map(|v| v.to_le_bytes()).collect() };
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
    enc.set_render_pipeline_state(&solid);
    enc.set_vertex_bytes(&quad(-1.0, 0.0, 0.0, 1.0), 0);
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    enc.set_fragment_bytes(&[1.0f32, 0.0, 0.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.set_render_pipeline_state(&varying);
    enc.set_vertex_bytes(&quad(0.0, -1.0, 1.0, 0.0), 0);
    enc.set_vertex_bytes(&colors([0.0, 1.0, 0.0, 1.0]), 1);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rquads: {e}").into());
    }
    let back = read(&target)?;
    let mut good = 0;
    for y in 0..h {
        for x in 0..w {
            let p = &back[((y * w + x) * 4) as usize..][..4];
            let want: [u8; 4] = if x < w / 2 && y < h / 2 {
                [255, 0, 0, 255]
            } else if x >= w / 2 && y >= h / 2 {
                [0, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            good += (p == want) as usize;
        }
    }
    report("rquads", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);
    if good != (w * h) as usize {
        // where it went: the corners and the centre
        for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w / 4, h / 4), (3 * w / 4, 3 * h / 4)] {
            let p = &back[((y * w + x) * 4) as usize..][..4];
            println!("relish-metalbench:   rquads pixel ({x},{y}) = {p:?}");
        }
    }

    // the whole target against an expectation per pixel, with a tolerance per channel; prints a few misses
    let check = |name: &str, back: &[u8], tol: i32, want: &dyn Fn(u32, u32) -> [u8; 4]| -> usize {
        let mut good = 0;
        let mut shown = 0;
        for y in 0..h {
            for x in 0..w {
                let p = &back[((y * w + x) * 4) as usize..][..4];
                let e = want(x, y);
                if p.iter().zip(e.iter()).all(|(a, b)| (*a as i32 - *b as i32).abs() <= tol) {
                    good += 1;
                } else if shown < 4 {
                    shown += 1;
                    println!("relish-metalbench:   {name} pixel ({x},{y}) = {p:?}, want {e:?}");
                }
            }
        }
        good
    };
    let f4 = |c: [f32; 4]| -> Vec<u8> { c.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let quadz = |x0: f32, y0: f32, x1: f32, y1: f32, z: f32, cw: bool| -> Vec<u8> {
        let v = if cw {
            [[x0, y0], [x0, y1], [x1, y0], [x0, y1], [x1, y1], [x1, y0]]
        } else {
            [[x0, y0], [x1, y0], [x0, y1], [x0, y1], [x1, y0], [x1, y1]]
        };
        v.iter().flat_map(|[x, y]| [*x, *y, z, 1.0f32]).flat_map(|v| v.to_le_bytes()).collect()
    };
    const RED: [u8; 4] = [255, 0, 0, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    // blending: source-over of (1, 0, 0, 0.5) on (0, 0, 1, 1)
    let t = Instant::now();
    let mut bd = rd.clone();
    bd.fragment_function = Some("solid_fs".into());
    bd.blend[0] = Some(Blend::ALPHA);
    let blend = dev.new_render_pipeline_state(lib, &bd)?;
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 1.0, 1.0]))?;
    enc.set_render_pipeline_state(&blend);
    enc.set_vertex_bytes(&quadz(-1.0, -1.0, 1.0, 1.0, 0.0, false), 0);
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    enc.set_fragment_bytes(&f4([1.0, 0.0, 0.0, 0.5]), 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let back = read(&target)?;
    let good = check("rblend", &back, 1, &|_, _| [128, 0, 128, 191]);
    report("rblend", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // depth: a full quad at z 0.5 (red), the left half at 0.7 (green, behind: fails LESS), the right half at 0.3
    // (blue, in front)
    let t = Instant::now();
    let mut dd = TextureDescriptor::new_2d(pf::DEPTH32_FLOAT, w, h, false);
    dd.usage = USAGE_RENDER_TARGET;
    let depth = dev.new_texture(&dd)?;
    let mut zd = rd.clone();
    zd.fragment_function = Some("solid_fs".into());
    zd.depth_format = Some(pf::DEPTH32_FLOAT);
    let zpso = dev.new_render_pipeline_state(lib, &zd)?;
    let less = dev.new_depth_stencil_state(&DepthStencilDescriptor { depth_compare: 1, depth_write: true, ..Default::default() });
    let mut cb = queue.command_buffer();
    let zpass = RenderPassDescriptor {
        colors: vec![Some(ColorAttachment::new(&target, LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))],
        depth: Some(DepthAttachment {
            texture: depth.clone(),
            level: 0,
            slice: 0,
            load_action: LoadAction::Clear,
            clear_depth: 1.0,
            stencil_load_action: LoadAction::DontCare,
            clear_stencil: 0,
            stencil: None,
        }),
    };
    let mut enc = cb.render_command_encoder(&zpass)?;
    enc.set_render_pipeline_state(&zpso);
    enc.set_depth_stencil_state(Some(&less));
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    for (q, c) in [
        (quadz(-1.0, -1.0, 1.0, 1.0, 0.5, false), [1.0, 0.0, 0.0, 1.0]),
        (quadz(-1.0, -1.0, 0.0, 1.0, 0.7, false), [0.0, 1.0, 0.0, 1.0]),
        (quadz(0.0, -1.0, 1.0, 1.0, 0.3, false), [0.0, 0.0, 1.0, 1.0]),
    ] {
        enc.set_vertex_bytes(&q, 0);
        enc.set_fragment_bytes(&f4(c), 0);
        enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    }
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rdepth: {e}").into());
    }
    let back = read(&target)?;
    let good = check("rdepth", &back, 0, &|x, _| if x < w / 2 { RED } else { BLUE });
    report("rdepth", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // culling: back faces culled, Metal's default front winding (clockwise in its y-up clip space): the left
    // quad winds clockwise (kept), the right one counter-clockwise (culled)
    let t = Instant::now();
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
    enc.set_render_pipeline_state(&solid);
    enc.set_cull_mode(CullMode::Back);
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    enc.set_fragment_bytes(&f4([1.0, 0.0, 0.0, 1.0]), 0);
    enc.set_vertex_bytes(&quadz(-1.0, -1.0, 0.0, 1.0, 0.0, true), 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.set_vertex_bytes(&quadz(0.0, -1.0, 1.0, 1.0, 0.0, false), 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let back = read(&target)?;
    let good = check("rcull", &back, 0, &|x, _| if x < w / 2 { RED } else { BLACK });
    report("rcull", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);
    if good != (w * h) as usize {
        let p = |x: u32| back[((h / 2 * w + x) * 4) as usize];
        println!("relish-metalbench:   rcull: left red {} right red {} (left only = right; right only = the winding is inverted: RG_WINDING_FLIP)", p(w / 4) == 255, p(3 * w / 4) == 255);
    }

    // indexed draw: 4 vertices, 6 u16 indices after 2 unused ones (index buffer offset 4), the top half in green
    let t = Instant::now();
    let ib = dev.new_buffer(16)?;
    write(&ib, &[9u16, 9, 0, 1, 2, 2, 1, 3][..]);
    let verts: Vec<u8> = [[-1.0f32, 0.0], [1.0, 0.0], [-1.0, 1.0], [1.0, 1.0]]
        .iter()
        .flat_map(|[x, y]| [*x, *y, 0.0, 1.0])
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
    enc.set_render_pipeline_state(&varying);
    enc.set_vertex_bytes(&verts, 0);
    enc.set_vertex_bytes(&colors([0.0, 1.0, 0.0, 1.0]), 1);
    enc.draw_indexed_primitives(PrimitiveType::Triangle, 6, IndexType::UInt16, &ib, 4, 1, 0, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rindexed: {e}").into());
    }
    let back = read(&target)?;
    let good = check("rindexed", &back, 0, &|_, y| if y < h / 2 { GREEN } else { BLACK });
    report("rindexed", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // scissor: a full-target quad through a 16x12 scissor at (8, 4)
    let t = Instant::now();
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
    enc.set_render_pipeline_state(&solid);
    enc.set_scissor_rect(8, 4, 16, 12);
    enc.set_vertex_bytes(&quadz(-1.0, -1.0, 1.0, 1.0, 0.0, false), 0);
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    enc.set_fragment_bytes(&f4([0.0, 0.0, 1.0, 1.0]), 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let back = read(&target)?;
    let good = check("rscissor", &back, 0, &|x, y| if (8..24).contains(&x) && (4..16).contains(&y) { BLUE } else { BLACK });
    report("rscissor", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // vertex descriptor: interleaved float2 + uchar4-normalized from a buffer, a per-instance offset from
    // setVertexBytes; one quad, two instances: the top-left and bottom-right quadrants
    let t = Instant::now();
    let mut vd = RenderPipelineDescriptor { vertex_function: "attr_vs".into(), fragment_function: Some("color_fs".into()), ..Default::default() };
    vd.color_formats[0] = Some(pf::RGBA8_UNORM);
    vd.vertex_descriptor = Some(VertexDescriptor {
        attributes: vec![
            VertexAttribute { index: 0, format: 29, offset: 0, buffer_index: 0 }, // Float2
            VertexAttribute { index: 1, format: 9, offset: 8, buffer_index: 0 },  // UChar4Normalized
            VertexAttribute { index: 2, format: 29, offset: 0, buffer_index: 1 }, // Float2
        ],
        layouts: vec![
            VertexLayout { buffer_index: 0, stride: 12, step_function: 1, step_rate: 1 },
            VertexLayout { buffer_index: 1, stride: 8, step_function: 2, step_rate: 1 },
        ],
    });
    let vpso = dev.new_render_pipeline_state(lib, &vd)?;
    let mut vdata = Vec::new();
    for [x, y] in [[-1.0f32, 0.0], [0.0, 0.0], [-1.0, 1.0], [-1.0, 1.0], [0.0, 0.0], [0.0, 1.0]] {
        vdata.extend_from_slice(&x.to_le_bytes());
        vdata.extend_from_slice(&y.to_le_bytes());
        vdata.extend_from_slice(&[0, 255, 0, 255]);
    }
    let vbuf = dev.new_buffer(vdata.len() as u64)?;
    write(&vbuf, &vdata[..]);
    let offsets: Vec<u8> = [0.0f32, 0.0, 1.0, -1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
    enc.set_render_pipeline_state(&vpso);
    enc.set_vertex_buffer(&vbuf, 0, 0);
    enc.set_vertex_bytes(&offsets, 1);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 2, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rvertex: {e}").into());
    }
    let back = read(&target)?;
    let good = check("rvertex", &back, 0, &|x, y| if (x < w / 2) == (y < h / 2) { GREEN } else { BLACK });
    report("rvertex", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // two color attachments, each its own clear color; the left-half quad writes the varying color to the first and
    // the source texture, sampled in the fragment function at the pixel, to the second
    let t = Instant::now();
    let mut d2 = TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false);
    d2.usage = USAGE_RENDER_TARGET | USAGE_SHADER_READ;
    let target2 = dev.new_texture(&d2)?;
    let srct = dev.new_texture(&TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false))?;
    let sdata = texels(pf::RGBA8_UNORM, w, h, 33);
    srct.replace_region(Region::new_2d(0, 0, w, h), 0, 0, &sdata, w * 4, 0)?;
    let mut md = rd.clone();
    md.fragment_function = Some("mrt_fs".into());
    md.color_formats[1] = Some(pf::RGBA8_UNORM);
    let mpso = dev.new_render_pipeline_state(lib, &md)?;
    let smp = dev.new_sampler_state(SamplerDescriptor::new());
    let mpass = RenderPassDescriptor {
        colors: vec![
            Some(ColorAttachment::new(&target, LoadAction::Clear, [0.0, 0.0, 0.0, 1.0])),
            Some(ColorAttachment::new(&target2, LoadAction::Clear, [0.0, 0.0, 1.0, 1.0])),
        ],
        depth: None,
    };
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&mpass)?;
    enc.set_render_pipeline_state(&mpso);
    enc.set_vertex_bytes(&quadz(-1.0, -1.0, 0.0, 1.0, 0.0, false), 0);
    enc.set_vertex_bytes(&colors([0.0, 1.0, 0.0, 1.0]), 1);
    enc.set_fragment_texture(&srct, 0);
    enc.set_fragment_sampler_state(&smp, 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rmrt: {e}").into());
    }
    let a = read(&target)?;
    let b = read(&target2)?;
    let mut good = check("rmrt[0]", &a, 0, &|x, _| if x < w / 2 { GREEN } else { BLACK });
    good += check("rmrt[1]", &b, 0, &|x, y| {
        if x < w / 2 {
            let i = ((y * w + x) * 4) as usize;
            [sdata[i], sdata[i + 1], sdata[i + 2], sdata[i + 3]]
        } else {
            BLUE
        }
    });
    report("rmrt", good, 2 * (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);
    if good != 2 * (w * h) as usize {
        // which part fails: the second output, or the sample in the fragment function
        for f in ["mrtc_fs", "mrts_fs"] {
            let mut dd = md.clone();
            dd.fragment_function = Some(f.into());
            let p2 = dev.new_render_pipeline_state(lib, &dd)?;
            let mut cb = queue.command_buffer();
            let mut enc = cb.render_command_encoder(&mpass)?;
            enc.set_render_pipeline_state(&p2);
            enc.set_vertex_bytes(&quadz(-1.0, -1.0, 0.0, 1.0, 0.0, false), 0);
            enc.set_vertex_bytes(&colors([0.0, 1.0, 0.0, 1.0]), 1);
            enc.set_fragment_texture(&srct, 0);
            enc.set_fragment_sampler_state(&smp, 0);
            enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            let (a, b) = (read(&target)?, read(&target2)?);
            let px = |v: &[u8], x: u32, y: u32| -> [u8; 4] {
                let i = ((y * w + x) * 4) as usize;
                [v[i], v[i + 1], v[i + 2], v[i + 3]]
            };
            println!(
                "relish-metalbench:   rmrt {f}: [0] at (1,0) {:?} (3,5) {:?}; [1] at (1,0) {:?} (3,5) {:?}; source (1,0) {:?}",
                px(&a, 1, 0), px(&a, 3, 5), px(&b, 1, 0), px(&b, 3, 5), px(&sdata, 1, 0)
            );
        }
        // (a) the second attachment pre-filled grey and loaded (no clear): grey after = the draw never writes it
        target2.replace_region(Region::new_2d(0, 0, w, h), 0, 0, &vec![128u8; (w * h * 4) as usize], w * 4, 0)?;
        let mut dd = md.clone();
        dd.fragment_function = Some("mrtc_fs".into());
        let p2 = dev.new_render_pipeline_state(lib, &dd)?;
        let lpass = RenderPassDescriptor {
            colors: vec![
                Some(ColorAttachment::new(&target, LoadAction::Clear, [0.0, 0.0, 0.0, 1.0])),
                Some(ColorAttachment::new(&target2, LoadAction::Load, [0.0; 4])),
            ],
            depth: None,
        };
        let mut cb = queue.command_buffer();
        let mut enc = cb.render_command_encoder(&lpass)?;
        enc.set_render_pipeline_state(&p2);
        enc.set_vertex_bytes(&quadz(-1.0, -1.0, 0.0, 1.0, 0.0, false), 0);
        enc.set_vertex_bytes(&colors([0.0, 1.0, 0.0, 1.0]), 1);
        enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let b = read(&target2)?;
        println!("relish-metalbench:   rmrt load: [1] at (1,0) {:?} (60,5) {:?} (want magenta left, grey right)", &b[4..8], &b[(5 * w as usize + 60) * 4..][..4]);
        // (b) one attachment, the fragment function only samples
        let mut dd = rd.clone();
        dd.fragment_function = Some("tex_fs".into());
        let p3 = dev.new_render_pipeline_state(lib, &dd)?;
        let mut cb = queue.command_buffer();
        let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
        enc.set_render_pipeline_state(&p3);
        enc.set_vertex_bytes(&quadz(-1.0, -1.0, 1.0, 1.0, 0.0, false), 0);
        enc.set_vertex_bytes(&colors([0.0; 4]), 1);
        enc.set_fragment_texture(&srct, 0);
        enc.set_fragment_sampler_state(&smp, 0);
        enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let a = read(&target)?;
        let same = a.iter().zip(&sdata).filter(|(x, y)| x == y).count();
        println!("relish-metalbench:   rmrt tex_fs alone: {same}/{} bytes equal the source; (1,0) {:?} want {:?}", a.len(), &a[4..8], &sdata[4..8]);
    }

    // indirect draws: a quad from MTLDrawPrimitivesIndirectArguments (top-left), an indexed one from
    // MTLDrawIndexedPrimitivesIndirectArguments (bottom-right)
    let t = Instant::now();
    let args = dev.new_buffer(64)?;
    write(&args, &[6u32, 1, 0, 0, 0, 0, 0, 0, 6, 1, 0, 0, 0][..]);
    let ib = dev.new_buffer(12)?;
    write(&ib, &[0u16, 1, 2, 2, 1, 3][..]);
    let br: Vec<u8> = [[0.0f32, -1.0], [1.0, -1.0], [0.0, 0.0], [1.0, 0.0]]
        .iter()
        .flat_map(|[x, y]| [*x, *y, 0.0, 1.0])
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&pass(LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))?;
    enc.set_render_pipeline_state(&solid);
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    enc.set_fragment_bytes(&f4([1.0, 0.0, 0.0, 1.0]), 0);
    enc.set_vertex_bytes(&quadz(-1.0, 0.0, 0.0, 1.0, 0.0, false), 0);
    enc.draw_primitives_indirect(PrimitiveType::Triangle, &args, 0);
    enc.set_vertex_bytes(&br, 0);
    enc.draw_indexed_primitives_indirect(PrimitiveType::Triangle, IndexType::UInt16, &ib, 0, &args, 32);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rindirect: {e}").into());
    }
    let back = read(&target)?;
    let good = check("rindirect", &back, 0, &|x, y| if (x < w / 2) == (y < h / 2) { RED } else { BLACK });
    report("rindirect", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    // MSAA: 4 samples, resolved into the target. A triangle over the lower-left half: pixels clear of its diagonal
    // are exact, and pixels on it get in-between coverage (what a single-sample target never has)
    let t = Instant::now();
    let mut msd = TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false);
    msd.texture_type = TextureType::D2Multisample;
    msd.sample_count = 4;
    msd.usage = USAGE_RENDER_TARGET;
    let ms = dev.new_texture(&msd)?;
    let mut sd = rd.clone();
    sd.fragment_function = Some("solid_fs".into());
    sd.sample_count = 4;
    let mspso = dev.new_render_pipeline_state(lib, &sd)?;
    let mut ca = ColorAttachment::new(&ms, LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]);
    ca.resolve = Some((target.clone(), 0, 0));
    let mut cb = queue.command_buffer();
    let mut enc = cb.render_command_encoder(&RenderPassDescriptor { colors: vec![Some(ca)], depth: None })?;
    enc.set_render_pipeline_state(&mspso);
    let tri: Vec<u8> = [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0]]
        .iter()
        .flat_map(|[x, y]| [*x, *y, 0.0, 1.0])
        .flat_map(|v| v.to_le_bytes())
        .collect();
    enc.set_vertex_bytes(&tri, 0);
    enc.set_vertex_bytes(&colors([0.0; 4]), 1);
    enc.set_fragment_bytes(&f4([1.0, 0.0, 0.0, 1.0]), 0);
    enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("rmsaa: {e}").into());
    }
    let back = read(&target)?;
    let (mut good, mut partial) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let p = &back[((y * w + x) * 4) as usize..][..4];
            let d = (y as f32 + 0.5) / h as f32 - (x as f32 + 0.5) / w as f32;
            if d > 0.04 {
                good += (p == RED) as usize;
            } else if d < -0.04 {
                good += (p == BLACK) as usize;
            } else {
                good += 1;
                partial += (p[0] > 0 && p[0] < 255) as usize;
            }
        }
    }
    println!("relish-metalbench:   rmsaa: {partial} edge pixels with partial coverage");
    if partial == 0 {
        good = 0;
    }
    report("rmsaa", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3);

    for (name, good, total, ms) in surftest(dev, lib)? {
        report(name, good, total, ms);
    }
    Ok(all)
}

extern "C" {
    fn rmb_surface_create(width: u32, height: u32, bytes_per_row: u32) -> *mut std::ffi::c_void;
    fn rmb_surface_info(s: *mut std::ffi::c_void, base: *mut *mut u8, bytes_per_row: *mut u64, alloc_size: *mut u64,
                        row_alignment: *mut u64, id: *mut u32);
    fn rmb_surface_lock(s: *mut std::ffi::c_void, read_only: bool) -> i32;
    fn rmb_surface_unlock(s: *mut std::ffi::c_void, read_only: bool) -> i32;
    fn rmb_surface_release(s: *mut std::ffi::c_void);
}

/// A BGRA IOSurface (tools/m4/relish_metalbench.c), released on drop.
struct Surface {
    raw: *mut std::ffi::c_void,
    base: *mut u8,
    bpr: u64,
    alloc: u64,
    align: u64,
    id: u32,
}

impl Surface {
    fn new(w: u32, h: u32, bytes_per_row: u32) -> Result<Surface> {
        let raw = unsafe { rmb_surface_create(w, h, bytes_per_row) };
        if raw.is_null() {
            return Err(format!("IOSurfaceCreate({w}x{h}, rows {bytes_per_row}) failed").into());
        }
        let mut s = Surface { raw, base: std::ptr::null_mut(), bpr: 0, alloc: 0, align: 0, id: 0 };
        unsafe { rmb_surface_info(raw, &mut s.base, &mut s.bpr, &mut s.alloc, &mut s.align, &mut s.id) };
        Ok(s)
    }
    /// writes `w * 4`-byte rows into the surface's rows, under its lock, then flushes the CPU caches for the GPU
    fn write(&self, data: &[u8], w: u32, h: u32) {
        unsafe {
            rmb_surface_lock(self.raw, false);
            for y in 0..h as usize {
                std::ptr::copy_nonoverlapping(data.as_ptr().add(y * w as usize * 4), self.base.add(y * self.bpr as usize), w as usize * 4);
            }
            rmb_surface_unlock(self.raw, false);
        }
        crate::cpu_cache_flush(self.base, self.alloc);
    }
    /// what the GPU wrote: the CPU caches invalidated first, then the rows read under a read-only lock
    fn read(&self, w: u32, h: u32) -> Vec<u8> {
        crate::cpu_cache_flush(self.base, self.alloc);
        let mut out = vec![0u8; (w * h * 4) as usize];
        unsafe {
            rmb_surface_lock(self.raw, true);
            for y in 0..h as usize {
                std::ptr::copy_nonoverlapping(self.base.add(y * self.bpr as usize), out.as_mut_ptr().add(y * w as usize * 4), w as usize * 4);
            }
            rmb_surface_unlock(self.raw, true);
        }
        out
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { rmb_surface_release(self.raw) }
    }
}

/// IOSurface-backed textures, as drawables and CA's layers are: a no-copy buffer over the surface's memory and a
/// linear BGRA8 texture over it. surfread: the GPU samples what the CPU wrote; surfdraw: a render pass draws into the
/// surface (a drawable); surfblit: a blit copies a texture into it.
fn surftest(dev: &Device, lib: &Library) -> Result<Vec<(&'static str, usize, usize, f64)>> {
    let (w, h) = (64u32, 48u32);
    let mut out = Vec::new();
    let t = Instant::now();
    let natural = Surface::new(w, h, 0)?;
    println!(
        "relish-metalbench:   surface {:#x}: {w}x{h} BGRA, rows {} bytes (IOSurface's row alignment {}), {} bytes at {:p}",
        natural.id, natural.bpr, natural.align, natural.alloc, natural.base
    );
    let mut desc = TextureDescriptor::new_2d(pf::BGRA8_UNORM, w, h, false);
    desc.usage = USAGE_SHADER_READ | USAGE_SHADER_WRITE | USAGE_RENDER_TARGET;
    let try_surface = |s: &Surface| -> Result<(Buffer, crate::Texture)> {
        let buf = unsafe { dev.new_buffer_no_copy(s.base, s.alloc)? };
        let tex = buf.new_texture(&desc, 0, s.bpr as u32)?;
        Ok((buf, tex))
    };
    let (surf, (buf, tex)) = match try_surface(&natural) {
        Ok(bt) => (natural, bt),
        Err(e) => {
            let row = (w * 4 + 63) & !63;
            println!("relish-metalbench:   surface with IOSurface's own rows refused ({e}); again with rows of {row} bytes");
            let s = Surface::new(w, h, row)?;
            let bt = try_surface(&s)?;
            (s, bt)
        }
    };

    let mut rd = RenderPipelineDescriptor { vertex_function: "quad_vs".into(), ..Default::default() };
    rd.color_formats[0] = Some(pf::BGRA8_UNORM);
    rd.fragment_function = Some("tex_fs".into());
    let pso = dev.new_render_pipeline_state(lib, &rd)?;
    let smp = dev.new_sampler_state(SamplerDescriptor::new());
    let queue = dev.new_command_queue();
    let quad = |x1: f32| -> Vec<u8> {
        [[-1.0f32, -1.0], [x1, -1.0], [-1.0, 1.0], [-1.0, 1.0], [x1, -1.0], [x1, 1.0]]
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0.0f32, 1.0f32])
            .flat_map(|v| v.to_le_bytes())
            .collect()
    };
    let colors: Vec<u8> = (0..6).flat_map(|_| [1.0f32, 1.0, 1.0, 1.0]).flat_map(|v| v.to_le_bytes()).collect();
    let draw = |target: &crate::Texture, source: &crate::Texture, x1: f32| -> Result<()> {
        let mut cb = queue.command_buffer();
        let mut enc = cb.render_command_encoder(&RenderPassDescriptor {
            colors: vec![Some(ColorAttachment::new(target, LoadAction::Clear, [0.0, 0.0, 1.0, 1.0]))],
            depth: None,
        })?;
        enc.set_render_pipeline_state(&pso);
        enc.set_vertex_bytes(&quad(x1), 0);
        enc.set_vertex_bytes(&colors, 1);
        enc.set_fragment_texture(source, 0);
        enc.set_fragment_sampler_state(&smp, 0);
        enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        match cb.error() {
            Some(e) => Err(e.into()),
            None => Ok(()),
        }
    };
    let same = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(x, y)| x == y).count();
    let show = |name: &str, got: &[u8], want: &[u8]| {
        for (i, (g, x)) in got.chunks_exact(4).zip(want.chunks_exact(4)).enumerate().filter(|(_, (g, x))| g != x).take(3) {
            println!("relish-metalbench:   {name} pixel ({},{}) = {g:?}, want {x:?}", i as u32 % w, i as u32 / w);
        }
    };

    // surfread: CPU -> surface -> sampled into an ordinary texture
    let sdata = texels(pf::BGRA8_UNORM, w, h, 61);
    surf.write(&sdata, w, h);
    let mut dd = TextureDescriptor::new_2d(pf::BGRA8_UNORM, w, h, false);
    dd.usage = USAGE_RENDER_TARGET | USAGE_SHADER_READ;
    let dst = dev.new_texture(&dd)?;
    draw(&dst, &tex, 1.0)?;
    let mut back = vec![0u8; (w * h * 4) as usize];
    dst.get_bytes(&mut back, w * 4, 0, Region::new_2d(0, 0, w, h), 0, 0)?;
    let good = same(&back, &sdata);
    show("surfread", &back, &sdata);
    out.push(("surfread", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3));

    // surfdraw: the surface as a render target (a drawable): the left half sampled from a texture, the right half the
    // clear color (blue: B, G, R, A = 255, 0, 0, 255 in memory)
    let t = Instant::now();
    let src = dev.new_texture(&TextureDescriptor::new_2d(pf::BGRA8_UNORM, w, h, false))?;
    let s2 = texels(pf::BGRA8_UNORM, w, h, 62);
    src.replace_region(Region::new_2d(0, 0, w, h), 0, 0, &s2, w * 4, 0)?;
    draw(&tex, &src, 0.0)?;
    let got = surf.read(w, h);
    let want: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, k) = (i % w, i as usize * 4);
            if x < w / 2 { [s2[k], s2[k + 1], s2[k + 2], s2[k + 3]] } else { [255, 0, 0, 255] }
        })
        .collect();
    let good = same(&got, &want);
    show("surfdraw", &got, &want);
    out.push(("surfdraw", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3));

    // surfblit: a blit copies a texture into the surface
    let t = Instant::now();
    let s3 = texels(pf::BGRA8_UNORM, w, h, 63);
    src.replace_region(Region::new_2d(0, 0, w, h), 0, 0, &s3, w * 4, 0)?;
    let mut cb = queue.command_buffer();
    let mut blit = cb.blit_command_encoder();
    blit.copy_from_texture(&src, 0, 0, [0, 0, 0], [w, h, 1], &tex, 0, 0, [0, 0, 0]);
    blit.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    if let Some(e) = cb.error() {
        return Err(format!("surfblit: {e}").into());
    }
    let got = surf.read(w, h);
    let good = same(&got, &s3);
    show("surfblit", &got, &s3);
    out.push(("surfblit", good, (w * h) as usize, t.elapsed().as_secs_f64() * 1e3));
    // the GPU's hold on the surface's pages goes before the surface
    drop(tex);
    drop(buf);
    drop(surf);
    Ok(out)
}

fn bench(dev: &Device, lib: &Library, total: u32, per_cb: u32) -> Result<bool> {
    const N: u32 = 4096;
    let c0 = Instant::now();
    let pso = dev.new_compute_pipeline_state(lib, "fillb")?;
    println!("relish-metalbench: pipeline: {:.2} ms (AIR -> SPIR-V; ir3 on first dispatch)", c0.elapsed().as_secs_f64() * 1e3);
    let buf = dev.new_buffer(N as u64 * 4)?;
    let queue = dev.new_command_queue();
    let (mut encode, mut commit, mut wait) = (0f64, 0f64, 0f64);
    let (mut done, mut cbs) = (0u32, 0u32);
    let t0 = Instant::now();
    while done < total {
        let mut cb = queue.command_buffer();
        let this_cb = per_cb.min(total - done);
        {
            let mut enc = cb.compute_command_encoder();
            let e0 = Instant::now();
            for _ in 0..this_cb {
                let base: u32 = 0xcafe0000;
                enc.set_compute_pipeline_state(&pso);
                enc.set_buffer(&buf, 0, 0);
                enc.set_bytes(&base.to_le_bytes(), 1);
                enc.dispatch_threads([N, 1, 1], [64, 1, 1]);
            }
            enc.end_encoding();
            encode += e0.elapsed().as_secs_f64();
        }
        let e1 = Instant::now();
        cb.commit();
        let e2 = Instant::now();
        cb.wait_until_completed();
        let e3 = Instant::now();
        if cb.status() != CommandBufferStatus::Completed {
            return Err(format!("command buffer {cbs} failed: {}", cb.error().unwrap_or("?")).into());
        }
        commit += (e2 - e1).as_secs_f64();
        wait += (e3 - e2).as_secs_f64();
        done += this_cb;
        cbs += 1;
    }
    let secs = t0.elapsed().as_secs_f64();
    let good = u32s(&buf).iter().enumerate().filter(|(i, &v)| v == 0xcafe0000 + *i as u32).count();
    println!("relish-metalbench: {total} dispatches in {cbs} command buffers");
    println!("relish-metalbench: encode {:.2} us per dispatch (CPU)", encode / total as f64 * 1e6);
    println!("relish-metalbench: commit {:.2} us per command buffer (CPU)", commit / cbs as f64 * 1e6);
    println!("relish-metalbench: wait   {:.2} us per command buffer (wall)", wait / cbs as f64 * 1e6);
    println!("relish-metalbench: total  {:.2} ms, {:.0} dispatches/s", secs * 1e3, total as f64 / secs);
    println!("relish-metalbench: result {good}/{N} words right: {}", if good == N as usize { "PASS" } else { "FAIL" });
    Ok(good == N as usize)
}

/// rmrt on a new device (a fresh gallium context): two color attachments, the second sampled from a texture
fn mrt_fresh(air: &[u8]) -> Result<()> {
    let dev = Device::system_default()?;
    let lib = dev.new_library_with_data(air)?;
    let (w, h) = (64u32, 48u32);
    let mut d = TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false);
    d.usage = USAGE_RENDER_TARGET | USAGE_SHADER_READ;
    let (a, b) = (dev.new_texture(&d)?, dev.new_texture(&d)?);
    let src = dev.new_texture(&TextureDescriptor::new_2d(pf::RGBA8_UNORM, w, h, false))?;
    let sdata = texels(pf::RGBA8_UNORM, w, h, 33);
    src.replace_region(Region::new_2d(0, 0, w, h), 0, 0, &sdata, w * 4, 0)?;
    {
        let mut back = vec![0u8; sdata.len()];
        src.get_bytes(&mut back, w * 4, 0, Region::new_2d(0, 0, w, h), 0, 0)?;
        let same = back.iter().zip(&sdata).filter(|(x, y)| x == y).count();
        println!("relish-metalbench:   rmrt-fresh src readback: (1,0) {:?} expect {:?} equal {}/{}", &back[4..8], &sdata[4..8], same, sdata.len());
    }
    let only = std::env::var("RG_MRT_ONLY").ok();
    let queue = dev.new_command_queue();
    let smp = dev.new_sampler_state(SamplerDescriptor::new());
    let quad: Vec<u8> = [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        .iter()
        .flat_map(|[x, y]| [*x, *y, 0.0, 1.0])
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let col: Vec<u8> = (0..6).flat_map(|_| [0.0f32, 1.0, 0.0, 1.0]).flat_map(|v| v.to_le_bytes()).collect();
    for (f, two) in [("mrtc_fs", true), ("mrt_fs", true), ("tex_fs", false), ("texrd_fs", false), ("texl_fs", false), ("posc_fs", false), ("texc_fs", false), ("sizes_fs", false)] {
        if only.as_deref().is_some_and(|o| o != f) {
            continue;
        }
        let mut rd = RenderPipelineDescriptor { vertex_function: "quad_vs".into(), fragment_function: Some(f.into()), ..Default::default() };
        rd.color_formats[0] = Some(pf::RGBA8_UNORM);
        if two {
            rd.color_formats[1] = Some(pf::RGBA8_UNORM);
        }
        let pso = dev.new_render_pipeline_state(&lib, &rd)?;
        let mut colors = vec![Some(ColorAttachment::new(&a, LoadAction::Clear, [0.0, 0.0, 0.0, 1.0]))];
        if two {
            colors.push(Some(ColorAttachment::new(&b, LoadAction::Clear, [0.0, 0.0, 1.0, 1.0])));
        }
        let mut cb = queue.command_buffer();
        let mut enc = cb.render_command_encoder(&RenderPassDescriptor { colors, depth: None })?;
        enc.set_render_pipeline_state(&pso);
        enc.set_vertex_bytes(&quad, 0);
        enc.set_vertex_bytes(&col, 1);
        enc.set_fragment_texture(&src, 0);
        enc.set_fragment_sampler_state(&smp, 0);
        enc.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0);
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        let mut ra = vec![0u8; (w * h * 4) as usize];
        let mut rb = ra.clone();
        a.get_bytes(&mut ra, w * 4, 0, Region::new_2d(0, 0, w, h), 0, 0)?;
        b.get_bytes(&mut rb, w * 4, 0, Region::new_2d(0, 0, w, h), 0, 0)?;
        let eq = |v: &[u8]| v.iter().zip(&sdata).filter(|(x, y)| x == y).count();
        println!(
            "relish-metalbench:   rmrt-fresh {f}: [0] (1,0) {:?} src-equal {}/{}; [1] (1,0) {:?} src-equal {}/{}",
            &ra[4..8], eq(&ra), ra.len(), &rb[4..8], eq(&rb), rb.len()
        );
    }
    Ok(())
}

fn run(args: &[String]) -> Result<bool> {
    let air = args.get(1).ok_or("usage: relish-metalbench KERNELS.air [dispatches] [per-command-buffer]")?;
    let total: u32 = args.get(2).map(|s| s.parse()).transpose()?.filter(|&n| n > 0).unwrap_or(2000);
    let per_cb: u32 = args.get(3).map(|s| s.parse()).transpose()?.filter(|&n| n > 0).unwrap_or(100);
    let t = Instant::now();
    let dev = Device::system_default()?;
    println!("relish-metalbench: device {} ({:.1} ms)", dev.name(), t.elapsed().as_secs_f64() * 1e3);
    let air_bytes = std::fs::read(air)?;
    if std::env::var_os("RG_MRT_FRESH").is_some() {
        mrt_fresh(&air_bytes)?;
        return Ok(true);
    }
    let lib = dev.new_library_with_data(&air_bytes)?;
    let mut ok = selftest(&dev, &lib)?;
    // the nmb_* interface (nmb.rs) the Objective-C frontend drives
    let t = Instant::now();
    match crate::nmb::selftest(&air_bytes) {
        Ok(results) => {
            for (name, good, total) in results {
                println!("relish-metalbench: selftest {name:<9} {good}/{total} right ({:.1} ms with pipeline): {}",
                         t.elapsed().as_secs_f64() * 1e3, if good == total { "PASS" } else { "FAIL" });
                ok &= good == total;
            }
        }
        Err(e) => {
            println!("relish-metalbench: selftest nmb: {e}: FAIL");
            ok = false;
        }
    }
    let ok = bench(&dev, &lib, total, per_cb)? && ok;
    println!("relish-metalbench: {}", if ok { "PASS" } else { "FAIL" });
    Ok(ok)
}

/// The executable's `main` (tools/m4/relish_metalbench.c) calls this.
#[no_mangle]
pub extern "C" fn relish_metal_main(argc: c_int, argv: *const *const c_char) -> c_int {
    let args: Vec<String> = (0..argc.max(0) as usize)
        .map(|i| unsafe { CStr::from_ptr(*argv.add(i)) }.to_string_lossy().into_owned())
        .collect();
    match std::panic::catch_unwind(|| run(&args)) {
        Ok(Ok(true)) => 0,
        Ok(Ok(false)) => 1,
        Ok(Err(e)) => {
            eprintln!("relish-metalbench: {e}");
            1
        }
        Err(_) => {
            eprintln!("relish-metalbench: panic");
            3
        }
    }
}
