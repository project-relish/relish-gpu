//! relish-metalbench: the M4 check and benchmark of this crate on the phone.
//!   relish-metalbench KERNELS.air [dispatches] [per-command-buffer]      (re-runnable)
//! First a self-test through the Metal-shaped API (tools/m3/kernels.metal: fill, saxpy with setBytes, reverse64 with
//! threadgroup memory, fillb), then the same loop as tools/m4/metalbench.m (per dispatch: setComputePipelineState +
//! setBuffer + setBytes + dispatchThreads; commit and wait per command buffer) so the numbers compare line for line.
use std::ffi::{c_char, c_int, CStr};
use std::time::Instant;

use crate::{Buffer, CommandBufferStatus, Device, Library, Result};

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
    Ok(all)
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

fn run(args: &[String]) -> Result<bool> {
    let air = args.get(1).ok_or("usage: relish-metalbench KERNELS.air [dispatches] [per-command-buffer]")?;
    let total: u32 = args.get(2).map(|s| s.parse()).transpose()?.filter(|&n| n > 0).unwrap_or(2000);
    let per_cb: u32 = args.get(3).map(|s| s.parse()).transpose()?.filter(|&n| n > 0).unwrap_or(100);
    let t = Instant::now();
    let dev = Device::system_default()?;
    println!("relish-metalbench: device {} ({:.1} ms)", dev.name(), t.elapsed().as_secs_f64() * 1e3);
    let lib = dev.new_library_with_data(&std::fs::read(air)?)?;
    let ok = selftest(&dev, &lib)?;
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
