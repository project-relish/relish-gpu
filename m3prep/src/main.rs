//! relish-m3prep: compile one Metal compute kernel with metal2vulkan for a device profile, plan and instantiate one
//! dispatch, and write a bundle for `relish-m3run` (tools/m3run.c) to run through gallium freedreno on the phone.
//!   relish-m3prep KERNELS.air|.metallib PROFILE.json OUT_DIR KERNEL [THREADS]
//! KERNEL is one of the test kernels in tools/m3/kernels.metal (fill, saxpy, reverse64): the tool knows each one's
//! buffers, their initial contents and the expected result. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::fmt::Write as _;
use std::path::Path;

use metal2vulkan::bind::{BindState, BoundBuffer, Dispatch, StageTable, WriteSource};
use metal2vulkan::device::{Device, DeviceDescription, DevicePolicy};
use metal2vulkan::library::Library;
use metal2vulkan::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, SlotClass, Stage, StageSource};
use metal2vulkan::Budget;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Buf {
    slot: u32,
    init: Vec<u8>,
    expect: Option<Vec<u8>>,
}

fn u32s(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The test kernels' buffers, initial contents and expected results, and their threadgroup size.
/// ... and the threadgroup memory lengths it sets (`setThreadgroupMemoryLength:atIndex:`).
fn scenario(kernel: &str, n: u32) -> Result<(Vec<Buf>, u32, Vec<(u32, u32)>)> {
    let idx: Vec<u32> = (0..n).collect();
    Ok(match kernel {
        "fill" => (
            vec![Buf { slot: 0, init: u32s(&vec![0xdeadbeef; n as usize]), expect: Some(u32s(&idx.iter().map(|i| 0xcafe0000 + i).collect::<Vec<_>>())) }],
            64,
            vec![],
        ),
        "saxpy" => {
            let x: Vec<f32> = idx.iter().map(|&i| i as f32).collect();
            let y: Vec<f32> = idx.iter().map(|&i| 2.0 * i as f32).collect();
            let want: Vec<f32> = idx.iter().map(|&i| 3.0 * i as f32 + 2.0 * i as f32).collect();
            (
                vec![
                    Buf { slot: 0, init: f32s(&x), expect: None },
                    Buf { slot: 1, init: f32s(&y), expect: Some(f32s(&want)) },
                    Buf { slot: 2, init: f32s(&[3.0]), expect: None },
                ],
                64,
                vec![],
            )
        }
        "reverse64" => {
            let want: Vec<u32> = idx.iter().map(|&i| (i / 64) * 64 + (63 - i % 64)).collect();
            // threadgroup(0): 64 uints
            (vec![Buf { slot: 0, init: u32s(&idx), expect: Some(u32s(&want)) }], 64, vec![(0, 64 * 4)])
        }
        _ => return Err(format!("unknown test kernel {kernel} (fill, saxpy, reverse64)").into()),
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err("usage: relish-m3prep KERNELS.air|.metallib PROFILE.json OUT_DIR KERNEL [THREADS]".into());
    }
    let (input, profile, out, kernel) = (&args[1], &args[2], Path::new(&args[3]), args[4].as_str());
    let n: u32 = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(4096);
    let n = (n / 64).max(1) * 64;
    std::fs::create_dir_all(out)?;

    let description = DeviceDescription::from_khronos_json(&std::fs::read_to_string(profile)?, None)?;
    let device = Device::new(description, DevicePolicy::default())?;
    let bytes = std::fs::read(input)?;
    let library = if input.ends_with(".air") { Library::from_air(&bytes)? } else { Library::parse(&bytes)? };
    let function = FunctionDescriptor::new(library.function(kernel)?);
    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
    let pipeline = device.compile_compute_pipeline(&descriptor, &Budget::standard())?;

    let (bufs, group, threadgroup) = scenario(kernel, n)?;
    let mut table = StageTable::default();
    for (index, length) in threadgroup {
        table.threadgroup_lengths.insert(index, length);
    }
    for b in &bufs {
        table.buffers.insert(
            b.slot,
            BoundBuffer::Buffer { length: b.init.len() as u64, offset: 0, gpu_address: 0x1_0000, device_address: None, attribute_stride: None },
        );
    }
    let mut state = BindState::default();
    state.stages.insert(Stage::Kernel, table);
    let plan = pipeline.plan(&device, &state.shape())?;
    if !plan.variant.is_empty() {
        return Err("the plan asks for another variant (not handled by M3)".into());
    }
    let dispatch = Dispatch::Threads { threads: [n, 1, 1], threads_per_group: [group, 1, 1] };
    let commands = plan.instantiate_dispatch(&state, &dispatch)?;
    if !commands.push_holes.is_empty() || commands.root_table.is_some() || !commands.descriptor_bytes.is_empty() {
        return Err("the dispatch needs device addresses, a root table or argument tables (not handled by M3)".into());
    }

    let spirv: Vec<u8> = pipeline.stage.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(out.join(format!("{kernel}.spv")), &spirv)?;

    let mut s = String::new();
    writeln!(s, "kernel {kernel}")?;
    writeln!(s, "spirv {kernel}.spv")?;
    writeln!(s, "entry {}", pipeline.stage.entry_point)?;
    writeln!(s, "threads {n} {group}")?;
    for b in &bufs {
        let init = format!("{kernel}.buf{}.init", b.slot);
        std::fs::write(out.join(&init), &b.init)?;
        let mut line = format!("buffer {} {} {init}", b.slot, b.init.len());
        if let Some(e) = &b.expect {
            let f = format!("{kernel}.buf{}.expect", b.slot);
            std::fs::write(out.join(&f), e)?;
            line += &format!(" {f}");
        }
        writeln!(s, "{line}")?;
    }
    let mut push_size = 0;
    for r in &pipeline.layout.push_constants {
        push_size = push_size.max(r.offset + r.size);
    }
    writeln!(s, "pushsize {push_size}")?;
    for w in &plan.descriptors {
        let slot = match &w.source {
            WriteSource::Buffer { slot } | WriteSource::InlineBytes { slot } if slot.class == SlotClass::Buffer => slot.index,
            other => return Err(format!("set {} binding {}: {other:?} is not a buffer (not handled by M3)", w.set, w.binding).into()),
        };
        let range = commands
            .descriptor_ranges
            .iter()
            .find(|r| r.set == w.set && r.binding == w.binding)
            .map(|r| (r.range.offset, r.range.range))
            .unwrap_or((0, 0));
        writeln!(s, "binding {} {} {} {:?} slot {slot} offset {} range {}", w.set, w.binding, w.array_element, w.ty, range.0, range.1)?;
    }
    for region in &commands.regions {
        if region.indirect.is_some() {
            return Err("indirect region (not handled by M3)".into());
        }
        let g = region.group_count;
        writeln!(s, "region {} {} {}", g[0], g[1], g[2])?;
        for e in &region.specialization.entries {
            let b = &region.specialization.data[e.offset as usize..(e.offset + e.size) as usize];
            writeln!(s, "spec {} {} {}", e.constant_id, e.size, hex(b))?;
        }
        for p in &region.push_constants {
            writeln!(s, "push {} {}", p.offset, hex(&p.bytes))?;
        }
    }
    writeln!(s, "end")?;
    std::fs::write(out.join(format!("{kernel}.bundle")), &s)?;
    print!("{s}");
    println!("relish-m3prep: {kernel}: {} SPIR-V words, {} bindings, {} regions -> {}", pipeline.stage.spirv.len(),
             plan.descriptors.len(), commands.regions.len(), out.display());
    Ok(())
}
