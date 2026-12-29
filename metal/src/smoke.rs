//! relish-smoke (feature "offline", tools/offline): this crate against a device that executes nothing (fake_iokit.c), for what a
//! compiler cannot see: panics, refusals, wrong plumbing. Every form of pipeline, draw and dispatch with our own shaders
//! (tools/offline/tests/*.metal); each must be made and encoded without an error. What is drawn is not looked at.
//! Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use crate::airlib::LinkedFunction;
use crate::*;

fn library(dev: &Device, dir: &str, name: &str) -> Result<Library> {
    dev.new_library_with_data(&std::fs::read(format!("{dir}/{name}"))?)
}

fn function(l: &Library, name: &str, constants: &[(u32, u32, u32)]) -> Result<FunctionDescriptor> {
    let v = constants.iter().fold(FunctionConstantValues::default(), |v, (i, ty, bits)| v.with_index(*i, FunctionConstantValue::new(*ty, bits.to_le_bytes().to_vec())));
    l.function_descriptor(name, v)
}

fn with_linked(mut f: FunctionDescriptor, list: &[(&str, FunctionDescriptor)]) -> FunctionDescriptor {
    f.linked = list.iter().map(|(n, d)| LinkedFunction { function: d.function.clone(), constants: d.constants.clone(), specialized_name: Some(n.to_string()) }).collect();
    f
}

fn attributes(list: &[(u32, u32, u32)], step_function: u32) -> Option<VertexDescriptor> {
    let attributes = list.iter().map(|(index, format, offset)| VertexAttribute { index: *index, format: *format, offset: *offset, buffer_index: 0 }).collect();
    Some(VertexDescriptor { attributes, layouts: vec![VertexLayout { buffer_index: 0, stride: 24, step_function, step_rate: (step_function != 0) as u32 }] })
}

type Case = (&'static str, RenderPipelineDescriptor);

fn pipelines(tests: &Library, linked: &Library) -> Result<Vec<Case>> {
    let ints = [(0, 29, 0), (1, 13, 8), (2, 3, 12)];
    let base = |v: &str, f: Option<&str>| -> Result<RenderPipelineDescriptor> {
        let mut d = RenderPipelineDescriptor { vertex: Some(function(tests, v, &[])?), vertex_descriptor: attributes(&ints, 1), ..Default::default() };
        d.fragment = f.map(|f| function(tests, f, &[])).transpose()?;
        d.color_formats[0] = d.fragment.as_ref().map(|_| pixel_format::RGBA8_UNORM);
        d.depth_format = Some(252);
        Ok(d)
    };
    let mut out: Vec<Case> = Vec::new();
    out.push(("integers as floats", base("v_floats", Some("f_plain"))?));
    let mut d = base("v_floats", Some("f_plain"))?;
    d.vertex_descriptor = attributes(&ints, 0);
    out.push(("constant step function", d));
    let mut d = base("v_floats", Some("f_plain"))?;
    d.vertex_descriptor = attributes(&ints, 2);
    out.push(("per instance", d));
    out.push(("depth only", base("v_floats", None)?));
    let mut d = base("v_depth", None)?;
    d.vertex_descriptor = None;
    out.push(("depth only, vertices from a buffer", d));
    let mut d = base("v_floats", Some("f_plain"))?;
    d.no_raster = true;
    out.push(("no rasterization", d));
    let mut d = base("v_void", None)?;
    d.vertex_descriptor = None;
    d.no_raster = true;
    out.push(("a vertex function that returns nothing", d));
    let mut d = base("v_far", Some("f_plain"))?;
    d.vertex_descriptor = None;
    out.push(("buffers 29 and 30", d));
    for m in 1..4 {
        let mut d = base("v_floats", Some("f_effect"))?;
        d.fragment = Some(with_linked(d.fragment.unwrap(), &[("effect", function(linked, "effect_mode", &[(0, 29, m), (1, 3, 0x3f00_0000)])?)]));
        d.color_formats[0] = Some(43);
        d.blend[0] = Some(Blend::ALPHA);
        out.push(("a linked function, blending into BGR5A1", d));
    }
    let mut d = base("v_floats", Some("f_effect2"))?;
    d.fragment = Some(with_linked(d.fragment.unwrap(), &[("effect", function(linked, "effect_nested", &[])?), ("blend", function(linked, "blend_over", &[])?)]));
    out.push(("linked functions that call each other", d));
    out.push(("sample_compare", base("v_floats", Some("f_compare"))?));
    Ok(out)
}

fn draws(dev: &Device, queue: &CommandQueue, cases: &[(&'static str, RenderPipelineState, bool)]) -> Result<()> {
    let target = |format: u32| -> Result<Texture> {
        let mut d = TextureDescriptor::new_2d(format, 64, 64, false);
        d.usage = USAGE_RENDER_TARGET | USAGE_SHADER_READ;
        dev.new_texture(&d)
    };
    let (plain, packed, depth) = (target(pixel_format::RGBA8_UNORM)?, target(43)?, target(252)?);
    let (vertices, indices, args) = (dev.new_buffer(4096)?, dev.new_buffer(1024)?, dev.new_buffer(256)?);
    let compare = dev.new_sampler_state(SamplerDescriptor { compare_function: 1, min_filter: 1, mag_filter: 1, ..Default::default() });
    for (name, pso, is_packed) in cases {
        let mut cb = queue.command_buffer();
        {
            let color = ColorAttachment::new(if *is_packed { &packed } else { &plain }, LoadAction::Clear, [0.0; 4]);
            let mut e = cb.render_command_encoder(&RenderPassDescriptor {
                colors: vec![Some(color)],
                depth: Some(DepthAttachment { texture: depth.clone(), level: 0, slice: 0, load_action: LoadAction::Clear, clear_depth: 1.0, stencil_load_action: LoadAction::DontCare, clear_stencil: 0, stencil: None }),
            })?;
            e.set_render_pipeline_state(pso);
            for i in [0, 1, 29, 30] {
                e.set_vertex_buffer(&vertices, 64 + 16 * i as u64, i);
            }
            e.set_fragment_bytes(&[0; 64], 0);
            e.set_fragment_texture(&depth, 0);
            e.set_fragment_sampler_state(&compare, 0);
            e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            e.draw_primitives(PrimitiveType::TriangleStrip, 1, 4, 3, 2);
            e.draw_indexed_primitives(PrimitiveType::Triangle, 6, IndexType::UInt16, &indices, 128, 1, 2, 0);
            e.draw_indexed_primitives(PrimitiveType::Triangle, 6000, IndexType::UInt32, &indices, 512, 1, 0, 0); // past its end
            e.draw_primitives_indirect(PrimitiveType::Triangle, &args, 16);
            e.draw_indexed_primitives_indirect(PrimitiveType::Triangle, IndexType::UInt16, &indices, 64, &args, 32);
            e.draw_primitives(PrimitiveType::Point, 0, 1, 1, 0);
        }
        cb.commit();
        cb.wait_until_completed();
        match cb.error() {
            Some(why) => return Err(format!("draws with \"{name}\": {why}").into()),
            None => println!("ok   draws: {name}"),
        }
    }
    Ok(())
}

fn kernels(dev: &Device, queue: &CommandQueue, tests: &Library, linked: &Library) -> Result<()> {
    let effect = with_linked(function(tests, "k_effect", &[])?, &[("effect", function(linked, "effect_tint", &[])?)]);
    kernels_of(dev, queue, vec![effect, function(tests, "k_fill", &[])?, function(tests, "k_null", &[])?])
}

fn kernels_of(dev: &Device, queue: &CommandQueue, list: Vec<FunctionDescriptor>) -> Result<()> {
    for f in list {
        let name = f.function.name().to_string();
        println!("ok   reflection of {name}: {} bytes", reflect(&f)?.len());
        let ready = KernelReady::new(dev.raw_device(), &f).map_err(|e| format!("kernel {name}: {e}"))?;
        let pso = dev.new_compute_pipeline_state_ready(Ok(ready))?;
        let buffer = dev.new_buffer(65536)?;
        let mut cb = queue.command_buffer();
        {
            let mut e = cb.compute_command_encoder();
            e.set_compute_pipeline_state(&pso);
            e.set_buffer(&buffer, 0, 0);
            e.set_bytes(&[0; 256], 1);
            e.dispatch_threads([100, 3, 1], [64, 1, 1]);
            e.dispatch_threadgroups([4, 1, 1], [64, 1, 1]);
            if flags::INDIRECT {
                e.dispatch_threadgroups_indirect(&buffer, 4096, [32, 1, 1]);
                e.dispatch_threadgroups([2, 1, 1], [64, 1, 1]);
            }
        }
        cb.commit();
        cb.wait_until_completed();
        if let Some(why) = cb.error() {
            return Err(format!("dispatches of {name}: {why}").into());
        }
        println!("ok   dispatches: {name}");
    }
    Ok(())
}

/// 406: what a pipeline reads through argument buffers is found by the handles in them, each at its own index
fn argument_buffers(dev: &Device, lib: &Library) -> Result<()> {
    let queue = dev.new_command_queue();
    let mut d = RenderPipelineDescriptor { vertex: Some(function(lib, "v_args", &[])?), fragment: Some(function(lib, "f_args", &[])?), ..Default::default() };
    d.color_formats[0] = Some(pixel_format::RGBA8_UNORM);
    let p = dev.new_render_pipeline_state(lib, &d)?;
    let texture = || -> Result<Texture> {
        let mut t = TextureDescriptor::new_2d(pixel_format::RGBA8_UNORM, 16, 16, false);
        t.usage = USAGE_RENDER_TARGET | USAGE_SHADER_READ;
        dev.new_texture(&t)
    };
    let (textures, smp) = ([texture()?, texture()?, texture()?, texture()?], dev.new_sampler_state(SamplerDescriptor::default()));
    let (args, colors) = (dev.new_buffer(4096)?, dev.new_buffer(4096)?);
    let put = |at: usize, v: u64| unsafe { std::ptr::write_unaligned(args.contents().add(at) as *mut u64, v) };
    // Mixed (argbuf.metal) at 512, Plain at 1024: handles where the compiler put the members
    let mixed = [(16, argbuf::texture_id(&textures[0])), (32, argbuf::texture_id(&textures[1])), (40, argbuf::texture_id(&textures[2])), (48, argbuf::texture_id(&textures[3])),
        (56, argbuf::sampler_id(&smp))];
    for (at, v) in mixed {
        put(512 + at, v);
    }
    put(1024 + 16, argbuf::buffer_address(&colors) + 64);
    let bytes = |at: usize| unsafe { std::slice::from_raw_parts(args.contents().add(at), 4096 - at) };
    let mut seen = Vec::new();
    for (stage, at) in [(0, 1024), (1, 512)] {
        argbuf::resolve(p.members(stage), |_| Some(bytes(at)), |index, r| {
            seen.push(match r {
                argbuf::Resource::Buffer(b, off) => format!("{stage} buffer {} +{off}", b == colors),
                argbuf::Resource::Texture(t) => format!("{stage} texture {:?}", textures.iter().position(|x| std::sync::Arc::ptr_eq(&x.0, &t.0))),
                argbuf::Resource::Sampler(s) => format!("{stage} sampler {}", s.id() == smp.id()),
            });
            assert!(index >= argbuf::AT);
        });
    }
    seen.sort();
    let want = ["0 buffer true +64", "1 sampler true", "1 texture Some(0)", "1 texture Some(2)"];
    if seen != want {
        return Err(format!("argument buffers: {seen:?}, not {want:?}").into());
    }
    drop(textures);
    let mut lost = 0;
    argbuf::resolve(p.members(1), |_| Some(bytes(512)), |_, _| lost += 1);
    if lost != 1 {
        return Err(format!("argument buffers: {lost} resources found after the textures were gone").into());
    }
    println!("ok   argument buffers: {} members read, handles found, freed ones not", want.len());
    let _ = queue;
    Ok(())
}

/// a list of kernels dispatched in every way
fn more_kernels(dev: &Device, lib: &Library, names: &[&str]) -> Result<()> {
    kernels_of(dev, &dev.new_command_queue(), names.iter().map(|n| function(lib, n, &[])).collect::<Result<Vec<_>>>()?)
}

fn run(dir: &str) -> Result<()> {
    let dev = Device::system_default()?;
    let (tests, linked) = (library(&dev, dir, "tests.metallib")?, library(&dev, dir, "linked.metallib")?);
    let air = library(&dev, dir, "linked.air");
    println!("ok   a bare AIR module: {}", air.map_or_else(|e| format!("refused, {e}"), |l| format!("{:?}", l.function_list())));
    let mut made = Vec::new();
    for (name, d) in pipelines(&tests, &linked)? {
        dev.render_job(&tests, &d)?.run();
        let p = dev.new_render_pipeline_state(&tests, &d).map_err(|e| format!("pipeline \"{name}\": {e}"))?;
        if !p.path().starts_with("own") {
            return Err(format!("pipeline \"{name}\" is not our own compiler's").into());
        }
        if let Some(f) = &d.fragment {
            reflect(f)?;
        }
        println!("ok   pipeline: {name}, {} bytes of reflection", reflect(d.vertex.as_ref().unwrap())?.len());
        made.push((name, p, d.color_formats[0] == Some(43)));
    }
    let queue = dev.new_command_queue();
    draws(&dev, &queue, &made)?;
    kernels(&dev, &queue, &tests, &linked)?;
    if flags::INDIRECT {
        more_kernels(&dev, &library(&dev, dir, "argbuf.metallib")?, &["k_grid"])?;
    }
    if flags::ARGBUF {
        argument_buffers(&dev, &library(&dev, dir, "argbuf.metallib")?)?;
    }
    Ok(())
}

/// 0: every case passed
#[no_mangle]
pub unsafe extern "C" fn relish_smoke_main(dir: *const std::ffi::c_char) -> i32 {
    match run(&unsafe { CStr::from_ptr(dir) }.to_string_lossy()) {
        Ok(()) => {
            println!("PASS");
            0
        }
        Err(e) => {
            println!("FAIL {e}");
            1
        }
    }
}
