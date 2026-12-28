//! Render pipelines and render command encoders (M5, first cut): metal2vulkan's vertex and fragment SPIR-V become
//! gallium vertex and fragment shaders; a render pass draws into one color attachment, cleared or loaded; draws
//! fetch their vertices in the shaders (`[[vertex_id]]` and buffers). Blending, depth/stencil, vertex descriptors,
//! indexed and indirect draws come next. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;
// 350: relish's shared objects counted atomically (Arc, under the old name): the encode thread records Core
// Animation's calls (cloning the textures, buffers and pipelines they name) without the driver lock while the replay
// thread replays under it (nmb.rs entry_split). Their other state is still only touched under the lock.
use std::sync::Arc as Rc;

use metal2vulkan::bind::{
    BindShape, BindState, BindingPlan, BoundBuffer, BoundSampler, BoundTexture, DrawCall, IndexBufferRef, IndirectRef,
    StageTable,
};
use metal2vulkan::cache::{SpecializationKey, VariantKey};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipeline as M2vRenderPipeline,
    RenderPipelineDescriptor as M2vRenderPipelineDescriptor, Stage, StageSource, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor as M2vVertexDescriptor, VertexStride,
};
use metal2vulkan::vk;

use crate::ffi::*;
use crate::{
    mtl, plan_bindings, Buffer, CommandBuffer, Device, DeviceInner, Error, Library, Result, SamplerState, Source,
    Texture,
};

/// MTLRenderPipelineColorAttachmentDescriptor's blending (MTLBlendFactor and MTLBlendOperation values)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    pub source_rgb: u32,
    pub destination_rgb: u32,
    pub rgb_operation: u32,
    pub source_alpha: u32,
    pub destination_alpha: u32,
    pub alpha_operation: u32,
}

impl Blend {
    /// source-over: rgb and alpha source * sourceAlpha + destination * (1 - sourceAlpha)
    pub const ALPHA: Blend = Blend {
        source_rgb: 4,      // MTLBlendFactorSourceAlpha
        destination_rgb: 5, // MTLBlendFactorOneMinusSourceAlpha
        rgb_operation: 0,   // MTLBlendOperationAdd
        source_alpha: 4,
        destination_alpha: 5,
        alpha_operation: 0,
    };
}

/// MTLVertexAttributeDescriptor (`format`: MTLVertexFormat)
#[derive(Clone, Copy, Debug)]
pub struct VertexAttribute {
    pub index: u32,
    pub format: u32,
    pub offset: u32,
    pub buffer_index: u32,
}

/// MTLVertexBufferLayoutDescriptor (`step_function`: MTLVertexStepFunction, 1 per vertex, 2 per instance)
#[derive(Clone, Copy, Debug)]
pub struct VertexLayout {
    pub buffer_index: u32,
    pub stride: u32,
    pub step_function: u32,
    pub step_rate: u32,
}

/// MTLVertexDescriptor
#[derive(Clone, Debug, Default)]
pub struct VertexDescriptor {
    pub attributes: Vec<VertexAttribute>,
    pub layouts: Vec<VertexLayout>,
}

/// 331: a render pipeline's front key: a SHA-256 of everything new_render_pipeline_state makes metal2vulkan's
/// descriptor from (each stage function's content hash, entry name and constant values; formats, blending, write
/// masks, vertex descriptor, samples) and of this build of librelish_nmb.dylib (its size and time on disk: another
/// build may key or compile differently). metal2vulkan's own key (render_variant_key) decodes and specializes both
/// functions to find it: ~20 ms per new pipeline on Core Animation's thread (kern.sweet_profile 329b, flush330.txt:
/// 22-52 new pipelines per 10 s, none made before in the process). m2v_cache keeps front key -> pipeline key on disk.
/// None (no front key, the full path as before) for linked functions, dynamic libraries, or a function by name only.
// relish-front-key {
pub(crate) fn front_key(desc: &RenderPipelineDescriptor) -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let build = crate::m2v_cache::build_id()?;
    let mut h = Sha256::new();
    h.update(b"relish/m2v-front/v1\0");
    h.update(build.as_bytes());
    let mut stage = |f: Option<&FunctionDescriptor>, named: Option<&str>| -> Option<()> {
        match f {
            Some(f) => {
                if f.linked != Default::default() || f.libraries != Default::default() {
                    return None;
                }
                let info = f.function.info();
                h.update(b"F");
                h.update(info.air_hash);
                h.update(info.name.as_bytes());
                h.update(b"\0");
                h.update(format!("{:?}", f.constants).as_bytes());
            }
            None if named.is_some() => return None,
            None => h.update(b"-"),
        }
        Some(())
    };
    stage(desc.vertex.as_ref(), Some(desc.vertex_function.as_str()).filter(|_| desc.vertex.is_none()))?;
    stage(desc.fragment.as_ref(), desc.fragment_function.as_deref().filter(|_| desc.fragment.is_none()))?;
    h.update(
        format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}",
            desc.color_formats, desc.blend, desc.write_mask, desc.depth_format, desc.stencil_format, desc.vertex_descriptor, desc.sample_count
        )
        .as_bytes(),
    );
    Some(h.finalize().into())
}
// relish-front-key }

/// 333: metal2vulkan's work for a new render pipeline (key, cache lookup, compile on a miss), taken out from under the
/// driver lock: only metal2vulkan's own shared, immutable objects (Device::m2v_render_job)
pub struct M2vRenderJob {
    m2v: metal2vulkan::device::Device,
    d: M2vRenderPipelineDescriptor,
    front: Option<[u8; 32]>,
    /// relish's gallium device, for the AIR frontend's build (rg_air_prepare reads only what never changes of it)
    raw: usize,
}

impl M2vRenderJob {
    /// Into metal2vulkan's caches (memory and disk), where the pipeline's creation under the lock then finds it.
    /// 384: the AIR frontend first; metal2vulkan only for a pipeline that one does not take.
    pub fn run(&self) {
        if let Some(a) = OwnAsk::new(&self.d) {
            if OWN_KEPT.lock().unwrap_or_else(|e| e.into_inner()).contains(&(self.raw, a.key)) {
                return; // another pipeline has these shaders
            }
            if a.prepare(self.raw as *mut rg_device) {
                return;
            }
        }
        let _ = crate::m2v_cache::render(&self.m2v, &self.d, &VariantKey::new(), self.front);
    }
}

/// MTLRenderPipelineDescriptor (the parts handled so far)
#[derive(Clone, Debug, Default)]
pub struct RenderPipelineDescriptor {
    pub vertex_function: String,
    pub fragment_function: Option<String>,
    /// the vertex function with its constant values: used instead of `vertex_function` when set
    pub vertex: Option<FunctionDescriptor>,
    /// the fragment function with its constant values: used instead of `fragment_function` when set
    pub fragment: Option<FunctionDescriptor>,
    /// MTLPixelFormat of each color attachment
    pub color_formats: [Option<u32>; 8],
    /// blending of each color attachment (None: off)
    pub blend: [Option<Blend>; 8],
    /// MTLColorWriteMask of each color attachment (None: all)
    pub write_mask: [Option<u32>; 8],
    pub depth_format: Option<u32>,
    pub stencil_format: Option<u32>,
    pub vertex_descriptor: Option<VertexDescriptor>,
    /// rasterSampleCount (0 or 1: single sample)
    pub sample_count: u32,
}

/// A render pipeline's compiled gallium shaders. Shared device-wide (DeviceInner::shaders) by every pipeline with the
/// same SPIR-V, entry points, specialization and bindings: WindowServer makes a new pipeline object for the same
/// functions again and again, and one fragment shader (395443 words of SPIR-V) cost ~2.6 s to create and ~12 s of
/// ir3 at its first draw each time (2026-12-11: a stall of 12-64 s every ~15 s for minutes after boot).
pub(crate) struct Shaders {
    dev: *mut rg_device,
    vs: *mut rg_shader,
    fs: *mut rg_shader,
}

impl Drop for Shaders {
    fn drop(&mut self) {
        unsafe {
            rg_shader_destroy(self.dev, self.vs);
            rg_shader_destroy(self.dev, self.fs);
        }
    }
}

/// The device-wide key of a set of shaders: everything rg_shader_create is given.
fn shaders_key(vertex: &StageCode, fragment: Option<&StageCode>, values: &[rg_spec], bindings: &[rg_binding]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for code in std::iter::once(Some(vertex)).chain(std::iter::once(fragment)) {
        match code {
            Some(c) => {
                c.spirv.len().hash(&mut h);
                c.spirv.hash(&mut h);
                c.entry.hash(&mut h);
            }
            None => 0usize.hash(&mut h),
        }
    }
    for v in values {
        (v.id, v.size, v.value).hash(&mut h);
    }
    for b in bindings {
        (b.set, b.binding, b.index, b.uniform, b.kind).hash(&mut h);
    }
    h.finish()
}

struct RenderPlan {
    plan: BindingPlan,
    bindings: Vec<rg_binding>,
    sources: Vec<(Stage, Source)>,
    shaders: RefCell<HashMap<SpecializationKey, Rc<Shaders>>>,
    /// the AIR frontend's shaders for this plan (AIR draw, /var/local/relish-nmb-air-draw)
    air: RefCell<AirState>,
}

/// Where a plan's AIR shaders are (RenderPipelineState::air_shaders).
enum AirState {
    Unasked,
    /// being built by the AIR worker (relish_gallium.c rg_air_render) under this key
    Pending(u64),
    Ready(Rc<Shaders>),
    /// stays on metal2vulkan
    Off,
}

/// A pipeline's AIR shaders in the native layout (322): drawn without metal2vulkan's binding plan (draw_native).
pub(crate) struct AirNative {
    shaders: Rc<Shaders>,
    n: rg_air_native,
    dev: *mut rg_device,
}

impl Drop for AirNative {
    fn drop(&mut self) {
        for st in &self.n.fixed {
            for f in st {
                if !f.is_null() {
                    unsafe { rg_sampler_destroy(self.dev, *f) };
                }
            }
        }
    }
}

enum AirNativeState {
    Unasked,
    Pending(u64),
    Ready(Rc<AirNative>),
    Off,
}

/// AIR draw's native layout: on with AIR draw unless /var/local/relish-nmb-air-plan exists (read once a process)
pub(crate) fn air_native_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| unsafe { rg_air_draw_on() } && !std::path::Path::new("/var/local/relish-nmb-air-plan").exists())
}

fn bits(mut m: u32) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let i = m.trailing_zeros();
        m &= m - 1;
        Some(i)
    })
}

/// A Metal function's constant values as the AIR frontend takes them (index, bits), by index or by name.
pub(crate) fn air_consts(fd: &FunctionDescriptor) -> Vec<rg_air_const> {
    let info = fd.function.info();
    let bits = |b: &[u8]| {
        let mut w = [0u8; 8];
        let n = b.len().min(8);
        w[..n].copy_from_slice(&b[..n]);
        u64::from_le_bytes(w)
    };
    let mut consts: Vec<rg_air_const> = Vec::new();
    let add = |consts: &mut Vec<rg_air_const>, i: u32, b: &[u8]| {
        consts.push(rg_air_const { index: i, supplied: 1, bits: bits(b) });
        // 386: a vector's bytes 8 to 15 (RenderBox's uint4), in an entry of their own (RG_AIR_CONST_HI)
        if b.len() > 8 {
            consts.push(rg_air_const { index: i | 0x8000_0000, supplied: 1, bits: bits(&b[8..]) });
        }
    };
    for (i, v) in &fd.constants.by_index {
        add(&mut consts, *i, &v.bytes);
    }
    for (name, v) in &fd.constants.by_name {
        if let Some(i) = info.constants.iter().find(|c| &c.name == name).and_then(|c| c.index) {
            if !consts.iter().any(|c| c.index == i) {
                add(&mut consts, i, &v.bytes);
            }
        }
    }
    // in index order: the by-name map's order is a hash map's, different in every process, and the list is hashed into
    // the AIR cache keys (every fixed_frag_lph_cph variant, ~60 constants by name, built again on each launch: 323)
    consts.sort_by_key(|c| c.index);
    consts
}

struct StageCode {
    spirv: Vec<u32>,
    entry: CString,
}

/// What draw culling (nmb::cull_pass) needs to know of a render pipeline, worked out once as it is made (2026-12-19,
/// after ios-redfin's HM_CULL / hakios-metal cullNote, MIT).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CullInfo {
    /// color attachments the pipeline writes (a write mask not 0)
    pub writes: u8,
    /// the attachments it writes opaquely: all of `writes` when each has blending off and the full mask and the
    /// fragment stage neither discards, writes a sample mask, nor reads its target; else 0
    pub opaque: u8,
    /// blending on an attachment it writes
    pub blends: bool,
    /// framebuffer fetch: the attachments it reads itself (input or storage attachments)
    pub reads: u8,
    /// a stage writes memory other than its attachments (storage buffers, images, atomics): never culled, never a cover
    pub side_effects: bool,
    pub single_sample: bool,
    /// vertex attribute 0: (MTLVertexFormat, offset, buffer index, layout stride, per vertex)
    pub attr0: Option<(u32, u32, u32, u32, bool)>,
}

/// SPIR-V facts for culling: (discards, sample mask built-in, writes memory). Unknown or odd code: all true.
fn spirv_cull_facts(w: &[u32]) -> (bool, bool, bool) {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return (true, true, true);
    }
    let (mut kill, mut smask, mut writes) = (false, false, false);
    // pointers into storage memory (StorageBuffer 12, PhysicalStorageBuffer 5349, Uniform 2 for BufferBlock SSBOs),
    // followed through access chains, copies, selects and phis; two passes for forward references
    let mut mem: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for _ in 0..2 {
        let mut i = 5;
        while i < w.len() {
            let n = (w[i] >> 16) as usize;
            let op = w[i] & 0xffff;
            if n == 0 || i + n > w.len() {
                return (true, true, true);
            }
            let ins = &w[i..i + n];
            match op {
                59 if n >= 4 && matches!(ins[3], 2 | 12 | 5349) => {
                    mem.insert(ins[2]);
                }
                65 | 66 | 67 | 70 | 83 | 124 if n >= 4 && mem.contains(&ins[3]) => {
                    mem.insert(ins[2]);
                }
                120 if n >= 3 => {
                    mem.insert(ins[2]);
                }
                169 if n >= 6 && (mem.contains(&ins[4]) || mem.contains(&ins[5])) => {
                    mem.insert(ins[2]);
                }
                245 if n >= 5 && ins[3..].iter().step_by(2).any(|v| mem.contains(v)) => {
                    mem.insert(ins[2]);
                }
                62 | 63 if n >= 2 && mem.contains(&ins[1]) => writes = true,
                // a storage pointer handed to a function: what the callee does with it is not followed
                57 if n >= 4 && ins[4..].iter().any(|v| mem.contains(v)) => writes = true,
                99 => writes = true,
                227..=242 | 5614 | 5615 | 6035 => writes = true,
                252 | 4416 | 5380 => kill = true,
                71 if n >= 4 && ins[2] == 11 && ins[3] == 20 => smask = true,
                72 if n >= 5 && ins[3] == 11 && ins[4] == 20 => smask = true,
                _ => {}
            }
            i += n;
        }
    }
    (kill, smask, writes)
}

/// What metal2vulkan makes of a pipeline: its compiled stages, layout and fixed-function state.
struct M2vPart {
    pipeline: M2vRenderPipeline,
    vertex: StageCode,
    fragment: Option<StageCode>,
    push_size: u32,
    state: *mut rg_render_state,
    cull: CullInfo,
}

/// 384: a pipeline made without metal2vulkan's compiler: what the AIR frontend's shaders read and write, with the vertex
/// elements and the blend state worked out here from the Metal descriptor. metal2vulkan's part is made only if a draw
/// needs it (an indirect draw, indices past their buffer).
struct OwnState {
    state: *mut rg_render_state,
    velems: *mut rg_velems,
    /// the vertex buffers fetched: (gallium binding, Metal buffer index)
    buffers: Vec<(u32, u32)>,
    /// color attachments a draw writes or reads (touches_color)
    touches: u8,
}

/// The AIR frontend's build of a render pipeline in the native layout, as asked for (OwnAsk::new: None when the pipeline
/// has something only metal2vulkan does yet).
struct OwnAsk<'a> {
    key: u64,
    vbc: &'a [u8],
    fbc: &'a [u8],
    ve: CString,
    fe: CString,
    vc: Vec<rg_air_const>,
    fc: Vec<rg_air_const>,
    /// the vertex descriptor's attributes
    locs: Vec<u32>,
}

/// 384: pipelines made since the process started: without metal2vulkan's compiler, with it, and of the first, those that
/// needed it later after all
pub(crate) static OWN_STATS: [std::sync::atomic::AtomicU32; 3] = [const { std::sync::atomic::AtomicU32::new(0) }; 3];

/// 384: which (device, key) DeviceInner::own_shaders holds, to ask without the driver lock
static OWN_KEPT: std::sync::Mutex<std::collections::BTreeSet<(usize, u64)>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Why a pipeline goes to metal2vulkan, once per reason and process.
pub(crate) fn own_note(why: &str) {
    static TOLD: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut t = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    if t.len() < 400 && !t.iter().any(|w| w == why) {
        t.push(why.to_string());
        crate::nmb::note(&format!("pipeline through metal2vulkan: {why}"));
    }
}

/// MTLVertexFormat read as floats without a conversion of integers (normalized, packed, half, float); None: a format
/// not handled here
fn vertex_format_float(f: mtl::VertexFormat) -> Option<bool> {
    match f as u32 {
        7..=12 | 19..=24 | 25..=31 | 40..=42 | 47 | 48 | 51..=53 => Some(true),
        // unsigned integers read as integers; signed ones are left to metal2vulkan (it fetches them in the shader)
        1..=3 | 13..=15 | 36..=39 | 45 | 49 => Some(false),
        _ => None,
    }
}

impl<'a> OwnAsk<'a> {
    fn new(d: &'a M2vRenderPipelineDescriptor) -> Option<OwnAsk<'a>> {
        // /var/local/relish-nmb-m2v-for: a process that stays with metal2vulkan (rg_air_draw_on)
        if !air_native_enabled() {
            return None;
        }
        let (StageSource::Function(vfd), Some(StageSource::Function(ffd))) = (&d.vertex, d.fragment.as_ref()) else {
            own_note("no fragment function, or a stage that is not a function");
            return None;
        };
        for f in [vfd, ffd] {
            if f.linked != Default::default() || f.libraries != Default::default() {
                own_note("linked functions or dynamic libraries");
                return None;
            }
        }
        // the attachment formats whose blending or masks metal2vulkan rewrites (rotated channels, extended range, YCbCr)
        for c in d.color_attachments.iter().flatten() {
            // 386: and one gallium has no format for (XR10, two-plane: backboardd makes 45 such pipelines): no texture of
            // it can be made, so the pipeline never draws and is not worth metal2vulkan's compile
            if unsafe { rg_format_bytes(c.pixel_format as u32) } == 0 {
                continue;
            }
            if !matches!(c.pixel_format as u32, 1 | 10..=14 | 20 | 22..=25 | 30..=34 | 53..=55 | 60 | 62..=65 | 70..=74 | 80 | 81 | 90..=94 | 103..=105 | 110 | 112..=115 | 123..=125) {
                own_note(&format!("a color attachment of format {}", c.pixel_format as u32));
                return None;
            }
        }
        let locs: Vec<u32> = d.vertex_descriptor.as_ref().map(|v| v.attributes.keys().copied().collect()).unwrap_or_default();
        let (vinfo, finfo) = (vfd.function.info(), ffd.function.info());
        let (vc, fc) = (air_consts(vfd), air_consts(ffd));
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            // 389: the bitcode itself, not the hash its library states for it (whatever made the library wrote that)
            ("own2", vfd.function.air_bitcode().ok()?, vinfo.name, &vc, ffd.function.air_bitcode().ok()?, finfo.name, &fc, &locs).hash(&mut h);
            h.finish()
        };
        Some(OwnAsk {
            key,
            vbc: vfd.function.air_bitcode().ok()?,
            fbc: ffd.function.air_bitcode().ok()?,
            ve: CString::new(vinfo.name).ok()?,
            fe: CString::new(finfo.name).ok()?,
            vc,
            fc,
            locs,
        })
    }

    fn stages(&self) -> (rg_air_stage_in, rg_air_stage_in) {
        (
            rg_air_stage_in { bc: self.vbc.as_ptr(), size: self.vbc.len(), entry: self.ve.as_ptr(), consts: self.vc.as_ptr(), nconsts: self.vc.len() as u32 },
            rg_air_stage_in { bc: self.fbc.as_ptr(), size: self.fbc.len(), entry: self.fe.as_ptr(), consts: self.fc.as_ptr(), nconsts: self.fc.len() as u32 },
        )
    }

    /// Built or read from the cache on this thread; false: the AIR frontend refuses it.
    fn prepare(&self, dev: *mut rg_device) -> bool {
        let (v, f) = self.stages();
        unsafe { rg_air_prepare(dev, self.key, &v, &f, self.locs.as_ptr(), self.locs.len() as u32 | RG_AIR_OWN_ATTRS) == 1 }
    }
}

struct RenderInner {
    dev: Rc<DeviceInner>,
    m2v: std::cell::OnceCell<M2vPart>,
    /// 384: the pipeline as made without metal2vulkan
    own: Option<OwnState>,
    plans: RefCell<HashMap<BindShape, Rc<RenderPlan>>>,
    /// vertex element states by the bindings' strides (a per-bind stride makes one per stride set)
    velems: RefCell<HashMap<Vec<u32>, *mut rg_velems>>,
    /// metal2vulkan's description of the pipeline, for compiling its variants
    desc: M2vRenderPipelineDescriptor,
    /// the variant this pipeline was compiled under (empty: the pipeline as created)
    variant: VariantKey,
    /// the variants a binding shape asked for (BindingPlan::variant), compiled on first need
    variants: RefCell<Vec<(VariantKey, RenderPipelineState)>>,
    /// per binding shape: the variant to draw with, or none (this pipeline)
    variant_of: RefCell<HashMap<BindShape, Option<RenderPipelineState>>>,
    /// the pipeline's front key (front_key, 331), for its variants' too
    front: Option<[u8; 32]>,
    /// draw culling's facts of this pipeline
    cull: CullInfo,
    /// a Core Animation quad vertex function (fixed_vert_lph_spc, Vfx*): looked up by name once
    quad: std::cell::Cell<Option<bool>>,
    /// the pipeline's AIR shaders in the native layout (AIR draw, 322)
    air_native: RefCell<AirNativeState>,
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        self.plans.borrow_mut().clear();
        self.variant_of.borrow_mut().clear();
        self.variants.borrow_mut().clear();
        for (_, v) in self.velems.borrow_mut().drain() {
            unsafe { rg_velems_destroy(self.dev.raw, v) };
        }
        if let Some(p) = self.m2v.get() {
            unsafe { rg_render_state_destroy(self.dev.raw, p.state) }
        }
        if let Some(o) = &self.own {
            unsafe {
                rg_velems_destroy(self.dev.raw, o.velems);
                rg_render_state_destroy(self.dev.raw, o.state);
            }
        }
    }
}

/// MTLRenderPipelineState
#[derive(Clone)]
pub struct RenderPipelineState(Rc<RenderInner>);

impl RenderPipelineState {
    /// The address that names this pipeline in the debug log.
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as u64
    }
}

impl Device {
    /// `newRenderPipelineStateWithDescriptor:`
    pub fn new_render_pipeline_state(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<RenderPipelineState> {
        let d = self.m2v_desc(library, desc)?;
        // vertex attribute 0 and its layout, for draw culling's vertex box (nmb::cull_pass)
        let attr0 = desc.vertex_descriptor.as_ref().and_then(|vd| {
            let a = vd.attributes.iter().find(|a| a.index == 0)?;
            let l = vd.layouts.iter().find(|l| l.buffer_index == a.buffer_index)?;
            Some((a.format, a.offset, a.buffer_index, l.stride, l.step_function == 1))
        });
        let front = front_key(desc);
        if let Some(p) = self.build_own(&d, attr0, front) {
            OWN_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(p);
        }
        OWN_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.build_render(d, VariantKey::new(), attr0, front)
    }

    /// 384: a render pipeline from the AIR frontend's shaders and the Metal descriptor alone. None: something in it is
    /// metal2vulkan's to do (own_note says what).
    fn build_own(
        &self,
        d: &M2vRenderPipelineDescriptor,
        attr0: Option<(u32, u32, u32, u32, bool)>,
        front: Option<[u8; 32]>,
    ) -> Option<RenderPipelineState> {
        let ask = OwnAsk::new(d)?;
        let dev = self.0.raw;
        let kept = self.0.own_shaders.borrow().get(&ask.key).cloned();
        let native = match kept {
            Some(n) => n,
            None => {
                if !ask.prepare(dev) {
                    return None;
                }
                let (v, f) = ask.stages();
                let (mut vs, mut fs) = (std::ptr::null_mut(), std::ptr::null_mut());
                let mut n = rg_air_native::default();
                let r = unsafe {
                    rg_air_render(dev, ask.key, &v, &f, std::ptr::null(), 0, ask.locs.as_ptr(), ask.locs.len() as u32 | RG_AIR_OWN_ATTRS, &mut vs, &mut fs, &mut n)
                };
                if r != 1 {
                    own_note("shaders built but not taken");
                    return None;
                }
                let native = Rc::new(AirNative { shaders: Rc::new(Shaders { dev, vs, fs }), n, dev });
                self.0.own_shaders.borrow_mut().insert(ask.key, native.clone());
                OWN_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((dev as usize, ask.key));
                native
            }
        };
        let n = &native.n;
        // vertex elements: the attributes the shader reads, by rising Metal index (rg_air_native.attrs)
        let (mut attrs, mut binds): (Vec<rg_vertex_attr>, Vec<rg_vertex_binding>) = (Vec::new(), Vec::new());
        let mut buffers: Vec<(u32, u32)> = Vec::new();
        for (i, index) in bits(n.attrs).enumerate() {
            let vd = d.vertex_descriptor.as_ref()?;
            let a = vd.attributes.get(&index)?;
            let l = vd.layouts.get(&a.buffer_index)?;
            if vertex_format_float(a.format) != Some(n.attrs_float & (1 << index) != 0) {
                own_note(&format!("vertex format {} read as {}", a.format as u32, if n.attrs_float & (1 << index) != 0 { "floats" } else { "integers" }));
                return None;
            }
            let align = metal2vulkan::metal::vertex::vertex_alignment(a.format).ok()?.max(1);
            let stride = l.stride.filter(|s| *s <= 2048 && s % align == 0);
            let step = l.step_function as u32;
            let (Some(stride), true, true) = (stride, a.offset % align == 0 && a.offset <= 2047, step == 1 || (step == 2 && l.step_rate > 0)) else {
                own_note(&format!("vertex layout: stride {:?}, offset {}, step function {step} rate {}", l.stride, a.offset, l.step_rate));
                return None;
            };
            let binding = match buffers.iter().find(|b| b.1 == a.buffer_index) {
                Some(b) => b.0,
                None => {
                    let b = buffers.len() as u32;
                    buffers.push((b, a.buffer_index));
                    binds.push(rg_vertex_binding { binding: b, stride, per_instance: (step == 2) as u32, divisor: l.step_rate });
                    b
                }
            };
            let vk_format = metal2vulkan::metal::vertex::vk_vertex_format(a.format).ok()?.as_raw() as u32;
            attrs.push(rg_vertex_attr { location: i as u32, binding, vk_format, offset: a.offset });
        }
        // the blend state, by metal2vulkan's tables (no shader of its is needed for them)
        let mut rd = rg_render_desc::default();
        let mut cull = CullInfo { attr0, single_sample: d.raster_sample_count <= 1, ..Default::default() };
        let mut all_opaque = true;
        for (i, c) in d.color_attachments.iter().enumerate().take(8) {
            let Some(c) = c else { continue };
            rd.ncolor = i as u32 + 1;
            // an attachment the fragment function does not write keeps what it holds
            let mask = if n.colors & (1 << i) != 0 { metal2vulkan::metal::state::color_write_mask(c.write_mask).ok()?.as_raw() } else { 0 };
            rd.rt[i].write_mask = mask;
            let blend = metal2vulkan::metal::state::blend_state(c, self.0.m2v.profile()).ok()?;
            if let Some(b) = &blend {
                rd.rt[i] = rg_blend_rt {
                    enable: 1,
                    src_color: b.src_color.as_raw(),
                    dst_color: b.dst_color.as_raw(),
                    color_op: b.color_op.as_raw(),
                    src_alpha: b.src_alpha.as_raw(),
                    dst_alpha: b.dst_alpha.as_raw(),
                    alpha_op: b.alpha_op.as_raw(),
                    write_mask: mask,
                };
            }
            if mask != 0 {
                cull.writes |= 1 << i;
                cull.blends |= blend.is_some();
                all_opaque &= blend.is_none() && mask & 0xf == 0xf;
            }
        }
        // framebuffer fetch: which attachment is not known here, so all of them count as read
        if n.fbfetch != 0 {
            cull.reads = d.color_attachments.iter().enumerate().take(8).filter(|(_, c)| c.is_some()).fold(0, |m, (i, _)| m | 1 << i);
        }
        cull.side_effects = n.facts & (RG_AIR_FACT_FS_WRITES | RG_AIR_FACT_VS_WRITES) != 0;
        if all_opaque && cull.writes != 0 && n.facts & (RG_AIR_FACT_DISCARD | RG_AIR_FACT_SAMPLE_MASK) == 0 && cull.reads == 0 && cull.single_sample {
            cull.opaque = cull.writes;
        }
        let velems = if attrs.is_empty() {
            std::ptr::null_mut()
        } else {
            let v = unsafe { rg_velems_create(dev, attrs.as_ptr(), attrs.len() as u32, binds.as_ptr(), binds.len() as u32) };
            if v.is_null() {
                own_note("gallium could not make the vertex element state");
                return None;
            }
            v
        };
        let own = OwnState { state: unsafe { rg_render_state_create(dev, &rd) }, velems, buffers, touches: cull.writes | cull.reads };
        Some(self.render_state(d.clone(), VariantKey::new(), front, cull, None, Some((own, native))))
    }

    fn render_state(
        &self,
        d: M2vRenderPipelineDescriptor,
        variant: VariantKey,
        front: Option<[u8; 32]>,
        cull: CullInfo,
        part: Option<M2vPart>,
        own: Option<(OwnState, Rc<AirNative>)>,
    ) -> RenderPipelineState {
        let m2v = std::cell::OnceCell::new();
        if let Some(p) = part {
            let _ = m2v.set(p);
        }
        let (own, native) = match own {
            Some((o, n)) => (Some(o), AirNativeState::Ready(n)),
            None => (None, AirNativeState::Unasked),
        };
        RenderPipelineState(Rc::new(RenderInner {
            dev: self.0.clone(),
            m2v,
            own,
            plans: RefCell::new(HashMap::new()),
            velems: RefCell::new(HashMap::new()),
            desc: d,
            variant,
            variants: RefCell::new(Vec::new()),
            variant_of: RefCell::new(HashMap::new()),
            front,
            cull,
            quad: std::cell::Cell::new(None),
            air_native: RefCell::new(native),
        }))
    }

    /// 333: what metal2vulkan needs to key and compile this pipeline, to run without the driver lock (M2vRenderJob)
    pub fn m2v_render_job(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<M2vRenderJob> {
        Ok(M2vRenderJob { m2v: self.0.m2v.clone(), d: self.m2v_desc(library, desc)?, front: front_key(desc), raw: self.0.raw as usize })
    }

    /// 358: the `reflection:` of the render pipeline `desc` describes (metal2vulkan, from the functions' AIR)
    pub fn render_reflection(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<metal2vulkan::reflection::RenderPipelineReflection> {
        Ok(self.m2v_desc(library, desc)?.reflection(&metal2vulkan::Budget::standard())?)
    }

    /// metal2vulkan's descriptor of a render pipeline
    // relish-front-key {
    fn m2v_desc(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<M2vRenderPipelineDescriptor> {
        let vf = match &desc.vertex {
            Some(v) => v.clone(),
            None => FunctionDescriptor::new(library.inner.function(&desc.vertex_function)?),
        };
        let mut d = M2vRenderPipelineDescriptor::new(StageSource::Function(vf));
        if let Some(f) = &desc.fragment {
            d.fragment = Some(StageSource::Function(f.clone()));
        } else if let Some(f) = &desc.fragment_function {
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(library.inner.function(f)?)));
        }
        for (i, f) in desc.color_formats.iter().enumerate() {
            if let Some(f) = f {
                let mut c = ColorAttachmentDescriptor::new(mtl::PixelFormat::try_from(crate::public_format(*f))?);
                if let Some(b) = desc.blend[i] {
                    c.blending_enabled = true;
                    c.source_rgb_blend_factor = mtl::BlendFactor::try_from(b.source_rgb)?;
                    c.destination_rgb_blend_factor = mtl::BlendFactor::try_from(b.destination_rgb)?;
                    c.rgb_blend_operation = mtl::BlendOperation::try_from(b.rgb_operation)?;
                    c.source_alpha_blend_factor = mtl::BlendFactor::try_from(b.source_alpha)?;
                    c.destination_alpha_blend_factor = mtl::BlendFactor::try_from(b.destination_alpha)?;
                    c.alpha_blend_operation = mtl::BlendOperation::try_from(b.alpha_operation)?;
                }
                if let Some(m) = desc.write_mask[i] {
                    c.write_mask = mtl::ColorWriteMask::try_from(m)?;
                }
                d.color_attachments[i] = Some(c);
            }
        }
        if let Some(vd) = &desc.vertex_descriptor {
            let mut v = M2vVertexDescriptor::new();
            for l in &vd.layouts {
                let mut layout = VertexBufferLayoutDescriptor::new(Some(l.stride));
                layout.step_function = mtl::VertexStepFunction::try_from(l.step_function)?;
                layout.step_rate = l.step_rate;
                v.layouts.insert(l.buffer_index, layout);
            }
            for a in &vd.attributes {
                v.attributes.insert(a.index, VertexAttributeDescriptor::new(mtl::VertexFormat::try_from(a.format)?, a.offset, a.buffer_index));
            }
            d.vertex_descriptor = Some(v);
        }
        d.raster_sample_count = desc.sample_count.max(1);
        if let Some(f) = desc.depth_format {
            d.depth_format = Some(mtl::PixelFormat::try_from(f)?);
        }
        if let Some(f) = desc.stencil_format {
            d.stencil_format = Some(mtl::PixelFormat::try_from(f)?);
        }
        Ok(d)
    }
    // relish-front-key }

    /// AIR shadow mode (2026-12-19; /var/local/relish-nmb-air-shadow names the process): the pipeline's functions also
    /// go straight from AIR to NIR (the AIR frontend, src/compiler/air) and through ir3, and are thrown away; one log
    /// line each from the background worker (relish_gallium.c rg_air_run: ir3 instructions, registers, waves, private
    /// memory, or "refused: CATEGORY: reason"). Once per function and
    /// constant values per process. metal2vulkan's shaders still draw.
    fn air_shadow(&self, d: &M2vRenderPipelineDescriptor) {
        if !unsafe { rg_air_shadow_on() } {
            return;
        }
        thread_local! {
            static SEEN: RefCell<std::collections::HashSet<u64>> = RefCell::new(std::collections::HashSet::new());
        }
        for (stage, src) in [(0u32, Some(&d.vertex)), (1u32, d.fragment.as_ref())] {
            let Some(StageSource::Function(fd)) = src else { continue };
            let info = fd.function.info();
            let consts = air_consts(fd);
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (stage, info.air_hash, info.name, &consts).hash(&mut h);
                h.finish()
            };
            if !SEEN.with(|s| s.borrow_mut().insert(key)) {
                continue;
            }
            let tag = if stage == 0 { "vs" } else { "fs" };
            let bc = match fd.function.air_bitcode() {
                Ok(b) => b,
                Err(e) => {
                    crate::nmb::note(&format!("air shadow {tag} {}: refused: no bitcode: {e:?}", info.name));
                    continue;
                }
            };
            let Ok(entry) = CString::new(info.name) else { continue };
            // the worker logs the result ("air shadow vs|fs NAME: ...")
            unsafe {
                rg_air_shadow(self.0.raw, stage, bc.as_ptr(), bc.len(), entry.as_ptr(), consts.as_ptr(), consts.len() as u32)
            };
        }
    }

    /// A render pipeline from metal2vulkan's description, as created (an empty variant) or under the variant a binding
    /// shape asked for.
    fn build_render(
        &self,
        d: M2vRenderPipelineDescriptor,
        variant: VariantKey,
        attr0: Option<(u32, u32, u32, u32, bool)>,
        front: Option<[u8; 32]>,
    ) -> Result<RenderPipelineState> {
        let part = self.m2v_part(&d, &variant, attr0, front)?;
        if variant.is_empty() {
            self.air_shadow(&d);
        }
        Ok(self.render_state(d, variant, front, part.cull, Some(part), None))
    }

    /// metal2vulkan's part of a pipeline: compiled, or from its caches.
    fn m2v_part(
        &self,
        d: &M2vRenderPipelineDescriptor,
        variant: &VariantKey,
        attr0: Option<(u32, u32, u32, u32, bool)>,
        front: Option<[u8; 32]>,
    ) -> Result<M2vPart> {
        let pipeline = crate::m2v_cache::render(&self.0.m2v, d, variant, front)?;
        let code = |stage: vk::ShaderStage| -> Result<Option<StageCode>> {
            match pipeline.stages.iter().find(|s| s.stage == stage) {
                Some(s) => Ok(Some(StageCode { spirv: s.spirv.to_vec(), entry: CString::new(s.entry_point.to_string())? })),
                None => Ok(None),
            }
        };
        let vertex = code(vk::ShaderStage::VERTEX)?.ok_or("the render pipeline has no vertex stage")?;
        let fragment = code(vk::ShaderStage::FRAGMENT)?;
        let push_size = pipeline.layout.push_constants.iter().map(|r| r.offset + r.size).max().unwrap_or(0);
        let mut rd = rg_render_desc::default();
        for (i, c) in pipeline.graphics.color_attachments.iter().enumerate().take(8) {
            rd.ncolor = i as u32 + 1;
            if let Some(c) = c {
                rd.rt[i].write_mask = c.write_mask.as_raw();
                if let Some(b) = &c.blend {
                    rd.rt[i] = rg_blend_rt {
                        enable: 1,
                        src_color: b.src_color.as_raw(),
                        dst_color: b.dst_color.as_raw(),
                        color_op: b.color_op.as_raw(),
                        src_alpha: b.src_alpha.as_raw(),
                        dst_alpha: b.dst_alpha.as_raw(),
                        alpha_op: b.alpha_op.as_raw(),
                        write_mask: c.write_mask.as_raw(),
                    };
                }
            }
        }
        // 359: attributes the shader fetches itself (formats or strides fixed-function fetch cannot take): the plan
        // binds their vertex buffers as storage buffers of the vertex stage (WriteSource::Buffer at the buffer's slot,
        // which the vertex-buffer table shares) and the binder writes their strides into the push block; nothing more
        // to do here (refused before: minecraftpe and Cut the Rope, 2026-12-20, "the vertex descriptor has attributes
        // the shader would fetch itself", minecraftpe re-asking ~400 pipelines a second and drawing black). Noted once.
        if !pipeline.vertex_input.pulled.is_empty() {
            static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let p: Vec<String> = pipeline
                    .vertex_input
                    .pulled
                    .iter()
                    .map(|a| format!("attribute {} buffer {} {:?} offset {}", a.attribute, a.buffer_index, a.format, a.offset))
                    .collect();
                crate::nmb::note(&format!("vertex attributes fetched in the shader: {}", p.join(", ")));
            }
        }
        let state = unsafe { rg_render_state_create(self.0.raw, &rd) };
        let cull = {
            let g = &pipeline.graphics;
            let mut c = CullInfo { attr0, single_sample: d.raster_sample_count <= 1, ..Default::default() };
            let mut all_opaque = true;
            for (i, a) in g.color_attachments.iter().enumerate().take(8) {
                if let Some(a) = a {
                    let mask = a.write_mask.as_raw();
                    if mask == 0 {
                        continue;
                    }
                    c.writes |= 1 << i;
                    if a.blend.is_some() {
                        c.blends = true;
                        all_opaque = false;
                    }
                    if mask & 0xf != 0xf {
                        all_opaque = false;
                    }
                }
            }
            for a in g.input_attachments.iter() {
                c.reads |= 1u8.checked_shl(a.color_index).unwrap_or(0);
            }
            for a in g.storage_attachments.iter() {
                c.reads |= 1u8.checked_shl(a.color_index).unwrap_or(0);
                c.side_effects = true;
            }
            let (vk, _, vw) = spirv_cull_facts(&vertex.spirv);
            let (fk, fs, fw) = fragment.as_ref().map_or((false, false, false), |f| spirv_cull_facts(&f.spirv));
            c.side_effects |= vw || fw || vk;
            if all_opaque && c.writes != 0 && !fk && !fs && c.reads == 0 && c.single_sample {
                c.opaque = c.writes;
            }
            c
        };
        Ok(M2vPart { pipeline, vertex, fragment, push_size, state, cull })
    }
}

impl RenderPipelineState {
    /// metal2vulkan's part of this pipeline: there from the start for one it made, made now for one relish made itself
    /// (384) that a draw needs it for after all.
    fn m2v(&self) -> Result<&M2vPart> {
        if let Some(p) = self.0.m2v.get() {
            return Ok(p);
        }
        let t = std::time::Instant::now();
        let p = Device(self.0.dev.clone()).m2v_part(&self.0.desc, &self.0.variant, self.0.cull.attr0, self.0.front)?;
        OWN_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::nmb::note(&format!(
            "pipeline {}: metal2vulkan needed at a draw ({:.0} ms)",
            crate::nmb::render_name(self.id()).unwrap_or_default(),
            t.elapsed().as_secs_f64() * 1000.0
        ));
        Ok(self.0.m2v.get_or_init(|| p))
    }

    /// What draw culling needs to know of this pipeline.
    pub(crate) fn cull_info(&self) -> CullInfo {
        self.0.cull
    }

    /// Whether the vertex function is one of Core Animation's quad ones (iOS 16's fixed_vert_lph_spc, iOS 27's
    /// generated Vfx*), by its name, worked out once (the name is recorded right after the pipeline is made)
    pub(crate) fn is_quad(&self) -> bool {
        if let Some(q) = self.0.quad.get() {
            return q;
        }
        match crate::nmb::render_name(self.id()) {
            Some(n) => {
                let q = n.starts_with("fixed_vert_lph_spc ") || n.starts_with("Vfx");
                self.0.quad.set(Some(q));
                q
            }
            None => false,
        }
    }

    /// Whether a draw through this pipeline writes color attachment `index` (a write mask) or reads it (framebuffer
    /// fetch, as an input or storage attachment): a `DontCare` load of an attachment no draw touches is left as it is.
    pub fn touches_color(&self, index: usize) -> bool {
        if let Some(o) = &self.0.own {
            return index < 8 && o.touches & (1 << index) != 0;
        }
        let Ok(p) = self.m2v() else { return true };
        let g = &p.pipeline.graphics;
        g.color_attachments.get(index).and_then(|c| c.as_ref()).is_some_and(|c| c.write_mask.as_raw() != 0)
            || g.input_attachments.iter().any(|a| a.color_index as usize == index)
            || g.storage_attachments.iter().any(|a| a.color_index as usize == index)
    }
}

impl RenderPipelineState {
    /// The vertex element state for these per-binding strides (binding order); null without vertex input.
    fn velems_for(&self, strides: &[u32]) -> Result<*mut rg_velems> {
        let vi = &self.m2v()?.pipeline.vertex_input;
        if vi.attributes.is_empty() {
            return Ok(std::ptr::null_mut());
        }
        if let Some(v) = self.0.velems.borrow().get(strides) {
            return Ok(*v);
        }
        let attrs: Vec<rg_vertex_attr> = vi
            .attributes
            .iter()
            .map(|a| rg_vertex_attr { location: a.location, binding: a.binding, vk_format: a.format.as_raw() as u32, offset: a.offset })
            .collect();
        let bindings: Vec<rg_vertex_binding> = vi
            .bindings
            .iter()
            .zip(strides)
            .map(|(b, &stride)| rg_vertex_binding {
                binding: b.binding,
                stride,
                per_instance: (b.input_rate == vk::VertexInputRate::INSTANCE) as u32,
                divisor: b.divisor,
            })
            .collect();
        let v = unsafe {
            rg_velems_create(self.0.dev.raw, attrs.as_ptr(), attrs.len() as u32, bindings.as_ptr(), bindings.len() as u32)
        };
        if v.is_null() {
            return Err("gallium could not make the vertex element state".into());
        }
        self.0.velems.borrow_mut().insert(strides.to_vec(), v);
        Ok(v)
    }

    /// The variant of this pipeline a binding shape needs (`BindingPlan::variant`; a swizzled storage texture, a
    /// pixel-coordinate sampler, a vertex buffer the shader must pull, ...), compiled on first need; None when the
    /// pipeline as created serves it. Refused before, and the command buffer with it (com.apple.dock.extra, 2026-12-12).
    fn variant_for(&self, shape: &BindShape) -> Result<Option<RenderPipelineState>> {
        if let Some(v) = self.0.variant_of.borrow().get(shape) {
            return Ok(v.clone());
        }
        let plan = self.m2v()?.pipeline.plan(&self.0.dev.m2v, shape)?;
        let out = if plan.variant.is_empty() || plan.variant == self.0.variant {
            None
        } else {
            let found = self.0.variants.borrow().iter().find(|(k, _)| *k == plan.variant).map(|(_, p)| p.clone());
            Some(match found {
                Some(p) => p,
                None => {
                    let t = crate::nmb::slow_clock();
                    let p = Device(self.0.dev.clone()).build_render(self.0.desc.clone(), plan.variant.clone(), self.0.cull.attr0, self.0.front)?;
                    crate::nmb::compile_note(1, t);
                    crate::nmb::slow_note(&format!(
                        "render pipeline variant compiled in {:.0} ms: {:?}",
                        crate::nmb::ms_since(t),
                        plan.variant
                    ));
                    self.0.variants.borrow_mut().push((plan.variant.clone(), p.clone()));
                    p
                }
            })
        };
        self.0.variant_of.borrow_mut().insert(shape.clone(), out.clone());
        Ok(out)
    }

    fn plan_for(&self, shape: &BindShape) -> Result<Rc<RenderPlan>> {
        if let Some(p) = self.0.plans.borrow().get(shape) {
            return Ok(p.clone());
        }
        let t = crate::nmb::slow_clock();
        let plan = self.m2v()?.pipeline.plan(&self.0.dev.m2v, shape)?;
        crate::nmb::compile_note(3, t);
        let ms = crate::nmb::ms_since(t);
        if ms > 20.0 {
            crate::nmb::slow_note(&format!("binding plan (metal2vulkan) {ms:.0} ms"));
        }
        if !plan.variant.is_empty() && plan.variant != self.0.variant {
            return Err("this binding shape needs another render pipeline variant than the one it was given".into());
        }
        let (dev, sets) = (&self.0.dev, &self.m2v()?.pipeline.layout.sets);
        let (bindings, sources) = plan_bindings(
            &plan,
            &|set, binding| crate::layout_fixed_sampler(dev, sets, set, binding),
            &|n| crate::neutral_texture(dev, n),
        )?;
        // RELISH_NMB_BINDINGS=1 (relish-replay): the plan's gallium slots, one line each
        if bindings_trace() {
            for (b, (stage, src)) in bindings.iter().zip(sources.iter()) {
                crate::nmb::note(&format!(
                    "binding set {} binding {}: {stage:?} {src:?} -> kind {} uniform {} index {}",
                    b.set, b.binding, b.kind, b.uniform, b.index
                ));
            }
        }
        let entry = Rc::new(RenderPlan {
            plan,
            bindings,
            sources,
            shaders: RefCell::new(HashMap::new()),
            air: RefCell::new(AirState::Unasked),
        });
        self.0.plans.borrow_mut().insert(shape.clone(), entry.clone());
        Ok(entry)
    }

    /// AIR draw in the native layout (2026-12-19, 322): the pipeline's AIR shaders read each Metal buffer, texture and
    /// sampler at a fixed gallium slot (rg_air_native), so draw_native binds them straight from the encoder's tables:
    /// no binding shape, no metal2vulkan plan or instantiation per draw (the binder was a third of the replay, 1.1 s
    /// of every 10 s of Control Center, 321). One build per pipeline, not per binding shape. None: not ready yet, or
    /// not possible (the plan-based AIR path and metal2vulkan's then). /var/local/relish-nmb-air-plan: never native.
    pub(crate) fn air_native(&self) -> Option<Rc<AirNative>> {
        if !air_native_enabled() || !self.0.variant.is_empty() {
            return None;
        }
        if self.0.own.is_none() && self.0.m2v.get().is_none() {
            return None;
        }
        let dev = self.0.dev.raw;
        let mut st = self.0.air_native.borrow_mut();
        let pending = match &*st {
            AirNativeState::Ready(n) => return Some(n.clone()),
            AirNativeState::Off => return None,
            AirNativeState::Pending(k) => Some(*k),
            AirNativeState::Unasked => None,
        };
        let (mut vs, mut fs) = (std::ptr::null_mut(), std::ptr::null_mut());
        let mut out = rg_air_native::default();
        let r = match pending {
            Some(key) => unsafe {
                rg_air_render(dev, key, std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), 0, &mut vs, &mut fs, &mut out)
            },
            None => {
                let vi = &self.0.m2v.get()?.pipeline.vertex_input;
                if !vi.pulled.is_empty() || vi.bindings.iter().any(|b| !matches!(b.stride, VertexStride::Static(_))) {
                    *st = AirNativeState::Off;
                    return None;
                }
                let (Some(StageSource::Function(vfd)), Some(StageSource::Function(ffd))) = (Some(&self.0.desc.vertex), self.0.desc.fragment.as_ref())
                else {
                    *st = AirNativeState::Off;
                    return None;
                };
                // vertex elements' Metal attribute indices, in element order (as air_shaders)
                let mut by_loc: Vec<_> = vi.attributes.iter().collect();
                by_loc.sort_by_key(|a| a.location);
                let mut locs: Vec<u32> = Vec::new();
                for a in by_loc {
                    let buffer = vi.bindings.iter().find(|b| b.binding == a.binding).map(|b| b.buffer_index);
                    let metal = buffer.and_then(|bi| {
                        self.0.desc.vertex_descriptor.as_ref().and_then(|vd| {
                            let hits: Vec<u32> =
                                vd.attributes.iter().filter(|(_, d)| d.buffer_index == bi && d.offset == a.offset).map(|(i, _)| *i).collect();
                            (hits.len() == 1).then(|| hits[0])
                        })
                    });
                    match metal {
                        Some(m) => locs.push(m),
                        None => {
                            *st = AirNativeState::Off;
                            return None;
                        }
                    }
                }
                let (vc, fc) = (air_consts(vfd), air_consts(ffd));
                let (vinfo, finfo) = (vfd.function.info(), ffd.function.info());
                let (Ok(vbc), Ok(fbc)) = (vfd.function.air_bitcode(), ffd.function.air_bitcode()) else {
                    *st = AirNativeState::Off;
                    return None;
                };
                let (Ok(ve), Ok(fe)) = (CString::new(vinfo.name), CString::new(finfo.name)) else {
                    *st = AirNativeState::Off;
                    return None;
                };
                let key = {
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    ("native", vinfo.air_hash, vinfo.name, &vc, finfo.air_hash, finfo.name, &fc, &locs).hash(&mut h);
                    h.finish()
                };
                let vin = rg_air_stage_in { bc: vbc.as_ptr(), size: vbc.len(), entry: ve.as_ptr(), consts: vc.as_ptr(), nconsts: vc.len() as u32 };
                let fin = rg_air_stage_in { bc: fbc.as_ptr(), size: fbc.len(), entry: fe.as_ptr(), consts: fc.as_ptr(), nconsts: fc.len() as u32 };
                *st = AirNativeState::Pending(key);
                unsafe {
                    rg_air_render(dev, key, &vin, &fin, std::ptr::null(), 0, locs.as_ptr(), locs.len() as u32, &mut vs, &mut fs, &mut out)
                }
            }
        };
        match r {
            1 => {
                let n = Rc::new(AirNative { shaders: Rc::new(Shaders { dev, vs, fs }), n: out, dev });
                *st = AirNativeState::Ready(n.clone());
                Some(n)
            }
            0 => None,
            _ => {
                *st = AirNativeState::Off;
                None
            }
        }
    }

    /// 401 (the glass log): which shaders this pipeline draws with now
    pub(crate) fn path(&self) -> String {
        let own = if self.0.own.is_some() { "own" } else { "m2v" };
        match &*self.0.air_native.borrow() {
            AirNativeState::Ready(n) => format!("{own} native vs {:x} fs {:x} cb {:x} smp {:x}", n.shaders.vs as usize, n.shaders.fs as usize, n.n.cb[1], n.n.smp[1]),
            AirNativeState::Pending(_) => format!("{own} pending"),
            AirNativeState::Unasked => format!("{own} unasked"),
            AirNativeState::Off => format!("{own} off"),
        }
    }

    /// AIR draw (2026-12-19, 315): this plan's shaders from the AIR frontend (relish_gallium.c rg_air_render), when the
    /// process is in /var/local/relish-nmb-air-draw and they are ready; None draws with metal2vulkan's (shaders_for)
    /// meanwhile or for good. The plan's bindings stay metal2vulkan's: the AIR shaders' Metal slots are rewritten to
    /// the plan's gallium slots.
    fn air_shaders(&self, plan: &RenderPlan) -> Option<Rc<Shaders>> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| unsafe { rg_air_draw_on() }) || !self.0.variant.is_empty() {
            return None;
        }
        // the plan-based AIR shaders only for a pipeline the native layout refused (322): not built twice
        if air_native_enabled() && !matches!(&*self.0.air_native.borrow(), AirNativeState::Off) {
            return None;
        }
        let dev = self.0.dev.raw;
        let mut st = plan.air.borrow_mut();
        let (mut vs, mut fs) = (std::ptr::null_mut(), std::ptr::null_mut());
        let pending = match &*st {
            AirState::Ready(s) => return Some(s.clone()),
            AirState::Off => return None,
            AirState::Pending(key) => Some(*key),
            AirState::Unasked => None,
        };
        let r = match pending {
            Some(key) => unsafe {
                rg_air_render(dev, key, std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), 0, &mut vs, &mut fs, std::ptr::null_mut())
            },
            None => {
                let names = crate::nmb::render_name(self.id()).unwrap_or_default();
                let off = |why: &str| {
                    thread_local! {
                        static TOLD: RefCell<std::collections::HashSet<String>> = RefCell::new(std::collections::HashSet::new());
                    }
                    let line = format!("air draw {names}: stays on metal2vulkan: {why}");
                    if TOLD.with(|t| t.borrow_mut().insert(line.clone())) {
                        crate::nmb::note(&line);
                    }
                };
                let (Some(StageSource::Function(vfd)), Some(StageSource::Function(ffd))) = (Some(&self.0.desc.vertex), self.0.desc.fragment.as_ref())
                else {
                    off("not a vertex + fragment function pipeline");
                    *st = AirState::Off;
                    return None;
                };
                // metal2vulkan's bind-offset residuals (PushField::SlotBindOffset) by stage and Metal buffer index
                let mut biases: Vec<(u32, u32, i32)> = Vec::new();
                // the runtime facts metal2vulkan's shaders read that the AIR ones do not (viewport compensation,
                // point guards, exact color-write rules, ...): named once per pipeline, for a picture that differs
                {
                    let mut other: Vec<String> = plan
                        .plan
                        .push
                        .fields
                        .iter()
                        .filter(|f| !matches!(f.field, metal2vulkan::pipeline::PushField::SlotBindOffset(_)))
                        .map(|f| format!("{:?}", f.field))
                        .collect();
                    other.sort();
                    other.dedup();
                    if !other.is_empty() {
                        thread_local! {
                            static TOLD_PUSH: RefCell<std::collections::HashSet<String>> = RefCell::new(std::collections::HashSet::new());
                        }
                        let line = format!("air draw {names}: metal2vulkan push fields the AIR shaders do not read: {}", other.join(", "));
                        if TOLD_PUSH.with(|t| t.borrow_mut().insert(line.clone())) {
                            crate::nmb::note(&line);
                        }
                    }
                }
                for f in &plan.plan.push.fields {
                    if let metal2vulkan::pipeline::PushField::SlotBindOffset(sr) = f.field {
                        if sr.class != metal2vulkan::pipeline::SlotClass::Buffer {
                            continue;
                        }
                        let stage = match sr.stage {
                            Stage::Vertex => 0,
                            Stage::Fragment => 1,
                            _ => continue,
                        };
                        match f.location {
                            metal2vulkan::bind::FieldLocation::PushWindow { offset } => biases.push((stage, sr.index, offset as i32)),
                            _ => {
                                off("a buffer's bind offset spilled to the argument table");
                                *st = AirState::Off;
                                return None;
                            }
                        }
                    }
                }
                let mut slots = Vec::new();
                for (b, (stage, src)) in plan.bindings.iter().zip(plan.sources.iter()) {
                    let stage = match stage {
                        Stage::Vertex => 0,
                        Stage::Fragment => 1,
                        _ => {
                            off("a binding of another stage");
                            *st = AirState::Off;
                            return None;
                        }
                    };
                    let (a, bb) = match src {
                        Source::Buffer { slot, .. } => (*slot as i32, -1),
                        Source::Texture { slot, .. } => (*slot as i32, -1),
                        Source::Image { slot, .. } => (*slot as i32, -1),
                        Source::Sampler { slot, .. } => (-1, *slot as i32),
                        Source::Combined { tex, smp, .. } => (*tex as i32, *smp as i32),
                        Source::CombinedFixed { tex, .. } => (*tex as i32, -2),
                        Source::Attachment => (-1, -1),
                        // metal2vulkan's sRGB write table rounds its shaders' outputs to Metal's exact codes; the
                        // attachment converts either way, so the AIR shaders (which do not read it) need nothing
                        Source::ColorWriteTable => (-1, -1),
                        // a neutral texture: what the AIR shader reads without a slot reads zero (relish_gallium.c)
                        Source::Neutral { .. } => (-1, -1),
                        #[allow(unreachable_patterns)]
                        _ => {
                            off(&format!("the plan has a {src:?} binding"));
                            *st = AirState::Off;
                            return None;
                        }
                    };
                    let bias = if b.kind == RG_BIND_BUFFER {
                        biases.iter().find(|(st, i, _)| *st == stage && *i as i32 == a).map(|(_, _, o)| *o).unwrap_or(-1)
                    } else {
                        -1
                    };
                    slots.push(rg_air_slot { stage, kind: b.kind, uniform: b.uniform as u32, index: b.index, a, b: bb, bias });
                }
                // the Metal attribute index of each of relish's vertex elements, in element order (metal2vulkan's
                // attributes by location): matched to the Metal vertex descriptor by buffer and offset, since
                // metal2vulkan numbers its locations in the function's parameter order and not by attribute index
                // (320: 319 ranked them by index, and Core Animation's colors read its positions)
                let vi = &self.0.m2v.get()?.pipeline.vertex_input;
                let mut by_loc: Vec<_> = vi.attributes.iter().collect();
                by_loc.sort_by_key(|a| a.location);
                let mut locs: Vec<u32> = Vec::new();
                for a in by_loc {
                    let buffer = vi.bindings.iter().find(|b| b.binding == a.binding).map(|b| b.buffer_index);
                    let metal = buffer.and_then(|bi| {
                        self.0.desc.vertex_descriptor.as_ref().and_then(|vd| {
                            let hits: Vec<u32> =
                                vd.attributes.iter().filter(|(_, d)| d.buffer_index == bi && d.offset == a.offset).map(|(i, _)| *i).collect();
                            (hits.len() == 1).then(|| hits[0])
                        })
                    });
                    match metal {
                        Some(m) => locs.push(m),
                        None => {
                            off("a vertex attribute that matches no single Metal attribute (buffer, offset)");
                            *st = AirState::Off;
                            return None;
                        }
                    }
                }
                let (vc, fc) = (air_consts(vfd), air_consts(ffd));
                let (vi, fi) = (vfd.function.info(), ffd.function.info());
                let (Ok(vbc), Ok(fbc)) = (vfd.function.air_bitcode(), ffd.function.air_bitcode()) else {
                    off("no AIR bitcode");
                    *st = AirState::Off;
                    return None;
                };
                let (Ok(ve), Ok(fe)) = (CString::new(vi.name), CString::new(fi.name)) else {
                    *st = AirState::Off;
                    return None;
                };
                let key = {
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    (vi.air_hash, vi.name, &vc, fi.air_hash, fi.name, &fc, &slots, &locs).hash(&mut h);
                    h.finish()
                };
                let vin = rg_air_stage_in { bc: vbc.as_ptr(), size: vbc.len(), entry: ve.as_ptr(), consts: vc.as_ptr(), nconsts: vc.len() as u32 };
                let fin = rg_air_stage_in { bc: fbc.as_ptr(), size: fbc.len(), entry: fe.as_ptr(), consts: fc.as_ptr(), nconsts: fc.len() as u32 };
                *st = AirState::Pending(key);
                unsafe {
                    rg_air_render(dev, key, &vin, &fin, slots.as_ptr(), slots.len() as u32, locs.as_ptr(), locs.len() as u32, &mut vs, &mut fs, std::ptr::null_mut())
                }
            }
        };
        match r {
            1 => {
                let s = Rc::new(Shaders { dev, vs, fs });
                *st = AirState::Ready(s.clone());
                Some(s)
            }
            0 => None,
            _ => {
                *st = AirState::Off;
                None
            }
        }
    }

    fn shaders_for(&self, plan: &RenderPlan) -> Result<Rc<Shaders>> {
        let part = self.m2v()?;
        let spec = &plan.plan.specialization;
        if let Some(s) = plan.shaders.borrow().get(spec) {
            return Ok(s.clone());
        }
        let mut values = Vec::new();
        for e in &spec.entries {
            let bytes = &spec.data[e.offset as usize..(e.offset + e.size) as usize];
            let mut v = [0u8; 8];
            v[..bytes.len().min(8)].copy_from_slice(&bytes[..bytes.len().min(8)]);
            values.push(rg_spec { id: e.constant_id, size: e.size, value: u64::from_le_bytes(v) });
        }
        let dev = &self.0.dev;
        let key = shaders_key(&part.vertex, part.fragment.as_ref(), &values, &plan.bindings);
        if let Some(s) = dev.shaders.borrow().get(&key) {
            plan.shaders.borrow_mut().insert(spec.clone(), s.clone());
            return Ok(s.clone());
        }
        let make = |stage: u32, code: &StageCode| unsafe {
            rg_shader_create(
                dev.raw,
                stage,
                code.spirv.as_ptr(),
                code.spirv.len() as u32,
                code.entry.as_ptr(),
                values.as_ptr(),
                values.len() as u32,
                plan.bindings.as_ptr(),
                plan.bindings.len() as u32,
            )
        };
        // a shader this large is worth looking at (debug): its SPIR-V to /tmp/relish-spirv-WORDS-{vs,fs}.spv once
        if crate::nmb::debug_clock().is_some() {
            if let Some(f) = part.fragment.as_ref().filter(|f| f.spirv.len() > 100_000) {
                let base = format!("/tmp/relish-spirv-{}", f.spirv.len());
                if !std::path::Path::new(&format!("{base}-fs.spv")).exists() {
                    let list: Vec<String> = plan
                        .bindings
                        .iter()
                        .map(|b| format!("{}.{}->{}{}{}", b.set, b.binding, ["buf", "tex", "smp", "img"].get(b.kind as usize).unwrap_or(&"?"), b.index, if b.uniform { "u" } else { "" }))
                        .collect();
                    crate::nmb::slow_note(&format!("big shader {} words: bindings {}", f.spirv.len(), list.join(" ")));
                    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
                    let _ = std::fs::write(format!("{base}-fs.spv"), bytes(&f.spirv));
                    let _ = std::fs::write(format!("{base}-vs.spv"), bytes(&part.vertex.spirv));
                }
            }
        }
        // the pipeline's Metal function names on its shaders (shader statistics; every SPIR-V entry point is "main")
        let label = crate::nmb::render_name(self.id()).and_then(|n| std::ffi::CString::new(n).ok());
        if let Some(l) = &label {
            unsafe { crate::ffi::rg_set_shader_label(l.as_ptr()) };
        }
        let t = crate::nmb::slow_clock();
        // with a fragment shader the two are compiled together and linked (rg_shaders_create_linked): compiled alone,
        // a fragment input the vertex shader leaves undefined read stale varying slots, a different picture each draw
        let (vs, fs) = match &part.fragment {
            Some(f) => {
                let (mut vs, mut fs) = (std::ptr::null_mut(), std::ptr::null_mut());
                let v = &part.vertex;
                unsafe {
                    rg_shaders_create_linked(
                        dev.raw,
                        v.spirv.as_ptr(),
                        v.spirv.len() as u32,
                        v.entry.as_ptr(),
                        f.spirv.as_ptr(),
                        f.spirv.len() as u32,
                        f.entry.as_ptr(),
                        values.as_ptr(),
                        values.len() as u32,
                        plan.bindings.as_ptr(),
                        plan.bindings.len() as u32,
                        &mut vs,
                        &mut fs,
                    )
                };
                (vs, fs)
            }
            None => (make(0, &part.vertex), std::ptr::null_mut()),
        };
        crate::nmb::compile_note(0, t);
        if label.is_some() {
            unsafe { crate::ffi::rg_set_shader_label(std::ptr::null()) };
        }
        let ms = crate::nmb::ms_since(t);
        if ms > 20.0 {
            crate::nmb::slow_note(&format!(
                "shader compile (spirv_to_nir + ir3) {ms:.0} ms: {} + {} words of SPIR-V ({} / {})",
                part.vertex.spirv.len(),
                part.fragment.as_ref().map_or(0, |f| f.spirv.len()),
                part.vertex.entry.to_string_lossy(),
                part.fragment.as_ref().map_or("-".into(), |f| f.entry.to_string_lossy())
            ));
        }
        let shaders = Rc::new(Shaders { dev: dev.raw, vs, fs });
        if vs.is_null() || (part.fragment.is_some() && fs.is_null()) {
            return Err("gallium could not compile the render pipeline's shaders (spirv_to_nir / ir3)".into());
        }
        plan.shaders.borrow_mut().insert(spec.clone(), shaders.clone());
        {
            let mut cache = dev.shaders.borrow_mut();
            if cache.len() >= 512 {
                // the ones no pipeline holds any more go first
                cache.retain(|_, s| Rc::strong_count(s) > 1);
            }
            cache.insert(key, shaders.clone());
        }
        Ok(shaders)
    }
}

/// MTLStencilDescriptor (MTLCompareFunction, MTLStencilOperation values)
#[derive(Clone, Copy, Debug)]
pub struct StencilDescriptor {
    pub compare: u32,
    pub stencil_failure: u32,
    pub depth_failure: u32,
    pub depth_stencil_pass: u32,
    pub read_mask: u32,
    pub write_mask: u32,
}

/// MTLDepthStencilDescriptor
#[derive(Clone, Copy, Debug)]
pub struct DepthStencilDescriptor {
    /// MTLCompareFunction (7 = always: Metal's default)
    pub depth_compare: u32,
    pub depth_write: bool,
    pub front: Option<StencilDescriptor>,
    pub back: Option<StencilDescriptor>,
}

impl Default for DepthStencilDescriptor {
    fn default() -> Self {
        DepthStencilDescriptor { depth_compare: 7, depth_write: false, front: None, back: None }
    }
}

struct DsaInner {
    dev: Rc<DeviceInner>,
    raw: *mut rg_dsa,
}

impl Drop for DsaInner {
    fn drop(&mut self) {
        unsafe { rg_dsa_destroy(self.dev.raw, self.raw) }
    }
}

/// MTLDepthStencilState
#[derive(Clone)]
pub struct DepthStencilState(Rc<DsaInner>);

impl Device {
    /// `newDepthStencilStateWithDescriptor:`
    pub fn new_depth_stencil_state(&self, desc: &DepthStencilDescriptor) -> DepthStencilState {
        let face = |s: &StencilDescriptor| rg_stencil_face {
            compare: s.compare,
            fail_op: s.stencil_failure,
            depth_fail_op: s.depth_failure,
            pass_op: s.depth_stencil_pass,
            read_mask: s.read_mask,
            write_mask: s.write_mask,
        };
        // Metal: a face without a stencil descriptor passes always and keeps
        let off = StencilDescriptor { compare: 7, stencil_failure: 0, depth_failure: 0, depth_stencil_pass: 0, read_mask: 0xff, write_mask: 0xff };
        let d = rg_dsa_desc {
            depth_compare: desc.depth_compare,
            depth_write: desc.depth_write as u32,
            stencil: (desc.front.is_some() || desc.back.is_some()) as u32,
            front: face(desc.front.as_ref().unwrap_or(&off)),
            back: face(desc.back.as_ref().unwrap_or(&off)),
        };
        let raw = unsafe { rg_dsa_create(self.0.raw, &d) };
        DepthStencilState(Rc::new(DsaInner { dev: self.0.clone(), raw }))
    }
}

/// MTLLoadAction
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadAction {
    DontCare,
    Load,
    Clear,
}

/// MTLRenderPassColorAttachmentDescriptor
#[derive(Clone)]
pub struct ColorAttachment {
    pub texture: Texture,
    pub level: u32,
    pub slice: u32,
    pub load_action: LoadAction,
    pub clear_color: [f64; 4],
    /// resolveTexture / resolveLevel / resolveSlice (store action MultisampleResolve)
    pub resolve: Option<(Texture, u32, u32)>,
    /// the resolve is upside down (OpenGL's yInvert)
    pub resolve_flip: bool,
}

impl ColorAttachment {
    pub fn new(texture: &Texture, load_action: LoadAction, clear_color: [f64; 4]) -> ColorAttachment {
        ColorAttachment { texture: texture.clone(), level: 0, slice: 0, load_action, clear_color, resolve: None, resolve_flip: false }
    }
}

/// MTLRenderPassDepthAttachmentDescriptor + MTLRenderPassStencilAttachmentDescriptor, on one texture
#[derive(Clone)]
pub struct DepthAttachment {
    pub texture: Texture,
    pub level: u32,
    pub slice: u32,
    pub load_action: LoadAction,
    pub clear_depth: f64,
    pub stencil_load_action: LoadAction,
    pub clear_stencil: u32,
    /// the stencil attachment when it is a texture of its own (OpenGL ES: Depth32Float and Stencil8 side by side)
    pub stencil: Option<Texture>,
}

/// MTLRenderPassDescriptor (one color attachment so far)
#[derive(Clone)]
pub struct RenderPassDescriptor {
    /// colorAttachments[0..8]
    pub colors: Vec<Option<ColorAttachment>>,
    pub depth: Option<DepthAttachment>,
}

/// MTLCullMode
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CullMode {
    None = 0,
    Front = 1,
    Back = 2,
}

/// MTLWinding
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Winding {
    Clockwise = 0,
    CounterClockwise = 1,
}

/// MTLIndexType
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexType {
    UInt16 = 0,
    UInt32 = 1,
}

/// MTLPrimitiveType
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveType {
    Point = 0,
    Line = 1,
    LineStrip = 2,
    Triangle = 3,
    TriangleStrip = 4,
    /// private: OpenGL's (AppleMetalGLRenderer)
    LineLoop = 5,
    TriangleFan = 6,
}

enum RBound {
    Buffer(Buffer, u64),
    Bytes(Vec<u8>),
}

pub struct RenderCommandEncoder<'a> {
    cb: &'a mut CommandBuffer,
    pso: Option<RenderPipelineState>,
    /// both stages' binding tables, as the binder reads them (kept here, so a draw neither copies nor moves them)
    bind: BindState,
    buffers: BTreeMap<(Stage, u32), RBound>,
    textures: BTreeMap<(Stage, u32), Texture>,
    samplers: BTreeMap<(Stage, u32), SamplerState>,
    shape: Option<BindShape>,
    /// MTLCullMode, MTLWinding, MTLTriangleFillMode, MTLDepthClipMode
    raster: [u32; 4],
    /// setDepthBias:slopeScale:clamp:
    depth_bias: [f32; 3],
    /// rg_gl.invert as set (set_gl)
    gl_invert: u32,
    dss: Option<DepthStencilState>,
    /// the argument buffer of the indirect draw being recorded
    pending_indirect: Option<Buffer>,
    /// what this encoder last gave gallium, so a draw sends only what changed (each set makes freedreno rebuild and
    /// re-emit that state: relish-mtlnative 2026-12-11, 50 draws a command buffer, 190 us a draw before this)
    applied: RefCell<SlotMap<Applied>>,
    last_render: Option<(usize, usize, usize, usize)>,
    last_vbs: Option<Vec<(usize, u64, Vec<u8>)>>,
    last_push: Option<Vec<u8>>,
    /// the last draw's (pipeline id, binding shape, variant, plan): reused while both stay the same
    last_plan: Option<(u64, BindShape, RenderPipelineState, Rc<RenderPlan>)>,
    /// the objects `applied` names by address, kept alive so a new object can't reuse an address this encoder compares against
    held: RefCell<(Vec<Buffer>, Vec<Texture>, Vec<SamplerState>)>,
    /// a draw was made in this pass (a later framebuffer fetch needs its writes made visible: rg_fb_fetch_barrier)
    drew: bool,
    /// 2026-12-19: each binding given to the one stage that reads it (its plan source's stage), not to both: every
    /// texture, sampler and buffer went to the vertex stage too, where freedreno rebuilt and re-emitted its state for
    /// nothing (rg_set_texture -> fd6_set_sampler_views per stage; relish was ~a fifth of backboardd's CPU in Control
    /// Center). /var/local/relish-nmb-bind-both-stages: both, as before (read when the encoder is made)
    stage_bind: bool,
    /// the stage mask the current apply() binds to (RG_STAGE_VS / RG_STAGE_FS), part of the `applied` keys
    bind_stage: std::cell::Cell<u32>,
    /// 354: a draw's scratch (vertex strides, vertex buffers), kept between draws: the per-draw Vecs were
    /// allocations and frees, and the replay thread's time is mostly in system code (malloc among it, prof353)
    scratch_strides: Vec<u32>,
    scratch_vbs: Vec<rg_vb>,
}

/// a draw's own steps, summed in microseconds while RELISH_NMB_TIMING is set (nmb prints and clears them)
pub(crate) const NDP: usize = 9;
/// "bindings" is the buffers only on the AIR native path, whose textures, samplers and images are "native textures"
pub(crate) const DRAW_PHASE_NAMES: [&str; NDP] = [
    "binder",
    "vertex layout",
    "vertex buffers",
    "shaders",
    "bindings",
    "push constants",
    "bind render",
    "gallium draw",
    "native textures",
];
pub(crate) static DRAW_PHASES: std::sync::Mutex<[f64; NDP]> = std::sync::Mutex::new([0.0; NDP]);

/// the `applied` map's hasher: its keys are two small integers, and std's SipHash was a measurable share of a draw

fn draw_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // the frametimes switch too: nmb's slow-commit line shows these steps
    // 343: /var/local/relish-nmb-frametimes-phases (was the frametimes switch: ~10 clock reads a draw, each a kernel trap)
    *ON.get_or_init(|| std::env::var_os("RELISH_NMB_TIMING").is_some()) || crate::nmb::runtime_flag("frametimes-phases")
}

/// `since` is None while timing is off: a clock read is a kernel call on the phone (no EL0 timer access), ~0.4 us
fn draw_phase(on: bool, i: usize, since: &mut Option<std::time::Instant>) {
    if let (true, Some(then)) = (on, *since) {
        let now = std::time::Instant::now();
        DRAW_PHASES.lock().unwrap_or_else(|e| e.into_inner())[i] += now.duration_since(then).as_secs_f64() * 1e6;
        *since = Some(now);
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct SlotHasher(u64);
impl std::hash::Hasher for SlotHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(5) ^ *b as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
type SlotMap<V> = HashMap<(u32, u32), V, std::hash::BuildHasherDefault<SlotHasher>>;

/// the AIR native path's first draw with nothing bound at a slot its shaders read, per stage, kind and index: noted
fn air_unbound_note(stage: usize, kind: &str, idx: u32) {
    static SEEN: std::sync::Mutex<Vec<(usize, &'static str, u32)>> = std::sync::Mutex::new(Vec::new());
    let kind: &'static str = match kind {
        "constant buffer" => "constant buffer",
        "device buffer" => "device buffer",
        "texture" => "texture",
        _ => "image",
    };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 64 && !seen.contains(&(stage, kind, idx)) {
        seen.push((stage, kind, idx));
        drop(seen);
        crate::nmb::note(&format!(
            "air native: {} {kind} {idx} read with nothing bound: reads zero",
            if stage == 0 { "vertex" } else { "fragment" }
        ));
    }
}

/// one gallium slot's last contents (a binding kind and index)
#[derive(PartialEq)]
enum Applied {
    SsboBytes(Vec<u8>),
    /// the bytes as set, and the length they were padded to
    CbufBytes(Vec<u8>, usize),
    Buffer(usize, u64, u64, bool),
    Texture(usize, i32),
    Image(usize, u32),
    Sampler(usize),
}

impl Drop for RenderCommandEncoder<'_> {
    fn drop(&mut self) {
        // endEncoding: multisample resolves
        unsafe { rg_end_render(self.cb.dev.0.raw) }
        // diagnostic (/var/local/relish-nmb-flush-passes): each render pass sent to the GPU on its own, so a pass that
        // samples what an earlier one in the same command buffer drew cannot see it unfinished
        if crate::nmb::runtime_flag("flush-passes") || crate::nmb::pass_mode().is_some() {
            unsafe {
                let f = rg_flush(self.cb.dev.0.raw);
                rg_fence_destroy(self.cb.dev.0.raw, f);
            }
        }
    }
}

impl CommandBuffer {
    /// `renderCommandEncoderWithDescriptor:`
    pub fn render_command_encoder(&mut self, pass: &RenderPassDescriptor) -> Result<RenderCommandEncoder<'_>> {
        let colors = || pass.colors.iter().flatten();
        // 358: an attachment made without renderTarget usage is drawn anyway (once noted a process): Apple's driver does
        // not enforce the flag and games rely on it (Cut the Rope, 2026-12-20: "an attachment's texture was not made
        // with renderTarget usage", a black screen); freedreno makes a surface over any texture of a renderable format
        for t in colors().map(|c| &c.texture).chain(pass.depth.iter().map(|d| &d.texture)) {
            if t.descriptor().usage & crate::USAGE_RENDER_TARGET == 0 {
                static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    let d = t.descriptor();
                    crate::nmb::note(&format!(
                        "render pass attachment without renderTarget usage (format {} {}x{} usage {:#x}): drawn anyway",
                        d.pixel_format, d.width, d.height, d.usage
                    ));
                }
            }
        }
        if colors().next().is_none() && pass.depth.is_none() {
            return Err("a render pass without attachments (not handled yet)".into());
        }
        if pass.colors.len() > 8 {
            return Err("more than 8 color attachments".into());
        }
        let none = rg_pass_color {
            texture: std::ptr::null_mut(),
            level: 0,
            slice: 0,
            clear: 0,
            clear_color: [0.0; 4],
            resolve: std::ptr::null_mut(),
            resolve_level: 0,
            resolve_slice: 0,
            resolve_flip: 0,
        };
        let mut p = rg_pass_desc {
            ncolor: pass.colors.len() as u32,
            color: [none; 8],
            depth: std::ptr::null_mut(),
            depth_level: 0,
            depth_slice: 0,
            depth_clear: 0,
            stencil_clear: 0,
            clear_depth: 1.0,
            clear_stencil: 0,
            stencil: std::ptr::null_mut(),
        };
        for (i, c) in pass.colors.iter().enumerate() {
            if let Some(c) = c {
                let pc = &mut p.color[i];
                pc.texture = c.texture.0.raw;
                pc.level = c.level;
                pc.slice = c.slice;
                pc.clear = (c.load_action == LoadAction::Clear) as u32;
                pc.clear_color = c.clear_color;
                if let Some((t, level, slice)) = &c.resolve {
                    pc.resolve = t.0.raw;
                    pc.resolve_level = *level;
                    pc.resolve_slice = *slice;
                    pc.resolve_flip = c.resolve_flip as u32;
                }
            }
        }
        if let Some(d) = &pass.depth {
            p.depth = d.texture.0.raw;
            p.depth_level = d.level;
            p.depth_slice = d.slice;
            p.depth_clear = (d.load_action == LoadAction::Clear) as u32;
            p.stencil_clear = (d.stencil_load_action == LoadAction::Clear) as u32;
            p.clear_depth = d.clear_depth;
            p.clear_stencil = d.clear_stencil;
            p.stencil = d.stencil.as_ref().map_or(std::ptr::null_mut(), |s| s.0.raw);
        }
        let raw = self.dev.0.raw;
        // a test (crate::nmb::sysmem_where): this pass in sysmem or GMEM by what it is; the pass is flushed on its own at
        // its end, so the choice applies to it alone
        if let Some(mode) = crate::nmb::pass_mode() {
            let c0 = pass.colors.iter().flatten().next();
            let (w, h) = c0.map(|c| { let d = c.texture.descriptor(); (d.width >> c.level, d.height >> c.level) }).unwrap_or((0, 0));
            let load = c0.is_some_and(|c| c.load_action == LoadAction::Load);
            let buffer = c0.is_some_and(|c| c.texture.backing().is_some());
            let fb = w >= 1920 && h >= 1080;
            let mrt = pass.colors.iter().flatten().count() > 1;
            let on = match mode.as_str() {
                "mrt" => mrt,
                "nomrt" => !mrt,
                "all" => true,
                "fb" => fb,
                "notfb" => !fb,
                "load" => load,
                "noload" => !load,
                "buffer" => buffer,
                "nobuffer" => !buffer,
                "odd" => h % 4 != 0,
                "even" => h % 4 == 0,
                _ => false,
            };
            unsafe { rg_set_force_sysmem(on) };
        }
        unsafe {
            rg_bind_stages(raw, RG_STAGE_VS | RG_STAGE_FS);
            rg_begin_render(raw, &p);
        }
        Ok(RenderCommandEncoder {
            cb: self,
            pso: None,
            bind: {
                let mut bind = BindState::default();
                bind.stages.insert(Stage::Vertex, StageTable::default());
                bind.stages.insert(Stage::Fragment, StageTable::default());
                bind
            },
            buffers: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            shape: None,
            raster: [0; 4],
            depth_bias: [0.0; 3],
            gl_invert: 0,
            dss: None,
            pending_indirect: None,
            applied: RefCell::new(SlotMap::default()),
            last_render: None,
            last_vbs: None,
            last_push: None,
            last_plan: None,
            held: RefCell::new(Default::default()),
            drew: false,
            stage_bind: !crate::nmb::runtime_flag("bind-both-stages"),
            bind_stage: std::cell::Cell::new(RG_STAGE_VS | RG_STAGE_FS),
            scratch_strides: Vec::new(),
            scratch_vbs: Vec::new(),
        })
    }
}

impl RenderCommandEncoder<'_> {
    fn table(&mut self, stage: Stage) -> &mut StageTable {
        self.shape = None;
        let stage = if stage == Stage::Vertex { Stage::Vertex } else { Stage::Fragment };
        self.bind.stages.get_mut(&stage).expect("both stages' tables are made with the encoder")
    }

    pub fn set_render_pipeline_state(&mut self, pso: &RenderPipelineState) {
        self.pso = Some(pso.clone());
        self.shape = None;
    }

    fn set_buffer(&mut self, stage: Stage, buffer: &Buffer, offset: u64, index: u32) {
        self.table(stage).buffers.insert(
            index,
            BoundBuffer::Buffer {
                length: buffer.0.length,
                offset,
                gpu_address: buffer.0.gpu_address,
                device_address: None,
                attribute_stride: None,
            },
        );
        self.buffers.insert((stage, index), RBound::Buffer(buffer.clone(), offset));
    }

    fn set_bytes(&mut self, stage: Stage, bytes: &[u8], index: u32) {
        if let Some(RBound::Bytes(old)) = self.buffers.get_mut(&(stage, index)) {
            if old.len() == bytes.len() {
                old.copy_from_slice(bytes);
                return;
            }
        }
        self.table(stage).buffers.insert(index, BoundBuffer::Bytes { len: bytes.len() as u32, attribute_stride: None });
        self.buffers.insert((stage, index), RBound::Bytes(bytes.to_vec()));
    }

    fn set_texture(&mut self, stage: Stage, texture: &Texture, index: u32) {
        self.table(stage).textures.insert(index, BoundTexture::Texture { facts: texture.0.facts, resource_id: None });
        self.textures.insert((stage, index), texture.clone());
    }

    fn set_sampler_state(&mut self, stage: Stage, sampler: &SamplerState, index: u32) {
        self.table(stage).samplers.insert(index, BoundSampler::new(sampler.0.desc));
        self.samplers.insert((stage, index), sampler.clone());
    }

    pub fn set_vertex_buffer(&mut self, buffer: &Buffer, offset: u64, index: u32) {
        self.set_buffer(Stage::Vertex, buffer, offset, index)
    }
    pub fn set_vertex_bytes(&mut self, bytes: &[u8], index: u32) {
        self.set_bytes(Stage::Vertex, bytes, index)
    }
    pub fn set_fragment_buffer(&mut self, buffer: &Buffer, offset: u64, index: u32) {
        self.set_buffer(Stage::Fragment, buffer, offset, index)
    }
    pub fn set_fragment_bytes(&mut self, bytes: &[u8], index: u32) {
        self.set_bytes(Stage::Fragment, bytes, index)
    }
    pub fn set_vertex_texture(&mut self, texture: &Texture, index: u32) {
        self.set_texture(Stage::Vertex, texture, index)
    }
    pub fn set_fragment_texture(&mut self, texture: &Texture, index: u32) {
        self.set_texture(Stage::Fragment, texture, index)
    }
    pub fn set_vertex_sampler_state(&mut self, sampler: &SamplerState, index: u32) {
        self.set_sampler_state(Stage::Vertex, sampler, index)
    }
    pub fn set_fragment_sampler_state(&mut self, sampler: &SamplerState, index: u32) {
        self.set_sampler_state(Stage::Fragment, sampler, index)
    }

    fn raster(&mut self, i: usize, v: u32) {
        if self.raster[i] != v {
            self.raster[i] = v;
            let r = self.raster;
            unsafe { rg_set_raster(self.cb.dev.0.raw, r[0], r[1], r[2], r[3]) };
        }
    }
    /// `setCullMode:`
    pub fn set_cull_mode(&mut self, mode: CullMode) {
        self.raster(0, mode as u32)
    }
    /// `setFrontFacingWinding:`
    pub fn set_front_facing_winding(&mut self, winding: Winding) {
        self.raster(1, winding as u32)
    }
    /// `setTriangleFillMode:` (false: fill, true: lines)
    pub fn set_triangle_fill_lines(&mut self, lines: bool) {
        self.raster(2, lines as u32)
    }
    /// `setDepthClipMode:` (false: clip, true: clamp)
    pub fn set_depth_clamp(&mut self, clamp: bool) {
        self.raster(3, clamp as u32)
    }
    /// `setDepthBias:slopeScale:clamp:`
    pub fn set_depth_bias(&mut self, bias: f32, slope: f32, clamp: f32) {
        let b = [bias, slope, clamp];
        if self.depth_bias != b {
            self.depth_bias = b;
            let r = self.raster;
            unsafe {
                rg_set_depth_bias(self.cb.dev.0.raw, bias, slope, clamp);
                rg_set_raster(self.cb.dev.0.raw, r[0], r[1], r[2], r[3]);
            }
        }
    }
    /// Metal's private OpenGL state (iOS's OpenGL ES on Metal). The whole-target viewport and scissor a pass starts with are set
    /// again: they are inverted with the target; the caller sets its own after this.
    pub fn set_gl(&mut self, gl: &rg_gl, size: [u32; 2]) {
        let dev = self.cb.dev.0.raw;
        let r = self.raster;
        unsafe {
            rg_set_gl(dev, gl);
            if gl.invert != self.gl_invert {
                self.gl_invert = gl.invert;
                for i in 0..16 {
                    rg_set_viewport_index(dev, i, 0.0, 0.0, size[0] as f64, size[1] as f64, 0.0, 1.0);
                    rg_set_scissor_index(dev, i, 0, 0, size[0], size[1]);
                }
            }
            rg_set_raster(dev, r[0], r[1], r[2], r[3]);
            rg_bind_dsa(dev, self.dss.as_ref().map(|d| d.0.raw).unwrap_or(std::ptr::null_mut()));
        }
    }
    /// `setDepthStencilState:` (None: depth and stencil off)
    pub fn set_depth_stencil_state(&mut self, dss: Option<&DepthStencilState>) {
        self.dss = dss.cloned();
        unsafe { rg_bind_dsa(self.cb.dev.0.raw, dss.map(|d| d.0.raw).unwrap_or(std::ptr::null_mut())) }
    }
    /// `setStencilFrontReferenceValue:backReferenceValue:`
    pub fn set_stencil_reference_values(&mut self, front: u32, back: u32) {
        unsafe { rg_set_stencil_ref(self.cb.dev.0.raw, front, back) }
    }
    /// `setBlendColorRed:green:blue:alpha:`
    pub fn set_blend_color(&mut self, rgba: [f32; 4]) {
        unsafe { rg_set_blend_color(self.cb.dev.0.raw, rgba.as_ptr()) }
    }
    /// `setScissorRect:`
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        unsafe { rg_set_scissor(self.cb.dev.0.raw, x, y, width, height) }
    }

    /// one of `setScissorRects:count:`'s rectangles
    pub fn set_scissor_rect_at(&mut self, index: u32, x: u32, y: u32, width: u32, height: u32) {
        unsafe { rg_set_scissor_index(self.cb.dev.0.raw, index, x, y, width, height) }
    }

    /// one of `setViewports:count:`'s viewports
    #[allow(clippy::too_many_arguments)]
    pub fn set_viewport_at(&mut self, index: u32, x: f64, y: f64, width: f64, height: f64, znear: f64, zfar: f64) {
        unsafe { rg_set_viewport_index(self.cb.dev.0.raw, index, x, y, width, height, znear, zfar) }
    }

    /// `setViewport:` (origin top-left, y down, as Metal's)
    pub fn set_viewport(&mut self, x: f64, y: f64, width: f64, height: f64, znear: f64, zfar: f64) {
        unsafe { rg_set_viewport(self.cb.dev.0.raw, x, y, width, height, znear, zfar) }
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`
    pub fn draw_primitives(&mut self, ty: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32) {
        let call = DrawCall::Primitives { vertex_start, vertex_count, instance_count, base_instance };
        let r = self.draw(ty, call, None);
        self.report(r);
    }

    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_primitives(
        &mut self,
        ty: PrimitiveType,
        index_count: u32,
        index_type: IndexType,
        index_buffer: &Buffer,
        index_buffer_offset: u64,
        instance_count: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        let size = if index_type == IndexType::UInt16 { 2 } else { 4 };
        let call = DrawCall::Indexed {
            index_type: if size == 2 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 },
            index_buffer: IndexBufferRef::new(0, index_buffer.0.length),
            index_count,
            index_offset: index_buffer_offset,
            instance_count,
            base_vertex,
            base_instance,
        };
        let r = if index_buffer_offset % size as u64 != 0 {
            Err("the index buffer offset is not a multiple of the index size".into())
        } else {
            self.draw(ty, call, Some((index_buffer, size)))
        };
        self.report(r);
    }

    fn report(&mut self, r: Result<()>) {
        if let Err(e) = r {
            // every distinct reason, not only a command buffer's first (the nmb log; nothing without the log file)
            crate::nmb::note_refusal(&format!("draw failed: {e}"));
            if self.cb.error.is_none() {
                eprintln!("relish-metal: draw failed: {e}");
                self.cb.error = Some(e.to_string());
            }
        }
    }

    /// `drawPrimitives:indirectBuffer:indirectBufferOffset:` (MTLDrawPrimitivesIndirectArguments)
    pub fn draw_primitives_indirect(&mut self, ty: PrimitiveType, indirect: &Buffer, offset: u64) {
        let call = DrawCall::Indirect { indirect: IndirectRef::new(0, offset), indexed: None };
        let r = self.draw_indirect(ty, call, indirect, None);
        self.report(r);
    }

    /// `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`
    pub fn draw_indexed_primitives_indirect(
        &mut self,
        ty: PrimitiveType,
        index_type: IndexType,
        index_buffer: &Buffer,
        index_buffer_offset: u64,
        indirect: &Buffer,
        offset: u64,
    ) {
        let size = if index_type == IndexType::UInt16 { 2 } else { 4 };
        let r = if index_buffer_offset != 0 {
            // gallium's indirect indexed draw reads from the index buffer's start
            Err("an indirect indexed draw with an index buffer offset (not handled yet)".into())
        } else {
            let call = DrawCall::Indirect {
                indirect: IndirectRef::new(0, offset),
                indexed: Some((
                    if size == 2 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 },
                    IndexBufferRef::new(1, index_buffer.0.length),
                    index_buffer_offset,
                )),
            };
            self.draw_indirect(ty, call, indirect, Some((index_buffer, size)))
        };
        self.report(r);
    }

    fn draw_indirect(&mut self, ty: PrimitiveType, call: DrawCall, indirect: &Buffer, indexed: Option<(&Buffer, u32)>) -> Result<()> {
        self.pending_indirect = Some(indirect.clone());
        let r = self.draw(ty, call, indexed);
        self.pending_indirect = None;
        r
    }

    pub fn end_encoding(self) {}

    fn draw(&mut self, ty: PrimitiveType, call: DrawCall, indexed: Option<(&Buffer, u32)>) -> Result<()> {
        // RELISH_NO_DEDUPE=1 sends every binding on every draw again (to rule the dedupe out when something looks wrong)
        static NO_DEDUPE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_DEDUPE.get_or_init(|| std::env::var_os("RELISH_NO_DEDUPE").is_some()) || crate::nmb::runtime_flag("no-dedupe") {
            self.applied.borrow_mut().clear();
            (self.last_render, self.last_vbs, self.last_push) = (None, None, None);
        }
        let pso = self.pso.clone().ok_or("draw without a render pipeline state")?;
        // AIR native layout: bound straight from the encoder's tables (draw_native), no binder
        if let Some(n) = pso.air_native() {
            if self.draw_native(ty, &call, indexed, &pso, &n)? {
                return Ok(());
            }
        }
        let on = draw_timing();
        let mut t = on.then(std::time::Instant::now);
        let dev = self.cb.dev.0.raw;
        // the binder reads the encoder's own tables (a clone of each table's maps on every draw, and dropping them, was
        // a sixth of a draw: relish-mtlnative profile 2026-12-11)
        if self.shape.is_none() {
            self.shape = Some(self.bind.shape());
        }
        // the last draw's variant and plan again when its pipeline and binding shape are this draw's (2026-12-19: the
        // binder was a fifth of the replay; Core Animation rebinds per draw but mostly keeps the shape): one shape
        // comparison instead of two shape hashes
        let base_id = pso.id();
        let reuse = match &self.last_plan {
            Some((id, shape, v, p)) if *id == base_id && Some(shape) == self.shape.as_ref() => Some((v.clone(), p.clone())),
            _ => None,
        };
        let (pso, plan) = match reuse {
            Some(r) => r,
            None => {
                let shape = self.shape.as_ref().unwrap();
                let v = match pso.variant_for(shape)? {
                    Some(v) => v,
                    None => pso,
                };
                let plan = v.plan_for(shape)?;
                self.last_plan = Some((base_id, shape.clone(), v.clone(), plan.clone()));
                (v, plan)
            }
        };
        let cmds = plan.plan.instantiate_draw(&self.bind, &call)?;
        draw_phase(on, 0, &mut t);
        if cmds.index_overrun.is_some() {
            return Err("the draw reads indices past its index buffer (not handled yet)".into());
        }
        if !cmds.push_holes.is_empty() || !cmds.root_tables.is_empty() || !cmds.descriptor_bytes.is_empty() {
            return Err("the draw needs device addresses, root tables or argument tables (not handled yet)".into());
        }
        // fixed-function vertex fetch: the bindings' strides (static, or this draw's per-bind ones), the buffers
        let part = pso.m2v()?;
        let vi = &part.pipeline.vertex_input;
        let strides: Vec<u32> = vi
            .bindings
            .iter()
            .map(|b| match b.stride {
                VertexStride::Static(s) => s,
                VertexStride::PerBind => cmds.vertex_strides.iter().find(|(n, _)| *n == b.binding).map(|(_, s)| *s).unwrap_or(0),
            })
            .collect();
        let velems = pso.velems_for(&strides)?;
        draw_phase(on, 1, &mut t);
        if !plan.plan.vertex_buffers.is_empty() {
            let count = plan.plan.vertex_buffers.iter().map(|v| v.binding + 1).max().unwrap_or(0) as usize;
            let mut vbs = vec![rg_vb { buffer: std::ptr::null_mut(), offset: 0, bytes: std::ptr::null(), size: 0 }; count];
            for v in &plan.plan.vertex_buffers {
                let at = cmds.buffer_offsets.iter().find(|(n, _)| *n == v.binding).map(|(_, o)| *o);
                let vb = &mut vbs[v.binding as usize];
                match self.buffers.get(&(Stage::Vertex, v.buffer_index)) {
                    Some(RBound::Buffer(buf, offset)) => {
                        vb.buffer = buf.0.raw;
                        vb.offset = at.unwrap_or(*offset);
                    }
                    Some(RBound::Bytes(bytes)) => {
                        vb.bytes = bytes.as_ptr().cast();
                        vb.size = bytes.len() as u32;
                    }
                    None => return Err(format!("the vertex descriptor reads buffer {}, which is unbound", v.buffer_index).into()),
                }
            }
            let key: Vec<(usize, u64, Vec<u8>)> = vbs
                .iter()
                .map(|v| {
                    let bytes = if v.bytes.is_null() { Vec::new() } else { unsafe { std::slice::from_raw_parts(v.bytes as *const u8, v.size as usize) }.to_vec() };
                    (v.buffer as usize, v.offset, bytes)
                })
                .collect();
            if self.last_vbs.as_ref() != Some(&key) {
                unsafe { rg_set_vertex_buffers(dev, count as u32, vbs.as_ptr()) };
                self.last_vbs = Some(key);
                let mut held = self.held.borrow_mut();
                for v in &plan.plan.vertex_buffers {
                    if let Some(RBound::Buffer(buf, _)) = self.buffers.get(&(Stage::Vertex, v.buffer_index)) {
                        held.0.push(buf.clone());
                    }
                }
            }
        }
        draw_phase(on, 2, &mut t);
        enum Go {
            Draw(u32, u32, u32, u32),
            Indexed(u32, u32, i32, u32, u32),
            Indirect(u64, u32, u32),
        }
        let go = match (cmds.draw, indexed) {
            (vk::DrawCommand::Draw { vertex_count, instance_count, first_vertex, first_instance, .. }, None) => {
                Go::Draw(first_vertex, vertex_count, instance_count, first_instance)
            }
            (
                vk::DrawCommand::DrawIndexed {
                    index_buffer_offset, index_count, instance_count, first_index, vertex_offset, first_instance, ..
                },
                Some((_, size)),
            ) => Go::Indexed(
                first_index + (index_buffer_offset / size as u64) as u32,
                index_count,
                vertex_offset,
                instance_count,
                first_instance,
            ),
            // indirect: gallium reads the arguments on the GPU (the a6xx takes a base instance, which metal2vulkan's
            // Vulkan 1.2 floor profile cannot: `indirect_needs_arguments` asks a Vulkan consumer to read them on the CPU)
            (vk::DrawCommand::DrawIndirect { offset, draw_count, stride, .. }, None)
            | (vk::DrawCommand::DrawIndexedIndirect { offset, draw_count, stride, .. }, Some(_)) => {
                Go::Indirect(offset, draw_count, stride)
            }
            _ => return Err("this draw form is not handled yet".into()),
        };
        let shaders = match pso.air_shaders(&plan) {
            Some(s) => s,
            None => pso.shaders_for(&plan)?,
        };
        draw_phase(on, 3, &mut t);

        // bindings: each to the stage whose argument table it comes from (stage_bind), or to both
        for (i, b) in plan.bindings.iter().enumerate() {
            let (stage, source) = &plan.sources[i];
            let range = cmds
                .descriptor_ranges
                .iter()
                .find(|r| r.set == b.set && r.binding == b.binding)
                .map(|r| (r.range.offset, r.range.range))
                .unwrap_or((0, 0));
            self.apply(dev, *stage, b, source, range)?;
        }
        // push constants and the rest of the draw: both stages again
        if self.bind_stage.get() != (RG_STAGE_VS | RG_STAGE_FS) {
            unsafe { rg_bind_stages(dev, RG_STAGE_VS | RG_STAGE_FS) };
            self.bind_stage.set(RG_STAGE_VS | RG_STAGE_FS);
        }
        draw_phase(on, 4, &mut t);
        if part.push_size > 0 {
            let mut push = vec![0u8; part.push_size as usize];
            for p in &cmds.push_constants {
                let end = (p.offset as usize + p.bytes.len()).min(push.len());
                push[p.offset as usize..end].copy_from_slice(&p.bytes[..end - p.offset as usize]);
            }
            static RG_DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *RG_DEBUG.get_or_init(|| std::env::var_os("RG_DEBUG").is_some()) {
                let words: Vec<String> = push.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
                eprintln!("relish-metal: draw push constants ({} bytes): {}", push.len(), words.join(" "));
                for b in &plan.bindings {
                    eprintln!("relish-metal:   binding set {} binding {} -> kind {} index {}", b.set, b.binding, b.kind, b.index);
                }
                for f in &plan.plan.push.fields {
                    eprintln!("relish-metal:   push field {:?}", f);
                }
            }
            if self.last_push.as_ref() != Some(&push) {
                unsafe { rg_set_cbuf_bytes(dev, 0, push.as_ptr().cast(), push.len() as u32) };
                self.last_push = Some(push);
            }
        }
        draw_phase(on, 5, &mut t);
        let render = (shaders.vs as usize, shaders.fs as usize, part.state as usize, velems as usize);
        if self.last_render != Some(render) {
            unsafe { rg_bind_render(dev, shaders.vs, shaders.fs, part.state, velems) };
            self.last_render = Some(render);
        }
        draw_phase(on, 6, &mut t);
        // framebuffer fetch after an earlier draw of this pass: that draw's writes visible to the fetch first
        // (/var/local/relish-nmb-no-fb-barrier: without, a diagnostic)
        if self.drew && plan.sources.iter().any(|(_, s)| matches!(s, Source::Attachment)) && !crate::nmb::runtime_flag("no-fb-barrier") {
            unsafe { crate::ffi::rg_fb_fetch_barrier(dev) };
        }
        self.drew = true;
        unsafe {
            match go {
                Go::Draw(first, count, instances, base) => rg_draw(dev, ty as u32, first, count, instances, base),
                Go::Indexed(first, count, base_vertex, instances, base) => {
                    let (ib, size) = indexed.unwrap();
                    rg_draw_indexed(dev, ty as u32, ib.0.raw, size, first, count, base_vertex, instances, base)
                }
                Go::Indirect(offset, count, stride) => {
                    let args = self.pending_indirect.as_ref().ok_or("an indirect draw without its argument buffer")?;
                    let (ib, size) = indexed.map(|(b, s)| (b.0.raw, s)).unwrap_or((std::ptr::null_mut(), 0));
                    rg_draw_indirect(dev, ty as u32, args.0.raw, offset, count, stride, ib, size)
                }
            }
        }
        draw_phase(on, 7, &mut t);
        Ok(())
    }

    /// A draw of a pipeline whose AIR shaders use the native layout (322): every Metal buffer, texture and sampler the
    /// shaders read goes to its fixed gallium slot (rg_air_native) from the encoder's own tables, each buffer bound at
    /// its offset rounded down to 64 bytes with the remainder in the push block (constant buffer 0 at stage * 128 +
    /// 4 * index), which the shaders add. false: a draw form this path does not take (indirect, patches, an index
    /// range past its buffer): the caller draws it the planned way.
    fn draw_native(&mut self, ty: PrimitiveType, call: &DrawCall, indexed: Option<(&Buffer, u32)>, pso: &RenderPipelineState, n: &AirNative) -> Result<bool> {
        let (is_indexed, first, count, base_vertex, instances, base_instance) = match (call, indexed) {
            (DrawCall::Primitives { vertex_start, vertex_count, instance_count, base_instance, .. }, None) => {
                (false, *vertex_start, *vertex_count, 0i32, *instance_count, *base_instance)
            }
            (DrawCall::Indexed { index_count, index_offset, instance_count, base_vertex, base_instance, .. }, Some((ib, size))) => {
                let size64 = size as u64;
                if size == 0 || index_offset % size64 != 0 || index_offset + *index_count as u64 * size64 > ib.0.length {
                    return Ok(false);
                }
                (true, (index_offset / size64) as u32, *index_count, *base_vertex, *instance_count, *base_instance)
            }
            _ => return Ok(false),
        };
        let dev = self.cb.dev.0.raw;
        let on = draw_timing();
        let mut t = on.then(std::time::Instant::now);
        draw_phase(on, 0, &mut t);
        // the vertex elements, the buffers they read and the blend state: relish's own (384) or metal2vulkan's
        let theirs: Vec<(u32, u32)>;
        let (velems, state, vertex_buffers): (_, _, &[(u32, u32)]) = match &pso.0.own {
            Some(o) => (o.velems, o.state, &o.buffers),
            None => {
                let part = pso.m2v()?;
                let vi = &part.pipeline.vertex_input;
                let mut strides = std::mem::take(&mut self.scratch_strides);
                strides.clear();
                strides.extend(vi.bindings.iter().map(|b| if let VertexStride::Static(s) = b.stride { s } else { 0 }));
                let velems = pso.velems_for(&strides);
                self.scratch_strides = strides;
                theirs = vi.bindings.iter().map(|b| (b.binding, b.buffer_index)).collect();
                (velems?, part.state, &theirs)
            }
        };
        draw_phase(on, 1, &mut t);
        if !vertex_buffers.is_empty() {
            let count = vertex_buffers.iter().map(|b| b.0 + 1).max().unwrap_or(0) as usize;
            let mut vbs = std::mem::take(&mut self.scratch_vbs);
            vbs.clear();
            vbs.resize(count, rg_vb { buffer: std::ptr::null_mut(), offset: 0, bytes: std::ptr::null(), size: 0 });
            for &(binding, buffer_index) in vertex_buffers {
                let vb = &mut vbs[binding as usize];
                match self.buffers.get(&(Stage::Vertex, buffer_index)) {
                    Some(RBound::Buffer(buf, offset)) => {
                        vb.buffer = buf.0.raw;
                        vb.offset = *offset;
                    }
                    Some(RBound::Bytes(bytes)) => {
                        vb.bytes = bytes.as_ptr().cast();
                        vb.size = bytes.len() as u32;
                    }
                    None => return Err(format!("the vertex descriptor reads buffer {}, which is unbound", buffer_index).into()),
                }
            }
            let same = match &self.last_vbs {
                Some(k) if k.len() == vbs.len() => k.iter().zip(vbs.iter()).all(|((b, o, bytes), v)| {
                    *b == v.buffer as usize
                        && *o == v.offset
                        && if v.bytes.is_null() {
                            bytes.is_empty()
                        } else {
                            bytes[..] == *unsafe { std::slice::from_raw_parts(v.bytes as *const u8, v.size as usize) }
                        }
                }),
                _ => false,
            };
            if !same {
                let key: Vec<(usize, u64, Vec<u8>)> = vbs
                    .iter()
                    .map(|v| {
                        let bytes = if v.bytes.is_null() { Vec::new() } else { unsafe { std::slice::from_raw_parts(v.bytes as *const u8, v.size as usize) }.to_vec() };
                        (v.buffer as usize, v.offset, bytes)
                    })
                    .collect();
                unsafe { rg_set_vertex_buffers(dev, count as u32, vbs.as_ptr()) };
                self.last_vbs = Some(key);
                let mut held = self.held.borrow_mut();
                for &(_, buffer_index) in vertex_buffers {
                    if let Some(RBound::Buffer(buf, _)) = self.buffers.get(&(Stage::Vertex, buffer_index)) {
                        held.0.push(buf.clone());
                    }
                }
            }
            self.scratch_vbs = vbs;
        }
        draw_phase(on, 2, &mut t);
        let shaders = n.shaders.clone();
        draw_phase(on, 3, &mut t);
        let mut push = [0u8; 256];
        for (si, stage, mask) in [(0usize, Stage::Vertex, RG_STAGE_VS), (1usize, Stage::Fragment, RG_STAGE_FS)] {
            let nn = &n.n;
            let any_fixed = nn.fixed[si].iter().any(|f| !f.is_null());
            if nn.cb[si] | nn.sb[si] | nn.tex[si] | nn.smp[si] | nn.img[si] == 0 && !any_fixed {
                continue;
            }
            if self.bind_stage.get() != mask {
                unsafe { rg_bind_stages(dev, mask) };
                self.bind_stage.set(mask);
            }
            for (uniform, set) in [(true, nn.cb[si]), (false, nn.sb[si])] {
                for idx in bits(set) {
                    let gi = if uniform { 1 + idx } else { idx };
                    match self.buffers.get(&(stage, idx)) {
                        Some(RBound::Buffer(buf, off)) => {
                            let aligned = off & !63u64;
                            let res = (off - aligned) as u32;
                            let at = si * 128 + 4 * idx as usize;
                            push[at..at + 4].copy_from_slice(&res.to_le_bytes());
                            let raw = buf.0.raw;
                            // a constant buffer's window: at most 64 KiB past the aligned base (the a6xx's UBO descriptors
                            // and Metal's constant address space both stop there)
                            let range = buf.length().saturating_sub(aligned);
                            let range = if uniform { range.min(65536) } else { range };
                            let key = if uniform { gi + 1000 } else { gi };
                            if self.once(RG_BIND_BUFFER, key, Applied::Buffer(raw as usize, aligned, range, uniform), || unsafe {
                                if uniform {
                                    rg_set_cbuf(dev, gi, raw, aligned, range);
                                } else {
                                    rg_set_ssbo(dev, gi, raw, aligned, range, true);
                                }
                            }) {
                                self.held.borrow_mut().0.push(buf.clone());
                            }
                        }
                        Some(RBound::Bytes(bytes)) if uniform => {
                            let len = (bytes.len() + 15) & !15;
                            let key = (RG_BIND_BUFFER, self.akey(gi + 1000));
                            let same = matches!(self.applied.borrow().get(&key), Some(Applied::CbufBytes(v, l)) if *l == len && v[..] == bytes[..]);
                            if !same {
                                let mut padded = bytes.clone();
                                padded.resize(len, 0);
                                unsafe { rg_set_cbuf_bytes(dev, gi, padded.as_ptr().cast(), padded.len() as u32) };
                                Self::note_applied(&mut self.applied.borrow_mut(), key.0, key.1, Applied::CbufBytes(bytes.clone(), len));
                            }
                        }
                        Some(RBound::Bytes(bytes)) => {
                            let key = (RG_BIND_BUFFER, self.akey(gi));
                            let same = matches!(self.applied.borrow().get(&key), Some(Applied::SsboBytes(v)) if v[..] == bytes[..]);
                            if !same {
                                unsafe { rg_set_ssbo_bytes(dev, gi, bytes.as_ptr().cast(), bytes.len() as u32) };
                                Self::note_applied(&mut self.applied.borrow_mut(), key.0, key.1, Applied::SsboBytes(bytes.clone()));
                            }
                        }
                        // nothing bound at a slot the shader reads: zeros, as metal2vulkan's plan gives it (a slot left
                        // alone kept an earlier draw's buffer: 322)
                        None => {
                            air_unbound_note(si, if uniform { "constant buffer" } else { "device buffer" }, idx);
                            static ZERO: [u8; 256] = [0; 256];
                            if uniform {
                                self.once(RG_BIND_BUFFER, gi + 1000, Applied::CbufBytes(Vec::new(), 256), || unsafe {
                                    rg_set_cbuf_bytes(dev, gi, ZERO.as_ptr().cast(), 256)
                                });
                            } else {
                                self.once(RG_BIND_BUFFER, gi, Applied::SsboBytes(Vec::new()), || unsafe {
                                    rg_set_ssbo_bytes(dev, gi, ZERO.as_ptr().cast(), 256)
                                });
                            }
                        }
                    }
                }
            }
            draw_phase(on, 4, &mut t);
            for ti in bits(nn.tex[si]) {
                let from = nn.tex_from[si][ti as usize & 31] as u32;
                if let Some(tx) = self.textures.get(&(stage, from)) {
                    let raw = tx.0.raw;
                    if self.once(RG_BIND_TEXTURE, ti, Applied::Texture(raw as usize, -1), || unsafe { rg_set_texture(dev, ti, raw, -1) }) {
                        self.held.borrow_mut().1.push(tx.clone());
                    }
                } else {
                    // nothing bound: no view, which samples zero (322 left the slot alone, and the poster's texture 11
                    // sampled whatever an earlier draw had there: a grainy wallpaper)
                    air_unbound_note(si, "texture", from);
                    self.once(RG_BIND_TEXTURE, ti, Applied::Texture(0, -1), || unsafe { rg_set_texture(dev, ti, std::ptr::null_mut(), -1) });
                }
            }
            for sidx in bits(nn.smp[si]) {
                if let Some(sm) = self.samplers.get(&(stage, sidx)) {
                    let raw = sm.air_cso()?.raw;
                    if self.once(RG_BIND_SAMPLER, sidx, Applied::Sampler(raw as usize), || unsafe { rg_set_sampler(dev, sidx, raw) }) {
                        self.held.borrow_mut().2.push(sm.clone());
                    }
                }
            }
            for (sidx, f) in nn.fixed[si].iter().enumerate() {
                if !f.is_null() {
                    let f = *f;
                    self.once(RG_BIND_SAMPLER, sidx as u32, Applied::Sampler(f as usize), || unsafe { rg_set_sampler(dev, sidx as u32, f) });
                }
            }
            for ii in bits(nn.img[si]) {
                if let Some(tx) = self.textures.get(&(stage, ii)) {
                    let raw = tx.0.raw;
                    if self.once(RG_BIND_IMAGE, ii, Applied::Image(raw as usize, 0), || unsafe { rg_set_image(dev, ii, raw, 0) }) {
                        self.held.borrow_mut().1.push(tx.clone());
                    }
                } else {
                    air_unbound_note(si, "image", ii);
                    self.once(RG_BIND_IMAGE, ii, Applied::Image(0, 0), || unsafe { rg_set_image(dev, ii, std::ptr::null_mut(), 0) });
                }
            }
            draw_phase(on, 8, &mut t);
        }
        draw_phase(on, 4, &mut t);
        if self.bind_stage.get() != (RG_STAGE_VS | RG_STAGE_FS) {
            unsafe { rg_bind_stages(dev, RG_STAGE_VS | RG_STAGE_FS) };
            self.bind_stage.set(RG_STAGE_VS | RG_STAGE_FS);
        }
        if self.last_push.as_deref() != Some(&push[..]) {
            unsafe { rg_set_cbuf_bytes(dev, 0, push.as_ptr().cast(), push.len() as u32) };
            // the last block's buffer reused (a Vec per draw otherwise)
            match &mut self.last_push {
                Some(v) => {
                    v.clear();
                    v.extend_from_slice(&push);
                }
                None => self.last_push = Some(push.to_vec()),
            }
        }
        draw_phase(on, 5, &mut t);
        let render = (shaders.vs as usize, shaders.fs as usize, state as usize, velems as usize);
        if self.last_render != Some(render) {
            unsafe { rg_bind_render(dev, shaders.vs, shaders.fs, state, velems) };
            self.last_render = Some(render);
        }
        draw_phase(on, 6, &mut t);
        if self.drew && n.n.fbfetch != 0 && !crate::nmb::runtime_flag("no-fb-barrier") {
            unsafe { crate::ffi::rg_fb_fetch_barrier(dev) };
        }
        self.drew = true;
        unsafe {
            if is_indexed {
                let (ib, size) = indexed.unwrap();
                rg_draw_indexed(dev, ty as u32, ib.0.raw, size, first, count, base_vertex, instances, base_instance);
            } else {
                rg_draw(dev, ty as u32, first, count, instances, base_instance);
            }
        }
        draw_phase(on, 7, &mut t);
        Ok(true)
    }

    /// Sends `what` for slot (kind, index) unless gallium has it already; `send` makes the call.
    /// an `applied` key: the slot and, with stage_bind, the stage it was given to (the same slot may be the vertex
    /// stage's in one pipeline and the fragment stage's in the next)
    fn akey(&self, index: u32) -> u32 {
        index | (self.bind_stage.get() << 24)
    }

    fn once(&self, kind: u32, index: u32, what: Applied, send: impl FnOnce()) -> bool {
        let index = self.akey(index);
        let mut applied = self.applied.borrow_mut();
        if applied.get(&(kind, index)) == Some(&what) {
            return false;
        }
        send();
        Self::note_applied(&mut applied, kind, index, what);
        true
    }

    /// 389: what a slot holds now, for the stages in the key's high byte; what was noted for it under another set of those
    /// stages no longer holds. metal2vulkan's neutral textures go to both stages: a draw of its with an unbound slot left
    /// the native path (one stage a call) believing its texture was still there, and the next draws read nothing. Both
    /// kinds of pipeline in one pass are rare in the interface and common in games (since 384).
    fn note_applied(applied: &mut SlotMap<Applied>, kind: u32, index: u32, what: Applied) {
        let (slot, mask) = (index & 0x00ff_ffff, index >> 24);
        for other in [RG_STAGE_VS, RG_STAGE_FS, RG_STAGE_VS | RG_STAGE_FS] {
            if other != mask && other & mask != 0 {
                applied.remove(&(kind, slot | other << 24));
            }
        }
        applied.insert((kind, index), what);
    }

    fn apply(&self, dev: *mut rg_device, stage: Stage, b: &rg_binding, source: &Source, (offset, range): (u64, u64)) -> Result<()> {
        // a neutral (zero) resource carries no stage: plan_bindings files it under the fragment stage, but the
        // function that declares it may be the vertex one (2026-12-19, relish 292: Photos drew garbage), so both
        let mask = if !self.stage_bind || matches!(source, Source::Neutral { .. }) {
            RG_STAGE_VS | RG_STAGE_FS
        } else if stage == Stage::Vertex {
            RG_STAGE_VS
        } else if stage == Stage::Fragment {
            RG_STAGE_FS
        } else {
            RG_STAGE_VS | RG_STAGE_FS
        };
        if mask != self.bind_stage.get() {
            unsafe { rg_bind_stages(dev, mask) };
            self.bind_stage.set(mask);
        }
        let unbound = |what: &str, slot: u32| -> Error { format!("the {stage:?} function reads {what} {slot}, which is unbound").into() };
        let texture = |slot: u32| self.textures.get(&(stage, slot)).ok_or_else(|| unbound("texture", slot));
        let sampler = |slot: u32| self.samplers.get(&(stage, slot)).ok_or_else(|| unbound("sampler", slot));
        match source {
            Source::Buffer { slot, inline } => match (self.buffers.get(&(stage, *slot)), *inline) {
                // inline bytes: compared in place first, so a draw that changes nothing allocates nothing
                (Some(RBound::Bytes(bytes)), true) if !b.uniform => {
                    let key = (b.kind, self.akey(b.index));
                    let same = matches!(self.applied.borrow().get(&key), Some(Applied::SsboBytes(v)) if v[..] == bytes[..]);
                    if !same {
                        unsafe { rg_set_ssbo_bytes(dev, b.index, bytes.as_ptr().cast(), bytes.len() as u32) };
                        Self::note_applied(&mut self.applied.borrow_mut(), key.0, key.1, Applied::SsboBytes(bytes.clone()));
                    }
                }
                (Some(RBound::Bytes(bytes)), true) => {
                    let len = range.max(bytes.len() as u64) as usize;
                    let key = (b.kind, self.akey(b.index + 1000));
                    let same = matches!(self.applied.borrow().get(&key), Some(Applied::CbufBytes(v, l)) if *l == len && v[..] == bytes[..]);
                    if !same {
                        let mut padded = bytes.clone();
                        padded.resize(len, 0);
                        unsafe { rg_set_cbuf_bytes(dev, b.index, padded.as_ptr().cast(), padded.len() as u32) };
                        Self::note_applied(&mut self.applied.borrow_mut(), key.0, key.1, Applied::CbufBytes(bytes.clone(), len));
                    }
                }
                (Some(RBound::Buffer(buf, _)), false) => {
                    let raw = buf.0.raw;
                    // no range from the binder (none for this set/binding): the rest of the buffer, not zero bytes
                    let range = if range == 0 { buf.length().saturating_sub(offset) } else { range };
                    if bindings_trace() {
                        crate::nmb::note(&format!(
                            "apply {stage:?} slot {slot}: {} index {} offset {offset} range {range} (buffer {} bytes)",
                            if b.uniform { "cbuf" } else { "ssbo" }, b.index, buf.length()
                        ));
                    }
                    let key = if b.uniform { b.index + 1000 } else { b.index };
                    if self.once(b.kind, key, Applied::Buffer(raw as usize, offset, range, b.uniform), || unsafe {
                        if b.uniform {
                            rg_set_cbuf(dev, b.index, raw, offset, range);
                        } else {
                            rg_set_ssbo(dev, b.index, raw, offset, range, true);
                        }
                    }) {
                        self.held.borrow_mut().0.push(buf.clone());
                    }
                }
                (None, _) => return Err(unbound("buffer", *slot)),
                _ => return Err(format!("{stage:?} slot {slot}: the plan and the binding disagree on setBytes").into()),
            },
            Source::ColorWriteTable => {
                let raw = self.cb.dev.0.color_write_table()?;
                let range = metal2vulkan::bind::color_write_table().len() as u64;
                let key = if b.uniform { b.index + 1000 } else { b.index };
                self.once(b.kind, key, Applied::Buffer(raw as usize, 0, range, b.uniform), || unsafe {
                    if b.uniform {
                        rg_set_cbuf(dev, b.index, raw, 0, range);
                    } else {
                        rg_set_ssbo(dev, b.index, raw, 0, range, false);
                    }
                });
            }
            Source::Texture { slot, level } => {
                let t = texture(*slot)?;
                let raw = t.0.raw;
                if self.once(RG_BIND_TEXTURE, b.index, Applied::Texture(raw as usize, *level), || unsafe { rg_set_texture(dev, b.index, raw, *level) }) {
                    self.held.borrow_mut().1.push(t.clone());
                }
            }
            // framebuffer fetch: the shader reads the color attachment itself (lower_input_attachments)
            Source::Attachment => {}
            // a slot the shader declares and nothing is bound at: the device's zero 1x1 texture (crate::neutral_texture)
            Source::Neutral { tex, fixed, smp } => {
                let (tex, fixed) = (*tex, *fixed);
                self.once(RG_BIND_TEXTURE, b.index, Applied::Texture(tex as usize, -1), || unsafe { rg_set_texture(dev, b.index, tex, -1) });
                if let Some(s) = fixed {
                    self.once(RG_BIND_SAMPLER, b.index, Applied::Sampler(s as usize), || unsafe { rg_set_sampler(dev, b.index, s) });
                } else if let Some((slot, key)) = smp {
                    let s = sampler(*slot)?;
                    let raw = s.cso(*key)?.raw;
                    if self.once(RG_BIND_SAMPLER, b.index, Applied::Sampler(raw as usize), || unsafe { rg_set_sampler(dev, b.index, raw) }) {
                        self.held.borrow_mut().2.push(s.clone());
                    }
                }
            }
            Source::Image { slot, level } => {
                let t = texture(*slot)?;
                let raw = t.0.raw;
                if self.once(RG_BIND_IMAGE, b.index, Applied::Image(raw as usize, *level), || unsafe { rg_set_image(dev, b.index, raw, *level) }) {
                    self.held.borrow_mut().1.push(t.clone());
                }
            }
            Source::Sampler { slot, key } => {
                let s = sampler(*slot)?;
                let raw = s.cso(*key)?.raw;
                if self.once(RG_BIND_SAMPLER, b.index, Applied::Sampler(raw as usize), || unsafe { rg_set_sampler(dev, b.index, raw) }) {
                    self.held.borrow_mut().2.push(s.clone());
                }
            }
            Source::CombinedFixed { tex, level, smp } => {
                let t = texture(*tex)?;
                let (traw, sraw) = (t.0.raw, *smp);
                if self.once(RG_BIND_TEXTURE, b.index, Applied::Texture(traw as usize, *level), || unsafe { rg_set_texture(dev, b.index, traw, *level) }) {
                    self.held.borrow_mut().1.push(t.clone());
                }
                // the device keeps this sampler state while it lives: no hold needed
                self.once(RG_BIND_SAMPLER, b.index, Applied::Sampler(sraw as usize), || unsafe { rg_set_sampler(dev, b.index, sraw) });
            }
            Source::Combined { tex, level, smp, key } => {
                let (t, s) = (texture(*tex)?, sampler(*smp)?);
                let (traw, sraw) = (t.0.raw, s.cso(*key)?.raw);
                // texture and sampler slots share their index space with the plain texture/sampler bindings
                if self.once(RG_BIND_TEXTURE, b.index, Applied::Texture(traw as usize, *level), || unsafe { rg_set_texture(dev, b.index, traw, *level) }) {
                    self.held.borrow_mut().1.push(t.clone());
                }
                if self.once(RG_BIND_SAMPLER, b.index, Applied::Sampler(sraw as usize), || unsafe { rg_set_sampler(dev, b.index, sraw) }) {
                    self.held.borrow_mut().2.push(s.clone());
                }
            }
        }
        Ok(())
    }
}

/// RELISH_NMB_BINDINGS set: each render plan's gallium slots and each buffer applied go to the log (relish-replay)
fn bindings_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RELISH_NMB_BINDINGS").is_some())
}
