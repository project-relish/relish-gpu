//! Render pipelines and render command encoders. A pipeline's shaders come from the AIR frontend in the native layout: each Metal
//! buffer, texture and sampler at a fixed gallium slot, which a draw binds straight from the encoder's tables. Vertex elements,
//! blending and masks come from the descriptor (tables.rs). Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
// 350: relish's shared objects counted atomically (Arc, under the old name): the encode thread records Core
// Animation's calls (cloning the textures, buffers and pipelines they name) without the driver lock while the replay
// thread replays under it (nmb.rs entry_split). Their other state is still only touched under the lock.
use std::sync::Arc as Rc;

use crate::ffi::*;
use crate::{airlib, tables, Buffer, CommandBuffer, Device, DeviceInner, Error, FunctionDescriptor, Library, Result, SamplerState, Texture};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Stage {
    Vertex,
    Fragment,
}

/// One draw call, as its Metal method states it (indices from the bound index buffer's start)
enum DrawCall {
    Primitives { vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32 },
    Indexed { index_count: u32, index_offset: u64, instance_count: u32, base_vertex: i32, base_instance: u32 },
    Indirect { offset: u64, index_offset: u64 },
}

/// 416: drawPatches: and drawIndexedPatches:, with or without an indirect buffer (its patches, instances, first patch and base instance then)
#[derive(Clone)]
pub struct PatchDraw {
    pub control_points: u32,
    pub start: u32,
    pub count: u32,
    pub instances: u32,
    pub base_instance: u32,
    pub patch_indices: Option<(Buffer, u64)>,
    pub point_indices: Option<(Buffer, u64)>,
    pub indirect: Option<(Buffer, u64)>,
}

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

/// 416: struct air_patch_params (nir_air.h), after the push block
const TESS_BLOCK: usize = 32;

/// what `once` remembers a slot of (kinds of binding)
const RG_BIND_BUFFER: u32 = 0;
const RG_BIND_TEXTURE: u32 = 1;
const RG_BIND_SAMPLER: u32 = 2;
const RG_BIND_IMAGE: u32 = 3;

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

/// 333, 384: a new render pipeline's shaders made without the driver lock (Device::render_job), where the pipeline's creation under
/// it then finds them
pub struct RenderJob {
    desc: RenderPipelineDescriptor,
    /// relish's gallium device, for the AIR frontend's build (rg_air_prepare reads only what never changes of it)
    raw: usize,
}

impl RenderJob {
    pub fn run(&self) {
        if let Some(a) = OwnAsk::new(&self.desc, self.raw as *mut rg_device) {
            if OWN_KEPT.lock().unwrap_or_else(|e| e.into_inner()).contains(&(self.raw, a.key)) {
                return; // another pipeline has these shaders
            }
            let _ = a.prepare(self.raw as *mut rg_device); // (its refusal is met again under the lock, and answered there)
        }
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
    /// 402: rasterizationEnabled = NO
    pub no_raster: bool,
    /// 416: a post-tessellation vertex function's pipeline: its tessellation state (the attributes are taken from the vertex descriptor)
    pub tess: Option<rg_air_tess>,
}

impl RenderPipelineDescriptor {
    /// The same with its functions given as such, those named taken from `library`.
    fn complete(&self, library: &Library) -> Result<RenderPipelineDescriptor> {
        let mut d = self.clone();
        if d.vertex.is_none() {
            d.vertex = Some(FunctionDescriptor::new(library.inner.function(&self.vertex_function)?));
        }
        if let (None, Some(name)) = (&d.fragment, &self.fragment_function) {
            d.fragment = Some(FunctionDescriptor::new(library.inner.function(name)?));
        }
        Ok(d)
    }
}

/// A render pipeline's compiled gallium shaders, shared by every pipeline of the same functions (DeviceInner::own_shaders)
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

/// A pipeline's AIR shaders in the native layout (322).
pub(crate) struct AirNative {
    shaders: Rc<Shaders>,
    n: rg_air_native,
    dev: *mut rg_device,
}

impl AirNative {
    /// where the binding for one of a stage's Metal indices is kept (406: an argument buffer's member has a place of its own)
    fn at(&self, stage: usize, kind: u8, metal: u32) -> u32 {
        let member = crate::flags::ARGBUF && self.n.members[stage][..self.n.nmembers[stage] as usize].iter().any(|m| m.kind == kind && m.index as u32 == metal);
        metal + if member { crate::argbuf::AT } else { 0 }
    }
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
fn air_consts(function: &airlib::Function, constants: &crate::FunctionConstantValues) -> Vec<rg_air_const> {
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
    for (i, v) in &constants.by_index {
        add(&mut consts, *i, &v.bytes);
    }
    for (name, v) in &constants.by_name {
        if let Some(i) = function.constants().iter().find(|c| &c.name == name).map(|c| c.index) {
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

/// What a pipeline is beside its shaders, worked out from the Metal descriptor.
struct OwnState {
    state: *mut rg_render_state,
    velems: *mut rg_velems,
    /// the vertex buffers fetched: (gallium binding, Metal buffer index)
    buffers: Vec<(u32, u32)>,
    /// color attachments a draw writes or reads (touches_color)
    touches: u8,
}

/// The AIR frontend's build of a render pipeline in the native layout, as asked for
struct OwnAsk<'a> {
    key: u64,
    /// vertex, fragment (without a fragment function: no bitcode and an empty name)
    stages: [AskStage<'a>; 2],
    /// the vertex descriptor's attributes, with what a fetch of each gives above RG_AIR_LOC_CLASS
    locs: Vec<u32>,
    no_raster: bool,
    /// 418: for constant buffers at offsets that are no multiple of 16
    loose: bool,
}

/// 402: a stage's function as the AIR frontend takes it, with the functions linked with it
#[derive(Default)]
pub(crate) struct AskStage<'a> {
    bc: &'a [u8],
    entry: CString,
    consts: Vec<rg_air_const>,
    linked: Vec<(CString, &'a [u8], Vec<rg_air_const>)>,
    tess: Option<rg_air_tess>,
}

impl<'a> AskStage<'a> {
    /// None: a name with a NUL
    pub(crate) fn new(f: &'a FunctionDescriptor) -> Option<AskStage<'a>> {
        let mut linked = Vec::new();
        for l in &f.linked {
            linked.push((CString::new(l.name()).ok()?, l.function.bitcode(), air_consts(&l.function, &l.constants)));
        }
        Some(AskStage {
            bc: f.function.bitcode(),
            entry: CString::new(f.function.name()).ok()?,
            consts: air_consts(&f.function, &f.constants),
            linked,
            tess: None,
        })
    }

    /// `f` with this stage as the C side takes it (the pointers live as long as the call)
    pub(crate) fn with<R>(&self, f: impl FnOnce(&rg_air_stage_in) -> R) -> R {
        let linked: Vec<rg_air_linked> = self
            .linked
            .iter()
            .map(|(name, bc, consts)| rg_air_linked { name: name.as_ptr(), bc: bc.as_ptr(), size: bc.len(), consts: consts.as_ptr(), nconsts: consts.len() as u32 })
            .collect();
        f(&rg_air_stage_in {
            bc: self.bc.as_ptr(),
            size: self.bc.len(),
            entry: self.entry.as_ptr(),
            consts: self.consts.as_ptr(),
            nconsts: self.consts.len() as u32,
            nlinked: linked.len() as u32,
            linked: linked.as_ptr(),
            tess: self.tess.as_ref().map_or(std::ptr::null(), |t| t),
        })
    }
}

/// 384: render pipelines made since the process started, and those refused (404)
pub(crate) static OWN_STATS: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// 384: which (device, key) DeviceInner::own_shaders holds, to ask without the driver lock
static OWN_KEPT: std::sync::Mutex<std::collections::BTreeSet<(usize, u64)>> = std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Why a pipeline was refused, once per reason and process ("pipeline refused: kernel NAME: why").
pub(crate) fn refusal_note(why: &str) {
    static TOLD: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut t = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    if t.len() < 400 && !t.iter().any(|w| w == why) {
        t.push(why.to_string());
        crate::nmb::note(&format!("pipeline refused: {why}"));
    }
}

impl<'a> OwnAsk<'a> {
    /// `d` with its functions given (RenderPipelineDescriptor::complete)
    fn new(d: &'a RenderPipelineDescriptor, dev: *mut rg_device) -> Option<OwnAsk<'a>> {
        Self::with(d, dev, false)
    }

    fn with(d: &'a RenderPipelineDescriptor, dev: *mut rg_device, loose: bool) -> Option<OwnAsk<'a>> {
        let mut stages = [
            AskStage::new(d.vertex.as_ref()?)?,
            match &d.fragment {
                Some(f) => AskStage::new(f)?,
                None => AskStage::default(), // 402: depth and stencil alone
            },
        ];
        stages[0].tess = d.tess.map(|mut t| {
            for a in d.vertex_descriptor.iter().flat_map(|v| &v.attributes) {
                let l = d.vertex_descriptor.as_ref().and_then(|v| v.layouts.iter().find(|l| l.buffer_index == a.buffer_index));
                if let (Some(to), Some(l)) = (t.attr.get_mut(a.index as usize), l) {
                    *to = rg_air_tess_attr { there: 1, format: a.format, buffer: a.buffer_index, offset: a.offset, stride: l.stride, step: l.step_function, rate: l.step_rate };
                }
            }
            t
        });
        // 402: every color format gallium has is drawn to as it is (43, BGR5A1, among them); one it does not have (XR10, two-plane: backboardd makes 45 such pipelines) has no texture either
        let locs: Vec<u32> = d
            .vertex_descriptor
            .iter()
            .flat_map(|v| &v.attributes)
            .filter_map(|a| Some(a.index | u32::try_from(unsafe { rg_vertex_format_class(dev, a.format) }).ok()? << RG_AIR_LOC_CLASS))
            .collect();
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            // 389: the bitcode itself, not the hash its library states for it (whatever made the library wrote that)
            "own3".hash(&mut h);
            for s in &stages {
                (s.bc, &s.entry, &s.consts, &s.linked).hash(&mut h);
            }
            (&locs, d.no_raster).hash(&mut h);
            if let Some(t) = &stages[0].tess {
                t.hash(&mut h);
            }
            if loose {
                "loose".hash(&mut h);
            }
            h.finish()
        };
        Some(OwnAsk { key, stages, locs, no_raster: d.no_raster, loose })
    }

    fn nlocs(&self) -> u32 {
        self.locs.len() as u32 | RG_AIR_OWN_ATTRS | if self.no_raster { RG_AIR_NO_RASTER } else { 0 } | if self.loose { RG_AIR_LOOSE } else { 0 }
    }

    /// Built or read from the cache on this thread; Err: why the AIR frontend refuses it.
    fn prepare(&self, dev: *mut rg_device) -> Result<()> {
        let mut why = [0 as std::ffi::c_char; 400];
        let ready = self.stages[0].with(|v| {
            self.stages[1].with(|f| unsafe { rg_air_prepare(dev, self.key, v, f, self.locs.as_ptr(), self.nlocs(), why.as_mut_ptr(), why.len()) })
        });
        if ready == 1 {
            return Ok(());
        }
        Err(unsafe { std::ffi::CStr::from_ptr(why.as_ptr()) }.to_string_lossy().into_owned().into())
    }

    /// The shaders prepare() made ready, wrapped for gallium (under the driver lock).
    fn take(&self, dev: *mut rg_device) -> Option<AirNative> {
        let (mut vs, mut fs) = (std::ptr::null_mut(), std::ptr::null_mut());
        let mut n = rg_air_native::default();
        let r = unsafe { rg_air_render(dev, self.key, &mut vs, &mut fs, &mut n) };
        (r == 1).then(|| AirNative { shaders: Rc::new(Shaders { dev, vs, fs }), n, dev })
    }
}

struct RenderInner {
    dev: Rc<DeviceInner>,
    own: OwnState,
    /// draw culling's facts of this pipeline
    cull: CullInfo,
    /// a Core Animation quad vertex function (fixed_vert_lph_spc, Vfx*): looked up by name once
    quad: std::cell::Cell<Option<bool>>,
    /// 416: it draws patches
    tess: bool,
    /// 418: what it was made of, and its shaders for constant buffers at offsets that are no multiple of 16, made at the first such draw
    desc: Option<RenderPipelineDescriptor>,
    loose: RefCell<Option<Rc<AirNative>>>,
    native: Rc<AirNative>,
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        unsafe {
            rg_velems_destroy(self.dev.raw, self.own.velems);
            rg_render_state_destroy(self.dev.raw, self.own.state);
        }
    }
}

/// MTLRenderPipelineState
#[derive(Clone)]
pub struct RenderPipelineState(Rc<RenderInner>);

impl RenderPipelineState {
    /// 406: what its vertex (0) or fragment (1) function reads through argument buffers
    pub fn members(&self, stage: usize) -> &[rg_air_member] {
        let n = &self.0.native.n;
        &n.members[stage][..if crate::flags::ARGBUF { n.nmembers[stage] as usize } else { 0 }]
    }

    /// 418: its shaders for constant buffers bound at offsets that are no multiple of 16
    fn loose(&self, dev: &Device) -> Result<Rc<Shaders>> {
        if let Some(n) = &*self.0.loose.borrow() {
            return Ok(n.shaders.clone());
        }
        let d = self.0.desc.as_ref().ok_or("a pipeline without its description")?;
        crate::nmb::note(&format!(
            "a constant buffer at an offset that is no multiple of 16: {} / {}: other shaders made for it",
            d.vertex.as_ref().map_or("-", |f| f.function.name()),
            d.fragment.as_ref().map_or("-", |f| f.function.name())
        ));
        let n = dev.own_native(OwnAsk::with(d, dev.0.raw, true).ok_or("a function whose name holds a NUL")?)?;
        *self.0.loose.borrow_mut() = Some(n.clone());
        Ok(n.shaders.clone())
    }

    /// The address that names this pipeline in the debug log.
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as u64
    }
}

impl Device {
    /// `newRenderPipelineStateWithDescriptor:`
    pub fn new_render_pipeline_state(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<RenderPipelineState> {
        let desc = desc.complete(library)?;
        // vertex attribute 0 and its layout, for draw culling's vertex box (nmb::cull_pass)
        let attr0 = desc.vertex_descriptor.as_ref().and_then(|vd| {
            let a = vd.attributes.iter().find(|a| a.index == 0)?;
            let l = vd.layouts.iter().find(|l| l.buffer_index == a.buffer_index)?;
            Some((a.format, a.offset, a.buffer_index, l.stride, l.step_function == 1))
        });
        let made = self.build(&desc, attr0).map_err(|e| -> Error {
            let name = |f: &Option<FunctionDescriptor>| f.as_ref().map_or("-".to_string(), |f| f.function.name().to_string());
            let why = format!("{} / {}: {e}", name(&desc.vertex), name(&desc.fragment));
            refusal_note(&why);
            why.into()
        });
        OWN_STATS[made.is_err() as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        made
    }

    /// The shaders of an ask, kept or made (under the driver lock).
    fn own_native(&self, ask: OwnAsk<'_>) -> Result<Rc<AirNative>> {
        let dev = self.0.raw;
        let kept = self.0.own_shaders.borrow().get(&ask.key).cloned();
        Ok(match kept {
            Some(n) => n,
            None => {
                ask.prepare(dev)?;
                if crate::flags::SPARE && !unsafe { darwin_memory_ready() } {
                    return Err(crate::NO_MEMORY.into());
                }
                let n = ask.take(dev).ok_or("gallium made no shader state")?;
                let native = Rc::new(n);
                self.0.own_shaders.borrow_mut().insert(ask.key, native.clone());
                OWN_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((dev as usize, ask.key));
                native
            }
        })
    }

    /// 384: a render pipeline from the AIR frontend's shaders and the Metal descriptor.
    fn build(&self, d: &RenderPipelineDescriptor, attr0: Option<(u32, u32, u32, u32, bool)>) -> Result<RenderPipelineState> {
        let dev = self.0.raw;
        let native = self.own_native(OwnAsk::new(d, dev).ok_or("a function whose name holds a NUL")?)?;
        let n = &native.n;
        // vertex elements: the attributes the shader reads, by rising Metal index (rg_air_native.attrs)
        let (mut attrs, mut binds): (Vec<rg_vertex_attr>, Vec<rg_vertex_binding>) = (Vec::new(), Vec::new());
        let mut buffers: Vec<(u32, u32)> = Vec::new();
        for (i, index) in bits(n.attrs).enumerate() {
            let vd = d.vertex_descriptor.as_ref().ok_or("it reads vertex attributes and has no vertex descriptor")?;
            let a = vd.attributes.iter().find(|a| a.index == index).ok_or("a vertex attribute the descriptor does not have")?;
            let l = vd.layouts.iter().find(|l| l.buffer_index == a.buffer_index).ok_or("a vertex attribute whose buffer has no layout")?;
            // 402: integers read as floats are converted in the shader (its fetch counts as integers here); the other way round
            // Metal makes no pipeline
            let class = unsafe { rg_vertex_format_class(dev, a.format) };
            if class < 0 || (class == 0) != (n.attrs_float & (1 << index) != 0) {
                return Err(format!("vertex format {} read as {}", a.format, if n.attrs_float & (1 << index) != 0 { "floats" } else { "integers" }).into());
            }
            // 402: a step function "constant", or per instance with a rate of 0: every vertex reads the buffer's first element
            let step = l.step_function;
            let constant = step == 0 || (step == 2 && l.step_rate == 0);
            let stride = if constant { 0 } else { l.stride };
            if a.offset > 4095 || stride > 65535 || step > 2 {
                return Err(format!("vertex layout: stride {}, offset {}, step function {step} rate {}", l.stride, a.offset, l.step_rate).into());
            }
            let binding = match buffers.iter().find(|b| b.1 == a.buffer_index) {
                Some(b) => b.0,
                None => {
                    let b = buffers.len() as u32;
                    buffers.push((b, a.buffer_index));
                    binds.push(rg_vertex_binding { binding: b, stride, per_instance: (step == 2 && !constant) as u32, divisor: l.step_rate });
                    b
                }
            };
            attrs.push(rg_vertex_attr { location: i as u32, binding, offset: a.offset, mtl_format: a.format });
        }
        let factor = |f| tables::blend_factor(f).ok_or_else(|| format!("blend factor {f}"));
        let operation = |o| tables::blend_operation(o).ok_or_else(|| format!("blend operation {o}"));
        let mut rd = rg_render_desc::default();
        let mut cull = CullInfo { attr0, single_sample: d.sample_count <= 1, ..Default::default() };
        let mut all_opaque = true;
        for (i, _) in d.color_formats.iter().enumerate().filter(|(_, f)| f.is_some()) {
            rd.ncolor = i as u32 + 1;
            // an attachment the fragment function does not write keeps what it holds
            let mask = if n.colors & (1 << i) != 0 { tables::write_mask(d.write_mask[i].unwrap_or(0xf)) } else { 0 };
            rd.rt[i].write_mask = mask;
            let blend = d.blend[i];
            if let Some(b) = &blend {
                rd.rt[i] = rg_blend_rt {
                    enable: 1,
                    src_color: factor(b.source_rgb)?,
                    dst_color: factor(b.destination_rgb)?,
                    color_op: operation(b.rgb_operation)?,
                    src_alpha: factor(b.source_alpha)?,
                    dst_alpha: factor(b.destination_alpha)?,
                    alpha_op: operation(b.alpha_operation)?,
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
            cull.reads = d.color_formats.iter().enumerate().filter(|(_, f)| f.is_some()).fold(0, |m, (i, _)| m | 1 << i);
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
                return Err("gallium could not make the vertex element state".into());
            }
            v
        };
        let own = OwnState { state: unsafe { rg_render_state_create(dev, &rd) }, velems, buffers, touches: cull.writes | cull.reads };
        Ok(RenderPipelineState(Rc::new(RenderInner { dev: self.0.clone(), own, cull, quad: std::cell::Cell::new(None), tess: d.tess.is_some(), desc: crate::flags::TIGHT.then(|| d.clone()), loose: RefCell::new(None), native })))
    }

    /// 333: this pipeline's shaders, to be made without the driver lock
    pub fn render_job(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<RenderJob> {
        Ok(RenderJob { desc: desc.complete(library)?, raw: self.0.raw as usize })
    }
}

impl RenderPipelineState {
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
        index < 8 && self.0.own.touches & (1 << index) != 0
    }
}

impl RenderPipelineState {
    /// 401 (the glass log): which shaders this pipeline draws with
    pub(crate) fn path(&self) -> String {
        let n = &self.0.native;
        format!("own native vs {:x} fs {:x} cb {:x} smp {:x}", n.shaders.vs as usize, n.shaders.fs as usize, n.n.cb[1], n.n.smp[1])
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
    /// 416: a vertex a patch (rg_prims)
    Patch = 7,
}

enum RBound {
    Buffer(Buffer, u64),
    Bytes(Vec<u8>),
}

pub struct RenderCommandEncoder<'a> {
    cb: &'a mut CommandBuffer,
    pso: Option<RenderPipelineState>,
    buffers: Slots<(Stage, u32), RBound>,
    textures: Slots<(Stage, u32), Texture>,
    samplers: Slots<(Stage, u32), SamplerState>,
    /// MTLCullMode, MTLWinding, MTLTriangleFillMode, MTLDepthClipMode
    raster: [u32; 4],
    /// setDepthBias:slopeScale:clamp:
    depth_bias: [f32; 3],
    /// rg_gl.invert as set (set_gl)
    gl_invert: u32,
    dss: Option<DepthStencilState>,
    /// the argument buffer of the indirect draw being recorded
    pending_indirect: Option<Buffer>,
    /// 416: the patch draw under way; setTessellationFactorBuffer:offset:instanceStride: and setTessellationFactorScale:
    pending_patch: Option<PatchDraw>,
    tess_factors: Option<(Buffer, u64, u64)>,
    tess_scale: f32,
    /// what this encoder last gave gallium, so a draw sends only what changed (each set makes freedreno rebuild and
    /// re-emit that state: relish-mtlnative 2026-12-11, 50 draws a command buffer, 190 us a draw before this)
    applied: RefCell<SlotMap<Applied>>,
    last_render: Option<(usize, usize, usize, usize)>,
    last_vbs: Option<Vec<(usize, u64, Vec<u8>)>>,
    last_push: Option<Vec<u8>>,
    /// the objects `applied` names by address, kept alive so a new object can't reuse an address this encoder compares against
    held: RefCell<(Vec<Buffer>, Vec<Texture>, Vec<SamplerState>)>,
    /// a draw was made in this pass (a later framebuffer fetch needs its writes made visible: rg_fb_fetch_barrier)
    drew: bool,
    /// the stage mask the next binding goes to (RG_STAGE_VS / RG_STAGE_FS: only the one that reads it, or freedreno rebuilds and
    /// sends the other's state for nothing), part of the `applied` keys
    bind_stage: std::cell::Cell<u32>,
    /// 354: a draw's scratch (vertex buffers), kept between draws: the per-draw Vecs were
    /// allocations and frees, and the replay thread's time is mostly in system code (malloc among it, prof353)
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
/// What a pass has bound, by slot. 420: a list searched from its start: a pass binds a handful, each looked up several times a draw, and
/// the tree (`applied`: a hash table) it was before allocated for them in every pass.
struct Slots<K, V> {
    list: Vec<(K, V)>,
    map: HashMap<K, V, std::hash::BuildHasherDefault<SlotHasher>>,
}

impl<K: Copy + Eq + std::hash::Hash, V> Slots<K, V> {
    fn new() -> Self {
        Slots { list: if crate::flags::SLOTS { Vec::with_capacity(16) } else { Vec::new() }, map: HashMap::default() }
    }
    fn get(&self, k: &K) -> Option<&V> {
        if crate::flags::SLOTS { self.list.iter().find(|e| e.0 == *k).map(|e| &e.1) } else { self.map.get(k) }
    }
    fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        if crate::flags::SLOTS { self.list.iter_mut().find(|e| e.0 == *k).map(|e| &mut e.1) } else { self.map.get_mut(k) }
    }
    fn insert(&mut self, k: K, v: V) {
        if !crate::flags::SLOTS {
            self.map.insert(k, v);
        } else if let Some(have) = self.get_mut(&k) {
            *have = v;
        } else {
            self.list.push((k, v));
        }
    }
    fn remove(&mut self, k: &K) {
        if !crate::flags::SLOTS {
            self.map.remove(k);
        } else if let Some(i) = self.list.iter().position(|e| e.0 == *k) {
            self.list.swap_remove(i);
        }
    }
    fn clear(&mut self) {
        self.list.clear();
        self.map.clear();
    }
    fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.list.iter().map(|e| (&e.0, &e.1)).chain(self.map.iter())
    }
}

type SlotMap<V> = Slots<(u32, u32), V>;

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
            buffers: Slots::new(),
            textures: Slots::new(),
            samplers: Slots::new(),
            raster: [0; 4],
            depth_bias: [0.0; 3],
            gl_invert: 0,
            dss: None,
            pending_indirect: None,
            pending_patch: None,
            tess_factors: None,
            tess_scale: 1.0,
            applied: RefCell::new(SlotMap::new()),
            last_render: None,
            last_vbs: None,
            last_push: None,
            // 410: room for a usual pass at once
            held: RefCell::new(if crate::flags::CHEAP { (Vec::with_capacity(32), Vec::with_capacity(16), Vec::with_capacity(4)) } else { Default::default() }),
            drew: false,
            bind_stage: std::cell::Cell::new(RG_STAGE_VS | RG_STAGE_FS),
            scratch_vbs: Vec::new(),
        })
    }
}

impl RenderCommandEncoder<'_> {
    pub fn set_render_pipeline_state(&mut self, pso: &RenderPipelineState) {
        self.pso = Some(pso.clone());
    }

    fn set_buffer(&mut self, stage: Stage, buffer: &Buffer, offset: u64, index: u32) {
        self.buffers.insert((stage, index), RBound::Buffer(buffer.clone(), offset));
    }

    fn set_bytes(&mut self, stage: Stage, bytes: &[u8], index: u32) {
        if let Some(RBound::Bytes(old)) = self.buffers.get_mut(&(stage, index)) {
            if old.len() == bytes.len() {
                old.copy_from_slice(bytes);
                return;
            }
        }
        self.buffers.insert((stage, index), RBound::Bytes(bytes.to_vec()));
    }

    fn set_texture(&mut self, stage: Stage, texture: &Texture, index: u32) {
        self.textures.insert((stage, index), texture.clone());
    }

    fn set_sampler_state(&mut self, stage: Stage, sampler: &SamplerState, index: u32) {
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
        let call = DrawCall::Indirect { offset, index_offset: 0 };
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
        let r = if index_buffer_offset % size as u64 != 0 {
            Err("the index buffer offset is not a multiple of the index size".into())
        } else {
            let call = DrawCall::Indirect { offset, index_offset: index_buffer_offset };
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

    pub fn set_tessellation_factor_buffer(&mut self, factors: Option<(Buffer, u64, u64)>) {
        self.tess_factors = factors;
    }

    pub fn set_tessellation_factor_scale(&mut self, scale: f32) {
        self.tess_scale = scale;
    }

    /// `drawPatches:...` and `drawIndexedPatches:...` (416)
    pub fn draw_patches(&mut self, p: &PatchDraw) {
        self.pending_patch = Some(p.clone());
        let r = match &p.indirect {
            Some((args, offset)) => self.draw_indirect(PrimitiveType::Patch, DrawCall::Indirect { offset: *offset, index_offset: 0 }, args, None),
            None => self.draw(
                PrimitiveType::Patch,
                DrawCall::Primitives { vertex_start: p.start, vertex_count: p.count, instance_count: p.instances, base_instance: p.base_instance },
                None,
            ),
        };
        self.pending_patch = None;
        self.report(r);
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
        let n = &pso.0.native;
        let tess = pso.0.tess;
        if tess != self.pending_patch.is_some() {
            return Err(if tess { "a pipeline of patches in a draw of vertices" } else { "a draw of patches without a pipeline of patches" }.into());
        }
        enum Go {
            Draw(u32, u32, u32, u32),
            Indexed(u32, u32, i32, u32, u32),
            /// the arguments' offset, the first index
            Indirect(u64, u32),
        }
        let go = match (call, indexed) {
            (DrawCall::Primitives { vertex_start, vertex_count, instance_count, base_instance }, _) => Go::Draw(vertex_start, vertex_count, instance_count, base_instance),
            (DrawCall::Indexed { index_count, index_offset, instance_count, base_vertex, base_instance }, Some((ib, size))) => {
                // 402: indices past the buffer's end are left out
                let there = ib.0.length.saturating_sub(index_offset) / size as u64;
                if (index_count as u64) > there {
                    static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        crate::nmb::note(&format!("a draw of {index_count} indices with {there} in the buffer: only those drawn"));
                    }
                }
                let count = (index_count as u64).min(there) as u32;
                Go::Indexed((index_offset / size as u64) as u32, count, base_vertex, instance_count, base_instance)
            }
            (DrawCall::Indexed { .. }, None) => return Err("an indexed draw without an index buffer".into()),
            (DrawCall::Indirect { offset, index_offset }, ib) => Go::Indirect(offset, ib.map_or(0, |(_, size)| (index_offset / size as u64) as u32)),
        };
        let dev = self.cb.dev.0.raw;
        let on = draw_timing();
        let mut t = on.then(std::time::Instant::now);
        draw_phase(on, 0, &mut t);
        let OwnState { velems, state, buffers: vertex_buffers, .. } = &pso.0.own;
        let (velems, state) = (*velems, *state);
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
        let mut shaders = n.shaders.clone();
        let mut loose = false; // 418
        draw_phase(on, 3, &mut t);
        // 402: 512 when a stage compares buffer addresses (RG_AIR_FACT_ADDRESSES)
        let mut push = [0u8; 512 + TESS_BLOCK];
        let addresses = n.n.facts & RG_AIR_FACT_ADDRESSES != 0;
        if addresses {
            for ((stage, index), b) in self.buffers.iter() {
                let word = match b {
                    RBound::Buffer(buf, off) => crate::address_word(buf, *off),
                    RBound::Bytes(_) => crate::address_word_bytes(*index),
                };
                let at = 256 + (*stage == Stage::Fragment) as usize * 128 + 4 * *index as usize;
                push[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        if let Some(p) = &self.pending_patch {
            // 416: relish_gallium.c's air_patch_params, and the buffers only the tessellation stages read
            let (factors, factors_at, instance_stride) = self.tess_factors.as_ref().ok_or("a draw of patches without a tessellation factor buffer")?;
            let mut held = self.held.borrow_mut();
            held.0.push(factors.clone());
            let mut place = |b: &Option<(Buffer, u64)>| match b {
                Some((b, at)) => {
                    held.0.push(b.clone());
                    (b.0.raw, *at & !63, (*at & 63) as u32)
                }
                None => (std::ptr::null_mut(), 0, 0),
            };
            let (patches, points) = (place(&p.patch_indices), place(&p.point_indices));
            let words = [(*factors_at & 63) as u32, points.2, patches.2, *instance_stride as u32, self.tess_scale.to_bits(), p.control_points, p.patch_indices.is_some() as u32, 0];
            for (i, w) in words.iter().enumerate() {
                push[512 + 4 * i..516 + 4 * i].copy_from_slice(&w.to_le_bytes());
            }
            let d = rg_tess_draw { factors: factors.0.raw, patches: patches.0, points: points.0, factors_at: *factors_at & !63, patches_at: patches.1, points_at: points.1 };
            unsafe { rg_set_tess(dev, &d) };
        }
        let push = &mut push[..if tess { 512 + TESS_BLOCK } else if addresses { 512 } else { 256 }];
        for (si, stage, mask) in [(0usize, Stage::Vertex, if tess { RG_STAGE_DS } else { RG_STAGE_VS }), (1usize, Stage::Fragment, RG_STAGE_FS)] {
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
                for slot in bits(set) {
                    let idx = if uniform { nn.cb_from[si][slot as usize & 15] as u32 } else { slot };
                    let gi = if uniform { 1 + slot } else { slot };
                    match self.buffers.get(&(stage, n.at(si, 0, idx))) {
                        Some(RBound::Buffer(buf, off)) => {
                            let aligned = off & !63u64;
                            let res = (off - aligned) as u32;
                            loose |= uniform && res & 15 != 0;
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
                        // nothing bound at a slot the shader reads: zeros (a slot left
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
                if let Some(tx) = self.textures.get(&(stage, n.at(si, 1, from))) {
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
                if let Some(sm) = self.samplers.get(&(stage, n.at(si, 2, sidx))) {
                    let raw = sm.air_cso(nn.smp_compare[si] & (1 << sidx) != 0)?.raw;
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
                if let Some(tx) = self.textures.get(&(stage, n.at(si, 1, ii))) {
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
        let all = RG_STAGE_VS | RG_STAGE_FS | if tess { RG_STAGE_DS | RG_STAGE_HS } else { 0 };
        if self.bind_stage.get() != all {
            unsafe { rg_bind_stages(dev, all) };
            self.bind_stage.set(all);
        }
        if self.last_push.as_deref() != Some(&*push) {
            unsafe { rg_set_cbuf_bytes(dev, 0, push.as_ptr().cast(), push.len() as u32) };
            // the last block's buffer reused (a Vec per draw otherwise)
            match &mut self.last_push {
                Some(v) => {
                    v.clear();
                    v.extend_from_slice(push);
                }
                None => self.last_push = Some(push.to_vec()),
            }
        }
        draw_phase(on, 5, &mut t);
        if crate::flags::TIGHT && loose {
            shaders = pso.loose(&self.cb.dev)?;
        }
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
            match go {
                Go::Draw(first, count, instances, base) => rg_draw(dev, ty as u32, first, count, instances, base),
                Go::Indexed(first, count, base_vertex, instances, base) => {
                    let (ib, size) = indexed.unwrap();
                    rg_draw_indexed(dev, ty as u32, ib.0.raw, size, first, count, base_vertex, instances, base)
                }
                Go::Indirect(offset, first) => {
                    let args = self.pending_indirect.as_ref().ok_or("an indirect draw without its argument buffer")?;
                    let (ib, size) = indexed.map_or((std::ptr::null_mut(), 0), |(b, s)| (b.0.raw, s));
                    rg_draw_indirect(dev, ty as u32, args.0.raw, offset, 1, 0, ib, size, first)
                }
            }
        }
        draw_phase(on, 7, &mut t);
        Ok(())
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
    /// stages no longer holds.
    fn note_applied(applied: &mut SlotMap<Applied>, kind: u32, index: u32, what: Applied) {
        let (slot, mask) = (index & 0x00ff_ffff, index >> 24);
        for other in [RG_STAGE_VS, RG_STAGE_FS, RG_STAGE_VS | RG_STAGE_FS] {
            if other != mask && other & mask != 0 {
                applied.remove(&(kind, slot | other << 24));
            }
        }
        applied.insert((kind, index), what);
    }

}
