//! Render pipelines and render command encoders (M5, first cut): metal2vulkan's vertex and fragment SPIR-V become
//! gallium vertex and fragment shaders; a render pass draws into one color attachment, cleared or loaded; draws
//! fetch their vertices in the shaders (`[[vertex_id]]` and buffers). Blending, depth/stencil, vertex descriptors,
//! indexed and indirect draws come next. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;
use std::rc::Rc;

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
}

struct StageCode {
    spirv: Vec<u32>,
    entry: CString,
}

struct RenderInner {
    dev: Rc<DeviceInner>,
    pipeline: M2vRenderPipeline,
    vertex: StageCode,
    fragment: Option<StageCode>,
    push_size: u32,
    state: *mut rg_render_state,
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
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        self.plans.borrow_mut().clear();
        self.variant_of.borrow_mut().clear();
        self.variants.borrow_mut().clear();
        for (_, v) in self.velems.borrow_mut().drain() {
            unsafe { rg_velems_destroy(self.dev.raw, v) };
        }
        unsafe { rg_render_state_destroy(self.dev.raw, self.state) }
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
                let mut c = ColorAttachmentDescriptor::new(mtl::PixelFormat::try_from(*f)?);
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
        self.build_render(d, VariantKey::new())
    }

    /// A render pipeline from metal2vulkan's description, as created (an empty variant) or under the variant a binding
    /// shape asked for.
    fn build_render(&self, d: M2vRenderPipelineDescriptor, variant: VariantKey) -> Result<RenderPipelineState> {
        let pipeline = crate::m2v_cache::render(&self.0.m2v, &d, &variant)?;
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
        if !pipeline.vertex_input.pulled.is_empty() {
            return Err("the vertex descriptor has attributes the shader would fetch itself (not handled yet)".into());
        }
        let state = unsafe { rg_render_state_create(self.0.raw, &rd) };
        Ok(RenderPipelineState(Rc::new(RenderInner {
            dev: self.0.clone(),
            pipeline,
            vertex,
            fragment,
            push_size,
            state,
            plans: RefCell::new(HashMap::new()),
            velems: RefCell::new(HashMap::new()),
            desc: d,
            variant,
            variants: RefCell::new(Vec::new()),
            variant_of: RefCell::new(HashMap::new()),
        })))
    }
}

impl RenderPipelineState {
    /// Whether a draw through this pipeline writes color attachment `index` (a write mask) or reads it (framebuffer
    /// fetch, as an input or storage attachment): a `DontCare` load of an attachment no draw touches is left as it is.
    pub fn touches_color(&self, index: usize) -> bool {
        let g = &self.0.pipeline.graphics;
        g.color_attachments.get(index).and_then(|c| c.as_ref()).is_some_and(|c| c.write_mask.as_raw() != 0)
            || g.input_attachments.iter().any(|a| a.color_index as usize == index)
            || g.storage_attachments.iter().any(|a| a.color_index as usize == index)
    }
}

impl RenderPipelineState {
    /// The vertex element state for these per-binding strides (binding order); null without vertex input.
    fn velems_for(&self, strides: Vec<u32>) -> Result<*mut rg_velems> {
        let vi = &self.0.pipeline.vertex_input;
        if vi.attributes.is_empty() {
            return Ok(std::ptr::null_mut());
        }
        if let Some(v) = self.0.velems.borrow().get(&strides) {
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
            .zip(&strides)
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
        self.0.velems.borrow_mut().insert(strides, v);
        Ok(v)
    }

    /// The variant of this pipeline a binding shape needs (`BindingPlan::variant`; a swizzled storage texture, a
    /// pixel-coordinate sampler, a vertex buffer the shader must pull, ...), compiled on first need; None when the
    /// pipeline as created serves it. Refused before, and the command buffer with it (com.apple.dock.extra, 2026-12-12).
    fn variant_for(&self, shape: &BindShape) -> Result<Option<RenderPipelineState>> {
        if let Some(v) = self.0.variant_of.borrow().get(shape) {
            return Ok(v.clone());
        }
        let plan = self.0.pipeline.plan(&self.0.dev.m2v, shape)?;
        let out = if plan.variant.is_empty() || plan.variant == self.0.variant {
            None
        } else {
            let found = self.0.variants.borrow().iter().find(|(k, _)| *k == plan.variant).map(|(_, p)| p.clone());
            Some(match found {
                Some(p) => p,
                None => {
                    let t = crate::nmb::slow_clock();
                    let p = Device(self.0.dev.clone()).build_render(self.0.desc.clone(), plan.variant.clone())?;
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
        let plan = self.0.pipeline.plan(&self.0.dev.m2v, shape)?;
        crate::nmb::compile_note(3, t);
        let ms = crate::nmb::ms_since(t);
        if ms > 20.0 {
            crate::nmb::slow_note(&format!("binding plan (metal2vulkan) {ms:.0} ms"));
        }
        if !plan.variant.is_empty() && plan.variant != self.0.variant {
            return Err("this binding shape needs another render pipeline variant than the one it was given".into());
        }
        let (dev, sets) = (&self.0.dev, &self.0.pipeline.layout.sets);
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
        let entry = Rc::new(RenderPlan { plan, bindings, sources, shaders: RefCell::new(HashMap::new()) });
        self.0.plans.borrow_mut().insert(shape.clone(), entry.clone());
        Ok(entry)
    }

    fn shaders_for(&self, plan: &RenderPlan) -> Result<Rc<Shaders>> {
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
        let key = shaders_key(&self.0.vertex, self.0.fragment.as_ref(), &values, &plan.bindings);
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
            if let Some(f) = self.0.fragment.as_ref().filter(|f| f.spirv.len() > 100_000) {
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
                    let _ = std::fs::write(format!("{base}-vs.spv"), bytes(&self.0.vertex.spirv));
                }
            }
        }
        let t = crate::nmb::slow_clock();
        // with a fragment shader the two are compiled together and linked (rg_shaders_create_linked): compiled alone,
        // a fragment input the vertex shader leaves undefined read stale varying slots, a different picture each draw
        let (vs, fs) = match &self.0.fragment {
            Some(f) => {
                let (mut vs, mut fs) = (std::ptr::null_mut(), std::ptr::null_mut());
                let v = &self.0.vertex;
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
            None => (make(0, &self.0.vertex), std::ptr::null_mut()),
        };
        crate::nmb::compile_note(0, t);
        let ms = crate::nmb::ms_since(t);
        if ms > 20.0 {
            crate::nmb::slow_note(&format!(
                "shader compile (spirv_to_nir + ir3) {ms:.0} ms: {} + {} words of SPIR-V ({} / {})",
                self.0.vertex.spirv.len(),
                self.0.fragment.as_ref().map_or(0, |f| f.spirv.len()),
                self.0.vertex.entry.to_string_lossy(),
                self.0.fragment.as_ref().map_or("-".into(), |f| f.entry.to_string_lossy())
            ));
        }
        let shaders = Rc::new(Shaders { dev: dev.raw, vs, fs });
        if vs.is_null() || (self.0.fragment.is_some() && fs.is_null()) {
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
}

impl ColorAttachment {
    pub fn new(texture: &Texture, load_action: LoadAction, clear_color: [f64; 4]) -> ColorAttachment {
        ColorAttachment { texture: texture.clone(), level: 0, slice: 0, load_action, clear_color, resolve: None }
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
    dss: Option<DepthStencilState>,
    /// the argument buffer of the indirect draw being recorded
    pending_indirect: Option<Buffer>,
    /// what this encoder last gave gallium, so a draw sends only what changed (each set makes freedreno rebuild and
    /// re-emit that state: relish-mtlnative 2026-12-11, 50 draws a command buffer, 190 us a draw before this)
    applied: RefCell<HashMap<(u32, u32), Applied>>,
    last_render: Option<(usize, usize, usize, usize)>,
    last_vbs: Option<Vec<(usize, u64, Vec<u8>)>>,
    last_push: Option<Vec<u8>>,
    /// the objects `applied` names by address, kept alive so a new object can't reuse an address this encoder compares against
    held: RefCell<(Vec<Buffer>, Vec<Texture>, Vec<SamplerState>)>,
    /// a draw was made in this pass (a later framebuffer fetch needs its writes made visible: rg_fb_fetch_barrier)
    drew: bool,
}

/// a draw's own steps, summed in microseconds while RELISH_NMB_TIMING is set (nmb prints and clears them)
pub(crate) const DRAW_PHASE_NAMES: [&str; 8] =
    ["binder", "vertex layout", "vertex buffers", "shaders", "bindings", "push constants", "bind render", "gallium draw"];
pub(crate) static DRAW_PHASES: std::sync::Mutex<[f64; 8]> = std::sync::Mutex::new([0.0; 8]);

fn draw_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // the frametimes switch too: nmb's slow-commit line shows these steps
    *ON.get_or_init(|| std::env::var_os("RELISH_NMB_TIMING").is_some()) || crate::nmb::runtime_flag("frametimes")
}

/// `since` is None while timing is off: a clock read is a kernel call on the phone (no EL0 timer access), ~0.4 us
fn draw_phase(on: bool, i: usize, since: &mut Option<std::time::Instant>) {
    if let (true, Some(then)) = (on, *since) {
        let now = std::time::Instant::now();
        DRAW_PHASES.lock().unwrap_or_else(|e| e.into_inner())[i] += now.duration_since(then).as_secs_f64() * 1e6;
        *since = Some(now);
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
        for t in colors().map(|c| &c.texture).chain(pass.depth.iter().map(|d| &d.texture)) {
            if t.descriptor().usage & crate::USAGE_RENDER_TARGET == 0 {
                return Err("an attachment's texture was not made with renderTarget usage".into());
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
            dss: None,
            pending_indirect: None,
            applied: RefCell::new(HashMap::new()),
            last_render: None,
            last_vbs: None,
            last_push: None,
            held: RefCell::new(Default::default()),
            drew: false,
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
        let on = draw_timing();
        let mut t = on.then(std::time::Instant::now);
        let dev = self.cb.dev.0.raw;
        // the binder reads the encoder's own tables (a clone of each table's maps on every draw, and dropping them, was
        // a sixth of a draw: relish-mtlnative profile 2026-12-11)
        if self.shape.is_none() {
            self.shape = Some(self.bind.shape());
        }
        let pso = match pso.variant_for(self.shape.as_ref().unwrap())? {
            Some(v) => v,
            None => pso,
        };
        let plan = pso.plan_for(self.shape.as_ref().unwrap())?;
        let cmds = plan.plan.instantiate_draw(&self.bind, &call)?;
        draw_phase(on, 0, &mut t);
        if cmds.index_overrun.is_some() {
            return Err("the draw reads indices past its index buffer (not handled yet)".into());
        }
        if !cmds.push_holes.is_empty() || !cmds.root_tables.is_empty() || !cmds.descriptor_bytes.is_empty() {
            return Err("the draw needs device addresses, root tables or argument tables (not handled yet)".into());
        }
        // fixed-function vertex fetch: the bindings' strides (static, or this draw's per-bind ones), the buffers
        let vi = &pso.0.pipeline.vertex_input;
        let strides: Vec<u32> = vi
            .bindings
            .iter()
            .map(|b| match b.stride {
                VertexStride::Static(s) => s,
                VertexStride::PerBind => cmds.vertex_strides.iter().find(|(n, _)| *n == b.binding).map(|(_, s)| *s).unwrap_or(0),
            })
            .collect();
        let velems = pso.velems_for(strides)?;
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
        let shaders = pso.shaders_for(&plan)?;
        draw_phase(on, 3, &mut t);

        // bindings (both stages' gallium slots: a binding's index is the same in either shader)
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
        draw_phase(on, 4, &mut t);
        if pso.0.push_size > 0 {
            let mut push = vec![0u8; pso.0.push_size as usize];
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
        let render = (shaders.vs as usize, shaders.fs as usize, pso.0.state as usize, velems as usize);
        if self.last_render != Some(render) {
            unsafe { rg_bind_render(dev, shaders.vs, shaders.fs, pso.0.state, velems) };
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

    /// Sends `what` for slot (kind, index) unless gallium has it already; `send` makes the call.
    fn once(&self, kind: u32, index: u32, what: Applied, send: impl FnOnce()) -> bool {
        let mut applied = self.applied.borrow_mut();
        if applied.get(&(kind, index)) == Some(&what) {
            return false;
        }
        send();
        applied.insert((kind, index), what);
        true
    }

    fn apply(&self, dev: *mut rg_device, stage: Stage, b: &rg_binding, source: &Source, (offset, range): (u64, u64)) -> Result<()> {
        let unbound = |what: &str, slot: u32| -> Error { format!("the {stage:?} function reads {what} {slot}, which is unbound").into() };
        let texture = |slot: u32| self.textures.get(&(stage, slot)).ok_or_else(|| unbound("texture", slot));
        let sampler = |slot: u32| self.samplers.get(&(stage, slot)).ok_or_else(|| unbound("sampler", slot));
        match source {
            Source::Buffer { slot, inline } => match (self.buffers.get(&(stage, *slot)), *inline) {
                // inline bytes: compared in place first, so a draw that changes nothing allocates nothing
                (Some(RBound::Bytes(bytes)), true) if !b.uniform => {
                    let same = matches!(self.applied.borrow().get(&(b.kind, b.index)), Some(Applied::SsboBytes(v)) if v[..] == bytes[..]);
                    if !same {
                        unsafe { rg_set_ssbo_bytes(dev, b.index, bytes.as_ptr().cast(), bytes.len() as u32) };
                        self.applied.borrow_mut().insert((b.kind, b.index), Applied::SsboBytes(bytes.clone()));
                    }
                }
                (Some(RBound::Bytes(bytes)), true) => {
                    let len = range.max(bytes.len() as u64) as usize;
                    let key = (b.kind, b.index + 1000);
                    let same = matches!(self.applied.borrow().get(&key), Some(Applied::CbufBytes(v, l)) if *l == len && v[..] == bytes[..]);
                    if !same {
                        let mut padded = bytes.clone();
                        padded.resize(len, 0);
                        unsafe { rg_set_cbuf_bytes(dev, b.index, padded.as_ptr().cast(), padded.len() as u32) };
                        self.applied.borrow_mut().insert(key, Applied::CbufBytes(bytes.clone(), len));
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
