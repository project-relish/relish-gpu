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
use metal2vulkan::cache::SpecializationKey;
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipeline as M2vRenderPipeline,
    RenderPipelineDescriptor as M2vRenderPipelineDescriptor, Stage, StageSource, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor as M2vVertexDescriptor, VertexStride,
};
use metal2vulkan::vk;
use metal2vulkan::Budget;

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

struct Shaders {
    dev: Rc<DeviceInner>,
    vs: *mut rg_shader,
    fs: *mut rg_shader,
}

impl Drop for Shaders {
    fn drop(&mut self) {
        unsafe {
            rg_shader_destroy(self.dev.raw, self.vs);
            rg_shader_destroy(self.dev.raw, self.fs);
        }
    }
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
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        self.plans.borrow_mut().clear();
        for (_, v) in self.velems.borrow_mut().drain() {
            unsafe { rg_velems_destroy(self.dev.raw, v) };
        }
        unsafe { rg_render_state_destroy(self.dev.raw, self.state) }
    }
}

/// MTLRenderPipelineState
#[derive(Clone)]
pub struct RenderPipelineState(Rc<RenderInner>);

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
        let pipeline = self.0.m2v.compile_render_pipeline(&d, &Budget::standard())?;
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
        })))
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

    fn plan_for(&self, shape: &BindShape) -> Result<Rc<RenderPlan>> {
        if let Some(p) = self.0.plans.borrow().get(shape) {
            return Ok(p.clone());
        }
        let plan = self.0.pipeline.plan(&self.0.dev.m2v, shape)?;
        if !plan.variant.is_empty() {
            return Err("this binding shape needs a render pipeline variant (not handled yet)".into());
        }
        let (bindings, sources) = plan_bindings(&plan)?;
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
        let vs = make(0, &self.0.vertex);
        let fs = match &self.0.fragment {
            Some(f) => make(1, f),
            None => std::ptr::null_mut(),
        };
        let shaders = Rc::new(Shaders { dev: dev.clone(), vs, fs });
        if vs.is_null() || (self.0.fragment.is_some() && fs.is_null()) {
            return Err("gallium could not compile the render pipeline's shaders (spirv_to_nir / ir3)".into());
        }
        plan.shaders.borrow_mut().insert(spec.clone(), shaders.clone());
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
    vertex: StageTable,
    fragment: StageTable,
    buffers: BTreeMap<(Stage, u32), RBound>,
    textures: BTreeMap<(Stage, u32), Texture>,
    samplers: BTreeMap<(Stage, u32), SamplerState>,
    shape: Option<BindShape>,
    /// MTLCullMode, MTLWinding, MTLTriangleFillMode, MTLDepthClipMode
    raster: [u32; 4],
    dss: Option<DepthStencilState>,
    /// the argument buffer of the indirect draw being recorded
    pending_indirect: Option<Buffer>,
}

impl Drop for RenderCommandEncoder<'_> {
    fn drop(&mut self) {
        // endEncoding: multisample resolves
        unsafe { rg_end_render(self.cb.dev.0.raw) }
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
        unsafe {
            rg_bind_stages(raw, RG_STAGE_VS | RG_STAGE_FS);
            rg_begin_render(raw, &p);
        }
        Ok(RenderCommandEncoder {
            cb: self,
            pso: None,
            vertex: StageTable::default(),
            fragment: StageTable::default(),
            buffers: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            shape: None,
            raster: [0; 4],
            dss: None,
            pending_indirect: None,
        })
    }
}

impl RenderCommandEncoder<'_> {
    fn table(&mut self, stage: Stage) -> &mut StageTable {
        self.shape = None;
        if stage == Stage::Vertex {
            &mut self.vertex
        } else {
            &mut self.fragment
        }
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
        let pso = self.pso.clone().ok_or("draw without a render pipeline state")?;
        let dev = self.cb.dev.0.raw;
        let mut state = BindState::default();
        state.stages.insert(Stage::Vertex, self.vertex.clone());
        state.stages.insert(Stage::Fragment, self.fragment.clone());
        if self.shape.is_none() {
            self.shape = Some(state.shape());
        }
        let plan = pso.plan_for(self.shape.as_ref().unwrap())?;
        let cmds = plan.plan.instantiate_draw(&state, &call)?;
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
            unsafe { rg_set_vertex_buffers(dev, count as u32, vbs.as_ptr()) };
        }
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
        if pso.0.push_size > 0 {
            let mut push = vec![0u8; pso.0.push_size as usize];
            for p in &cmds.push_constants {
                let end = (p.offset as usize + p.bytes.len()).min(push.len());
                push[p.offset as usize..end].copy_from_slice(&p.bytes[..end - p.offset as usize]);
            }
            if std::env::var_os("RG_DEBUG").is_some() {
                let words: Vec<String> = push.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
                eprintln!("relish-metal: draw push constants ({} bytes): {}", push.len(), words.join(" "));
                for b in &plan.bindings {
                    eprintln!("relish-metal:   binding set {} binding {} -> kind {} index {}", b.set, b.binding, b.kind, b.index);
                }
                for f in &plan.plan.push.fields {
                    eprintln!("relish-metal:   push field {:?}", f);
                }
            }
            unsafe { rg_set_cbuf_bytes(dev, 0, push.as_ptr().cast(), push.len() as u32) };
        }
        unsafe {
            rg_bind_render(dev, shaders.vs, shaders.fs, pso.0.state, velems);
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
        Ok(())
    }

    fn apply(&self, dev: *mut rg_device, stage: Stage, b: &rg_binding, source: &Source, (offset, range): (u64, u64)) -> Result<()> {
        let unbound = |what: &str, slot: u32| -> Error { format!("the {stage:?} function reads {what} {slot}, which is unbound").into() };
        let texture = |slot: u32| self.textures.get(&(stage, slot)).ok_or_else(|| unbound("texture", slot));
        let sampler = |slot: u32| self.samplers.get(&(stage, slot)).ok_or_else(|| unbound("sampler", slot));
        match source {
            Source::Buffer { slot, inline } => match (self.buffers.get(&(stage, *slot)), *inline) {
                (Some(RBound::Bytes(bytes)), true) if !b.uniform => unsafe {
                    rg_set_ssbo_bytes(dev, b.index, bytes.as_ptr().cast(), bytes.len() as u32);
                },
                (Some(RBound::Bytes(bytes)), true) => {
                    let mut padded = bytes.clone();
                    padded.resize(range.max(bytes.len() as u64) as usize, 0);
                    unsafe { rg_set_cbuf_bytes(dev, b.index, padded.as_ptr().cast(), padded.len() as u32) };
                }
                (Some(RBound::Buffer(buf, _)), false) => unsafe {
                    if b.uniform {
                        rg_set_cbuf(dev, b.index, buf.0.raw, offset, range);
                    } else {
                        rg_set_ssbo(dev, b.index, buf.0.raw, offset, range, true);
                    }
                },
                (None, _) => return Err(unbound("buffer", *slot)),
                _ => return Err(format!("{stage:?} slot {slot}: the plan and the binding disagree on setBytes").into()),
            },
            Source::Texture { slot, level } => unsafe { rg_set_texture(dev, b.index, texture(*slot)?.0.raw, *level) },
            Source::Image { slot, level } => unsafe { rg_set_image(dev, b.index, texture(*slot)?.0.raw, *level) },
            Source::Sampler { slot, key } => {
                let c = sampler(*slot)?.cso(*key)?;
                unsafe { rg_set_sampler(dev, b.index, c.raw) };
            }
            Source::Combined { tex, level, smp, key } => {
                let c = sampler(*smp)?.cso(*key)?;
                unsafe {
                    rg_set_texture(dev, b.index, texture(*tex)?.0.raw, *level);
                    rg_set_sampler(dev, b.index, c.raw);
                }
            }
        }
        Ok(())
    }
}
