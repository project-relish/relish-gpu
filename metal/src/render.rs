//! Render pipelines and render command encoders (M5, first cut): metal2vulkan's vertex and fragment SPIR-V become
//! gallium vertex and fragment shaders; a render pass draws into one color attachment, cleared or loaded; draws
//! fetch their vertices in the shaders (`[[vertex_id]]` and buffers). Blending, depth/stencil, vertex descriptors,
//! indexed and indirect draws come next. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;
use std::rc::Rc;

use metal2vulkan::bind::{BindShape, BindState, BindingPlan, BoundBuffer, BoundSampler, BoundTexture, DrawCall, StageTable};
use metal2vulkan::cache::SpecializationKey;
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipeline as M2vRenderPipeline,
    RenderPipelineDescriptor as M2vRenderPipelineDescriptor, Stage, StageSource,
};
use metal2vulkan::vk;
use metal2vulkan::Budget;

use crate::ffi::*;
use crate::{
    mtl, plan_bindings, Buffer, CommandBuffer, Device, DeviceInner, Error, Library, Result, SamplerState, Source,
    Texture,
};

/// MTLRenderPipelineDescriptor (the parts handled so far)
#[derive(Clone, Debug, Default)]
pub struct RenderPipelineDescriptor {
    pub vertex_function: String,
    pub fragment_function: Option<String>,
    /// MTLPixelFormat of each color attachment
    pub color_formats: [Option<u32>; 8],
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
}

impl Drop for RenderInner {
    fn drop(&mut self) {
        self.plans.borrow_mut().clear();
        unsafe { rg_render_state_destroy(self.dev.raw, self.state) }
    }
}

/// MTLRenderPipelineState
#[derive(Clone)]
pub struct RenderPipelineState(Rc<RenderInner>);

impl Device {
    /// `newRenderPipelineStateWithDescriptor:`
    pub fn new_render_pipeline_state(&self, library: &Library, desc: &RenderPipelineDescriptor) -> Result<RenderPipelineState> {
        let vf = FunctionDescriptor::new(library.inner.function(&desc.vertex_function)?);
        let mut d = M2vRenderPipelineDescriptor::new(StageSource::Function(vf));
        if let Some(f) = &desc.fragment_function {
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(library.inner.function(f)?)));
        }
        for (i, f) in desc.color_formats.iter().enumerate() {
            if let Some(f) = f {
                d.color_attachments[i] = Some(ColorAttachmentDescriptor::new(mtl::PixelFormat::try_from(*f)?));
            }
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
            rd.write_mask[i] = c.as_ref().map(|c| c.write_mask.as_raw()).unwrap_or(0);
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
        })))
    }
}

impl RenderPipelineState {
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
}

/// MTLRenderPassDescriptor (one color attachment so far)
#[derive(Clone)]
pub struct RenderPassDescriptor {
    pub color: ColorAttachment,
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
}

impl CommandBuffer {
    /// `renderCommandEncoderWithDescriptor:`
    pub fn render_command_encoder(&mut self, pass: &RenderPassDescriptor) -> Result<RenderCommandEncoder<'_>> {
        let c = &pass.color;
        let d = c.texture.descriptor();
        if d.usage & crate::USAGE_RENDER_TARGET == 0 {
            return Err("the color attachment's texture was not made with renderTarget usage".into());
        }
        let raw = self.dev.0.raw;
        unsafe {
            rg_bind_stages(raw, RG_STAGE_VS | RG_STAGE_FS);
            rg_begin_render(raw, c.texture.0.raw, c.level, c.slice, c.load_action == LoadAction::Clear, c.clear_color.as_ptr());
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

    /// `setViewport:` (origin top-left, y down, as Metal's)
    pub fn set_viewport(&mut self, x: f64, y: f64, width: f64, height: f64, znear: f64, zfar: f64) {
        unsafe { rg_set_viewport(self.cb.dev.0.raw, x, y, width, height, znear, zfar) }
    }

    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`
    pub fn draw_primitives(&mut self, ty: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32) {
        if let Err(e) = self.draw(ty, vertex_start, vertex_count, instance_count, base_instance) {
            if self.cb.error.is_none() {
                eprintln!("relish-metal: draw failed: {e}");
                self.cb.error = Some(e.to_string());
            }
        }
    }

    pub fn end_encoding(self) {}

    fn draw(&mut self, ty: PrimitiveType, vertex_start: u32, vertex_count: u32, instance_count: u32, base_instance: u32) -> Result<()> {
        let pso = self.pso.clone().ok_or("draw without a render pipeline state")?;
        let dev = self.cb.dev.0.raw;
        let mut state = BindState::default();
        state.stages.insert(Stage::Vertex, self.vertex.clone());
        state.stages.insert(Stage::Fragment, self.fragment.clone());
        if self.shape.is_none() {
            self.shape = Some(state.shape());
        }
        let plan = pso.plan_for(self.shape.as_ref().unwrap())?;
        let call = DrawCall::Primitives { vertex_start, vertex_count, instance_count, base_instance };
        let cmds = plan.plan.instantiate_draw(&state, &call)?;
        if !cmds.push_holes.is_empty() || !cmds.root_tables.is_empty() || !cmds.descriptor_bytes.is_empty() {
            return Err("the draw needs device addresses, root tables or argument tables (not handled yet)".into());
        }
        if !cmds.buffer_offsets.is_empty() {
            return Err("the pipeline fetches vertex buffers fixed-function (vertex descriptors: not handled yet)".into());
        }
        let (first, count, instances, base) = match cmds.draw {
            vk::DrawCommand::Draw { vertex_count, instance_count, first_vertex, first_instance, .. } => {
                (first_vertex, vertex_count, instance_count, first_instance)
            }
            _ => return Err("only direct non-indexed draws so far".into()),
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
            unsafe { rg_set_cbuf_bytes(dev, 0, push.as_ptr().cast(), push.len() as u32) };
        }
        unsafe {
            rg_bind_render(dev, shaders.vs, shaders.fs, pso.0.state);
            rg_draw(dev, ty as u32, first, count, instances, base);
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
