//! relish-metal (M4): a Metal-shaped compute API straight on gallium freedreno, without Vulkan.
//!
//! metal2vulkan compiles each kernel (AIR -> SPIR-V, layout, binding plans); `src/gallium/relish_gallium.c` turns the
//! SPIR-V into an ir3 compute state and runs it. This crate is the Metal side: devices, libraries, pipelines, buffers,
//! queues, command buffers and compute encoders, with the per-call work kept small:
//!   * binding plans memoized per pipeline on metal2vulkan's `BindShape`, the shape recomputed only after a bind that
//!     can change it;
//!   * one gallium compute state per (plan, specialization);
//!   * the last dispatch's instantiation reused while the bindings, the pipeline and the grid are unchanged;
//!   * only changed bindings, constants and pipelines sent to gallium.
//! One gallium context per device: command buffers record into it in encoding order, and `commit` submits what was
//! recorded. Not thread-safe (`Device` is `!Send`). Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString};
use std::rc::Rc;

pub mod bench;
pub mod ffi;
pub mod nmb;
pub mod render;
pub use render::*;

use ffi::*;
use metal2vulkan::bind::{
    sampler_desc, BindShape, BindState, BindingPlan, BoundBuffer, BoundSampler, BoundTexture, Dispatch, DispatchCommands,
    ImageSource, SamplerSource, StageTable, TextureFacts, WriteSource,
};
pub use metal2vulkan::bind::SamplerDescriptor;
pub use metal2vulkan::metal as mtl;
use metal2vulkan::metal::sampler::OpaqueBlackBorder;
use metal2vulkan::cache::SpecializationKey;
use metal2vulkan::device::{Device as M2vDevice, DeviceDescription, DevicePolicy};
use metal2vulkan::library::Library as M2vLibrary;
use metal2vulkan::pipeline::{ComputePipeline as M2vPipeline, ComputePipelineDescriptor, SlotClass, Stage, StageSource};
pub use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, FunctionStage};
pub use metal2vulkan::pipeline::FunctionDescriptor;
use metal2vulkan::vk;
use metal2vulkan::Budget;

pub type Error = Box<dyn std::error::Error>;
pub type Result<T> = std::result::Result<T, Error>;

/// The device profile metal2vulkan compiles for, until the Adreno 640 has its own: the Vulkan 1.2 floor.
/// `RELISH_METAL_PROFILE=path.json` replaces it at run time.
const DEFAULT_PROFILE: &str =
    include_str!("../../../../metal-work/metal2vulkan/crates/metal2vulkan-validation/profiles/vk12-floor.json");

/// What the a6xx has beyond the profile (the Vulkan 1.2 floor lists no depth/stencil attachment formats). Until the
/// Adreno 640 has a profile of its own, the formats this layer maps for depth and stencil are added as freedreno
/// supports them: attachments, sampling, comparison, copies.
fn add_a6xx_formats(d: &mut DeviceDescription) {
    use metal2vulkan::device::FormatProperties;
    let f = vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON
        | vk::FormatFeatureFlags2::BLIT_SRC
        | vk::FormatFeatureFlags2::BLIT_DST
        | vk::FormatFeatureFlags2::TRANSFER_SRC
        | vk::FormatFeatureFlags2::TRANSFER_DST;
    for fmt in [
        vk::Format::D16_UNORM,
        vk::Format::D32_SFLOAT,
        vk::Format::S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ] {
        let p = d.formats.formats.entry(fmt).or_insert_with(FormatProperties::default);
        p.optimal_tiling |= f;
    }
    // multisampled color attachments: the a6xx renders 1, 2 and 4 samples of every color-renderable format
    let ms = vk::SampleCountFlags::COUNT_1 | vk::SampleCountFlags::COUNT_2 | vk::SampleCountFlags::COUNT_4;
    for p in d.formats.formats.values_mut() {
        if p.optimal_tiling.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT) {
            p.color_attachment_sample_counts |= ms;
        }
    }
}

struct DeviceInner {
    raw: *mut rg_device,
    m2v: M2vDevice,
    next_buffer: Cell<u64>,
    /// the encoder state whose gallium bindings the context holds now (`EncState::id`)
    ctx_owner: Cell<u64>,
    next_state: Cell<u64>,
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        unsafe { rg_device_destroy(self.raw) }
    }
}

#[derive(Clone)]
pub struct Device(Rc<DeviceInner>);

impl Device {
    /// `MTLCreateSystemDefaultDevice`: the Adreno through gallium freedreno on the Darwin backend.
    pub fn system_default() -> Result<Device> {
        let json = match std::env::var("RELISH_METAL_PROFILE") {
            Ok(path) => std::fs::read_to_string(path)?,
            Err(_) => DEFAULT_PROFILE.to_string(),
        };
        let mut description = DeviceDescription::from_khronos_json(&json, None)?;
        add_a6xx_formats(&mut description);
        let m2v = M2vDevice::new(description, DevicePolicy::default())?;
        let raw = unsafe { rg_device_create() };
        if raw.is_null() {
            return Err("no gallium device (relish_gallium: see stderr)".into());
        }
        Ok(Device(Rc::new(DeviceInner { raw, m2v, next_buffer: Cell::new(1), ctx_owner: Cell::new(0), next_state: Cell::new(1) })))
    }

    pub fn name(&self) -> String {
        unsafe { CStr::from_ptr(rg_device_name(self.0.raw)) }.to_string_lossy().into_owned()
    }

    /// `newLibraryWithData:` for an `.air` file or a `.metallib`.
    pub fn new_library_with_data(&self, bytes: &[u8]) -> Result<Library> {
        let lib = if bytes.starts_with(b"MTLB") { M2vLibrary::parse(bytes)? } else { M2vLibrary::from_air(bytes)? };
        Ok(Library { inner: lib })
    }

    /// `newBufferWithLength:options:MTLResourceStorageModeShared`: CPU-visible, zero-filled.
    pub fn new_buffer(&self, length: u64) -> Result<Buffer> {
        let raw = unsafe { rg_buffer_create(self.0.raw, length) };
        if raw.is_null() {
            return Err(format!("cannot allocate a {length}-byte buffer").into());
        }
        let contents = unsafe { rg_buffer_contents(raw) } as *mut u8;
        unsafe { std::ptr::write_bytes(contents, 0, length as usize) };
        let id = self.0.next_buffer.get();
        self.0.next_buffer.set(id + 1);
        Ok(Buffer(Rc::new(BufferInner { dev: self.0.clone(), raw, contents, length, gpu_address: id << 32, imported: false })))
    }

    /// `newBufferWithBytesNoCopy:length:options:deallocator:` over the caller's own pages (an IOSurface's memory):
    /// `pointer` 4K aligned, and the pages up to `length` rounded up to 4K the caller's, mapped until the buffer
    /// (and every texture over it) is gone. The GPU maps them non-cacheable while the CPU keeps its cacheable view:
    /// [`cpu_cache_flush`] after CPU writes before GPU work reads them, and after GPU writes before the CPU reads.
    ///
    /// # Safety
    /// The memory must stay valid and mapped for the buffer's life.
    pub unsafe fn new_buffer_no_copy(&self, pointer: *mut u8, length: u64) -> Result<Buffer> {
        let raw = unsafe { rg_buffer_create_user(self.0.raw, pointer.cast(), length) };
        if raw.is_null() {
            return Err(format!("cannot import {length} bytes at {pointer:p} (4K aligned? the kernel's BoImport?)").into());
        }
        let id = self.0.next_buffer.get();
        self.0.next_buffer.set(id + 1);
        Ok(Buffer(Rc::new(BufferInner { dev: self.0.clone(), raw, contents: pointer, length, gpu_address: id << 32, imported: true })))
    }

    /// `newComputePipelineStateWithFunction:` for `library`'s function `name`.
    pub fn new_compute_pipeline_state(&self, library: &Library, name: &str) -> Result<ComputePipelineState> {
        self.new_compute_pipeline_state_with(FunctionDescriptor::new(library.inner.function(name)?))
    }

    /// `newComputePipelineStateWithFunction:` for a function with its constant values.
    pub fn new_compute_pipeline_state_with(&self, function: FunctionDescriptor) -> Result<ComputePipelineState> {
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function));
        let pipeline = self.0.m2v.compile_compute_pipeline(&descriptor, &Budget::standard())?;
        let push_size = pipeline.layout.push_constants.iter().map(|r| r.offset + r.size).max().unwrap_or(0);
        let entry = CString::new(pipeline.stage.entry_point.to_string())?;
        Ok(ComputePipelineState(Rc::new(PipelineInner {
            dev: self.0.clone(),
            spirv: pipeline.stage.spirv.to_vec(),
            entry,
            push_size,
            pipeline,
            plans: RefCell::new(HashMap::new()),
        })))
    }

    /// `newTextureWithDescriptor:` (private storage: contents through `replace_region` / `get_bytes`).
    pub fn new_texture(&self, desc: &TextureDescriptor) -> Result<Texture> {
        let bpp = unsafe { rg_format_bytes(desc.pixel_format) };
        if bpp == 0 {
            return Err(format!("pixel format {} is not supported yet", desc.pixel_format).into());
        }
        let raw = unsafe {
            rg_texture_create(
                self.0.raw,
                desc.pixel_format,
                desc.texture_type as u32,
                desc.width,
                desc.height,
                desc.depth,
                desc.array_length,
                desc.mipmap_level_count,
                desc.usage,
                desc.sample_count.max(1),
            )
        };
        if raw.is_null() {
            return Err(format!("cannot create a {}x{} texture of format {}", desc.width, desc.height, desc.pixel_format).into());
        }
        Texture::wrap(&self.0, raw, desc, bpp, None)
    }

    /// `newSamplerStateWithDescriptor:`. The gallium sampler states are made on first use, one per way a plan uses
    /// the sampler (comparison, integer border, the texture format it reads).
    pub fn new_sampler_state(&self, desc: SamplerDescriptor) -> SamplerState {
        SamplerState(Rc::new(SamplerInner { dev: self.0.clone(), desc, states: RefCell::new(HashMap::new()) }))
    }

    pub fn new_command_queue(&self) -> CommandQueue {
        CommandQueue { dev: self.clone(), state: Rc::new(RefCell::new(None)) }
    }
}

/// Waits on a fence from [`CommandBuffer::fence_words`] without the device's context: from any thread, while
/// the command buffer stays alive on its own thread. true: signalled.
pub fn fence_wait_detached(words: (usize, usize), timeout_ns: u64) -> bool {
    unsafe { rg_fence_wait_detached(words.0 as *mut rg_device, words.1 as *mut rg_fence, timeout_ns) }
}

/// Clean and invalidate the CPU's data caches over `[pointer, pointer + length)`: memory the GPU and the CPU share
/// without coherency (no-copy buffers, IOSurfaces), after CPU writes before GPU reads and after GPU writes before CPU
/// reads.
pub fn cpu_cache_flush(pointer: *const u8, length: u64) {
    unsafe { rg_cpu_cache_flush(pointer.cast(), length) }
}

impl Texture {
    fn wrap(dev: &Rc<DeviceInner>, raw: *mut rg_texture, desc: &TextureDescriptor, bpp: u32, backing: Option<Buffer>) -> Result<Texture> {
        let mut facts = TextureFacts::new(
            match desc.texture_type {
                TextureType::D2 => mtl::TextureType::Type2D,
                TextureType::D2Array => mtl::TextureType::Type2DArray,
                TextureType::D3 => mtl::TextureType::Type3D,
                TextureType::D2Multisample => mtl::TextureType::Type2DMultisample,
            },
            mtl::PixelFormat::try_from(desc.pixel_format)?,
        );
        facts.usage = mtl::TextureUsage::try_from(desc.usage)?;
        facts.array_length = desc.array_length.max(1);
        facts.mipmap_level_count = desc.mipmap_level_count.max(1);
        facts.sample_count = desc.sample_count.max(1);
        Ok(Texture(Rc::new(TextureInner { dev: dev.clone(), raw, desc: desc.clone(), bytes_per_pixel: bpp, facts, _backing: backing })))
    }
}

#[derive(Clone)]
pub struct Library {
    inner: M2vLibrary,
}

impl Library {
    /// The functions in table order: name and stage.
    pub fn function_list(&self) -> Vec<(String, FunctionStage)> {
        self.inner.functions().map(|f| (f.name.to_string(), f.stage)).collect()
    }
    /// `newFunctionWithName:constantValues:` as a pipeline stage takes it.
    pub fn function_descriptor(&self, name: &str, constants: FunctionConstantValues) -> Result<FunctionDescriptor> {
        let mut d = FunctionDescriptor::new(self.inner.function(name)?);
        d.constants = constants;
        Ok(d)
    }
}

struct BufferInner {
    dev: Rc<DeviceInner>,
    raw: *mut rg_buffer,
    contents: *mut u8,
    length: u64,
    gpu_address: u64,
    /// the caller's own pages (no-copy): CPU-cached while the GPU's view is not
    imported: bool,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        unsafe { rg_buffer_destroy(self.dev.raw, self.raw) }
    }
}

#[derive(Clone)]
pub struct Buffer(Rc<BufferInner>);

impl PartialEq for Buffer {
    fn eq(&self, other: &Buffer) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl Buffer {
    pub fn contents(&self) -> *mut u8 {
        self.0.contents
    }
    pub fn length(&self) -> u64 {
        self.0.length
    }
    /// Whether this buffer is the caller's own pages (`new_buffer_no_copy`), which the CPU caches and the GPU does not:
    /// they need [`cpu_cache_flush`] around GPU work.
    pub fn is_imported(&self) -> bool {
        self.0.imported
    }
    /// How many handles (and textures over it, and recorded commands) share this buffer.
    pub fn holders(&self) -> usize {
        Rc::strong_count(&self.0)
    }
    /// `newTextureWithDescriptor:offset:bytesPerRow:` (and an IOSurface plane's texture, over a no-copy buffer of the
    /// surface): a linear 2D texture, one level, sharing the buffer's memory. Rows must be 64-byte aligned for 1-4 byte
    /// texels (128 for 8, 256 for 16): what the a6xx samples and renders linear images with.
    pub fn new_texture(&self, desc: &TextureDescriptor, offset: u64, bytes_per_row: u32) -> Result<Texture> {
        let bpp = unsafe { rg_format_bytes(desc.pixel_format) };
        if bpp == 0 {
            return Err(format!("pixel format {} is not supported yet", desc.pixel_format).into());
        }
        if desc.texture_type != TextureType::D2 || desc.mipmap_level_count > 1 || desc.sample_count > 1 {
            return Err("a texture over a buffer is 2D, one level, one sample".into());
        }
        let need = offset + bytes_per_row as u64 * (desc.height as u64 - 1) + bpp as u64 * desc.width as u64;
        if bytes_per_row < bpp * desc.width || need > self.0.length {
            return Err(format!("{}x{} texels, rows {bytes_per_row} bytes apart from {offset}, do not fit in {} bytes",
                desc.width, desc.height, self.0.length).into());
        }
        let raw = unsafe {
            rg_texture_over_buffer(self.0.dev.raw, self.0.raw, desc.pixel_format, desc.width, desc.height, offset, bytes_per_row, desc.usage)
        };
        if raw.is_null() {
            return Err(format!("no linear {}x{} texture of format {} at {offset}, rows {bytes_per_row} bytes apart (alignment?)",
                desc.width, desc.height, desc.pixel_format).into());
        }
        Texture::wrap(&self.0.dev, raw, desc, bpp, Some(self.clone()))
    }
    /// The buffer's bytes, for reading results after `wait_until_completed`.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.0.contents, self.0.length as usize) }
    }
}

/// MTLTextureType (the ones supported so far)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureType {
    D2 = 0,
    D2Array = 1,
    D3 = 2,
    D2Multisample = 3,
}

/// MTLTextureUsage bits
pub const USAGE_SHADER_READ: u32 = 1;
pub const USAGE_SHADER_WRITE: u32 = 2;
pub const USAGE_RENDER_TARGET: u32 = 4;

/// MTLPixelFormat values this layer maps (relish_gallium.c `mtl_format`)
pub mod pixel_format {
    pub const R8_UNORM: u32 = 10;
    pub const R16_FLOAT: u32 = 25;
    pub const RG8_UNORM: u32 = 30;
    pub const R32_UINT: u32 = 53;
    pub const R32_SINT: u32 = 54;
    pub const R32_FLOAT: u32 = 55;
    pub const RG16_FLOAT: u32 = 65;
    pub const RGBA8_UNORM: u32 = 70;
    pub const RGBA8_UNORM_SRGB: u32 = 71;
    pub const BGRA8_UNORM: u32 = 80;
    pub const BGRA8_UNORM_SRGB: u32 = 81;
    pub const RGB10A2_UNORM: u32 = 90;
    pub const RG32_FLOAT: u32 = 105;
    pub const RGBA16_FLOAT: u32 = 115;
    pub const RGBA32_UINT: u32 = 123;
    pub const RGBA32_FLOAT: u32 = 125;
    pub const DEPTH16_UNORM: u32 = 250;
    pub const DEPTH32_FLOAT: u32 = 252;
    pub const STENCIL8: u32 = 253;
    pub const DEPTH24_UNORM_STENCIL8: u32 = 255;
    pub const DEPTH32_FLOAT_STENCIL8: u32 = 260;
}

/// MTLTextureDescriptor
#[derive(Clone, Debug)]
pub struct TextureDescriptor {
    pub texture_type: TextureType,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_length: u32,
    pub mipmap_level_count: u32,
    pub usage: u32,
    /// 1, or 2/4 for a TextureType::D2Multisample render target
    pub sample_count: u32,
}

impl TextureDescriptor {
    /// `texture2DDescriptorWithPixelFormat:width:height:mipmapped:` (mipmapped: the full chain)
    pub fn new_2d(pixel_format: u32, width: u32, height: u32, mipmapped: bool) -> TextureDescriptor {
        let levels = if mipmapped { 32 - width.max(height).max(1).leading_zeros() } else { 1 };
        TextureDescriptor {
            texture_type: TextureType::D2,
            pixel_format,
            width,
            height,
            depth: 1,
            array_length: 1,
            mipmap_level_count: levels,
            usage: USAGE_SHADER_READ,
            sample_count: 1,
        }
    }
}

/// MTLRegion
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub origin: [u32; 3],
    pub size: [u32; 3],
}

impl Region {
    pub fn new_2d(x: u32, y: u32, width: u32, height: u32) -> Region {
        Region { origin: [x, y, 0], size: [width, height, 1] }
    }
}

struct TextureInner {
    dev: Rc<DeviceInner>,
    raw: *mut rg_texture,
    desc: TextureDescriptor,
    bytes_per_pixel: u32,
    facts: TextureFacts,
    /// a texture over a buffer keeps it
    _backing: Option<Buffer>,
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        unsafe { rg_texture_destroy(self.dev.raw, self.raw) }
    }
}

#[derive(Clone)]
pub struct Texture(Rc<TextureInner>);

impl PartialEq for Texture {
    fn eq(&self, other: &Texture) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

type SamplerKey = (bool, bool, OpaqueBlackBorder, Option<vk::Format>);

struct SamplerCso {
    dev: Rc<DeviceInner>,
    raw: *mut rg_sampler,
}

impl Drop for SamplerCso {
    fn drop(&mut self) {
        unsafe { rg_sampler_destroy(self.dev.raw, self.raw) }
    }
}

struct SamplerInner {
    dev: Rc<DeviceInner>,
    desc: SamplerDescriptor,
    states: RefCell<HashMap<SamplerKey, Rc<SamplerCso>>>,
}

/// MTLSamplerState
#[derive(Clone)]
pub struct SamplerState(Rc<SamplerInner>);

impl SamplerState {
    fn cso(&self, key: SamplerKey) -> Result<Rc<SamplerCso>> {
        if let Some(c) = self.0.states.borrow().get(&key) {
            return Ok(c.clone());
        }
        let (compare, integer, opaque_black, format) = key;
        let v = sampler_desc(&self.0.dev.m2v, &self.0.desc, compare, integer, opaque_black, format)?;
        let d = rg_sampler_desc {
            mag_filter: v.mag_filter.as_raw(),
            min_filter: v.min_filter.as_raw(),
            mipmap_mode: v.mipmap_mode.as_raw(),
            address: [v.address_mode_u.as_raw(), v.address_mode_v.as_raw(), v.address_mode_w.as_raw()],
            lod_bias: v.mip_lod_bias,
            min_lod: v.min_lod,
            max_lod: v.max_lod,
            max_anisotropy: v.max_anisotropy.unwrap_or(0.0),
            compare: v.compare.map(|c| c.as_raw()).unwrap_or(-1),
            border_color: v.border_color.as_raw(),
            reduction: v.reduction.as_raw(),
            unnormalized: (!self.0.desc.normalized_coordinates) as u32,
        };
        let raw = unsafe { rg_sampler_create(self.0.dev.raw, &d) };
        if raw.is_null() {
            return Err("gallium could not make the sampler state".into());
        }
        let c = Rc::new(SamplerCso { dev: self.0.dev.clone(), raw });
        self.0.states.borrow_mut().insert(key, c.clone());
        Ok(c)
    }
}

/// What a plan's descriptor write reads, by Metal slot.
#[derive(Clone, Debug)]
enum Source {
    Buffer { slot: u32, inline: bool },
    Texture { slot: u32, level: i32 },
    Image { slot: u32, level: u32 },
    Sampler { slot: u32, key: SamplerKey },
    Combined { tex: u32, level: i32, smp: u32, key: SamplerKey },
}

impl Texture {
    /// The buffer a texture over a buffer was made on.
    pub fn backing(&self) -> Option<&Buffer> {
        self.0._backing.as_ref()
    }
    /// A number no other live texture has (its allocation's address).
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as u64
    }
    pub fn descriptor(&self) -> &TextureDescriptor {
        &self.0.desc
    }
    pub fn bytes_per_pixel(&self) -> u32 {
        self.0.bytes_per_pixel
    }

    /// The size of mip `level` (width, height, depth).
    pub fn level_size(&self, level: u32) -> [u32; 3] {
        let d = &self.0.desc;
        let depth = if d.texture_type == TextureType::D3 { (d.depth >> level).max(1) } else { 1 };
        [(d.width >> level).max(1), (d.height >> level).max(1), depth]
    }

    fn check(&self, level: u32, slice: u32, region: &Region) -> Result<()> {
        let d = &self.0.desc;
        let s = self.level_size(level);
        let slices = if d.texture_type == TextureType::D2Array { d.array_length } else { 1 };
        if level >= d.mipmap_level_count.max(1) || slice >= slices {
            return Err(format!("level {level} / slice {slice} out of range").into());
        }
        for a in 0..3 {
            if region.size[a] == 0 || region.origin[a] + region.size[a] > s[a] {
                return Err(format!("region {region:?} outside level {level} ({}x{}x{})", s[0], s[1], s[2]).into());
            }
        }
        Ok(())
    }

    /// `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:`
    pub fn replace_region(&self, region: Region, level: u32, slice: u32, bytes: &[u8], bytes_per_row: u32, bytes_per_image: u32) -> Result<()> {
        self.check(level, slice, &region)?;
        let need = (region.size[2] as u64 - 1) * bytes_per_image as u64
            + (region.size[1] as u64 - 1) * bytes_per_row as u64
            + region.size[0] as u64 * self.0.bytes_per_pixel as u64;
        if (bytes.len() as u64) < need {
            return Err(format!("{} bytes given, the region needs {need}", bytes.len()).into());
        }
        unsafe {
            rg_texture_replace(
                self.0.dev.raw,
                self.0.raw,
                level,
                slice,
                region.origin.as_ptr(),
                region.size.as_ptr(),
                bytes.as_ptr().cast(),
                bytes_per_row,
                bytes_per_image,
            )
        };
        Ok(())
    }

    /// `getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:`
    pub fn get_bytes(&self, bytes: &mut [u8], bytes_per_row: u32, bytes_per_image: u32, region: Region, level: u32, slice: u32) -> Result<()> {
        self.check(level, slice, &region)?;
        let need = (region.size[2] as u64 - 1) * bytes_per_image as u64
            + (region.size[1] as u64 - 1) * bytes_per_row as u64
            + region.size[0] as u64 * self.0.bytes_per_pixel as u64;
        if (bytes.len() as u64) < need {
            return Err(format!("{} bytes of room, the region needs {need}", bytes.len()).into());
        }
        unsafe {
            rg_texture_read(
                self.0.dev.raw,
                self.0.raw,
                level,
                slice,
                region.origin.as_ptr(),
                region.size.as_ptr(),
                bytes.as_mut_ptr().cast(),
                bytes_per_row,
                bytes_per_image,
            )
        };
        Ok(())
    }
}

/// One plan of a pipeline (for one `BindShape`): its descriptor writes as gallium bindings, and its compute states.
struct PlanEntry {
    plan: BindingPlan,
    bindings: Vec<rg_binding>,
    /// Per binding: the Metal buffer slot it reads and whether that is the slot's inline bytes.
    sources: Vec<Source>,
    states: RefCell<HashMap<SpecializationKey, Rc<ComputeState>>>,
}

struct ComputeState {
    dev: Rc<DeviceInner>,
    raw: *mut rg_compute,
    block: [u32; 3],
}

impl Drop for ComputeState {
    fn drop(&mut self) {
        unsafe { rg_compute_destroy(self.dev.raw, self.raw) }
    }
}

struct PipelineInner {
    dev: Rc<DeviceInner>,
    pipeline: M2vPipeline,
    spirv: Vec<u32>,
    entry: CString,
    push_size: u32,
    plans: RefCell<HashMap<BindShape, Rc<PlanEntry>>>,
}

#[derive(Clone)]
pub struct ComputePipelineState(Rc<PipelineInner>);

impl ComputePipelineState {
    fn plan_for(&self, shape: &BindShape) -> Result<Rc<PlanEntry>> {
        if let Some(p) = self.0.plans.borrow().get(shape) {
            return Ok(p.clone());
        }
        let plan = self.0.pipeline.plan(&self.0.dev.m2v, shape)?;
        if !plan.variant.is_empty() {
            return Err("this binding shape needs a pipeline variant (not handled yet)".into());
        }
        let (bindings, staged) = plan_bindings(&plan)?;
        let sources = staged.into_iter().map(|(_, src)| src).collect();
        let entry = Rc::new(PlanEntry { plan, bindings, sources, states: RefCell::new(HashMap::new()) });
        self.0.plans.borrow_mut().insert(shape.clone(), entry.clone());
        Ok(entry)
    }

    fn state_for(&self, entry: &PlanEntry, spec: &SpecializationKey) -> Result<Rc<ComputeState>> {
        if let Some(s) = entry.states.borrow().get(spec) {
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
        let raw = unsafe {
            rg_compute_create(
                dev.raw,
                self.0.spirv.as_ptr(),
                self.0.spirv.len() as u32,
                self.0.entry.as_ptr(),
                values.as_ptr(),
                values.len() as u32,
                entry.bindings.as_ptr(),
                entry.bindings.len() as u32,
            )
        };
        if raw.is_null() {
            return Err("gallium could not compile the kernel (spirv_to_nir / ir3)".into());
        }
        let mut block = [0u32; 3];
        unsafe { rg_compute_block(raw, block.as_mut_ptr()) };
        let state = Rc::new(ComputeState { dev: dev.clone(), raw, block });
        entry.states.borrow_mut().insert(spec.clone(), state.clone());
        Ok(state)
    }
}

/// A plan's descriptor writes as gallium bindings, and what each one reads (by Metal stage and slot).
fn plan_bindings(plan: &BindingPlan) -> Result<(Vec<rg_binding>, Vec<(Stage, Source)>)> {
    let (mut bindings, mut sources) = (Vec::new(), Vec::new());
        // gallium slots: SSBOs, constant buffers (0 is the push constants), sampler views and sampler states (one
        // numbering, so a combined image sampler takes the same index in both), shader images
        let (mut ssbo, mut cbuf, mut tex, mut img) = (0u32, 1u32, 0u32, 0u32);
        let next = |n: &mut u32| {
            *n += 1;
            *n - 1
        };
        let level_of = |l: Option<u32>| l.map(|l| l as i32).unwrap_or(-1);
        for w in &plan.descriptors {
            let not_yet = || -> Error { format!("set {} binding {}: {:?} (not handled yet)", w.set, w.binding, w.source).into() };
            let stage = match &w.source {
                WriteSource::Buffer { slot, .. }
                | WriteSource::InlineBytes { slot, .. }
                | WriteSource::Texture { slot, .. }
                | WriteSource::Sampler { slot, .. } => slot.stage,
                WriteSource::CombinedImageSampler { image: ImageSource::Texture { slot, .. }, .. } => slot.stage,
                _ => return Err(not_yet()),
            };
            let (kind, uniform, index, source) = match &w.source {
                WriteSource::Buffer { slot, .. } | WriteSource::InlineBytes { slot, .. } if slot.class == SlotClass::Buffer => {
                    let inline = matches!(w.source, WriteSource::InlineBytes { .. });
                    let uniform = w.ty == vk::DescriptorType::UNIFORM_BUFFER;
                    let index = if uniform { next(&mut cbuf) } else { next(&mut ssbo) };
                    (RG_BIND_BUFFER, uniform, index, Source::Buffer { slot: slot.index, inline })
                }
                WriteSource::Texture { slot, view, .. } if w.ty == vk::DescriptorType::STORAGE_IMAGE => {
                    (RG_BIND_IMAGE, false, next(&mut img), Source::Image { slot: slot.index, level: view.level.unwrap_or(0) })
                }
                WriteSource::Texture { slot, view, .. } if w.ty == vk::DescriptorType::SAMPLED_IMAGE => {
                    (RG_BIND_TEXTURE, false, next(&mut tex), Source::Texture { slot: slot.index, level: level_of(view.level) })
                }
                WriteSource::Sampler { slot, compare, integer, opaque_black, .. } => (
                    RG_BIND_SAMPLER,
                    false,
                    next(&mut tex),
                    Source::Sampler { slot: slot.index, key: (*compare, *integer, *opaque_black, None) },
                ),
                WriteSource::CombinedImageSampler {
                    image: ImageSource::Texture { slot: ts, view, .. },
                    sampler: SamplerSource::Slot { slot: ss, compare, integer, opaque_black, .. },
                    ..
                } => (
                    RG_BIND_COMBINED,
                    false,
                    next(&mut tex),
                    Source::Combined {
                        tex: ts.index,
                        level: level_of(view.level),
                        smp: ss.index,
                        key: (*compare, *integer, *opaque_black, Some(view.format)),
                    },
                ),
                _ => return Err(not_yet()),
            };
            bindings.push(rg_binding { set: w.set, binding: w.binding, index, uniform, kind });
            sources.push((stage, source));
        }
        Ok((bindings, sources))
}

/// A queue keeps its last encoder's tracked state: the next encoder starts from it, so a command buffer that binds
/// what the last one bound re-plans nothing and sends gallium nothing (the gallium context keeps its bindings across
/// flushes). Bindings the new encoder does not repeat are dropped at its first dispatch, as Metal starts every encoder
/// empty.
#[derive(Clone)]
pub struct CommandQueue {
    dev: Device,
    state: Rc<RefCell<Option<EncState>>>,
}

impl CommandQueue {
    pub fn command_buffer(&self) -> CommandBuffer {
        CommandBuffer {
            dev: self.dev.clone(),
            queue_state: self.state.clone(),
            fence: std::ptr::null_mut(),
            committed: false,
            error: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandBufferStatus {
    NotEnqueued,
    Committed,
    Completed,
    Error,
}

pub struct CommandBuffer {
    dev: Device,
    queue_state: Rc<RefCell<Option<EncState>>>,
    fence: *mut rg_fence,
    committed: bool,
    error: Option<String>,
}

impl CommandBuffer {
    pub fn compute_command_encoder(&mut self) -> ComputeCommandEncoder<'_> {
        let dev = &self.dev.0;
        let mut s = self.queue_state.borrow_mut().take().unwrap_or_else(|| {
            let id = dev.next_state.get();
            dev.next_state.set(id + 1);
            EncState::new(id)
        });
        // this encoder's bindings go to the compute stage
        unsafe { rg_bind_stages(dev.raw, RG_STAGE_CS) };
        if dev.ctx_owner.get() != s.id {
            // another queue's encoder bound its own state since: what gallium holds is unknown
            s.forget_applied();
            dev.ctx_owner.set(s.id);
        }
        let fresh = !s.bound.is_empty()
            || !s.textures.is_empty()
            || !s.samplers.is_empty()
            || !s.table.threadgroup_lengths.is_empty()
            || s.pso.is_some();
        ComputeCommandEncoder { cb: self, s, fresh, set_slots: 0, set_tg: 0, set_tex: 0, set_smp: 0, set_pso: false }
    }

    /// `blitCommandEncoder`: buffer copies and fills (textures come with M5).
    pub fn blit_command_encoder(&mut self) -> BlitCommandEncoder<'_> {
        BlitCommandEncoder { cb: self }
    }

    /// Submits everything recorded on the device's context since the last commit.
    pub fn commit(&mut self) {
        if !self.committed {
            self.fence = unsafe { rg_flush(self.dev.0.raw) };
            self.committed = true;
        }
    }

    pub fn wait_until_completed(&mut self) {
        if !self.fence.is_null() && !unsafe { rg_fence_wait(self.dev.0.raw, self.fence, u64::MAX) } {
            self.error = Some("fence wait failed".into());
        }
    }

    pub fn status(&self) -> CommandBufferStatus {
        if self.error.is_some() {
            CommandBufferStatus::Error
        } else if !self.committed {
            CommandBufferStatus::NotEnqueued
        } else if self.fence.is_null() || unsafe { rg_fence_wait(self.dev.0.raw, self.fence, 0) } {
            CommandBufferStatus::Completed
        } else {
            CommandBufferStatus::Committed
        }
    }

    /// The fence of a committed command buffer as plain words, for a thread without the device to wait on
    /// ([`fence_wait_detached`]); None before commit or when nothing was submitted.
    pub fn fence_words(&self) -> Option<(usize, usize)> {
        if self.fence.is_null() { None } else { Some((self.dev.0.raw as usize, self.fence as usize)) }
    }

    /// Records an error found outside the encoders (a replay step that was refused).
    pub fn set_error(&mut self, error: String) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    /// The first error an encoder hit (Metal reports these on the command buffer).
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if !self.fence.is_null() {
            unsafe { rg_fence_destroy(self.dev.0.raw, self.fence) }
        }
    }
}

enum Bound {
    Buffer(Buffer, u64),
    Bytes(Vec<u8>),
}

#[derive(PartialEq)]
enum AppliedCbuf {
    None,
    Buffer(Buffer, u64, u64),
    Bytes(Vec<u8>),
}

/// The last dispatch's instantiation, reused while `gen`, the plan and the grid are the same.
struct LastDispatch {
    gen: u64,
    plan: *const PlanEntry,
    dispatch: ([u32; 3], [u32; 3]),
    commands: DispatchCommands,
    /// per region: its compute state and its push-constant block
    regions: Vec<(Rc<ComputeState>, Vec<u8>)>,
    /// per plan binding: the range it binds
    ranges: Vec<(u64, u64)>,
}

/// What an encoder tracks: Metal's bindings, the plan and instantiation memo, and what gallium holds.
struct EncState {
    id: u64,
    pso: Option<ComputePipelineState>,
    table: StageTable,
    bound: BTreeMap<u32, Bound>,
    textures: BTreeMap<u32, Texture>,
    samplers: BTreeMap<u32, SamplerState>,
    /// bumped by every bind that can change the plan or the instantiation (not by new setBytes contents)
    gen: u64,
    shape: Option<(u64, BindShape)>,
    plan: Option<(u64, *const PipelineInner, Rc<PlanEntry>)>,
    last: Option<LastDispatch>,
    /// held, so a bound compute state outlives its pipeline while gallium has it bound
    applied_state: Option<Rc<ComputeState>>,
    applied_ssbo: Vec<Option<(Buffer, u64, u64)>>,
    applied_cbuf: Vec<AppliedCbuf>,
    applied_tex: Vec<Option<(Texture, i32)>>,
    applied_img: Vec<Option<(Texture, u32)>>,
    applied_smp: Vec<Option<Rc<SamplerCso>>>,
    push: Vec<u8>,
}

impl EncState {
    fn new(id: u64) -> EncState {
        EncState {
            id,
            pso: None,
            table: StageTable::default(),
            bound: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            gen: 1,
            shape: None,
            plan: None,
            last: None,
            applied_state: None,
            applied_ssbo: Vec::new(),
            applied_cbuf: Vec::new(),
            applied_tex: Vec::new(),
            applied_img: Vec::new(),
            applied_smp: Vec::new(),
            push: Vec::new(),
        }
    }
    fn forget_applied(&mut self) {
        self.applied_state = None;
        self.applied_ssbo.clear();
        self.applied_cbuf.clear();
        self.applied_tex.clear();
        self.applied_img.clear();
        self.applied_smp.clear();
        self.push.clear();
    }
}

pub struct ComputeCommandEncoder<'a> {
    cb: &'a mut CommandBuffer,
    s: EncState,
    /// started from the queue's last state: bindings not repeated are dropped at the first dispatch
    fresh: bool,
    set_slots: u64,
    set_tg: u64,
    set_tex: u64,
    set_smp: u64,
    set_pso: bool,
}

impl Drop for ComputeCommandEncoder<'_> {
    fn drop(&mut self) {
        let s = std::mem::replace(&mut self.s, EncState::new(0));
        *self.cb.queue_state.borrow_mut() = Some(s);
    }
}

impl ComputeCommandEncoder<'_> {
    pub fn set_compute_pipeline_state(&mut self, pso: &ComputePipelineState) {
        self.set_pso = true;
        if self.s.pso.as_ref().is_some_and(|p| Rc::ptr_eq(&p.0, &pso.0)) {
            return;
        }
        self.s.pso = Some(pso.clone());
        self.s.gen += 1;
    }

    pub fn set_buffer(&mut self, buffer: &Buffer, offset: u64, index: u32) {
        self.set_slots |= 1u64 << (index & 63);
        let s = &mut self.s;
        if let Some(Bound::Buffer(b, o)) = s.bound.get(&index) {
            if Rc::ptr_eq(&b.0, &buffer.0) && *o == offset {
                return;
            }
        }
        s.table.buffers.insert(
            index,
            BoundBuffer::Buffer {
                length: buffer.0.length,
                offset,
                gpu_address: buffer.0.gpu_address,
                device_address: None,
                attribute_stride: None,
            },
        );
        s.bound.insert(index, Bound::Buffer(buffer.clone(), offset));
        s.gen += 1;
    }

    pub fn set_bytes(&mut self, bytes: &[u8], index: u32) {
        self.set_slots |= 1u64 << (index & 63);
        let s = &mut self.s;
        if let Some(Bound::Bytes(old)) = s.bound.get_mut(&index) {
            if old.len() == bytes.len() {
                // same length: the plan and the instantiation stand; only the uploaded bytes change
                old.copy_from_slice(bytes);
                return;
            }
        }
        s.table.buffers.insert(index, BoundBuffer::Bytes { len: bytes.len() as u32, attribute_stride: None });
        s.bound.insert(index, Bound::Bytes(bytes.to_vec()));
        s.gen += 1;
    }

    /// `setTexture:atIndex:`
    pub fn set_texture(&mut self, texture: &Texture, index: u32) {
        self.set_tex |= 1u64 << (index & 63);
        let s = &mut self.s;
        if s.textures.get(&index) == Some(texture) {
            return;
        }
        s.table.textures.insert(index, BoundTexture::Texture { facts: texture.0.facts, resource_id: None });
        s.textures.insert(index, texture.clone());
        s.gen += 1;
    }

    /// `setSamplerState:atIndex:`
    pub fn set_sampler_state(&mut self, sampler: &SamplerState, index: u32) {
        self.set_smp |= 1u64 << (index & 63);
        let s = &mut self.s;
        if s.samplers.get(&index).is_some_and(|x| Rc::ptr_eq(&x.0, &sampler.0)) {
            return;
        }
        s.table.samplers.insert(index, BoundSampler::new(sampler.0.desc));
        s.samplers.insert(index, sampler.clone());
        s.gen += 1;
    }

    pub fn set_threadgroup_memory_length(&mut self, length: u32, index: u32) {
        self.set_tg |= 1u64 << (index & 63);
        let s = &mut self.s;
        if s.table.threadgroup_lengths.get(&index) != Some(&length) {
            s.table.threadgroup_lengths.insert(index, length);
            s.gen += 1;
        }
    }

    /// The first dispatch of an encoder that started from the queue's last state: drop what this encoder did not set.
    fn prune(&mut self) {
        self.fresh = false;
        let s = &mut self.s;
        let (slots, tg) = (self.set_slots, self.set_tg);
        let stale: Vec<u32> = s.bound.keys().copied().filter(|i| slots & (1u64 << (i & 63)) == 0).collect();
        for i in stale {
            s.bound.remove(&i);
            s.table.buffers.remove(&i);
            s.gen += 1;
        }
        let stale: Vec<u32> = s.table.threadgroup_lengths.keys().copied().filter(|i| tg & (1u64 << (i & 63)) == 0).collect();
        for i in stale {
            s.table.threadgroup_lengths.remove(&i);
            s.gen += 1;
        }
        let (tm, sm) = (self.set_tex, self.set_smp);
        let stale: Vec<u32> = s.textures.keys().copied().filter(|i| tm & (1u64 << (i & 63)) == 0).collect();
        for i in stale {
            s.textures.remove(&i);
            s.table.textures.remove(&i);
            s.gen += 1;
        }
        let stale: Vec<u32> = s.samplers.keys().copied().filter(|i| sm & (1u64 << (i & 63)) == 0).collect();
        for i in stale {
            s.samplers.remove(&i);
            s.table.samplers.remove(&i);
            s.gen += 1;
        }
        if !self.set_pso {
            s.pso = None;
        }
    }

    pub fn dispatch_threads(&mut self, threads: [u32; 3], threads_per_group: [u32; 3]) {
        self.run(threads, threads_per_group, true);
    }

    pub fn dispatch_threadgroups(&mut self, groups: [u32; 3], threads_per_group: [u32; 3]) {
        self.run(groups, threads_per_group, false);
    }

    fn run(&mut self, grid: [u32; 3], tpg: [u32; 3], threads: bool) {
        if self.fresh {
            self.prune();
        }
        let dev = self.cb.dev.0.raw;
        if let Err(e) = self.s.dispatch(dev, grid, tpg, threads) {
            self.fail(e);
        }
    }

    pub fn end_encoding(self) {}

    fn fail(&mut self, e: Error) {
        if self.cb.error.is_none() {
            eprintln!("relish-metal: dispatch failed: {e}");
            self.cb.error = Some(e.to_string());
        }
    }

}

/// A texture, image or sampler binding: sent to gallium when it differs from what gallium holds.
#[allow(clippy::too_many_arguments)]
fn apply_texture_binding(
    dev: *mut rg_device,
    b: &rg_binding,
    source: &Source,
    textures: &BTreeMap<u32, Texture>,
    samplers: &BTreeMap<u32, SamplerState>,
    applied_tex: &mut Vec<Option<(Texture, i32)>>,
    applied_img: &mut Vec<Option<(Texture, u32)>>,
    applied_smp: &mut Vec<Option<Rc<SamplerCso>>>,
) -> Result<()> {
        let idx = b.index as usize;
        let texture = |slot: u32| -> Result<Texture> {
            match textures.get(&slot) {
                Some(t) => Ok(t.clone()),
                None => Err(format!("the kernel reads texture slot {slot}, which is unbound").into()),
            }
        };
        let sampler = |slot: u32| -> Result<SamplerState> {
            match samplers.get(&slot) {
                Some(t) => Ok(t.clone()),
                None => Err(format!("the kernel uses sampler slot {slot}, which is unbound").into()),
            }
        };
        let (view, smp) = match source {
            Source::Texture { slot, level } => (Some((texture(*slot)?, *level)), None),
            Source::Combined { tex, level, smp, key } => (Some((texture(*tex)?, *level)), Some(sampler(*smp)?.cso(*key)?)),
            Source::Sampler { slot, key } => (None, Some(sampler(*slot)?.cso(*key)?)),
            Source::Image { slot, level } => {
                let t = texture(*slot)?;
                if applied_img.len() <= idx {
                    applied_img.resize(idx + 1, None);
                }
                if applied_img[idx].as_ref() != Some(&(t.clone(), *level)) {
                    unsafe { rg_set_image(dev, b.index, t.0.raw, *level) };
                    applied_img[idx] = Some((t, *level));
                }
                return Ok(());
            }
            Source::Buffer { .. } => unreachable!(),
        };
        if let Some((t, level)) = view {
            if applied_tex.len() <= idx {
                applied_tex.resize(idx + 1, None);
            }
            if applied_tex[idx].as_ref() != Some(&(t.clone(), level)) {
                unsafe { rg_set_texture(dev, b.index, t.0.raw, level) };
                applied_tex[idx] = Some((t, level));
            }
        }
        if let Some(c) = smp {
            if applied_smp.len() <= idx {
                applied_smp.resize(idx + 1, None);
            }
            if !applied_smp[idx].as_ref().is_some_and(|a| Rc::ptr_eq(a, &c)) {
                unsafe { rg_set_sampler(dev, b.index, c.raw) };
                applied_smp[idx] = Some(c);
            }
        }
        Ok(())
}

impl EncState {
    fn state(&self) -> BindState {
        let mut state = BindState::default();
        state.stages.insert(Stage::Kernel, self.table.clone());
        state
    }

    fn dispatch(&mut self, dev: *mut rg_device, grid: [u32; 3], tpg: [u32; 3], threads: bool) -> Result<()> {
        let pso = self.pso.clone().ok_or("dispatch without a compute pipeline state")?;

        // the plan: memoized per shape, the shape recomputed only after a bind
        let cached = match &self.plan {
            Some((g, p, e)) if *g == self.gen && std::ptr::eq(*p, Rc::as_ptr(&pso.0)) => Some(e.clone()),
            _ => None,
        };
        let plan = match cached {
            Some(e) => e,
            None => {
                if self.shape.as_ref().map(|s| s.0) != Some(self.gen) {
                    let shape = self.state().shape();
                    self.shape = Some((self.gen, shape));
                }
                let entry = pso.plan_for(&self.shape.as_ref().unwrap().1)?;
                self.plan = Some((self.gen, Rc::as_ptr(&pso.0), entry.clone()));
                entry
            }
        };

        // the instantiation: reused while nothing it reads changed
        let key = (grid, tpg);
        let reuse = self.last.as_ref().is_some_and(|l| {
            l.gen == self.gen && std::ptr::eq(l.plan, Rc::as_ptr(&plan)) && l.dispatch == key
        });
        if !reuse {
            let dispatch = if threads {
                Dispatch::Threads { threads: grid, threads_per_group: tpg }
            } else {
                Dispatch::Threadgroups { groups: grid, threads_per_group: tpg }
            };
            let commands = plan.plan.instantiate_dispatch(&self.state(), &dispatch)?;
            if !commands.push_holes.is_empty() || commands.root_table.is_some() || !commands.descriptor_bytes.is_empty() {
                return Err("the dispatch needs device addresses, a root table or argument tables (not handled yet)".into());
            }
            let mut regions = Vec::new();
            for r in &commands.regions {
                if r.indirect.is_some() {
                    return Err("indirect dispatch (not handled yet)".into());
                }
                let state = pso.state_for(&plan, &r.specialization)?;
                let mut push = vec![0u8; pso.0.push_size as usize];
                for p in &r.push_constants {
                    let end = (p.offset as usize + p.bytes.len()).min(push.len());
                    push[p.offset as usize..end].copy_from_slice(&p.bytes[..end - p.offset as usize]);
                }
                regions.push((state, push));
            }
            let mut ranges = Vec::new();
            for b in &plan.bindings {
                let r = commands
                    .descriptor_ranges
                    .iter()
                    .find(|r| r.set == b.set && r.binding == b.binding)
                    .map(|r| (r.range.offset, r.range.range))
                    .unwrap_or((0, 0));
                ranges.push(r);
            }
            self.last = Some(LastDispatch { gen: self.gen, plan: Rc::as_ptr(&plan), dispatch: key, commands, regions, ranges });
        }
        let last = self.last.as_ref().unwrap();

        // bindings: only what changed goes to gallium
        for (i, b) in plan.bindings.iter().enumerate() {
            let (slot, inline) = match &plan.sources[i] {
                Source::Buffer { slot, inline } => (*slot, *inline),
                other => {
                    apply_texture_binding(
                        dev,
                        b,
                        other,
                        &self.textures,
                        &self.samplers,
                        &mut self.applied_tex,
                        &mut self.applied_img,
                        &mut self.applied_smp,
                    )?;
                    continue;
                }
            };
            let (offset, range) = last.ranges[i];
            match (self.bound.get(&slot), inline) {
                (Some(Bound::Bytes(bytes)), true) if !b.uniform => {
                    // storage-buffer bytes: a new upload every dispatch (the shader may read any of it)
                    unsafe { rg_set_ssbo_bytes(dev, b.index, bytes.as_ptr().cast(), bytes.len() as u32) };
                    let idx = b.index as usize;
                    if self.applied_ssbo.len() > idx {
                        self.applied_ssbo[idx] = None;
                    }
                }
                (Some(Bound::Bytes(bytes)), true) => {
                    let idx = b.index as usize;
                    if self.applied_cbuf.len() <= idx {
                        self.applied_cbuf.resize_with(idx + 1, || AppliedCbuf::None);
                    }
                    let want = range.max(bytes.len() as u64) as usize;
                    let same = matches!(&self.applied_cbuf[idx], AppliedCbuf::Bytes(a) if a.len() == want && a[..bytes.len()] == bytes[..]);
                    if !same {
                        let mut padded = bytes.clone();
                        padded.resize(want, 0);
                        unsafe { rg_set_cbuf_bytes(dev, b.index, padded.as_ptr().cast(), padded.len() as u32) };
                        self.applied_cbuf[idx] = AppliedCbuf::Bytes(padded);
                    }
                }
                (Some(Bound::Buffer(buf, _)), false) => {
                    let raw = buf.0.raw;
                    if b.uniform {
                        let idx = b.index as usize;
                        if self.applied_cbuf.len() <= idx {
                            self.applied_cbuf.resize_with(idx + 1, || AppliedCbuf::None);
                        }
                        let want = AppliedCbuf::Buffer(buf.clone(), offset, range);
                        if self.applied_cbuf[idx] != want {
                            unsafe { rg_set_cbuf(dev, b.index, raw, offset, range) };
                            self.applied_cbuf[idx] = want;
                        }
                    } else {
                        let idx = b.index as usize;
                        if self.applied_ssbo.len() <= idx {
                            self.applied_ssbo.resize(idx + 1, None);
                        }
                        let same = matches!(&self.applied_ssbo[idx], Some((a, o, r)) if a == buf && *o == offset && *r == range);
                        if !same {
                            unsafe { rg_set_ssbo(dev, b.index, raw, offset, range, true) };
                            self.applied_ssbo[idx] = Some((buf.clone(), offset, range));
                        }
                    }
                }
                (None, _) => return Err(format!("the kernel reads buffer slot {slot}, which is unbound").into()),
                _ => return Err(format!("slot {slot}: the plan and the binding disagree on setBytes").into()),
            }
        }

        // regions: compute state, push constants (constant buffer 0), launch
        for (r, (state, push)) in last.commands.regions.iter().zip(&last.regions) {
            if !self.applied_state.as_ref().is_some_and(|a| Rc::ptr_eq(a, state)) {
                unsafe { rg_bind_compute(dev, state.raw) };
                self.applied_state = Some(state.clone());
            }
            if !push.is_empty() && self.push != *push {
                unsafe { rg_set_cbuf_bytes(dev, 0, push.as_ptr().cast(), push.len() as u32) };
                self.push.clone_from(push);
            }
            unsafe { rg_dispatch(dev, r.group_count.as_ptr(), state.block.as_ptr()) };
        }
        Ok(())
    }
}

/// Metal's blit encoder for buffers. Each call goes straight to gallium (the a6xx 2D engine); freedreno orders it
/// against dispatches on the same buffers. Ranges are checked as Metal's validation layer would: a bad one fails the
/// command buffer instead of reaching the GPU.
pub struct BlitCommandEncoder<'a> {
    cb: &'a mut CommandBuffer,
}

impl BlitCommandEncoder<'_> {
    /// `copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:`
    pub fn copy_from_buffer(&mut self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        if src_offset.checked_add(size).is_none_or(|e| e > src.0.length)
            || dst_offset.checked_add(size).is_none_or(|e| e > dst.0.length)
        {
            self.fail(format!("copy of {size} bytes from {src_offset} to {dst_offset} is out of range"));
            return;
        }
        if Rc::ptr_eq(&src.0, &dst.0) && src_offset < dst_offset + size && dst_offset < src_offset + size {
            self.fail("copy within one buffer with overlapping ranges (Metal does not allow it)".into());
            return;
        }
        unsafe { rg_copy_buffer(self.cb.dev.0.raw, src.0.raw, src_offset, dst.0.raw, dst_offset, size) }
    }

    /// `copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:`
    #[allow(clippy::too_many_arguments)]
    pub fn copy_from_texture(
        &mut self,
        src: &Texture,
        src_slice: u32,
        src_level: u32,
        src_origin: [u32; 3],
        size: [u32; 3],
        dst: &Texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: [u32; 3],
    ) {
        let r = src
            .check(src_level, src_slice, &Region { origin: src_origin, size })
            .and_then(|_| dst.check(dst_level, dst_slice, &Region { origin: dst_origin, size }))
            .and_then(|_| {
                if src.0.bytes_per_pixel != dst.0.bytes_per_pixel {
                    Err("texture copy between formats of different sizes".into())
                } else {
                    Ok(())
                }
            });
        if let Err(e) = r {
            self.fail(e.to_string());
            return;
        }
        unsafe {
            rg_copy_texture(
                self.cb.dev.0.raw,
                src.0.raw,
                src_slice,
                src_level,
                src_origin.as_ptr(),
                size.as_ptr(),
                dst.0.raw,
                dst_slice,
                dst_level,
                dst_origin.as_ptr(),
            )
        }
    }

    /// `fillBuffer:range:value:`
    pub fn fill_buffer(&mut self, buffer: &Buffer, range: std::ops::Range<u64>, value: u8) {
        if range.start > range.end || range.end > buffer.0.length {
            self.fail(format!("fill of {range:?} is out of range"));
            return;
        }
        unsafe { rg_fill_buffer(self.cb.dev.0.raw, buffer.0.raw, range.start, range.end - range.start, value) }
    }

    pub fn end_encoding(self) {}

    fn fail(&mut self, e: String) {
        if self.cb.error.is_none() {
            eprintln!("relish-metal: blit failed: {e}");
            self.cb.error = Some(e);
        }
    }
}
