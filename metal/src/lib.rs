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
// 350: relish's shared objects counted atomically (Arc, under the old name): the encode thread records Core
// Animation's calls (cloning the textures, buffers and pipelines they name) without the driver lock while the replay
// thread replays under it (nmb.rs entry_split). Their other state is still only touched under the lock.
use std::sync::Arc as Rc;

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
    // color formats the Vulkan 1.2 floor leaves out (or lists for vertex buffers only) that freedreno samples, filters,
    // renders and blends on the a6xx (relish_gallium.c mtl_format; RGBA16Unorm draws were refused: WindowServer,
    // 2026-12-11 "needs Format { VK_FORMAT_R16G16B16A16_UNORM, SampledImage }")
    let color = vk::FormatFeatureFlags2::SAMPLED_IMAGE
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags2::COLOR_ATTACHMENT
        | vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND
        | vk::FormatFeatureFlags2::BLIT_SRC
        | vk::FormatFeatureFlags2::BLIT_DST
        | vk::FormatFeatureFlags2::TRANSFER_SRC
        | vk::FormatFeatureFlags2::TRANSFER_DST;
    for fmt in [
        vk::Format::R8_SRGB,
        vk::Format::R8G8_SRGB,
        vk::Format::R16_UNORM,
        vk::Format::R16_SNORM,
        vk::Format::R16G16_UNORM,
        vk::Format::R16G16_SNORM,
        vk::Format::R16G16B16A16_UNORM,
        vk::Format::R16G16B16A16_SNORM,
        vk::Format::B5G6R5_UNORM_PACK16,
        // OpenGL ES's 5_5_5_1 and 4_4_4_4 textures (A1BGR5Unorm, ABGR4Unorm)
        vk::Format::R5G5B5A1_UNORM_PACK16,
        vk::Format::R4G4B4A4_UNORM_PACK16,
        vk::Format::A2R10G10B10_UNORM_PACK32,
        // RG32Float with blending: Core Animation's path and mask pipelines render it (ControlCenter,
        // com.apple.dock.extra, 2026-12-12: "needs Format { VK_FORMAT_R32G32_SFLOAT, ColorAttachmentBlend }")
        vk::Format::R32G32_SFLOAT,
        // R32Float and RGBA32Float the same: iOS 27's backboardd blends into an R32Float attachment (color 2 of a
        // render pipeline; "needs Format { VK_FORMAT_R32_SFLOAT, ColorAttachmentBlend }", a crash loop, 2026-12-13).
        // freedreno blends every format that is not pure integer (fd6_screen.cc PIPE_BIND_BLENDABLE), as Turnip says.
        vk::Format::R32_SFLOAT,
        vk::Format::R32G32B32A32_SFLOAT,
        // 358: RG11B10Float renders and blends on the a6xx (PIPE_FORMAT_R11G11B10_FLOAT, mtl_format 92); games draw
        // into it (Cut the Rope, 2026-12-20: "needs Format { VK_FORMAT_B10G11R11_UFLOAT_PACK32, ColorAttachment }")
        vk::Format::B10G11R11_UFLOAT_PACK32,
    ] {
        let p = d.formats.formats.entry(fmt).or_insert_with(FormatProperties::default);
        p.optimal_tiling |= color;
    }
    // block-compressed formats the a6xx samples and filters (relish_gallium.c mtl_format: ASTC LDR, ETC2 / EAC); not
    // render targets. iOS 27's backboardd samples ASTC 4x4 ("needs Format { VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
    // SampledImage }", 2026-12-13).
    let compressed = vk::FormatFeatureFlags2::SAMPLED_IMAGE
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags2::TRANSFER_SRC
        | vk::FormatFeatureFlags2::TRANSFER_DST;
    for fmt in [
        vk::Format::ETC2_R8G8B8_UNORM_BLOCK,
        vk::Format::ETC2_R8G8B8_SRGB_BLOCK,
        vk::Format::ETC2_R8G8B8A1_UNORM_BLOCK,
        vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK,
        vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK,
        vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK,
        vk::Format::EAC_R11_UNORM_BLOCK,
        vk::Format::EAC_R11_SNORM_BLOCK,
        vk::Format::EAC_R11G11_UNORM_BLOCK,
        vk::Format::EAC_R11G11_SNORM_BLOCK,
        vk::Format::ASTC_4X4_UNORM_BLOCK,
        vk::Format::ASTC_4X4_SRGB_BLOCK,
        vk::Format::ASTC_5X4_UNORM_BLOCK,
        vk::Format::ASTC_5X4_SRGB_BLOCK,
        vk::Format::ASTC_5X5_UNORM_BLOCK,
        vk::Format::ASTC_5X5_SRGB_BLOCK,
        vk::Format::ASTC_6X5_UNORM_BLOCK,
        vk::Format::ASTC_6X5_SRGB_BLOCK,
        vk::Format::ASTC_6X6_UNORM_BLOCK,
        vk::Format::ASTC_6X6_SRGB_BLOCK,
        vk::Format::ASTC_8X5_UNORM_BLOCK,
        vk::Format::ASTC_8X5_SRGB_BLOCK,
        vk::Format::ASTC_8X6_UNORM_BLOCK,
        vk::Format::ASTC_8X6_SRGB_BLOCK,
        vk::Format::ASTC_8X8_UNORM_BLOCK,
        vk::Format::ASTC_8X8_SRGB_BLOCK,
        vk::Format::ASTC_10X5_UNORM_BLOCK,
        vk::Format::ASTC_10X5_SRGB_BLOCK,
        vk::Format::ASTC_10X6_UNORM_BLOCK,
        vk::Format::ASTC_10X6_SRGB_BLOCK,
        vk::Format::ASTC_10X8_UNORM_BLOCK,
        vk::Format::ASTC_10X8_SRGB_BLOCK,
        vk::Format::ASTC_10X10_UNORM_BLOCK,
        vk::Format::ASTC_10X10_SRGB_BLOCK,
        vk::Format::ASTC_12X10_UNORM_BLOCK,
        vk::Format::ASTC_12X10_SRGB_BLOCK,
        vk::Format::ASTC_12X12_UNORM_BLOCK,
        vk::Format::ASTC_12X12_SRGB_BLOCK,
    ] {
        let p = d.formats.formats.entry(fmt).or_insert_with(FormatProperties::default);
        p.optimal_tiling |= compressed;
    }
    // linear filtering of 32-bit float textures: the a6xx filters them (Turnip reports it, and the stock plugin answers
    // supports32BitFloatFiltering yes); the Vulkan 1.2 floor lists them sampled but not filtered. Core Animation's glass
    // reads its backdrop statistics (sum_rgba_rows/columns into RGBA32Float) filtered when the device says it can.
    for fmt in [vk::Format::R32_SFLOAT, vk::Format::R32G32_SFLOAT, vk::Format::R32G32B32A32_SFLOAT] {
        let p = d.formats.formats.entry(fmt).or_insert_with(FormatProperties::default);
        p.optimal_tiling |= vk::FormatFeatureFlags2::SAMPLED_IMAGE | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR;
    }
    // anisotropic filtering: the a6xx filters up to 16 samples (freedreno's sampler state, rg_sampler_create clamps to
    // 16); the Vulkan 1.2 floor has none, and metal2vulkan refused every sampler of maxAnisotropy > 1 (WindowServer,
    // 2026-12-11: "Unsupported { feature: SamplerAnisotropy }")
    d.features.insert(metal2vulkan::device::VkFeature::SamplerAnisotropy);
    // multiple viewports: the a6xx takes 16 (gallium's max_viewports; rg_set_viewport_index, nmb_render_set_viewports)
    // and a shader's [[viewport_array_index]] picks one, as the stock plugin reports (maxViewportCount 16, 2026-12-13)
    d.features.insert(metal2vulkan::device::VkFeature::MultiViewport);
    d.features.insert(metal2vulkan::device::VkFeature::ShaderOutputViewportIndex);
    // read-write textures (Metal's tier 2, as the stock plugin reports): the formats of both tiers as storage images,
    // which freedreno's ir3 reads and writes with a declared format on the a6xx (isam/ldib/stib; gallium's
    // is_format_supported(PIPE_BIND_SHADER_IMAGE) takes each). metal2vulkan derives the tier from these
    // (MetalDeviceProperties::read_write_texture_tier) and nmb_device_answer answers it (2026-12-13).
    for fmt in [
        vk::Format::R32_SFLOAT,
        vk::Format::R32_UINT,
        vk::Format::R32_SINT,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::Format::R32G32B32A32_UINT,
        vk::Format::R32G32B32A32_SINT,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R16G16B16A16_UINT,
        vk::Format::R16G16B16A16_SINT,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8B8A8_UINT,
        vk::Format::R8G8B8A8_SINT,
        vk::Format::R16_SFLOAT,
        vk::Format::R16_UINT,
        vk::Format::R16_SINT,
        vk::Format::R8_UNORM,
        vk::Format::R8_UINT,
        vk::Format::R8_SINT,
    ] {
        let p = d.formats.formats.entry(fmt).or_insert_with(FormatProperties::default);
        p.optimal_tiling |= vk::FormatFeatureFlags2::STORAGE_IMAGE;
    }
    // per-attachment blend state (gallium's independent_blend_enable, which rg_render_state_create always sets) and
    // framebuffer fetch: metal2vulkan reads [[color(n)]] from an input attachment under rasterization-order access,
    // which relish-gallium turns into freedreno's own framebuffer fetch (lower_input_attachments). Without them
    // metal2vulkan refused Core Animation's blend-mode and filter pipelines (com.apple.dock.extra, 2026-12-12:
    // "unsupported: FramebufferFetch", "unsupported: IndependentBlending").
    d.features.insert(metal2vulkan::device::VkFeature::IndependentBlend);
    d.extensions.insert(metal2vulkan::device::VkExtension::ExtRasterizationOrderAttachmentAccess);
    d.features.insert(metal2vulkan::device::VkFeature::RasterizationOrderColorAttachmentAccess);
    // 370: texel offsets a shader works out (Metal's sample/gather with an int2 offset): the a6xx takes them in registers (ir3's
    // has_off, Turnip's shaderImageGatherExtended and maintenance8, its limits below). Refused, Metal Performance Shaders'
    // lanczosVerticalUpScale did not build and MPS aborts: cameracaptured died and began again every minute (2026-12-24).
    d.features.insert(metal2vulkan::device::VkFeature::ShaderImageGatherExtended);
    d.extensions.insert(metal2vulkan::device::VkExtension::KhrMaintenance8);
    d.features.insert(metal2vulkan::device::VkFeature::Maintenance8);
    d.limits.min_texel_offset = -16;
    d.limits.max_texel_offset = 15;
    d.limits.min_texel_gather_offset = -32;
    d.limits.max_texel_gather_offset = 31;
    // 370: the other formats Metal lets a shader write (iOS's photo processing: RG16Float, "needs Format { VK_FORMAT_R16G16_SFLOAT,
    // StorageImage }"), as Turnip's shaderStorageImageExtendedFormats; and 16 written textures a stage, not the floor's 4
    // (gallium's a6xx has 24)
    for fmt in [
        vk::Format::R16G16_SFLOAT,
        vk::Format::R16G16_UNORM,
        vk::Format::R16G16_SNORM,
        vk::Format::R16G16_UINT,
        vk::Format::R16G16_SINT,
        vk::Format::R8G8_UNORM,
        vk::Format::R8G8_SNORM,
        vk::Format::R8G8_UINT,
        vk::Format::R8G8_SINT,
        vk::Format::R8_SNORM,
        vk::Format::R16_UNORM,
        vk::Format::R16_SNORM,
        vk::Format::R16G16B16A16_UNORM,
        vk::Format::R16G16B16A16_SNORM,
        vk::Format::R32G32_SFLOAT,
        vk::Format::R32G32_UINT,
        vk::Format::R32G32_SINT,
        vk::Format::B10G11R11_UFLOAT_PACK32,
        vk::Format::A2B10G10R10_UNORM_PACK32,
    ] {
        let p = d.formats.formats.entry(fmt).or_insert_with(FormatProperties::default);
        p.optimal_tiling |= vk::FormatFeatureFlags2::STORAGE_IMAGE;
    }
    d.limits.max_per_stage_descriptor_storage_images = d.limits.max_per_stage_descriptor_storage_images.max(16);
    d.limits.max_sampler_anisotropy_bits = 16f32.to_bits();
    // storage buffers per stage: gallium freedreno's a6xx takes 24 (freedreno_screen.c max_shader_buffers); the floor's
    // 4 refused a shader with 5 (replayd, 2026-12-12)
    d.limits.max_per_stage_descriptor_storage_buffers = d.limits.max_per_stage_descriptor_storage_buffers.max(24);
    // compute threadgroups: gallium freedreno's a6xx runs 1024 threads a group (freedreno_screen.c max_threads_per_block,
    // Turnip's maxComputeWorkGroupInvocations) and 32 KB of shared memory; the floor's 128 refused Core Image kernels of
    // 1024 (iconservicesagent, 2026-12-12: "MaxComputeWorkGroupInvocations, required: 1024, available: 128")
    d.limits.max_compute_work_group_invocations = d.limits.max_compute_work_group_invocations.max(1024);
    for (i, m) in [1024u32, 1024, 64].into_iter().enumerate() {
        d.limits.max_compute_work_group_size[i] = d.limits.max_compute_work_group_size[i].max(m);
    }
    d.limits.max_compute_shared_memory_size = d.limits.max_compute_shared_memory_size.max(32768);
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
    /// gallium sampler states of the pipelines' constexpr (immutable) samplers, one per distinct description
    fixed_samplers: RefCell<Vec<(vk::SamplerDesc, *mut rg_sampler)>>,
    /// compiled render shaders shared by every pipeline of the same code (render::Shaders)
    shaders: RefCell<HashMap<u64, Rc<render::Shaders>>>,
    /// 384: the AIR frontend's shaders of every pipeline made without metal2vulkan, by OwnAsk's key: a game makes the same
    /// functions into many pipelines that differ in blending or formats
    own_shaders: RefCell<HashMap<u64, Rc<render::AirNative>>>,
    /// metal2vulkan's neutral images (a slot the shader declares and nothing is bound at): one zero-filled 1x1 texture
    /// per Metal pixel format, made on first use
    neutral: RefCell<Vec<(u32, *mut rg_texture)>>,
    /// The shared immutable table used by emulated sRGB fragment writes.
    color_write_table: Cell<*mut rg_buffer>,
    /// 335: textures of their own (not views, not over a buffer) nothing holds any more, kept for the next texture of
    /// the same description (TexturePool)
    tex_pool: std::sync::Mutex<TexturePool>,
    /// 373: the kernel that turns a YCbCr surface into RGB (Texture::ycbcr_gpu), made at its first use; Some(null): it
    /// could not be made, and the CPU converts
    ycbcr_kernel: Cell<Option<*mut rg_compute>>,
    /// 374: the same for 8-bit 4:2:0 (ycbcr420.comp), a word of the surface at a time
    ycbcr420_kernel: Cell<Option<*mut rg_compute>>,
}

/// 335: released textures kept for reuse (Device::new_texture takes one of the same description before making one).
/// Core Animation makes and drops its transient textures every frame: each new one was a kernel BoAlloc + BoMap (up
/// to 38 ms; 729 BoAlloc per 10 s in backboardd's switcher) and each drop a BoFree and freedreno's sampler-view
/// teardown (kern.sweet_profile 334: new_texture 218, sampler-view invalidation ~320 of backboardd's samples). A new
/// texture's contents are undefined in Metal, so a reused one keeps the old ones. At most 48 textures or 96 MB; one
/// unused for 3 s is destroyed. /var/local/relish-nmb-no-texture-pool: every texture new, as before.
/// 341: up to 160 textures or 192 MB (48 / 96 MB from 335: in backboardd's switcher 1,939 textures were put back per
/// 10 s and 133 reused, pull340.txt; `evicted`: the keys of the last 256 dropped for room, to count the misses a larger
/// pool would have served)
#[derive(Default)]
struct TexturePool {
    free: Vec<(TexPoolKey, *mut rg_texture, u64, std::time::Instant)>,
    bytes: u64,
    evicted: std::collections::VecDeque<TexPoolKey>,
}

const TEX_POOL_MAX: usize = 160;
const TEX_POOL_BYTES: u64 = 192 << 20;

type TexPoolKey = (u32, u32, u32, u32, u32, u32, u32, u32, u32);

fn tex_pool_key(d: &TextureDescriptor) -> TexPoolKey {
    (d.texture_type.rg_type(), d.pixel_format, d.width, d.height, d.depth, d.array_length, d.mipmap_level_count, d.usage, d.sample_count.max(1))
}

/// 335: texture pool hits, misses and textures put back, these 10 s (the frametimes replay line)
/// 341: [3] the misses whose description was evicted for room before
pub(crate) static TEX_POOL_STATS: std::sync::Mutex<[u64; 4]> = std::sync::Mutex::new([0; 4]);

impl DeviceInner {
    /// The pool's textures unused for 3 s, taken out of it (the caller destroys them once it has let the pool go).
    fn tex_pool_expired(pool: &mut TexturePool, gone: &mut Vec<*mut rg_texture>) {
        let now = std::time::Instant::now();
        let mut i = 0;
        while i < pool.free.len() {
            if now.duration_since(pool.free[i].3).as_secs() >= 3 {
                let (_, raw, bytes, _) = pool.free.swap_remove(i);
                pool.bytes -= bytes;
                gone.push(raw);
            } else {
                i += 1;
            }
        }
    }

    /// 389: without the driver lock too, so it destroys nothing (tex_pool_put does, always under it)
    fn tex_pool_take(&self, d: &TextureDescriptor) -> Option<*mut rg_texture> {
        if crate::nmb::runtime_flag("no-texture-pool") {
            return None;
        }
        let mut pool = self.tex_pool.lock().unwrap_or_else(|e| e.into_inner());
        let key = tex_pool_key(d);
        let mut st = TEX_POOL_STATS.lock().unwrap_or_else(|e| e.into_inner());
        match pool.free.iter().rposition(|e| e.0 == key) {
            Some(i) => {
                let (_, raw, bytes, _) = pool.free.remove(i);
                pool.bytes -= bytes;
                st[0] += 1;
                Some(raw)
            }
            None => {
                st[1] += 1;
                if pool.evicted.contains(&key) {
                    st[3] += 1;
                }
                None
            }
        }
    }

    /// true: kept (the caller does not destroy it). Under the driver lock: destroys what the pool lets go.
    fn tex_pool_put(&self, d: &TextureDescriptor, raw: *mut rg_texture, bytes: u64) -> bool {
        if crate::nmb::runtime_flag("no-texture-pool") || bytes > 32 << 20 {
            return false;
        }
        let mut gone = Vec::new();
        let mut pool = self.tex_pool.lock().unwrap_or_else(|e| e.into_inner());
        Self::tex_pool_expired(&mut pool, &mut gone);
        while !pool.free.is_empty() && (pool.free.len() >= TEX_POOL_MAX || pool.bytes + bytes > TEX_POOL_BYTES) {
            let (k, old, b, _) = pool.free.remove(0);
            pool.bytes -= b;
            if pool.evicted.len() >= 256 {
                pool.evicted.pop_front();
            }
            pool.evicted.push_back(k);
            gone.push(old);
        }
        pool.free.push((tex_pool_key(d), raw, bytes, std::time::Instant::now()));
        pool.bytes += bytes;
        drop(pool);
        for old in gone {
            unsafe { rg_texture_destroy(self.raw, old) };
        }
        TEX_POOL_STATS.lock().unwrap_or_else(|e| e.into_inner())[2] += 1;
        true
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        self.shaders.borrow_mut().clear();
        self.own_shaders.borrow_mut().clear();
        for (_, raw) in self.neutral.borrow_mut().drain(..) {
            unsafe { rg_texture_destroy(self.raw, raw) };
        }
        for (_, raw) in self.fixed_samplers.borrow_mut().drain(..) {
            unsafe { rg_sampler_destroy(self.raw, raw) };
        }
        for (_, raw, _, _) in self.tex_pool.lock().unwrap_or_else(|e| e.into_inner()).free.drain(..) {
            unsafe { rg_texture_destroy(self.raw, raw) };
        }
        let color_write_table = self.color_write_table.replace(std::ptr::null_mut());
        if !color_write_table.is_null() {
            unsafe { rg_buffer_destroy(self.raw, color_write_table) };
        }
        for cs in [self.ycbcr_kernel.take(), self.ycbcr420_kernel.take()].into_iter().flatten().filter(|c| !c.is_null()) {
            unsafe { rg_compute_destroy(self.raw, cs) };
        }
        unsafe { rg_device_destroy(self.raw) }
    }
}

impl DeviceInner {
    /// 373: a YCbCr kernel (ycbcr.comp; 374: ycbcr420.comp), null where it cannot be made
    fn ycbcr_kernel(&self, words420: bool) -> *mut rg_compute {
        let slot = if words420 { &self.ycbcr420_kernel } else { &self.ycbcr_kernel };
        if let Some(cs) = slot.get() {
            return cs;
        }
        let code: &[u8] = if words420 { include_bytes!("ycbcr420.spv") } else { include_bytes!("ycbcr.spv") };
        let words: Vec<u32> = code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let bindings = [
            rg_binding { set: 0, binding: 0, index: 0, uniform: false, kind: RG_BIND_BUFFER },
            rg_binding { set: 0, binding: 1, index: 0, uniform: false, kind: RG_BIND_IMAGE },
        ];
        let cs = unsafe { rg_compute_create(self.raw, words.as_ptr(), words.len() as u32, c"main".as_ptr(), std::ptr::null(), 0, bindings.as_ptr(), 2) };
        let what = if words420 { "8-bit 4:2:0 YCbCr" } else { "YCbCr" };
        nmb::note(&format!("{what} pictures: {}", if cs.is_null() { "no GPU kernel" } else { "converted by the GPU" }));
        slot.set(Some(cs));
        cs
    }
    fn color_write_table(&self) -> Result<*mut rg_buffer> {
        let cached = self.color_write_table.get();
        if !cached.is_null() {
            return Ok(cached);
        }

        let bytes = metal2vulkan::bind::color_write_table();
        let raw = unsafe { rg_buffer_create(self.raw, bytes.len() as u64) };
        if raw.is_null() {
            return Err(format!(
                "cannot allocate the {}-byte sRGB color-write table",
                bytes.len()
            )
            .into());
        }
        let contents = unsafe { rg_buffer_contents(raw) }.cast::<u8>();
        if contents.is_null() {
            unsafe { rg_buffer_destroy(self.raw, raw) };
            return Err("cannot map the sRGB color-write table".into());
        }
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, bytes.len()) };
        self.color_write_table.set(raw);
        Ok(raw)
    }
}

/// A gallium sampler state for a Vulkan sampler description (metal2vulkan's mapping of a Metal sampler).
fn make_sampler(dev: *mut rg_device, v: &vk::SamplerDesc, unnormalized: bool) -> Result<*mut rg_sampler> {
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
        unnormalized: unnormalized as u32,
    };
    let raw = unsafe { rg_sampler_create(dev, &d) };
    if raw.is_null() {
        return Err("gallium could not make the sampler state".into());
    }
    Ok(raw)
}

/// The gallium sampler state of a pipeline's constexpr sampler (the layout's immutable sampler), made once a device.
fn fixed_sampler(dev: &DeviceInner, v: &vk::SamplerDesc) -> Result<*mut rg_sampler> {
    let mut list = dev.fixed_samplers.borrow_mut();
    if let Some((_, raw)) = list.iter().find(|(d, _)| d == v) {
        return Ok(*raw);
    }
    let raw = make_sampler(dev.raw, v, false)?;
    list.push((*v, raw));
    Ok(raw)
}

/// The immutable sampler of binding `binding` of set `set` in `layout`'s sets (as gallium's sampler state), if any.
fn layout_fixed_sampler(dev: &DeviceInner, sets: &[metal2vulkan::pipeline::DescriptorSetLayout], set: u32, binding: u32) -> Result<Option<*mut rg_sampler>> {
    let v = sets
        .iter()
        .find(|s| s.set == set)
        .and_then(|s| s.bindings.iter().find(|b| b.binding == binding))
        .and_then(|b| b.immutable_sampler);
    v.map(|v| fixed_sampler(dev, &v)).transpose()
}

/// The zero-filled 1x1 texture standing in for metal2vulkan's neutral sampled image of `sampled` numeric type (RGBA8
/// unorm, uint or sint). Without it a draw whose shader declares a texture the app left unbound failed its whole
/// command buffer ("Neutral(Image { .. }) (not handled yet)": ControlCenter, com.apple.dock.extra, 2026-12-12).
fn neutral_texture(dev: &DeviceInner, n: &metal2vulkan::bind::NeutralResource) -> Result<*mut rg_texture> {
    use metal2vulkan::bind::NeutralResource;
    use metal2vulkan::pipeline::SampledType;
    let NeutralResource::Image { sampled_type, depth_compare: false, samples: 1, storage_format: None, .. } = n else {
        return Err(format!("a neutral {n:?} (not handled yet)").into());
    };
    let format = match sampled_type {
        SampledType::Float => 70, // RGBA8Unorm
        SampledType::Uint => 73,  // RGBA8Uint
        SampledType::Sint => 74,  // RGBA8Sint
        _ => return Err(format!("a neutral {n:?} (not handled yet)").into()),
    };
    if let Some((_, raw)) = dev.neutral.borrow().iter().find(|(f, _)| *f == format) {
        return Ok(*raw);
    }
    let raw = unsafe { rg_texture_create(dev.raw, format, TextureType::D2 as u32, 1, 1, 1, 1, 1, USAGE_SHADER_READ, 1) };
    if raw.is_null() {
        return Err(format!("no neutral texture of format {format}").into());
    }
    let zero = [0u8; 4];
    let (origin, size) = ([0u32; 3], [1u32, 1, 1]);
    unsafe { rg_texture_replace(dev.raw, raw, 0, 0, origin.as_ptr(), size.as_ptr(), zero.as_ptr().cast(), 4, 4) };
    dev.neutral.borrow_mut().push((format, raw));
    Ok(raw)
}

#[derive(Clone)]
pub struct Device(Rc<DeviceInner>);

/// The AIR64 slice of a universal ("fat") metallib, as macOS ships its system libraries (QuartzCore's default.metallib:
/// a Mach-O style fat header, big-endian, one slice per GPU family; AIR64 is CPU type 0x01000017); other bytes as they are.
fn air64_slice(bytes: &[u8]) -> Result<&[u8]> {
    const AIR64: u32 = 0x0100_0017;
    let be32 = |at: usize| bytes.get(at..at + 4).map(|w| u32::from_be_bytes([w[0], w[1], w[2], w[3]]));
    let be64 = |at: usize| bytes.get(at..at + 8).map(|w| u64::from_be_bytes(w.try_into().unwrap()));
    let wide = match be32(0) {
        Some(0xcafe_babe) => false,
        Some(0xcafe_babf) => true,
        _ => return Ok(bytes),
    };
    let count = be32(4).ok_or("a fat metallib cut short")? as usize;
    let entry = if wide { 32 } else { 20 };
    for i in 0..count.min(64) {
        let at = 8 + entry * i;
        if be32(at).ok_or("a fat metallib cut short")? != AIR64 {
            continue;
        }
        let (offset, size) = if wide {
            (be64(at + 8).ok_or("a fat metallib cut short")? as usize, be64(at + 16).ok_or("a fat metallib cut short")? as usize)
        } else {
            (be32(at + 8).ok_or("a fat metallib cut short")? as usize, be32(at + 12).ok_or("a fat metallib cut short")? as usize)
        };
        return bytes.get(offset..offset.checked_add(size).ok_or("a fat metallib slice out of range")?)
            .ok_or_else(|| "a fat metallib slice out of range".into());
    }
    Err("a fat metallib without an AIR64 slice".into())
}

/// What gallium states of the device (rg_device_limits), for Metal's device queries.
#[derive(Clone, Copy, Debug)]
pub struct DeviceLimits {
    pub max_texture_2d: u32,
    pub max_array_layers: u32,
    pub max_3d_levels: u32,
    pub max_render_targets: u32,
    pub max_viewports: u32,
    pub max_textures: u32,
    pub max_samplers: u32,
    pub max_buffers: u32,
    pub max_constant_buffers: u32,
    pub max_threads_per_threadgroup: u32,
    pub max_threadgroup_memory: u32,
    /// BGRA8 render targets of 2, 4 and 8 samples
    pub msaa: [bool; 3],
    pub depth24_stencil8: bool,
}

impl Device {
    /// What metal2vulkan derives of Metal's features from the device's profile (argument buffer and read-write texture
    /// tiers, simdgroup support, float filtering): the stock plugin answers the same queries from it.
    pub fn metal_properties(&self) -> &metal2vulkan::device::MetalDeviceProperties {
        self.0.m2v.metal_properties()
    }

    /// The device's limits as gallium states them.
    pub fn limits(&self) -> DeviceLimits {
        let mut v = [0u32; 15];
        unsafe { rg_device_limits(self.0.raw, v.as_mut_ptr()) };
        DeviceLimits {
            max_texture_2d: v[0],
            max_array_layers: v[1],
            max_3d_levels: v[2],
            max_render_targets: v[3],
            max_viewports: v[4],
            max_textures: v[5],
            max_samplers: v[6],
            max_buffers: v[7],
            max_constant_buffers: v[8],
            max_threads_per_threadgroup: v[9],
            max_threadgroup_memory: v[10],
            msaa: [v[11] != 0, v[12] != 0, v[13] != 0],
            depth24_stencil8: v[14] != 0,
        }
    }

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
        Ok(Device(Rc::new(DeviceInner {
            raw,
            m2v,
            next_buffer: Cell::new(1),
            ctx_owner: Cell::new(0),
            next_state: Cell::new(1),
            fixed_samplers: RefCell::new(Vec::new()),
            shaders: RefCell::new(HashMap::new()),
            own_shaders: RefCell::new(HashMap::new()),
            neutral: RefCell::new(Vec::new()),
            color_write_table: Cell::new(std::ptr::null_mut()),
            tex_pool: std::sync::Mutex::new(TexturePool::default()),
            ycbcr_kernel: Cell::new(None),
            ycbcr420_kernel: Cell::new(None),
        })))
    }

    pub fn name(&self) -> String {
        unsafe { CStr::from_ptr(rg_device_name(self.0.raw)) }.to_string_lossy().into_owned()
    }

    /// `newLibraryWithData:` for an `.air` file or a `.metallib`.
    pub fn new_library_with_data(&self, bytes: &[u8]) -> Result<Library> {
        let bytes = air64_slice(bytes)?;
        let lib = if bytes.starts_with(b"MTLB") { M2vLibrary::parse(bytes)? } else { M2vLibrary::from_air(bytes)? };
        Ok(Library { inner: lib, tag: 0 })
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
        let inner = BufferInner { dev: self.0.clone(), raw, contents, length, gpu_address: id << 32, imported: false, mirror: std::ptr::null_mut(), seed: Default::default() };
        inner.count(true);
        Ok(Buffer(Rc::new(inner)))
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
            // Memory the kernel cannot import (not 4K aligned: Core Image's small bitmaps, iconservicesagent
            // 2026-12-12, refused before and the icons with them): a buffer of the GPU's own that mirrors it, the
            // caller's bytes copied in at each commit that uses it and back once the GPU is done (Buffer::mirror_in,
            // mirror_out). `contents` stays the caller's pointer, as Metal's no-copy contract says.
            let raw = unsafe { rg_buffer_create(self.0.raw, length.max(1)) };
            if raw.is_null() {
                return Err(format!("cannot import {length} bytes at {pointer:p}, nor allocate a mirror of them").into());
            }
            let mirror = unsafe { rg_buffer_contents(raw) } as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(pointer, mirror, length as usize) };
            static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                crate::nmb::note(&format!("no-copy {length} bytes at {pointer:p} (not importable): a mirrored buffer"));
            }
            let id = self.0.next_buffer.get();
            self.0.next_buffer.set(id + 1);
            let inner = BufferInner { dev: self.0.clone(), raw, contents: pointer, length, gpu_address: id << 32, imported: false, mirror, seed: Default::default() };
            inner.count(true);
            return Ok(Buffer(Rc::new(inner)));
        }
        let id = self.0.next_buffer.get();
        self.0.next_buffer.set(id + 1);
        let inner = BufferInner { dev: self.0.clone(), raw, contents: pointer, length, gpu_address: id << 32, imported: true, mirror: std::ptr::null_mut(), seed: Default::default() };
        inner.count(true);
        Ok(Buffer(Rc::new(inner)))
    }

    /// `newComputePipelineStateWithFunction:` for `library`'s function `name`.
    pub fn new_compute_pipeline_state(&self, library: &Library, name: &str) -> Result<ComputePipelineState> {
        self.new_compute_pipeline_state_with(FunctionDescriptor::new(library.inner.function(name)?))
    }

    /// `newComputePipelineStateWithFunction:` for a function with its constant values.
    pub fn new_compute_pipeline_state_with(&self, function: FunctionDescriptor) -> Result<ComputePipelineState> {
        let ready = KernelReady::new(self.raw_device(), &function);
        self.new_compute_pipeline_state_ready(function, ready)
    }

    /// The same with the kernel made ready before (KernelReady, without the driver lock); None: metal2vulkan's to do.
    pub fn new_compute_pipeline_state_ready(&self, function: FunctionDescriptor, ready: Option<KernelReady>) -> Result<ComputePipelineState> {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(mut ready) = ready {
            let mut info: rg_air_cs_info = unsafe { std::mem::zeroed() };
            unsafe { rg_air_kernel_info(self.0.raw, ready.kernel, &mut info) };
            let mut states = HashMap::new();
            if !ready.state.is_null() {
                let state = Rc::new(ComputeState { dev: self.0.clone(), raw: std::mem::replace(&mut ready.state, std::ptr::null_mut()), block: [0; 3] });
                states.insert(([0; 3], 0, 0, [0; 4]), state);
            }
            let kernel = AirKernel { dev: self.0.clone(), raw: std::mem::replace(&mut ready.kernel, std::ptr::null_mut()), info, states: RefCell::new(states) };
            KERNEL_STATS[0].fetch_add(1, Relaxed);
            return Ok(ComputePipelineState(Rc::new(PipelineInner {
                dev: self.0.clone(),
                air: Some(kernel),
                air_off: Cell::new(false),
                m2v: std::cell::OnceCell::new(),
                plans: RefCell::new(HashMap::new()),
                function,
                variant: metal2vulkan::cache::VariantKey::new(),
                variants: RefCell::new(Vec::new()),
                variant_of: RefCell::new(HashMap::new()),
            })));
        }
        KERNEL_STATS[1].fetch_add(1, Relaxed);
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(function.clone()));
        let pipeline = m2v_cache::compute(&self.0.m2v, &descriptor)?;
        self.compute_state(pipeline, function, metal2vulkan::cache::VariantKey::new())
    }

    /// A compute pipeline state of a compiled pipeline, `variant` the key it was compiled under (empty: as created).
    fn compute_state(
        &self,
        pipeline: M2vPipeline,
        function: FunctionDescriptor,
        variant: metal2vulkan::cache::VariantKey,
    ) -> Result<ComputePipelineState> {
        let m2v = std::cell::OnceCell::new();
        let _ = m2v.set(M2vKernel::new(pipeline)?);
        Ok(ComputePipelineState(Rc::new(PipelineInner {
            dev: self.0.clone(),
            air: None,
            air_off: Cell::new(true),
            m2v,
            plans: RefCell::new(HashMap::new()),
            function,
            variant,
            variants: RefCell::new(Vec::new()),
            variant_of: RefCell::new(HashMap::new()),
        })))
    }

    /// `newTextureWithDescriptor:` (private storage: contents through `replace_region` / `get_bytes`).
    pub fn new_texture(&self, desc: &TextureDescriptor) -> Result<Texture> {
        let raw = match self.texture_pool_take(desc)? {
            Some(raw) => raw,
            None => unsafe { create_raw_texture(self.raw_device(), desc) },
        };
        self.texture_from_raw(desc, raw)
    }

    /// 355: new_texture in steps, so the gallium resource (a kernel BoAlloc when the BO cache has none, ~300 us) can
    /// be made without relish's driver lock: a pooled texture of this description (taken under the lock), or None
    pub fn texture_pool_take(&self, desc: &TextureDescriptor) -> Result<Option<*mut rg_texture>> {
        if unsafe { rg_format_bytes(desc.pixel_format) } == 0 {
            return Err(format!("pixel format {} is not supported yet", desc.pixel_format).into());
        }
        Ok(self.0.tex_pool_take(desc))
    }

    /// the gallium device, for create_raw_texture
    pub fn raw_device(&self) -> usize {
        self.0.raw as usize
    }

    /// 355: a texture over `raw` (from texture_pool_take or create_raw_texture; null: refused), under the lock
    pub fn texture_from_raw(&self, desc: &TextureDescriptor, raw: *mut rg_texture) -> Result<Texture> {
        let bpp = unsafe { rg_format_bytes(desc.pixel_format) };
        if bpp == 0 {
            return Err(format!("pixel format {} is not supported yet", desc.pixel_format).into());
        }
        if raw.is_null() {
            return Err(format!("cannot create a {}x{} texture of format {} (usage {:#x}, {} samples): freedreno refuses it", desc.width, desc.height, desc.pixel_format, desc.usage, desc.sample_count.max(1)).into());
        }
        let t = Texture::wrap(&self.0, raw, desc, bpp, None)?;
        // 335: its own texture: back to the pool when released (TexturePool)
        let inner = Rc::try_unwrap(t.0).map_err(|_| "a fresh texture is shared")?;
        inner.poolable.set(true);
        Ok(Texture(Rc::new(inner)))
    }

    /// `newSamplerStateWithDescriptor:`. The gallium sampler states are made on first use, one per way a plan uses
    /// the sampler (comparison, integer border, the texture format it reads).
    pub fn new_sampler_state(&self, desc: SamplerDescriptor) -> SamplerState {
        SamplerState(Rc::new(SamplerInner {
            dev: self.0.clone(),
            desc,
            states: RefCell::new(HashMap::new()),
            air: RefCell::new(None),
        }))
    }

    pub fn new_command_queue(&self) -> CommandQueue {
        CommandQueue { dev: self.clone(), state: Rc::new(RefCell::new(None)) }
    }
}

/// 355: a new gallium texture for `desc` on gallium device `dev` (Device::raw_device). Only screen calls
/// (is_format_supported, resource_create), which gallium makes thread-safe: callable without relish's driver lock.
/// # Safety
/// `dev` must be a live device's raw_device.
pub unsafe fn create_raw_texture(dev: usize, desc: &TextureDescriptor) -> *mut rg_texture {
    unsafe {
        rg_texture_create(
            dev as *mut rg_device,
            desc.pixel_format,
            desc.texture_type.rg_type(),
            desc.width,
            desc.height,
            desc.depth,
            desc.array_length,
            desc.mipmap_level_count,
            desc.usage,
            desc.sample_count.max(1),
        )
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
/// `cpu_cache_flush` over only the pages still mapped readable; the bytes skipped (memory its owner unmapped while
/// a command buffer still named it).
pub fn cpu_cache_flush_mapped(pointer: *const u8, length: u64) -> u64 {
    unsafe { rg_cpu_cache_flush_mapped(pointer.cast(), length) }
}

impl Texture {
    fn wrap(dev: &Rc<DeviceInner>, raw: *mut rg_texture, desc: &TextureDescriptor, bpp: u32, backing: Option<Buffer>) -> Result<Texture> {
        let mut facts = TextureFacts::new(
            match desc.texture_type {
                TextureType::D2 => mtl::TextureType::Type2D,
                TextureType::D2Array => mtl::TextureType::Type2DArray,
                TextureType::D3 => mtl::TextureType::Type3D,
                TextureType::D2Multisample => mtl::TextureType::Type2DMultisample,
                TextureType::D2MultisampleArray => mtl::TextureType::Type2DMultisampleArray,
                TextureType::Cube => mtl::TextureType::Cube,
                TextureType::CubeArray => mtl::TextureType::CubeArray,
            },
            mtl::PixelFormat::try_from(public_format(desc.pixel_format))?,
        );
        facts.usage = mtl::TextureUsage::try_from(desc.usage)?;
        facts.array_length = desc.array_length.max(1);
        facts.mipmap_level_count = desc.mipmap_level_count.max(1);
        facts.sample_count = desc.sample_count.max(1);
        let inner =
            TextureInner { dev: dev.clone(), raw, desc: desc.clone(), bytes_per_pixel: bpp, facts, _backing: backing, shadow: None, shadow_sum: Cell::new(0), shadow_stage: RefCell::new(None), over: None, ycbcr: None, poolable: Cell::new(false), aliasable: std::sync::atomic::AtomicBool::new(false) };
        live::add(&live::TEXTURES, &live::TEXTURE_BYTES, inner.bytes());
        Ok(Texture(Rc::new(inner)))
    }
}

#[derive(Clone)]
pub struct Library {
    inner: M2vLibrary,
    /// where a capture finds this library's bytes again (nmb: the hash of a library saved with dump-libs; 0 none)
    pub tag: u64,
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

/// Live objects (debug: nmb notes them every 10 s): buffers, imported (no-copy) buffers and textures, each a count
/// and bytes. Textures count their own texels (a view or a texture over a buffer counts again: an upper bound).
pub mod live {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static BUFFERS: AtomicU64 = AtomicU64::new(0);
    pub static BUFFER_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static IMPORTED: AtomicU64 = AtomicU64::new(0);
    pub static IMPORTED_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static TEXTURES: AtomicU64 = AtomicU64::new(0);
    pub static TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) fn add(count: &AtomicU64, bytes: &AtomicU64, n: u64) {
        count.fetch_add(1, Relaxed);
        bytes.fetch_add(n, Relaxed);
    }
    pub(crate) fn sub(count: &AtomicU64, bytes: &AtomicU64, n: u64) {
        count.fetch_sub(1, Relaxed);
        bytes.fetch_sub(n, Relaxed);
    }
    pub fn summary() -> String {
        let mb = |b: &AtomicU64| b.load(Relaxed) as f64 / 1048576.0;
        format!(
            "live: {} buffers {:.1} MB, {} imported {:.1} MB, {} textures {:.1} MB",
            BUFFERS.load(Relaxed),
            mb(&BUFFER_BYTES),
            IMPORTED.load(Relaxed),
            mb(&IMPORTED_BYTES),
            TEXTURES.load(Relaxed),
            mb(&TEXTURE_BYTES)
        )
    }
}

impl BufferInner {
    fn count(&self, add: bool) {
        let (c, b) = if self.imported { (&live::IMPORTED, &live::IMPORTED_BYTES) } else { (&live::BUFFERS, &live::BUFFER_BYTES) };
        if add { live::add(c, b, self.length) } else { live::sub(c, b, self.length) }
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
    /// a mirrored no-copy buffer (memory the kernel could not import): the GPU's own copy, `contents` the caller's
    mirror: *mut u8,
    /// an IOSurface's live seed reader (the frontend's IOSurfaceGetSeed on the surface it keeps for this buffer):
    /// (function, context). The seed changes whenever a CPU writes the surface (IOSurfaceLock/Unlock), so an unchanged
    /// seed since the last commit flush means no CPU line of it can be dirty (nmb.rs SEED_CLEAN).
    seed: std::cell::Cell<Option<(usize, usize)>>,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        // a surface buffer's range may be mapped again for another surface: its clean seed goes with it (nmb.rs)
        if self.imported && self.seed.get().is_some() {
            crate::nmb::forget_seed_clean(self.contents as usize, self.length);
        }
        // 352: and its readable spans, remembered for the commit's clean
        if self.imported {
            crate::nmb::forget_spans(self.contents as usize, self.length);
        }
        self.count(false);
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
    /// the surface seed reader (nmb_buffer_set_surface_seed_source)
    pub fn set_seed_source(&self, f: usize, context: usize) {
        self.0.seed.set((f != 0).then_some((f, context)));
    }

    /// the surface's seed now, for a buffer over an IOSurface
    pub fn surface_seed(&self) -> Option<u32> {
        let (f, ctx) = self.0.seed.get()?;
        let f: unsafe extern "C" fn(*const std::ffi::c_void) -> u32 = unsafe { std::mem::transmute(f) };
        Some(unsafe { f(ctx as *const std::ffi::c_void) })
    }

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
    /// Whether this is a mirrored no-copy buffer (see `Device::new_buffer_no_copy`).
    pub fn is_mirror(&self) -> bool {
        !self.0.mirror.is_null()
    }
    /// A mirrored buffer: the caller's bytes into the GPU's copy (before GPU work that uses it).
    pub fn mirror_in(&self) {
        if self.is_mirror() {
            unsafe { std::ptr::copy_nonoverlapping(self.0.contents, self.0.mirror, self.0.length as usize) };
        }
    }
    /// A mirrored buffer: the GPU's copy back to the caller's bytes (after the GPU is done).
    pub fn mirror_out(&self) {
        if self.is_mirror() {
            unsafe { std::ptr::copy_nonoverlapping(self.0.mirror, self.0.contents, self.0.length as usize) };
        }
    }
    /// The device the buffer was made on.
    pub fn device(&self) -> Device {
        Device(self.0.dev.clone())
    }
    /// `gpuAddress`: the address the binder knows this buffer by (argument buffers name buffers by it)
    pub fn gpu_address(&self) -> u64 {
        self.0.gpu_address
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
            // rows the a6xx cannot take as a linear image (64-byte aligned for 1-4 byte texels, 128 for 8, 256 for 16):
            // a shadow texture of its own, kept in step with the buffer around each command buffer (Core Animation's
            // icon textures, RGBA16Float 104x104 at 832 bytes a row and 22x22 at 192: com.apple.dock.extra,
            // iconservicesagent, 2026-12-12)
            let raw = unsafe {
                rg_texture_create(self.0.dev.raw, desc.pixel_format, TextureType::D2 as u32, desc.width, desc.height, 1, 1, 1, desc.usage, 1)
            };
            if raw.is_null() {
                return Err(format!("no linear {}x{} texture of format {} at {offset}, rows {bytes_per_row} bytes apart, usage {:#x}, in {} bytes, and no shadow texture",
                    desc.width, desc.height, desc.pixel_format, desc.usage, self.0.length).into());
            }
            static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                crate::nmb::note(&format!(
                    "texture over a buffer {}x{} format {}, rows {bytes_per_row} bytes apart at {offset}: a shadow texture",
                    desc.width, desc.height, desc.pixel_format
                ));
            }
            let t = Texture::wrap(&self.0.dev, raw, desc, bpp, Some(self.clone()))?;
            let mut inner = Rc::try_unwrap(t.0).map_err(|_| "a fresh texture is shared")?;
            inner.shadow = Some((offset, bytes_per_row));
            let t = Texture(Rc::new(inner));
            t.shadow_upload();
            return Ok(t);
        }
        let t = Texture::wrap(&self.0.dev, raw, desc, bpp, Some(self.clone()))?;
        let mut inner = Rc::try_unwrap(t.0).map_err(|_| "a fresh texture is shared")?;
        inner.over = Some((offset, bytes_per_row));
        Ok(Texture(Rc::new(inner)))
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
    /// MTLTextureType2DMultisampleArray: a gallium 2D array with samples (2026-12-13)
    D2MultisampleArray = 4,
    /// 358: MTLTextureTypeCube: a gallium cube (6 layers, one a face; Metal's slice is the face)
    Cube = 5,
    /// 358: MTLTextureTypeCubeArray: a gallium cube array (6 layers a cube; Metal's slice is cube * 6 + face)
    CubeArray = 6,
}

impl TextureType {
    /// relish_gallium's rg_texture_type
    pub fn rg_type(self) -> u32 {
        match self {
            TextureType::D2MultisampleArray => 1,
            // relish_gallium.h RG_TEX_CUBE, RG_TEX_CUBE_ARRAY
            TextureType::Cube => 4,
            TextureType::CubeArray => 5,
            t => t as u32,
        }
    }
    /// 358: the gallium layers (Metal slices) of a texture of this type and `array_length`: an array's slices, a cube's
    /// 6 faces, a cube array's 6 a cube; 1 otherwise
    pub fn layers(self, array_length: u32) -> u32 {
        match self {
            TextureType::D2Array | TextureType::D2MultisampleArray => array_length.max(1),
            TextureType::Cube => 6,
            TextureType::CubeArray => 6 * array_length.max(1),
            _ => 1,
        }
    }
    /// whether it has array slices
    pub fn is_array(self) -> bool {
        matches!(self, TextureType::D2Array | TextureType::D2MultisampleArray)
    }
}

/// MTLTextureUsage bits
pub const USAGE_SHADER_READ: u32 = 1;
pub const USAGE_SHADER_WRITE: u32 = 2;
pub const USAGE_RENDER_TARGET: u32 = 4;

/// The public format a shader sees one of OpenGL's private ones as: BGRA4, and the RGBX formats.
pub(crate) fn public_format(f: u32) -> u32 {
    match f {
        44 => 42,
        300..=304 => f - 230,
        315 => 115,
        f => f,
    }
}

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
    /// a shadow texture (offset, bytes per row): a texture over a buffer whose rows the a6xx cannot take as a linear
    /// image is an ordinary texture of its own, the buffer's bytes copied in before each command buffer that uses it
    /// and back out after one that may have written it (Texture::shadow_upload / shadow_download)
    shadow: Option<(u64, u32)>,
    /// a shadow texture: a hash of the buffer's rows when they were last copied in or out (an upload only when the CPU
    /// changed them since: a command buffer still in flight that drew into the texture is not overwritten)
    shadow_sum: Cell<u64>,
    /// a shadow texture: its staging buffer with rows the a6xx takes, and the linear texture over it (made on first
    /// use), through which the GPU copies the buffer's rows in and out in the queue's order (Texture::shadow_stage)
    shadow_stage: RefCell<Option<(Buffer, Texture, u32)>>,
    /// a texture over a buffer read in place (not a shadow): its (offset, bytes per row) in the buffer, so a render pass
    /// that wrote only some rows has only those flushed (nmb.rs imported_ranges, 330)
    over: Option<(u64, u32)>,
    /// 372: the RGB picture of a two-plane YCbCr surface (Texture::ycbcr_refresh)
    ycbcr: Option<YCbCr>,
    /// 335: made by Device::new_texture (its own memory, not a view): to the device's TexturePool when dropped
    poolable: Cell<bool>,
    /// 399: makeAliasable was called on it (nmb_texture_make_aliasable), until its heap gives it out again
    aliasable: std::sync::atomic::AtomicBool,
}

/// 372: a two-plane YCbCr surface as Metal's YCBCR8/10_4xx_2P formats sample it, as RGB (Photos' full pictures and the larger
/// thumbnails). The a6xx has no such format through gallium: the planes are converted to RGBA8, again when the
/// surface's seed says a CPU or the video decoder wrote it since. 373: by the GPU (ycbcr.comp), in the queue before the
/// work that samples it; an sRGB one, one over a mirrored buffer, or without the kernel, by the CPU.
pub struct YCbCr {
    pub buffer: Buffer,
    /// (offset, bytes per row) of the luma and the chroma plane
    pub luma: (u64, u32),
    pub chroma: (u64, u32),
    /// 8-bit samples, or 16-bit ones with the value at the top (10-bit formats; their top 8 bits are used)
    pub wide: bool,
    /// chroma columns and rows are halved
    pub half: (bool, bool),
    pub full_range: bool,
    /// 0 BT.601, 1 BT.709, 2 BT.2020
    pub matrix: u32,
    done: Cell<Option<u32>>,
}

impl YCbCr {
    #[allow(clippy::too_many_arguments)]
    pub fn new(buffer: Buffer, luma: (u64, u32), chroma: (u64, u32), wide: bool, half: (bool, bool), full_range: bool, matrix: u32) -> YCbCr {
        YCbCr { buffer, luma, chroma, wide, half, full_range, matrix, done: Cell::new(None) }
    }
    fn fits(&self, w: u32, h: u32) -> bool {
        let bytes = if self.wide { 2u64 } else { 1 };
        let (cw, ch) = (if self.half.0 { w.div_ceil(2) } else { w } as u64, if self.half.1 { h.div_ceil(2) } else { h } as u64);
        let plane = |(offset, row): (u64, u32), width: u64, rows: u64| {
            row as u64 >= width && offset.checked_add(row as u64 * (rows - 1) + width).is_some_and(|e| e <= self.buffer.length())
        };
        w > 0 && h > 0 && plane(self.luma, w as u64 * bytes, h as u64) && plane(self.chroma, cw * 2 * bytes, ch)
    }
    fn planes(&self) -> (&[u8], &[u8]) {
        let all = self.buffer.as_slice();
        (&all[self.luma.0 as usize..], &all[self.chroma.0 as usize..])
    }
}

/// Black's luma, and the factors in 1/65536ths: luma's; red's of Cr; green's of Cb and Cr (taken away); blue's of Cb.
fn ycbcr_factors(full_range: bool, matrix: u32) -> [i32; 6] {
    let (kr, kb) = match matrix {
        1 => (0.2126f64, 0.0722),
        2 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    };
    let kg = 1.0 - kr - kb;
    let (ys, cs, y0) = if full_range { (1.0, 1.0, 0) } else { (255.0 / 219.0, 255.0 / 224.0, 16) };
    let fix = |v: f64| (v * 65536.0).round() as i32;
    [
        y0,
        fix(ys),
        fix(cs * 2.0 * (1.0 - kr)),
        fix(cs * 2.0 * (1.0 - kb) * kb / kg),
        fix(cs * 2.0 * (1.0 - kr) * kr / kg),
        fix(cs * 2.0 * (1.0 - kb)),
    ]
}

/// Two planes to RGBA8, `w` x `h`: chroma between its samples is their average (across) and the nearest row's (down).
#[allow(clippy::too_many_arguments)]
pub fn ycbcr_to_rgba(
    luma: &[u8],
    luma_row: usize,
    chroma: &[u8],
    chroma_row: usize,
    w: usize,
    h: usize,
    wide: bool,
    half: (bool, bool),
    full_range: bool,
    matrix: u32,
) -> Vec<u8> {
    let [y0, ky, r_cr, g_cb, g_cr, b_cb] = ycbcr_factors(full_range, matrix);
    let step = if wide { 2 } else { 1 };
    let top = step - 1; // the high byte of a little-endian 16-bit sample
    let cw = if half.0 { w.div_ceil(2) } else { w };
    let mut out = vec![255u8; w * h * 4];
    let (mut cb, mut cr) = (vec![0i32; w + 1], vec![0i32; w + 1]);
    let mut last = usize::MAX;
    for y in 0..h {
        let cy = if half.1 { y / 2 } else { y };
        if cy != last {
            last = cy;
            let line = &chroma[cy * chroma_row..][..cw * 2 * step];
            let at = |x: usize| (line[x * 2 * step + top] as i32 - 128, line[(x * 2 + 1) * step + top] as i32 - 128);
            if half.0 {
                for x in 0..cw {
                    let (b, r) = at(x);
                    let (b1, r1) = if x + 1 < cw { at(x + 1) } else { (b, r) };
                    cb[x * 2] = b;
                    cr[x * 2] = r;
                    if x * 2 + 1 <= w {
                        cb[x * 2 + 1] = (b + b1) >> 1;
                        cr[x * 2 + 1] = (r + r1) >> 1;
                    }
                }
            } else {
                for x in 0..w {
                    (cb[x], cr[x]) = at(x);
                }
            }
        }
        let line = &luma[y * luma_row..][..w * step];
        for (((px, l), &b), &r) in out[y * w * 4..][..w * 4].chunks_exact_mut(4).zip(line.chunks_exact(step)).zip(&cb).zip(&cr) {
            let v = (l[top] as i32 - y0) * ky + 32768;
            px[0] = ((v + r * r_cr) >> 16).clamp(0, 255) as u8;
            px[1] = ((v - b * g_cb - r * g_cr) >> 16).clamp(0, 255) as u8;
            px[2] = ((v + b * b_cb) >> 16).clamp(0, 255) as u8;
        }
    }
    out
}

impl TextureInner {
    fn bytes(&self) -> u64 {
        let d = &self.desc;
        d.width as u64 * d.height as u64 * d.depth.max(1) as u64 * d.array_length.max(1) as u64 * d.sample_count.max(1) as u64
            * self.bytes_per_pixel as u64
    }
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        live::sub(&live::TEXTURES, &live::TEXTURE_BYTES, self.bytes());
        if self.poolable.get() && self.dev.tex_pool_put(&self.desc, self.raw, self.bytes()) {
            return;
        }
        unsafe { rg_texture_destroy(self.dev.raw, self.raw) }
    }
}

#[derive(Clone)]
pub struct Texture(Rc<TextureInner>);

/// A texture nothing holds any more (Texture::give_up); its drop is its end.
pub struct LastTexture(#[allow(dead_code)] TextureInner);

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
    /// the sampler state the AIR shaders' native layout binds (render.rs draw_native): the descriptor as Metal states
    /// it, pixel coordinates by the hardware's unnormalized mode (metal2vulkan's shaders divide instead)
    air: RefCell<Option<Rc<SamplerCso>>>,
}

/// MTLSamplerState
#[derive(Clone)]
pub struct SamplerState(Rc<SamplerInner>);

impl SamplerState {
    /// The address that names this sampler (a capture's key for its descriptor).
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as *const u8 as u64
    }
    fn air_cso(&self) -> Result<Rc<SamplerCso>> {
        if let Some(c) = self.0.air.borrow().as_ref() {
            return Ok(c.clone());
        }
        let v = sampler_desc(&self.0.dev.m2v, &self.0.desc, false, false, OpaqueBlackBorder::Stated, None)?;
        let raw = make_sampler(self.0.dev.raw, &v, !self.0.desc.normalized_coordinates)?;
        let c = Rc::new(SamplerCso { dev: self.0.dev.clone(), raw });
        *self.0.air.borrow_mut() = Some(c.clone());
        Ok(c)
    }
    fn cso(&self, key: SamplerKey) -> Result<Rc<SamplerCso>> {
        if let Some(c) = self.0.states.borrow().get(&key) {
            return Ok(c.clone());
        }
        let (compare, integer, opaque_black, format) = key;
        let v = sampler_desc(&self.0.dev.m2v, &self.0.desc, compare, integer, opaque_black, format)?;
        // metal2vulkan handles Metal's pixel-coordinate samplers in the shader and describes every sampler with normalized
        // coordinates (vk::SamplerDesc); setting the hardware's unnormalized mode too divided the coordinates twice, and
        // every pixel sampled texel (0, 0) (Core Animation's SimpleTextureFragment wallpaper scaling, WindowServer)
        let raw = make_sampler(self.0.dev.raw, &v, false)?;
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
    /// a texture with the shader's own constexpr sampler (the device keeps the sampler state)
    CombinedFixed { tex: u32, level: i32, smp: *mut rg_sampler },
    /// color attachment `n` read as an input attachment (framebuffer fetch): nothing to bind, the shader reads the
    /// attachment itself
    Attachment,
    /// a neutral texture (nothing bound at a slot the shader declares), with a sampler: the pipeline's own, a bound
    /// one, or none
    Neutral { tex: *mut rg_texture, fixed: Option<*mut rg_sampler>, smp: Option<(u32, SamplerKey)> },
    /// the immutable table used by metal2vulkan's emulated sRGB fragment writes
    ColorWriteTable,
}

impl Texture {
    /// 372: an RGBA8 texture that shows a two-plane surface; converted by ycbcr_refresh (now, where the CPU does it)
    pub fn new_ycbcr(desc: &TextureDescriptor, source: YCbCr) -> Result<Texture> {
        if !source.fits(desc.width, desc.height) {
            return Err(format!("a {}x{} YCbCr texture does not fit in its surface", desc.width, desc.height).into());
        }
        // (the kernel writes it as an image: MTLTextureUsageShaderWrite)
        let gpu = desc.pixel_format == 70 && source.buffer.is_imported() && !source.buffer.0.dev.ycbcr_kernel(false).is_null();
        let desc = TextureDescriptor { usage: desc.usage | if gpu { 2 } else { 0 }, ..desc.clone() };
        let t = source.buffer.device().new_texture(&desc)?;
        let mut inner = Rc::try_unwrap(t.0).map_err(|_| "a fresh texture is shared")?;
        inner.ycbcr = Some(source);
        let t = Texture(Rc::new(inner));
        // the GPU's waits for the first command buffer that binds it: here another one's encoder may be half replayed
        if !gpu {
            t.ycbcr_refresh();
        }
        Ok(t)
    }

    /// 373: the conversion queued on the GPU (between encoders: replay_into)
    fn ycbcr_gpu(&self, s: &YCbCr) {
        let dev = &self.0.dev;
        let (w, h) = (self.0.desc.width, self.0.desc.height);
        // what the CPU wrote of the two planes to memory: the GPU does not see its caches
        let rows = if s.half.1 { h.div_ceil(2) } else { h };
        for ((at, row), n) in [(s.luma, h), (s.chroma, rows)] {
            let bytes = (row as u64 * n as u64).min(s.buffer.length() - at);
            cpu_cache_flush(unsafe { s.buffer.contents().add(at as usize) }, bytes);
        }
        let [y0, ky, r_cr, g_cb, g_cr, b_cb] = ycbcr_factors(s.full_range, s.matrix);
        let params: [u32; 16] = [
            w, h, s.luma.0 as u32, s.luma.1, s.chroma.0 as u32, s.chroma.1, s.wide as u32, s.half.0 as u32, s.half.1 as u32,
            y0 as u32, ky as u32, r_cr as u32, g_cb as u32, g_cr as u32, b_cb as u32, 0,
        ];
        // 374: 4x2 pixels a thread where the planes and rows begin on whole words
        let whole = [s.luma.0, s.luma.1 as u64, s.chroma.0, s.chroma.1 as u64].iter().all(|v| v % 4 == 0);
        let words420 = !s.wide && s.half == (true, true) && whole && !dev.ycbcr_kernel(true).is_null();
        let groups = if words420 { [w.div_ceil(32), h.div_ceil(16), 1] } else { [w.div_ceil(8), h.div_ceil(8), 1] };
        let block = [8u32, 8, 1];
        unsafe {
            rg_bind_stages(dev.raw, RG_STAGE_CS);
            rg_dispatch_barrier(dev.raw);
            rg_bind_compute(dev.raw, dev.ycbcr_kernel(words420));
            rg_set_ssbo(dev.raw, 0, s.buffer.0.raw, 0, s.buffer.length(), false);
            rg_set_image(dev.raw, 0, self.0.raw, 0);
            rg_set_cbuf_bytes(dev.raw, 0, params.as_ptr().cast(), 64);
            rg_dispatch(dev.raw, groups.as_ptr(), block.as_ptr());
            // nothing of it left bound: gallium would count every later dispatch as writing the picture
            rg_set_image(dev.raw, 0, std::ptr::null_mut(), 0);
            rg_set_ssbo(dev.raw, 0, std::ptr::null_mut(), 0, 0, false);
        }
        // no encoder state is what the context holds now (compute_command_encoder)
        dev.ctx_owner.set(u64::MAX);
    }
    /// The picture of a YCbCr surface brought up to date, before GPU work that samples it (nothing for other textures)
    pub fn ycbcr_refresh(&self) {
        let Some(s) = &self.0.ycbcr else { return };
        let seed = s.buffer.surface_seed();
        if s.done.get().is_some() && s.done.get() == seed {
            return;
        }
        if self.0.desc.usage & 2 != 0 {
            self.ycbcr_gpu(s);
            s.done.set(seed.or(Some(0)));
            return;
        }
        let (w, h) = (self.0.desc.width, self.0.desc.height);
        if s.buffer.is_imported() {
            cpu_cache_flush(s.buffer.contents(), s.buffer.length());
        }
        let (luma, chroma) = s.planes();
        let rgba = ycbcr_to_rgba(luma, s.luma.1 as usize, chroma, s.chroma.1 as usize, w as usize, h as usize, s.wide, s.half, s.full_range, s.matrix);
        let _ = self.replace_region(Region { origin: [0; 3], size: [w, h, 1] }, 0, 0, &rgba, w * 4, w * h * 4);
        s.done.set(seed.or(Some(0)));
    }

    /// Whether this is a shadow texture of a buffer's rows (Buffer::new_texture).
    pub fn is_shadow(&self) -> bool {
        self.0.shadow.is_some()
    }
    /// A shadow texture: the buffer's rows copied in (before GPU work that uses it; gallium orders the upload before
    /// the work submitted after it).
    pub fn shadow_upload(&self) {
        let (Some((offset, pitch)), Some(b)) = (self.0.shadow, self.0._backing.as_ref()) else { return };
        let d = &self.0.desc;
        let sum = self.shadow_rows_sum();
        if sum == self.0.shadow_sum.get() && sum != 0 {
            return;
        }
        let (origin, size) = ([0u32; 3], [d.width, d.height, 1]);
        let src = unsafe { b.contents().add(offset as usize) };
        unsafe { rg_texture_replace(self.0.dev.raw, self.0.raw, 0, 0, origin.as_ptr(), size.as_ptr(), src.cast(), pitch, pitch * d.height) };
        self.0.shadow_sum.set(sum);
    }
    /// A hash of the buffer rows a shadow texture stands for (FNV-1a over 8-byte words; 0 for none).
    fn shadow_rows_sum(&self) -> u64 {
        let (Some((offset, pitch)), Some(b)) = (self.0.shadow, self.0._backing.as_ref()) else { return 0 };
        let d = &self.0.desc;
        let row = (d.width * self.0.bytes_per_pixel) as usize;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for y in 0..d.height as usize {
            let p = unsafe { std::slice::from_raw_parts(b.contents().add(offset as usize + y * pitch as usize), row) };
            for c in p.chunks(8) {
                let mut w = [0u8; 8];
                w[..c.len()].copy_from_slice(c);
                h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100_0000_01b3);
            }
        }
        h | 1
    }
    /// Whether GPU work may write a shadow texture (render target or shader write usage): its texels go back to the
    /// buffer after each command buffer that uses it.
    pub fn shadow_written(&self) -> bool {
        self.0.shadow.is_some() && self.0.desc.usage & (USAGE_RENDER_TARGET | USAGE_SHADER_WRITE) != 0
    }
    /// A shadow texture: its texels copied back to the buffer's rows (after GPU work that may have written it is done).
    pub fn shadow_download(&self) {
        let (Some((offset, pitch)), Some(b)) = (self.0.shadow, self.0._backing.as_ref()) else { return };
        let d = &self.0.desc;
        let (origin, size) = ([0u32; 3], [d.width, d.height, 1]);
        let dst = unsafe { b.contents().add(offset as usize) };
        unsafe { rg_texture_read(self.0.dev.raw, self.0.raw, 0, 0, origin.as_ptr(), size.as_ptr(), dst.cast(), pitch, pitch * d.height) };
        self.0.shadow_sum.set(self.shadow_rows_sum());
    }
    /// A shadow texture: the offset and bytes per row of the buffer rows it stands for.
    pub fn shadow_layout(&self) -> Option<(u64, u32)> {
        self.0.shadow
    }
    /// A shadow texture: a staging buffer of the same texels with rows the a6xx takes as a linear image (64-byte
    /// aligned, 128 for 8-byte texels, 256 for 16), the linear texture over it, and its bytes per row. The GPU copies
    /// the buffer's rows through it (row by row, buffer to buffer, then texture to texture) at the start of each
    /// command buffer that uses the shadow and back at the end of each that may write it, so another texture over the
    /// same rows sees the writes in the queue's order, as Metal does. The CPU copies at commit and completion did not:
    /// a texture sampled in the next command buffer took the rows before the GPU had drawn them (iconservicesagent's
    /// icons, streaked with older content, 2026-12-13).
    pub fn shadow_stage(&self) -> Result<(Buffer, Texture, u32)> {
        if let Some(s) = self.0.shadow_stage.borrow().as_ref() {
            return Ok(s.clone());
        }
        let b = self.0._backing.as_ref().ok_or("not a texture over a buffer")?;
        let d = &self.0.desc;
        let bpp = self.0.bytes_per_pixel;
        let align = match bpp {
            8 => 128,
            16 => 256,
            _ => 64,
        };
        let pitch = (d.width * bpp).div_ceil(align) * align;
        let staging = b.device().new_buffer(pitch as u64 * d.height.max(1) as u64)?;
        let rows = staging.new_texture(&TextureDescriptor::new_2d(d.pixel_format, d.width, d.height, false), 0, pitch)?;
        if rows.is_shadow() {
            return Err("the staging rows are not a linear image either".into());
        }
        let s = (staging, rows, pitch);
        *self.0.shadow_stage.borrow_mut() = Some(s.clone());
        Ok(s)
    }
    /// The buffer a texture over a buffer was made on.
    pub fn backing(&self) -> Option<&Buffer> {
        self.0._backing.as_ref()
    }
    /// A texture read in place over a buffer: the bytes of its rows [y0, y1) in that buffer, (start, end) from the
    /// buffer's start. None for any other texture (a shadow, a view, its own memory).
    pub fn rows_in_backing(&self, y0: u32, y1: u32) -> Option<(u64, u64)> {
        let (offset, bpr) = self.0.over?;
        let len = self.0._backing.as_ref()?.length();
        let start = (offset + y0 as u64 * bpr as u64).min(len);
        let end = (offset + y1 as u64 * bpr as u64).min(len);
        Some((start, end.max(start)))
    }
    /// A number no other live texture has (its allocation's address).
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as u64
    }
    /// The memory this texture is over (its gallium resource), the same for each of its views and for the texture they
    /// view: draw culling's test whether a draw samples a pass's attachment
    pub(crate) fn memory_id(&self) -> usize {
        unsafe { crate::ffi::rg_texture_resource(self.0.raw) as usize }
    }
    pub fn descriptor(&self) -> &TextureDescriptor {
        &self.0.desc
    }
    /// `newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:`: a texture of its own over the same memory,
    /// read as `pixel_format` (of the same texel size), levels `levels` and slices `slices` (each start, count) of this
    /// one, through `swizzle` (MTLTextureSwizzle R, G, B, A; None for identity). Sampling and blits see the view; as a
    /// render target or storage image it is the whole texture still.
    pub fn new_view(&self, pixel_format: u32, texture_type: TextureType, levels: [u32; 2], slices: [u32; 2], swizzle: Option<[u32; 4]>) -> Result<Texture> {
        let d = &self.0.desc;
        let bpp = unsafe { rg_format_bytes(pixel_format) };
        if bpp == 0 || bpp != self.0.bytes_per_pixel {
            return Err(format!("a view as format {pixel_format} of a texture of format {}", d.pixel_format).into());
        }
        let raw = unsafe {
            rg_texture_view(
                self.0.dev.raw,
                self.0.raw,
                pixel_format,
                texture_type.rg_type(),
                levels[0],
                levels[1],
                slices[0],
                slices[1],
                swizzle.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            )
        };
        if raw.is_null() {
            return Err(format!("cannot make a view of levels {levels:?} slices {slices:?} as format {pixel_format}").into());
        }
        let mut desc = d.clone();
        desc.pixel_format = pixel_format;
        desc.texture_type = texture_type;
        desc.width = (d.width >> levels[0]).max(1);
        desc.height = (d.height >> levels[0]).max(1);
        if d.texture_type == TextureType::D3 {
            desc.depth = (d.depth >> levels[0]).max(1);
        }
        desc.mipmap_level_count = levels[1];
        // 358: Metal's arrayLength: a cube's is 1, a cube array's its cubes (slices are faces)
        desc.array_length = match texture_type {
            TextureType::Cube => 1,
            TextureType::CubeArray => (slices[1] / 6).max(1),
            _ => slices[1],
        };
        Texture::wrap(&self.0.dev, raw, &desc, bpp, self.0._backing.clone())
    }
    /// A descriptor's swizzle (MTLTextureSwizzle R, G, B, A): every sampled read goes through it.
    /// 389: never back into the texture pool: its next user would read through this swizzle.
    pub fn set_swizzle(&self, swizzle: [u32; 4]) {
        self.0.poolable.set(false);
        unsafe { rg_texture_set_swizzle(self.0.dev.raw, self.0.raw, swizzle.as_ptr()) }
    }
    /// How many handles (and views, and recorded commands) share this texture.
    pub fn holders(&self) -> usize {
        Rc::strong_count(&self.0)
    }
    /// 389: a texture of its own memory (no view, nothing under it): all its end needs is the gallium texture given back
    pub fn stands_alone(&self) -> bool {
        self.0.poolable.get() && self.0._backing.is_none()
    }
    /// 389: gives this handle up, from any thread, without the driver lock. If it was the last one, what is left of the
    /// texture comes back: to be dropped under the lock.
    pub fn give_up(self) -> Option<LastTexture> {
        Rc::into_inner(self.0).map(LastTexture)
    }
    pub fn bytes_per_pixel(&self) -> u32 {
        self.0.bytes_per_pixel
    }
    /// its size, without padding or smaller levels
    pub(crate) fn bytes(&self) -> u64 {
        self.0.bytes()
    }
    pub(crate) fn set_aliasable(&self, on: bool) {
        self.0.aliasable.store(on, std::sync::atomic::Ordering::Release);
    }
    pub(crate) fn aliasable(&self) -> bool {
        self.0.aliasable.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The size of mip `level` (width, height, depth).
    /// A new texture of this one's descriptor, shader-readable (a capture's draw-time snapshot of it).
    pub fn new_like(&self) -> Result<Texture> {
        let mut d = self.0.desc.clone();
        d.usage |= 1; // MTLTextureUsageShaderRead
        Device(self.0.dev.clone()).new_texture(&d)
    }

    pub fn level_size(&self, level: u32) -> [u32; 3] {
        let d = &self.0.desc;
        let depth = if d.texture_type == TextureType::D3 { (d.depth >> level).max(1) } else { 1 };
        [(d.width >> level).max(1), (d.height >> level).max(1), depth]
    }

    fn check(&self, level: u32, slice: u32, region: &Region) -> Result<()> {
        let d = &self.0.desc;
        let s = self.level_size(level);
        let slices = d.texture_type.layers(d.array_length);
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
        let need = region_bytes(self.0.desc.pixel_format, self.0.bytes_per_pixel, &region, bytes_per_row, bytes_per_image);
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
        let need = region_bytes(self.0.desc.pixel_format, self.0.bytes_per_pixel, &region, bytes_per_row, bytes_per_image);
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

/// 391: compute pipelines made since the process started: by the AIR frontend, by metal2vulkan, and of the first those that
/// needed metal2vulkan at a dispatch after all
pub(crate) static KERNEL_STATS: [std::sync::atomic::AtomicU32; 3] = [const { std::sync::atomic::AtomicU32::new(0) }; 3];

/// A kernel translated by the AIR frontend, and compiled when any threadgroup size does, before its pipeline is made: on
/// the calling thread, without the driver lock (new: None, and a line in the log once, when it is metal2vulkan's to do).
pub struct KernelReady {
    dev: *mut rg_device,
    kernel: *mut rg_air_kernel,
    state: *mut rg_compute,
}

impl Drop for KernelReady {
    fn drop(&mut self) {
        // (a state left here belongs to a pipeline that was not made: only then, and gallium's delete takes no context state)
        unsafe {
            rg_compute_destroy(self.dev, self.state);
            rg_air_kernel_destroy(self.kernel);
        }
    }
}

impl KernelReady {
    pub fn new(dev: usize, function: &FunctionDescriptor) -> Option<KernelReady> {
        if !render::air_native_enabled() {
            return None;
        }
        let name = function.function.info().name.to_string();
        if function.linked != Default::default() || function.libraries != Default::default() {
            render::own_note(&format!("kernel {name}: linked functions or dynamic libraries"));
            return None;
        }
        let bc = function.function.air_bitcode().ok()?;
        let entry = CString::new(name.as_str()).ok()?;
        let consts = render::air_consts(function);
        let stage = rg_air_stage_in { bc: bc.as_ptr(), size: bc.len(), entry: entry.as_ptr(), consts: consts.as_ptr(), nconsts: consts.len() as u32 };
        let mut why = [0 as std::ffi::c_char; 400];
        let dev = dev as *mut rg_device;
        let kernel = unsafe { rg_air_kernel_create(dev, &stage, why.as_mut_ptr(), why.len()) };
        if kernel.is_null() {
            render::own_note(&format!("kernel {name}: {}", unsafe { CStr::from_ptr(why.as_ptr()) }.to_string_lossy()));
            return None;
        }
        let mut ready = KernelReady { dev, kernel, state: std::ptr::null_mut() };
        if !unsafe { rg_air_kernel_is_sized(kernel) } {
            ready.state = unsafe { rg_air_kernel_state(dev, kernel, [1u32; 3].as_ptr(), 0, 0, [1u32; 4].as_ptr()) };
            if ready.state.is_null() {
                render::own_note(&format!("kernel {name}: ir3 does not compile it"));
                return None;
            }
        }
        Some(ready)
    }
}

/// A pipeline's kernel from the AIR frontend, with its compiled states by (threadgroup size when it matters, threadgroup
/// argument's length, sRGB images, imageblock: its size and the part of it a group covers).
struct AirKernel {
    dev: Rc<DeviceInner>,
    raw: *mut rg_air_kernel,
    info: rg_air_cs_info,
    states: RefCell<HashMap<([u32; 3], u32, u32, [u32; 4]), Rc<ComputeState>>>,
}

impl Drop for AirKernel {
    fn drop(&mut self) {
        self.states.borrow_mut().clear();
        unsafe {
            for f in self.info.fixed.iter().filter(|f| !f.is_null()) {
                rg_sampler_destroy(self.dev.raw, *f);
            }
            rg_air_kernel_destroy(self.raw);
        }
    }
}

impl AirKernel {
    /// None: ir3 refuses it
    fn state(&self, size: [u32; 3], tg_len: u32, srgb: u32, ib: [u32; 4]) -> Option<Rc<ComputeState>> {
        let key = (if self.info.sized != 0 { size } else { [0; 3] }, tg_len, srgb, ib);
        if let Some(s) = self.states.borrow().get(&key) {
            return Some(s.clone());
        }
        let t = crate::nmb::slow_clock();
        let raw = unsafe { rg_air_kernel_state(self.dev.raw, self.raw, size.as_ptr(), tg_len, srgb, ib.as_ptr()) };
        if raw.is_null() {
            return None;
        }
        crate::nmb::compile_note(2, t);
        let s = Rc::new(ComputeState { dev: self.dev.clone(), raw, block: size });
        self.states.borrow_mut().insert(key, s.clone());
        Some(s)
    }
}

/// What metal2vulkan makes of a kernel.
struct M2vKernel {
    pipeline: M2vPipeline,
    spirv: Vec<u32>,
    entry: CString,
    push_size: u32,
}

impl M2vKernel {
    fn new(pipeline: M2vPipeline) -> Result<M2vKernel> {
        let push_size = pipeline.layout.push_constants.iter().map(|r| r.offset + r.size).max().unwrap_or(0);
        let entry = CString::new(pipeline.stage.entry_point.to_string())?;
        Ok(M2vKernel { spirv: pipeline.stage.spirv.to_vec(), entry, push_size, pipeline })
    }
}

struct PipelineInner {
    dev: Rc<DeviceInner>,
    /// 391: the kernel without metal2vulkan, unless a dispatch of it had to go back (air_off)
    air: Option<AirKernel>,
    air_off: Cell<bool>,
    m2v: std::cell::OnceCell<M2vKernel>,
    plans: RefCell<HashMap<BindShape, Rc<PlanEntry>>>,
    /// the kernel as created, for compiling variants of it
    function: FunctionDescriptor,
    /// the variant key this state was compiled under (empty: as created)
    variant: metal2vulkan::cache::VariantKey,
    /// variants compiled for binding shapes that asked for one, by key, and which one each shape takes
    variants: RefCell<Vec<(metal2vulkan::cache::VariantKey, ComputePipelineState)>>,
    variant_of: RefCell<HashMap<BindShape, Option<ComputePipelineState>>>,
}

#[derive(Clone)]
pub struct ComputePipelineState(Rc<PipelineInner>);

impl ComputePipelineState {
    /// A number no other live compute pipeline has (its allocation's address).
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as u64
    }
    /// metal2vulkan's part, compiled now if the pipeline was made without it
    fn m2v(&self) -> Result<&M2vKernel> {
        if self.0.m2v.get().is_none() {
            KERNEL_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(self.0.function.clone()));
            let _ = self.0.m2v.set(M2vKernel::new(m2v_cache::compute(&self.0.dev.m2v, &descriptor)?)?);
        }
        Ok(self.0.m2v.get().unwrap())
    }
    fn plan_for(&self, shape: &BindShape) -> Result<Rc<PlanEntry>> {
        if let Some(p) = self.0.plans.borrow().get(shape) {
            return Ok(p.clone());
        }
        let plan = self.m2v()?.pipeline.plan(&self.0.dev.m2v, shape)?;
        if !plan.variant.is_empty() && plan.variant != self.0.variant {
            return Err("this binding shape needs another pipeline variant than the one compiled".into());
        }
        let (dev, sets) = (&self.0.dev, &self.m2v()?.pipeline.layout.sets);
        let (bindings, staged) =
            plan_bindings(&plan, &|set, binding| layout_fixed_sampler(dev, sets, set, binding), &|n| neutral_texture(dev, n))?;
        let sources = staged.into_iter().map(|(_, src)| src).collect();
        let entry = Rc::new(PlanEntry { plan, bindings, sources, states: RefCell::new(HashMap::new()) });
        self.0.plans.borrow_mut().insert(shape.clone(), entry.clone());
        Ok(entry)
    }

    /// The variant of this pipeline a binding shape needs (a pixel-coordinate or cubic sampler, an sRGB view, a
    /// storage image format, ...), compiled on first need as metal2vulkan describes: the kernel compiled under the
    /// key's lowering inputs and linked as a compiled stage. None when the pipeline as created serves the shape.
    /// Refused before, and the command buffer with it: every Core Image kernel of iconservicesagent (missing icons in
    /// System Settings, 2026-12-12).
    fn variant_for(&self, shape: &BindShape) -> Result<Option<ComputePipelineState>> {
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
                    let m2v = &self.0.dev.m2v;
                    let inputs = plan.variant.lowering_inputs(Stage::Kernel);
                    let compiled = m2v.compile_function(&self.0.function, &inputs, &Budget::standard())?;
                    let descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
                    let pipeline = m2v.compile_compute_pipeline(&descriptor, &Budget::standard())?;
                    let p = Device(self.0.dev.clone()).compute_state(pipeline, self.0.function.clone(), plan.variant.clone())?;
                    crate::nmb::compile_note(2, t);
                    crate::nmb::slow_note(&format!(
                        "compute pipeline variant compiled in {:.0} ms: {:?}",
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
        let m2v = self.m2v()?;
        let raw = unsafe {
            rg_compute_create(
                dev.raw,
                m2v.spirv.as_ptr(),
                m2v.spirv.len() as u32,
                m2v.entry.as_ptr(),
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
fn plan_bindings(
    plan: &BindingPlan,
    fixed: &dyn Fn(u32, u32) -> Result<Option<*mut rg_sampler>>,
    neutral: &dyn Fn(&metal2vulkan::bind::NeutralResource) -> Result<*mut rg_texture>,
) -> Result<(Vec<rg_binding>, Vec<(Stage, Source)>)> {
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
                WriteSource::Attachment { .. }
                | WriteSource::Neutral(_)
                | WriteSource::ColorWriteTable
                | WriteSource::CombinedImageSampler { image: ImageSource::Neutral(_), .. } => Stage::Fragment,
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
                WriteSource::CombinedImageSampler {
                    image: ImageSource::Texture { slot: ts, view, .. },
                    sampler: SamplerSource::Immutable,
                    ..
                } => (
                    RG_BIND_COMBINED,
                    false,
                    next(&mut tex),
                    Source::CombinedFixed {
                        tex: ts.index,
                        level: level_of(view.level),
                        smp: fixed(w.set, w.binding)?.ok_or_else(|| format!("set {} binding {}: no immutable sampler in the layout", w.set, w.binding))?,
                    },
                ),
                WriteSource::Attachment { color_index } => (RG_BIND_ATTACHMENT, false, *color_index, Source::Attachment),
                WriteSource::ColorWriteTable => {
                    let uniform = match w.ty {
                        vk::DescriptorType::UNIFORM_BUFFER => true,
                        vk::DescriptorType::STORAGE_BUFFER => false,
                        _ => {
                            return Err(format!(
                                "set {} binding {}: color-write table has descriptor type {:?}",
                                w.set, w.binding, w.ty
                            )
                            .into())
                        }
                    };
                    let index = if uniform { next(&mut cbuf) } else { next(&mut ssbo) };
                    (RG_BIND_BUFFER, uniform, index, Source::ColorWriteTable)
                }
                WriteSource::Neutral(n) if w.ty == vk::DescriptorType::SAMPLED_IMAGE => {
                    (RG_BIND_TEXTURE, false, next(&mut tex), Source::Neutral { tex: neutral(n)?, fixed: None, smp: None })
                }
                WriteSource::CombinedImageSampler { image: ImageSource::Neutral(n), sampler: SamplerSource::Immutable, .. } => {
                    let smp = fixed(w.set, w.binding)?
                        .ok_or_else(|| format!("set {} binding {}: no immutable sampler in the layout", w.set, w.binding))?;
                    (RG_BIND_COMBINED, false, next(&mut tex), Source::Neutral { tex: neutral(n)?, fixed: Some(smp), smp: None })
                }
                WriteSource::CombinedImageSampler {
                    image: ImageSource::Neutral(n),
                    sampler: SamplerSource::Slot { slot: ss, compare, integer, opaque_black, .. },
                    ..
                } => (
                    RG_BIND_COMBINED,
                    false,
                    next(&mut tex),
                    Source::Neutral {
                        tex: neutral(n)?,
                        fixed: None,
                        smp: Some((ss.index, (*compare, *integer, *opaque_black, None))),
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
    /// other handles hold this queue too
    pub fn shared(&self) -> bool {
        Rc::strong_count(&self.state) > 1
    }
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
        s.imageblock = (0, 0);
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

    /// Ends the context's current gallium batch here (a diagnostic: the GMEM check splits batches around a pass).
    pub fn flush_now(&mut self) {
        unsafe {
            let f = rg_flush(self.dev.0.raw);
            rg_fence_destroy(self.dev.0.raw, f);
        }
    }

    /// Submits everything recorded on the device's context since the last commit.
    pub fn commit(&mut self) {
        if !self.committed {
            self.fence = unsafe { rg_flush(self.dev.0.raw) };
            self.committed = true;
        }
    }

    /// Hands a committed command buffer's work to the kernel now (freedreno otherwise holds it until its fence is first
    /// asked about). The display takes a frame when WindowServer swaps, right after commit, waiting at most 4 ms for
    /// the swapping process's drawing to reach the GPU (kernel 0169): a frame still held here was shown before it was
    /// drawn, a black flicker (WindowServer on relish-metal, 2026-12-11).
    pub fn submit_now(&mut self) {
        if !self.fence.is_null() {
            // timeout 1 ns: flushes freedreno's deferred submits, then one poll (0 returned at once without flushing:
            // fd_pipe_wait_timeout, so this did nothing before 2026-12-13)
            let _ = unsafe { rg_fence_wait(self.dev.0.raw, self.fence, 1) };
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
    /// setImageblockWidth:height: of this encoder, 0 0 when it did not (392)
    imageblock: (u32, u32),
    /// bumped by every bind that can change the plan or the instantiation (not by new setBytes contents)
    gen: u64,
    shape: Option<(u64, BindShape)>,
    /// the plan for (bind generation, the bound state): the plan and the state (or its variant) it is for
    plan: Option<(u64, *const PipelineInner, Rc<PlanEntry>, ComputePipelineState)>,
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
            imageblock: (0, 0),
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

    pub fn set_imageblock_size(&mut self, width: u32, height: u32) {
        self.s.imageblock = (width.min(256), height.min(256));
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
            crate::nmb::note_refusal(&format!("dispatch failed: {e}"));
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
            Source::CombinedFixed { tex, level, smp } => {
                let t = texture(*tex)?;
                if applied_tex.len() <= idx {
                    applied_tex.resize(idx + 1, None);
                }
                if applied_tex[idx].as_ref() != Some(&(t.clone(), *level)) {
                    unsafe { rg_set_texture(dev, b.index, t.0.raw, *level) };
                    applied_tex[idx] = Some((t, *level));
                }
                // the device's own sampler state, never dropped while the device lives: set each time it is not the
                // last one this slot was given
                if applied_smp.len() <= idx {
                    applied_smp.resize(idx + 1, None);
                }
                applied_smp[idx] = None;
                unsafe { rg_set_sampler(dev, b.index, *smp) };
                return Ok(());
            }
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
            Source::Attachment => return Err("a kernel reads an input attachment".into()),
            Source::Neutral { tex, fixed, smp } => {
                unsafe { rg_set_texture(dev, b.index, *tex, -1) };
                if let Some(s) = fixed {
                    unsafe { rg_set_sampler(dev, b.index, *s) };
                } else if let Some((slot, key)) = smp {
                    let c = sampler(*slot)?.cso(*key)?;
                    unsafe { rg_set_sampler(dev, b.index, c.raw) };
                }
                if applied_tex.len() <= idx {
                    applied_tex.resize(idx + 1, None);
                }
                applied_tex[idx] = None;
                if applied_smp.len() <= idx {
                    applied_smp.resize(idx + 1, None);
                }
                applied_smp[idx] = None;
                return Ok(());
            }
            Source::Buffer { .. } => unreachable!(),
            Source::ColorWriteTable => return Err("the color-write table is only valid in render bindings".into()),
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

/// The parts of a grid of `threads` cut into groups of `tpg`: (first group, groups, size of each group). Metal lets the grid
/// end inside a group (dispatchThreads), which the hardware does not: the smaller groups at the ends are parts of their own.
fn grid_parts(threads: [u32; 3], tpg: [u32; 3]) -> Vec<([u32; 3], [u32; 3], [u32; 3])> {
    let mut parts = Vec::with_capacity(1);
    for m in 0..8 {
        let (mut base, mut groups, mut size) = ([0; 3], [1; 3], tpg);
        let mut some = true;
        for i in 0..3 {
            let (full, rest) = (threads[i] / tpg[i], threads[i] % tpg[i]);
            if m >> i & 1 == 0 {
                groups[i] = full;
                some &= full != 0;
            } else {
                base[i] = full;
                size[i] = rest;
                some &= rest != 0;
            }
        }
        if some {
            parts.push((base, groups, size));
        }
    }
    parts
}

impl EncState {
    /// A dispatch of a kernel from the AIR frontend (391): what it reads goes to its slots from the encoder's own tables.
    /// false: ir3 cannot compile it for this size (metal2vulkan's then).
    fn dispatch_air(&mut self, dev: *mut rg_device, grid: [u32; 3], tpg: [u32; 3], threads: bool, k: &AirKernel) -> Result<bool> {
        let tpg = tpg.map(|v| v.max(1));
        if tpg.iter().map(|v| *v as u64).product::<u64>() > 1024 {
            return Err(format!("a threadgroup of {tpg:?} threads (1024 is the most)").into());
        }
        if grid.contains(&0) {
            return Ok(true); // Metal's answer to an empty grid: nothing
        }
        let total = if threads { grid } else { [0, 1, 2].map(|i| grid[i].saturating_mul(tpg[i])) };
        let i = &k.info;
        let tg_len = if i.tg_arg != 0 { (self.table.threadgroup_lengths.get(&(i.tg_arg - 1)).copied().unwrap_or(0) + 15) & !15 } else { 0 };
        let images = &i.img[..i.nimg as usize];
        let mut srgb = 0u32;
        for (slot, metal) in images.iter().enumerate() {
            if self.textures.get(&(*metal as u32)).is_some_and(|t| unsafe { rg_texture_is_srgb(t.0.raw) }) {
                srgb |= 1 << slot;
            }
        }
        let mut parts = Vec::with_capacity(1);
        for (base, groups, size) in grid_parts(total, tpg) {
            // 392: an imageblock is as large as the group unless the encoder says otherwise; a smaller group at the grid's
            // edge covers its share of it
            let ib = match (i.ib_stride, self.imageblock) {
                (0, _) => [0; 4],
                (_, (0, _) | (_, 0)) => [tpg[0], tpg[1], size[0], size[1]],
                (_, (w, h)) => [w, h, (w * size[0]).div_ceil(tpg[0]), (h * size[1]).div_ceil(tpg[1])],
            };
            match k.state(size, tg_len, srgb, ib) {
                Some(s) => parts.push((base, groups, size, s)),
                None => return Ok(false),
            }
        }
        let mut push = rg_air_cs_push::default();
        for uniform in [true, false] {
            let list = if uniform { &i.cb[..i.ncb as usize] } else { &i.sb[..i.nsb as usize] };
            for (slot, metal) in list.iter().enumerate() {
                let index = slot as u32 + uniform as u32; // constant buffer 0 is the push block
                let idx = index as usize;
                if uniform && self.applied_cbuf.len() <= idx {
                    self.applied_cbuf.resize_with(idx + 1, || AppliedCbuf::None);
                }
                if !uniform && self.applied_ssbo.len() <= idx {
                    self.applied_ssbo.resize(idx + 1, None);
                }
                match self.bound.get(&(*metal as u32)) {
                    Some(Bound::Buffer(buf, off)) => {
                        let aligned = off & !63u64;
                        let rest = (off - aligned) as u32;
                        let range = buf.length().saturating_sub(aligned);
                        if uniform {
                            push.cb_offset[slot] = rest;
                            let want = AppliedCbuf::Buffer(buf.clone(), aligned, range.min(65536));
                            if self.applied_cbuf[idx] != want {
                                unsafe { rg_set_cbuf(dev, index, buf.0.raw, aligned, range.min(65536)) };
                                self.applied_cbuf[idx] = want;
                            }
                        } else {
                            push.sb_offset[slot] = rest;
                            let want = Some((buf.clone(), aligned, range));
                            if self.applied_ssbo[idx] != want {
                                unsafe { rg_set_ssbo(dev, index, buf.0.raw, aligned, range, true) };
                                self.applied_ssbo[idx] = want;
                            }
                        }
                    }
                    other => {
                        // setBytes, or nothing bound: zeros
                        static ZERO: [u8; 256] = [0; 256];
                        let bytes: &[u8] = if let Some(Bound::Bytes(b)) = other { b } else { &ZERO };
                        if uniform {
                            let len = (bytes.len() + 15) & !15;
                            let same = matches!(&self.applied_cbuf[idx], AppliedCbuf::Bytes(a) if a.len() == len && a[..bytes.len()] == *bytes);
                            if !same {
                                let mut padded = bytes.to_vec();
                                padded.resize(len, 0);
                                unsafe { rg_set_cbuf_bytes(dev, index, padded.as_ptr().cast(), len as u32) };
                                self.applied_cbuf[idx] = AppliedCbuf::Bytes(padded);
                            }
                        } else {
                            unsafe { rg_set_ssbo_bytes(dev, index, bytes.as_ptr().cast(), bytes.len() as u32) };
                            self.applied_ssbo[idx] = None;
                        }
                    }
                }
            }
        }
        for (idx, metal) in i.tex[..i.ntex as usize].iter().enumerate() {
            if self.applied_tex.len() <= idx {
                self.applied_tex.resize(idx + 1, None);
            }
            let want = self.textures.get(&(*metal as u32)).map(|t| (t.clone(), -1));
            if want.is_none() || self.applied_tex[idx] != want {
                let raw = want.as_ref().map_or(std::ptr::null_mut(), |t| t.0 .0.raw);
                unsafe { rg_set_texture(dev, idx as u32, raw, -1) };
                self.applied_tex[idx] = want;
            }
        }
        for (idx, metal) in i.smp[..i.nsmp as usize].iter().enumerate() {
            if self.applied_smp.len() <= idx {
                self.applied_smp.resize(idx + 1, None);
            }
            if *metal == 0xff {
                self.applied_smp[idx] = None;
                unsafe { rg_set_sampler(dev, idx as u32, i.fixed[idx]) };
            } else if let Some(s) = self.samplers.get(&(*metal as u32)) {
                let c = s.air_cso()?;
                if !self.applied_smp[idx].as_ref().is_some_and(|a| Rc::ptr_eq(a, &c)) {
                    unsafe { rg_set_sampler(dev, idx as u32, c.raw) };
                    self.applied_smp[idx] = Some(c);
                }
            }
        }
        for (idx, metal) in images.iter().enumerate() {
            if self.applied_img.len() <= idx {
                self.applied_img.resize(idx + 1, None);
            }
            // u32::MAX: bound as the view it is, which metal2vulkan's path (level 0 of the resource) does not do
            let want = self.textures.get(&(*metal as u32)).map(|t| (t.clone(), u32::MAX));
            if want.is_none() || self.applied_img[idx] != want {
                let raw = want.as_ref().map_or(std::ptr::null_mut(), |t| t.0 .0.raw);
                unsafe { rg_set_image_view(dev, idx as u32, raw) };
                self.applied_img[idx] = want;
            }
        }
        unsafe { rg_dispatch_barrier(dev) };
        for a in 0..3 {
            push.size[a] = tpg[a];
            push.groups[a] = total[a].div_ceil(tpg[a]);
            push.threads[a] = total[a];
        }
        for (base, groups, size, state) in &parts {
            if !self.applied_state.as_ref().is_some_and(|a| Rc::ptr_eq(a, state)) {
                unsafe { rg_bind_compute(dev, state.raw) };
                self.applied_state = Some(state.clone());
            }
            push.base[..3].copy_from_slice(base);
            let bytes = unsafe { std::slice::from_raw_parts((&push as *const rg_air_cs_push).cast::<u8>(), std::mem::size_of::<rg_air_cs_push>()) };
            if self.push != bytes {
                unsafe { rg_set_cbuf_bytes(dev, 0, bytes.as_ptr().cast(), bytes.len() as u32) };
                self.push.clear();
                self.push.extend_from_slice(bytes);
            }
            unsafe { rg_dispatch(dev, groups.as_ptr(), size.as_ptr()) };
        }
        Ok(true)
    }

    fn state(&self) -> BindState {
        let mut state = BindState::default();
        state.stages.insert(Stage::Kernel, self.table.clone());
        state
    }

    fn dispatch(&mut self, dev: *mut rg_device, grid: [u32; 3], tpg: [u32; 3], threads: bool) -> Result<()> {
        let pso = self.pso.clone().ok_or("dispatch without a compute pipeline state")?;
        if let Some(k) = pso.0.air.as_ref().filter(|_| !pso.0.air_off.get()) {
            if self.dispatch_air(dev, grid, tpg, threads, k)? {
                return Ok(());
            }
            pso.0.air_off.set(true);
        }

        // the plan: memoized per shape, the shape recomputed only after a bind
        let cached = match &self.plan {
            Some((g, p, e, v)) if *g == self.gen && std::ptr::eq(*p, Rc::as_ptr(&pso.0)) => Some((e.clone(), v.clone())),
            _ => None,
        };
        let (plan, pso) = match cached {
            Some(c) => c,
            None => {
                if self.shape.as_ref().map(|s| s.0) != Some(self.gen) {
                    let shape = self.state().shape();
                    self.shape = Some((self.gen, shape));
                }
                let shape = &self.shape.as_ref().unwrap().1;
                let base = Rc::as_ptr(&pso.0);
                let pso = match pso.variant_for(shape)? {
                    Some(v) => v,
                    None => pso,
                };
                let entry = pso.plan_for(shape)?;
                self.plan = Some((self.gen, base, entry.clone(), pso.clone()));
                (entry, pso)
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
                let mut push = vec![0u8; pso.m2v()?.push_size as usize];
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

        // the dispatches before this one done and their writes visible (rg_dispatch_barrier); the regions of one
        // dispatch run together. A concurrent encoder's dispatches are serialized too.
        unsafe { rg_dispatch_barrier(dev) };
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

    /// `copyFromBuffer:...toTexture:...` and back for a compressed texture (ASTC, ETC2; 371): the a6xx has no linear image
    /// of one to copy through, so the CPU hands the blocks to gallium, which keeps the upload in order with the GPU's work
    /// (as replaceRegion's). `taken`: the source's bytes from `offset` on, read when the copy was encoded.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_compressed(
        &mut self,
        buf: &Buffer,
        taken: Option<&[u8]>,
        offset: u64,
        bytes_per_row: u32,
        texture: &Texture,
        slice: u32,
        level: u32,
        region: Region,
        to_texture: bool,
    ) {
        let need = compressed_bytes(texture, &region, bytes_per_row);
        let r = if offset.checked_add(need).is_none_or(|e| e > buf.0.length) {
            Err(format!("a compressed copy of {need} bytes at {offset} does not fit in a buffer of {}", buf.0.length).into())
        } else if let (Some(bytes), true) = (taken, to_texture) {
            texture.replace_region(region, level, slice, bytes, bytes_per_row, 0)
        } else {
            unsafe { rg_buffer_cpu_sync(self.cb.dev.0.raw, buf.0.raw, !to_texture) };
            // (a mirrored buffer: the GPU's copy, which commit filled and copies back when the work is done)
            let base = if buf.is_mirror() { buf.0.mirror } else { buf.0.contents };
            let at = unsafe { base.add(offset as usize) };
            if to_texture {
                texture.replace_region(region, level, slice, unsafe { std::slice::from_raw_parts(at, need as usize) }, bytes_per_row, 0)
            } else {
                let r = texture.get_bytes(unsafe { std::slice::from_raw_parts_mut(at, need as usize) }, bytes_per_row, 0, region, level, slice);
                if buf.is_imported() {
                    cpu_cache_flush(at, need);
                }
                r
            }
        };
        if let Err(e) = r {
            self.fail(e.to_string());
        }
    }

    /// `generateMipmapsForTexture:`
    pub fn generate_mipmaps(&mut self, texture: &Texture) {
        if !unsafe { rg_generate_mipmaps(self.cb.dev.0.raw, texture.0.raw) } {
            self.fail(format!("cannot generate the mipmaps of a texture of format {}", texture.0.desc.pixel_format));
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
            crate::nmb::note_refusal(&format!("blit failed: {e}"));
            self.cb.error = Some(e);
        }
    }
}


/// A pixel format's block in pixels: 1x1 for every uncompressed format, 4x4 for ASTC 4x4 and ETC2, and so on
/// (rg_format_bytes is the bytes of one block). 2026-12-13: iOS 27's backboardd samples ASTC textures.
pub fn format_block(pixel_format: u32) -> (u32, u32) {
    let (mut w, mut h) = (1u32, 1u32);
    unsafe { rg_format_block(pixel_format, &mut w, &mut h) };
    (w.max(1), h.max(1))
}

/// The bytes a region of a texture covers in client memory: Metal's bytesPerRow / bytesPerImage count rows of blocks
/// for a compressed format, so the last row holds width / block-width blocks.
fn region_bytes(pixel_format: u32, bytes_per_block: u32, region: &Region, bytes_per_row: u32, bytes_per_image: u32) -> u64 {
    let (bw, bh) = format_block(pixel_format);
    let blocks_x = (region.size[0] as u64).div_ceil(bw as u64);
    let rows = (region.size[1] as u64).div_ceil(bh as u64);
    (region.size[2] as u64 - 1) * bytes_per_image as u64 + (rows.max(1) - 1) * bytes_per_row as u64 + blocks_x * bytes_per_block as u64
}

/// The bytes a one-slice region of a compressed texture covers in a buffer with rows of blocks `bytes_per_row` apart.
pub fn compressed_bytes(texture: &Texture, region: &Region, bytes_per_row: u32) -> u64 {
    region_bytes(texture.0.desc.pixel_format, texture.0.bytes_per_pixel, region, bytes_per_row, 0)
}

/// metal2vulkan's compiled pipelines, kept (2026-12-13). The translation from Metal (AIR) to SPIR-V ran again for every
/// pipeline object, even one identical to the last: iOS 27's backboardd spent ~400 ms on each of six identical glass
/// pipelines after a restart and ~360 ms on each Core Animation uber variant with every ir3 shader already in the disk
/// cache (13 s of pipeline creation in its first 30 s). metal2vulkan keys a pipeline before compiling (SHA-256 over the
/// functions, specialization, descriptor and device profile) and encodes / decodes a compiled one with its own checks
/// (versions, key, device, checksum: any mismatch is a miss); it leaves the storage to us. Kept in memory for the
/// process and on disk in /var/local/relish-shader-cache/m2v (shared by every process, like ir3's cache beside it).
/// /var/local/relish-nmb-no-m2v-cache: compile every time (a diagnostic).
pub(crate) mod m2v_cache {
    use super::{Budget, Result};
    use metal2vulkan::cache::{PipelineArtifact, PipelineKey, VariantKey};
    use metal2vulkan::device::Device;
    use metal2vulkan::pipeline::{
        ComputePipeline, ComputePipelineDescriptor, RenderPipeline, RenderPipelineDescriptor, StageEntries,
    };
    use std::collections::HashMap;
    use std::sync::Mutex;

    const DIR: &str = "/var/local/relish-shader-cache/m2v";
    static RENDER: Mutex<Option<HashMap<PipelineKey, RenderPipeline>>> = Mutex::new(None);
    static COMPUTE: Mutex<Option<HashMap<PipelineKey, ComputePipeline>>> = Mutex::new(None);

    fn path(key: &PipelineKey) -> String {
        let hex: String = key.0.iter().map(|b| format!("{b:02x}")).collect();
        format!("{DIR}/{hex}.m2v")
    }

    fn off() -> bool {
        crate::nmb::runtime_flag("no-m2v-cache")
    }

    /// The disk copy (written to a temporary name and renamed: a reader never sees half a file). Best effort: a
    /// process that may not write there just compiles again next time.
    fn store(key: &PipelineKey, bytes: &[u8]) {
        if std::fs::metadata(DIR).is_err() && std::fs::create_dir(DIR).is_ok() {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(DIR, std::fs::Permissions::from_mode(0o1777));
        }
        let final_path = path(key);
        let tmp = format!("{final_path}.{}.tmp", std::process::id());
        if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, &final_path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    fn load<T: PipelineArtifact>(key: &PipelineKey, dev: &Device) -> Option<T> {
        let bytes = std::fs::read(path(key)).ok()?;
        T::from_bytes_for_key(&bytes, key, dev).ok()
    }

    /// 331: this build of librelish_nmb.dylib, as its size and modification time (dladdr): part of each front key, so
    /// another build never maps a front key to a pipeline key it would not make. None: not known (no front keys).
    pub(crate) fn build_id() -> Option<&'static str> {
        use std::sync::OnceLock;
        static ID: OnceLock<Option<String>> = OnceLock::new();
        ID.get_or_init(|| {
            // 342: what a front key's answer depends on -- metal2vulkan's sources and relish's conversion of a
            // descriptor for it (render.rs) -- instead of the dylib's path, size and time: every install made every
            // front key new, and the first minute after one paid metal2vulkan's whole decode for each pipeline again
            // on Core Animation's thread (109 pipelines, 2.3 s in one 10 s window, pull341.txt). FRONT_VERSION: raise
            // when m2v_cache's own use of the key changes.
            const FRONT_VERSION: u32 = 2;
            use sha2::{Digest, Sha256};
            // 343: only the parts of render.rs between "// relish-front-key {" and "}" lines (front_key and
            // m2v_desc): any other edit of render.rs made every front key new too
            let src = include_str!("render.rs");
            let mut part = String::new();
            let mut on = false;
            for line in src.lines() {
                match line.trim() {
                    "// relish-front-key {" => on = true,
                    "// relish-front-key }" => on = false,
                    _ if on => {
                        part.push_str(line);
                        part.push('\n');
                    }
                    _ => {}
                }
            }
            let conv: [u8; 32] = Sha256::digest(if part.is_empty() { src } else { part.as_str() }.as_bytes()).into();
            let conv: String = conv.iter().take(8).map(|b| format!("{b:02x}")).collect();
            Some(format!("v{FRONT_VERSION}:{conv}:{}", metal2vulkan::cache::SOURCE_DIGEST))
        })
        .as_deref()
    }

    const FRONT_DIR: &str = "/var/local/relish-shader-cache/m2v/front";
    /// front key (with the variant) -> metal2vulkan's pipeline key, this process (331)
    static FRONT: Mutex<Option<HashMap<[u8; 32], PipelineKey>>> = Mutex::new(None);

    /// The pipeline key a front key was found to have, here or on disk.
    fn front_lookup(front: &[u8; 32]) -> Option<PipelineKey> {
        if let Some(k) = FRONT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(front) {
            return Some(*k);
        }
        let hex: String = front.iter().map(|b| format!("{b:02x}")).collect();
        let bytes = std::fs::read(format!("{FRONT_DIR}/{hex}")).ok()?;
        let arr: [u8; 32] = bytes.as_slice().try_into().ok()?;
        let k = PipelineKey::new(arr);
        FRONT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(*front, k);
        Some(k)
    }

    fn front_store(front: &[u8; 32], key: &PipelineKey) {
        FRONT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(*front, *key);
        if std::fs::metadata(FRONT_DIR).is_err() {
            let _ = std::fs::create_dir(DIR);
            if std::fs::create_dir(FRONT_DIR).is_ok() {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(DIR, std::fs::Permissions::from_mode(0o1777));
                let _ = std::fs::set_permissions(FRONT_DIR, std::fs::Permissions::from_mode(0o1777));
            }
        }
        let hex: String = front.iter().map(|b| format!("{b:02x}")).collect();
        let final_path = format!("{FRONT_DIR}/{hex}");
        let tmp = format!("{final_path}.{}.tmp", std::process::id());
        if std::fs::write(&tmp, key.0).is_ok() && std::fs::rename(&tmp, &final_path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    /// 331: front keys used / found / made these 10 s (the frametimes replay line)
    pub(crate) static FRONT_STATS: Mutex<[u64; 3]> = Mutex::new([0; 3]);

    pub(crate) fn render(dev: &Device, d: &RenderPipelineDescriptor, variant: &VariantKey, front: Option<[u8; 32]>) -> Result<RenderPipeline> {
        let compile = || -> Result<RenderPipeline> {
            Ok(if variant.is_empty() {
                dev.compile_render_pipeline(d, &Budget::standard())?
            } else {
                dev.compile_render_variant(d, variant, &Budget::standard())?
            })
        };
        if off() {
            return compile();
        }
        // 331: the front key (with the variant), unless /var/local/relish-nmb-no-front-key
        let front = front.filter(|_| !crate::nmb::runtime_flag("no-front-key")).map(|f| {
            if variant.is_empty() {
                f
            } else {
                use sha2::{Digest, Sha256};
                let mut h = Sha256::new();
                h.update(f);
                h.update(format!("{variant:?}").as_bytes());
                h.finalize().into()
            }
        });
        let st = |i: usize| FRONT_STATS.lock().unwrap_or_else(|e| e.into_inner())[i] += 1;
        if front.is_some() {
            st(0);
        }
        if let Some(key) = front.as_ref().and_then(front_lookup) {
            if let Some(p) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&key) {
                st(1);
                return Ok(p.clone());
            }
            if let Some(p) = load::<RenderPipeline>(&key, dev) {
                st(1);
                RENDER.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, p.clone());
                return Ok(p);
            }
        }
        let key = match dev.render_variant_key(d, variant, &Budget::standard(), &StageEntries::new()) {
            Ok(k) => k.pipeline,
            Err(_) => return compile(), // the compile gives the real error
        };
        if let Some(f) = &front {
            st(2);
            front_store(f, &key);
        }
        if let Some(p) = RENDER.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&key) {
            return Ok(p.clone());
        }
        let p = match load::<RenderPipeline>(&key, dev) {
            Some(p) => p,
            None => {
                let p = compile()?;
                store(&key, &p.to_bytes());
                p
            }
        };
        RENDER.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, p.clone());
        Ok(p)
    }

    pub(crate) fn compute(dev: &Device, d: &ComputePipelineDescriptor) -> Result<ComputePipeline> {
        let compile = || -> Result<ComputePipeline> { Ok(dev.compile_compute_pipeline(d, &Budget::standard())?) };
        if off() {
            return compile();
        }
        let key = dev.compute_pipeline_key(d);
        if let Some(p) = COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&key) {
            return Ok(p.clone());
        }
        let p = match load::<ComputePipeline>(&key, dev) {
            Some(p) => p,
            None => {
                let p = compile()?;
                store(&key, &p.to_bytes());
                p
            }
        };
        COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, p.clone());
        Ok(p)
    }
}
