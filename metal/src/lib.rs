//! relish-metal (M4): a Metal-shaped compute API straight on gallium freedreno, without Vulkan.
//!
//! The AIR frontend (src/compiler/air) reads Metal's shaders and `src/gallium/relish_gallium.c` compiles them (ir3) and runs them. This
//! crate is the Metal side: devices, libraries, pipelines, buffers, queues, command buffers and encoders, with the per-call work kept
//! small: each Metal buffer, texture and sampler has a fixed gallium slot per pipeline, and only what changed goes to gallium. Until 404
//! metal2vulkan compiled what the AIR frontend refused.
//! One gallium context per device: command buffers record into it in encoding order, and `commit` submits what was
//! recorded. Not thread-safe (`Device` is `!Send`). Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
// 350: relish's shared objects counted atomically (Arc, under the old name): the encode thread records Core
// Animation's calls (cloning the textures, buffers and pipelines they name) without the driver lock while the replay
// thread replays under it (nmb.rs entry_split). Their other state is still only touched under the lock.
use std::sync::Arc as Rc;

pub mod airlib;
pub mod argbuf;
pub mod bench;
pub mod ffi;
pub mod flags;
pub mod nmb;
pub mod render;
#[cfg(feature = "offline")]
pub mod smoke;
pub mod tables;
pub use render::*;

use ffi::*;
pub use airlib::{ConstantValue as FunctionConstantValue, ConstantValues as FunctionConstantValues, FunctionDescriptor, FunctionStage};
pub use tables::SamplerDescriptor;
pub type Error = Box<dyn std::error::Error>;
pub type Result<T> = std::result::Result<T, Error>;

struct DeviceInner {
    raw: *mut rg_device,
    next_buffer: Cell<u64>,
    /// the encoder state whose gallium bindings the context holds now (`EncState::id`)
    ctx_owner: Cell<u64>,
    next_state: Cell<u64>,
    /// 384: the shaders of every render pipeline made, by OwnAsk's key: a game makes the same
    /// functions into many pipelines that differ in blending or formats
    own_shaders: RefCell<HashMap<u64, Rc<render::AirNative>>>,
    /// 335: textures of their own (not views, not over a buffer) nothing holds any more, kept for the next texture of
    /// the same description (TexturePool)
    tex_pool: std::sync::Mutex<TexturePool>,
    /// 373: the kernels that turn a YCbCr surface into RGB (Texture::ycbcr_gpu; ycbcr.metal), [1] for 8-bit 4:2:0 (374), made at
    /// their first use; Some(None): it could not be made, and the CPU converts. (They hold no DeviceInner: raw handles)
    ycbcr_kernels: [RefCell<Option<Option<YCbCrKernel>>>; 2],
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
        self.own_shaders.borrow_mut().clear();
        for (_, raw, _, _) in self.tex_pool.lock().unwrap_or_else(|e| e.into_inner()).free.drain(..) {
            unsafe { rg_texture_destroy(self.raw, raw) };
        }
        for k in self.ycbcr_kernels.iter().filter_map(|k| k.borrow_mut().take().flatten()) {
            unsafe {
                rg_compute_destroy(self.raw, k.state);
                rg_air_kernel_destroy(k.kernel);
            }
        }
        unsafe { rg_device_destroy(self.raw) }
    }
}

#[derive(Clone, Copy)]
struct YCbCrKernel {
    kernel: *mut rg_air_kernel,
    state: *mut rg_compute,
}

impl DeviceInner {
    /// 373, 374: a YCbCr kernel (ycbcr.metal), None where it cannot be made
    fn ycbcr_kernel(&self, words420: bool) -> Option<YCbCrKernel> {
        let slot = &self.ycbcr_kernels[words420 as usize];
        if let Some(k) = *slot.borrow() {
            return k;
        }
        let made = || -> Result<YCbCrKernel> {
            let lib = airlib::Library::parse(include_bytes!("ycbcr.metallib"))?;
            let f = FunctionDescriptor::new(lib.function(if words420 { "ycbcr420" } else { "ycbcr" })?);
            let mut ready = KernelReady::new(self.raw as usize, &f)?;
            if ready.state.is_null() {
                return Err("it waits for a threadgroup size".into());
            }
            Ok(YCbCrKernel { kernel: std::mem::replace(&mut ready.kernel, std::ptr::null_mut()), state: std::mem::replace(&mut ready.state, std::ptr::null_mut()) })
        };
        let k = made();
        let what = if words420 { "8-bit 4:2:0 YCbCr" } else { "YCbCr" };
        nmb::note(&format!("{what} pictures: {}", k.as_ref().map_or_else(|e| format!("no GPU kernel: {e}"), |_| "converted by the GPU".into())));
        let k = k.ok();
        *slot.borrow_mut() = Some(k);
        k
    }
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

/// 417
pub(crate) const NO_MEMORY: &str = "the GPU's memory is used up: nothing new is started until some is free";

impl Device {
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
        let raw = unsafe { rg_device_create() };
        if raw.is_null() {
            return Err("no gallium device (relish_gallium: see stderr)".into());
        }
        if flags::SPARE {
            unsafe { darwin_memory_ready() }; // (the buffers kept back, made before they are needed)
        }
        Ok(Device(Rc::new(DeviceInner {
            raw,
            next_buffer: Cell::new(1),
            ctx_owner: Cell::new(0),
            next_state: Cell::new(1),
            own_shaders: RefCell::new(HashMap::new()),
            tex_pool: std::sync::Mutex::new(TexturePool::default()),
            ycbcr_kernels: [RefCell::new(None), RefCell::new(None)],
        })))
    }

    pub fn name(&self) -> String {
        unsafe { CStr::from_ptr(rg_device_name(self.0.raw)) }.to_string_lossy().into_owned()
    }

    /// `newLibraryWithData:` for an `.air` file or a `.metallib`.
    pub fn new_library_with_data(&self, bytes: &[u8]) -> Result<Library> {
        let bytes = air64_slice(bytes)?;
        let inner = if bytes.starts_with(b"MTLB") { airlib::Library::parse(bytes)? } else { airlib::Library::from_air(bytes, describe_air(bytes)?) };
        Ok(Library { inner, tag: 0 })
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
        self.new_compute_pipeline_state_ready(KernelReady::new(self.raw_device(), &function))
    }

    /// The same with the kernel made ready before (KernelReady, without the driver lock). What cannot be compiled is an error, as
    /// Metal answers; but for a kernel that reads an argument buffer: nothing here can fill one, so its pipeline is made (iOS's
    /// camera makes such a one with all its others, and may never use it) and each dispatch of it fails instead, as until 404.
    pub fn new_compute_pipeline_state_ready(&self, ready: Result<KernelReady>) -> Result<ComputePipelineState> {
        use std::sync::atomic::Ordering::Relaxed;
        if flags::SPARE && !unsafe { darwin_memory_ready() } {
            return Err(NO_MEMORY.into());
        }
        let mut ready = match ready {
            Ok(r) => r,
            Err(e) => {
                KERNEL_STATS[1].fetch_add(1, Relaxed);
                let why = e.to_string();
                if !why.contains("argument buffer") {
                    return Err(e);
                }
                return Ok(ComputePipelineState(Rc::new(PipelineInner { kernel: Err(why) })));
            }
        };
        let mut info: rg_air_cs_info = unsafe { std::mem::zeroed() };
        unsafe { rg_air_kernel_info(self.0.raw, ready.kernel, &mut info) };
        let mut states = HashMap::new();
        if !ready.state.is_null() {
            let state = Rc::new(ComputeState { dev: self.0.clone(), raw: std::mem::replace(&mut ready.state, std::ptr::null_mut()) });
            states.insert(([0; 3], Vec::new(), 0, [0; 4]), state);
        }
        let kernel = AirKernel { dev: self.0.clone(), raw: std::mem::replace(&mut ready.kernel, std::ptr::null_mut()), info, states: RefCell::new(states) };
        KERNEL_STATS[0].fetch_add(1, Relaxed);
        Ok(ComputePipelineState(Rc::new(PipelineInner { kernel: Ok(kernel) })))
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
            air: RefCell::new([None, None]),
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
        let inner =
            TextureInner { dev: dev.clone(), raw, desc: desc.clone(), bytes_per_pixel: bpp, _backing: backing, shadow: None, shadow_sum: Cell::new(0), shadow_stage: RefCell::new(None), over: None, ycbcr: None, poolable: Cell::new(false), aliasable: std::sync::atomic::AtomicBool::new(false) };
        live::add(&live::TEXTURES, &live::TEXTURE_BYTES, inner.bytes());
        Ok(Texture(Rc::new(inner)))
    }
}

/// A string the C side made, freed here; Err: what it said instead.
fn from_c(why: &[std::ffi::c_char], s: *mut std::ffi::c_char) -> Result<String> {
    extern "C" {
        fn free(p: *mut std::ffi::c_void);
    }
    if s.is_null() {
        return Err(unsafe { CStr::from_ptr(why.as_ptr()) }.to_string_lossy().into_owned().into());
    }
    let out = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
    unsafe { free(s.cast()) };
    Ok(out)
}

/// 403: what a bare AIR module holds (relish_gallium.h rg_air_describe)
fn describe_air(bytes: &[u8]) -> Result<airlib::Described> {
    let mut why = [0 as std::ffi::c_char; 300];
    let s = unsafe { rg_air_describe(bytes.as_ptr(), bytes.len(), why.as_mut_ptr(), why.len()) };
    let text = from_c(&why, s)?;
    let mut d = airlib::Described { name: String::new(), stage: FunctionStage::Other, patch: (0, 0), constants: Vec::new(), attributes: Vec::new() };
    for line in text.lines() {
        let number = |s: &str| s.parse::<u32>().unwrap_or(0);
        if let Some((kind, points)) = line.strip_prefix("patch ").and_then(|l| l.split_once(' ')) {
            d.patch = (kind.parse().unwrap_or(0), points.parse().unwrap_or(0));
            continue;
        }
        if let Some((stage, name)) = line.strip_prefix("entry ").and_then(|l| l.split_once(' ')) {
            d.name = name.to_string();
            d.stage = match number(stage) {
                0 => FunctionStage::Vertex,
                1 => FunctionStage::Fragment,
                2 => FunctionStage::Kernel,
                _ => FunctionStage::Visible,
            };
            continue;
        }
        let mut w = line.splitn(5, ' ');
        let (kind, a, b, c, name) = (w.next(), w.next(), w.next(), w.next(), w.next().unwrap_or("").to_string());
        let (data_type, index, flag) = (a.map_or(0, number), b.map_or(0, number), c == Some("1"));
        match kind {
            Some("constant") => d.constants.push(airlib::Constant { name, data_type, index, required: flag }),
            Some("attribute") => d.attributes.push(airlib::Attribute { name, index, data_type, active: flag, patch: false, control_point: false }),
            _ => {}
        }
    }
    Ok(d)
}

/// 403: a function's arguments for a pipeline's reflection: a JSON list (relish_gallium.h rg_air_reflect)
pub(crate) fn reflect(f: &FunctionDescriptor) -> Result<String> {
    let mut why = [0 as std::ffi::c_char; 300];
    let ask = render::AskStage::new(f).ok_or("a function whose name holds a NUL")?;
    let s = ask.with(|stage| unsafe { rg_air_reflect(stage, why.as_mut_ptr(), why.len()) });
    from_c(&why, s)
}

#[derive(Clone)]
pub struct Library {
    inner: airlib::Library,
    /// where a capture finds this library's bytes again (nmb: the hash of a library saved with dump-libs; 0 none)
    pub tag: u64,
}

impl Library {
    /// The functions in table order: name and stage.
    pub fn function_list(&self) -> Vec<(String, FunctionStage)> {
        self.inner.functions().map(|(n, s)| (n.to_string(), s)).collect()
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
    /// its gallium states, made when first bound: pixel coordinates by the hardware's unnormalized mode; 403: [1] for the
    /// shaders that sample with it comparing (sample_compare), which until then got one that never passes
    air: RefCell<[Option<Rc<SamplerCso>>; 2]>,
}

/// MTLSamplerState
#[derive(Clone)]
pub struct SamplerState(Rc<SamplerInner>);

impl SamplerState {
    /// The address that names this sampler (a capture's key for its descriptor).
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as *const u8 as u64
    }
    fn air_cso(&self, compare: bool) -> Result<Rc<SamplerCso>> {
        if let Some(c) = &self.0.air.borrow()[compare as usize] {
            return Ok(c.clone());
        }
        let v = tables::sampler(&self.0.desc, compare);
        let d = rg_sampler_desc {
            mag_filter: v.mag_filter,
            min_filter: v.min_filter,
            mipmap_mode: v.mipmap_mode,
            address: v.address,
            lod_bias: 0.0,
            min_lod: v.min_lod,
            max_lod: v.max_lod,
            max_anisotropy: v.max_anisotropy,
            compare: v.compare,
            border_color: v.border_color,
            reduction: 0,
            unnormalized: v.unnormalized,
        };
        let raw = unsafe { rg_sampler_create(self.0.dev.raw, &d) };
        if raw.is_null() {
            return Err("gallium could not make the sampler state".into());
        }
        let c = Rc::new(SamplerCso { dev: self.0.dev.clone(), raw });
        self.0.air.borrow_mut()[compare as usize] = Some(c.clone());
        Ok(c)
    }
}

impl Texture {
    /// 372: an RGBA8 texture that shows a two-plane surface; converted by ycbcr_refresh (now, where the CPU does it)
    pub fn new_ycbcr(desc: &TextureDescriptor, source: YCbCr) -> Result<Texture> {
        if !source.fits(desc.width, desc.height) {
            return Err(format!("a {}x{} YCbCr texture does not fit in its surface", desc.width, desc.height).into());
        }
        // (the kernel writes it as an image: MTLTextureUsageShaderWrite)
        let gpu = desc.pixel_format == 70 && source.buffer.is_imported() && source.buffer.0.dev.ycbcr_kernel(false).is_some();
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
        let by_words = if !s.wide && s.half == (true, true) && whole { dev.ycbcr_kernel(true) } else { None };
        let words420 = by_words.is_some();
        let Some(k) = by_words.or_else(|| dev.ycbcr_kernel(false)) else { return };
        let groups = if words420 { [w.div_ceil(32), h.div_ceil(16), 1] } else { [w.div_ceil(8), h.div_ceil(8), 1] };
        let block = [8u32, 8, 1];
        // the kernels' one device buffer, one constant buffer and one image are at slots 0, 1 (0 is the push block) and 0
        let push = rg_air_cs_push {
            size: [8, 8, 1, 0],
            groups: [groups[0], groups[1], 1, 0],
            threads: [groups[0] * 8, groups[1] * 8, 1, 0],
            ..Default::default()
        };
        unsafe {
            rg_bind_stages(dev.raw, RG_STAGE_CS);
            rg_dispatch_barrier(dev.raw);
            rg_bind_compute(dev.raw, k.state);
            rg_set_ssbo(dev.raw, 0, s.buffer.0.raw, 0, s.buffer.length(), false);
            rg_set_image_view(dev.raw, 0, self.0.raw);
            rg_set_cbuf_bytes(dev.raw, 0, (&push as *const rg_air_cs_push).cast(), std::mem::size_of::<rg_air_cs_push>() as u32);
            rg_set_cbuf_bytes(dev.raw, 1, params.as_ptr().cast(), 64);
            rg_dispatch(dev.raw, groups.as_ptr(), block.as_ptr());
            // nothing of it left bound: gallium would count every later dispatch as writing the picture
            rg_set_image_view(dev.raw, 0, std::ptr::null_mut());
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

struct ComputeState {
    dev: Rc<DeviceInner>,
    raw: *mut rg_compute,
}

impl Drop for ComputeState {
    fn drop(&mut self) {
        unsafe { rg_compute_destroy(self.dev.raw, self.raw) }
    }
}

/// 391: compute pipelines made since the process started, and those refused (404)
pub(crate) static KERNEL_STATS: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// 402: 32 bits that stand for a bound buffer's address in a shader that compares it with nil or with another's (nir_air.h): never 0,
/// `offset` counted in, so the same place bound twice is equal
pub(crate) fn address_word(buffer: &Buffer, offset: u64) -> u32 {
    ((buffer.0.gpu_address >> 32) as u32).wrapping_mul(0x9e37_79b0).wrapping_add(offset as u32).max(1)
}

/// The same for setBytes: a place of its own.
pub(crate) fn address_word_bytes(index: u32) -> u32 {
    0xb17e_0001 + (index << 8)
}

/// A kernel translated by the AIR frontend, and compiled when any threadgroup size does, before its pipeline is made: on the calling
/// thread, without the driver lock.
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
    /// Err: why it cannot be compiled (in the log once)
    pub fn new(dev: usize, function: &FunctionDescriptor) -> Result<KernelReady> {
        let name = function.function.name();
        let refuse = |why: &str| -> Error {
            let e = format!("kernel {name}: {why}");
            render::refusal_note(&e);
            e.into()
        };
        let ask = render::AskStage::new(function).ok_or("a function whose name holds a NUL")?;
        let mut why = [0 as std::ffi::c_char; 400];
        let dev = dev as *mut rg_device;
        let kernel = ask.with(|stage| unsafe { rg_air_kernel_create(dev, stage, why.as_mut_ptr(), why.len()) });
        if kernel.is_null() {
            return Err(refuse(&unsafe { CStr::from_ptr(why.as_ptr()) }.to_string_lossy()));
        }
        let mut ready = KernelReady { dev, kernel, state: std::ptr::null_mut() };
        if !unsafe { rg_air_kernel_is_sized(kernel) } {
            ready.state = unsafe { rg_air_kernel_state(dev, kernel, [1u32; 3].as_ptr(), std::ptr::null(), 0, [1u32; 4].as_ptr()) };
            if ready.state.is_null() {
                return Err(refuse("ir3 does not compile it"));
            }
        }
        Ok(ready)
    }
}

/// A pipeline's kernel from the AIR frontend, with its compiled states by (threadgroup size when it matters, threadgroup
/// argument's length, sRGB images, imageblock: its size and the part of it a group covers).
struct AirKernel {
    dev: Rc<DeviceInner>,
    raw: *mut rg_air_kernel,
    info: rg_air_cs_info,
    states: RefCell<HashMap<([u32; 3], Vec<u32>, u32, [u32; 4]), Rc<ComputeState>>>,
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
    fn state(&self, size: [u32; 3], tg: &[u32], srgb: u32, ib: [u32; 4]) -> Option<Rc<ComputeState>> {
        let key = (if self.info.sized != 0 { size } else { [0; 3] }, tg.to_vec(), srgb, ib);
        if let Some(s) = self.states.borrow().get(&key) {
            return Some(s.clone());
        }
        let t = crate::nmb::slow_clock();
        let lens: [u32; 31] = std::array::from_fn(|i| tg.get(i).copied().unwrap_or(0));
        let raw = unsafe { rg_air_kernel_state(self.dev.raw, self.raw, size.as_ptr(), lens.as_ptr(), srgb, ib.as_ptr()) };
        if raw.is_null() {
            return None;
        }
        crate::nmb::compile_note(2, t);
        let s = Rc::new(ComputeState { dev: self.dev.clone(), raw });
        self.states.borrow_mut().insert(key, s.clone());
        Some(s)
    }
}

impl rg_air_cs_info {
    /// where the binding for one of its Metal indices is kept (406: an argument buffer's member has a place of its own)
    fn at(&self, kind: u8, metal: u8) -> u32 {
        let member = flags::ARGBUF && self.members[..self.nmembers as usize].iter().any(|m| m.kind == kind && m.index == metal);
        metal as u32 + if member { argbuf::AT } else { 0 }
    }
}

struct PipelineInner {
    /// Err: it was made though it cannot run (Device::new_compute_pipeline_state_ready), and why
    kernel: std::result::Result<AirKernel, String>,
}

#[derive(Clone)]
pub struct ComputePipelineState(Rc<PipelineInner>);

impl ComputePipelineState {
    /// A number no other live compute pipeline has (its allocation's address).
    pub fn id(&self) -> u64 {
        Rc::as_ptr(&self.0) as u64
    }
    /// 406: what its kernel reads through argument buffers
    pub fn members(&self) -> &[rg_air_member] {
        self.0.kernel.as_ref().map_or(&[], |k| &k.info.members[..if flags::ARGBUF { k.info.nmembers as usize } else { 0 }])
    }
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
            || !s.threadgroup_lengths.is_empty()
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

/// What an encoder tracks: Metal's bindings and what gallium holds.
struct EncState {
    id: u64,
    pso: Option<ComputePipelineState>,
    threadgroup_lengths: BTreeMap<u32, u32>,
    bound: BTreeMap<u32, Bound>,
    textures: BTreeMap<u32, Texture>,
    samplers: BTreeMap<u32, SamplerState>,
    /// setImageblockWidth:height: of this encoder, 0 0 when it did not (392)
    imageblock: (u32, u32),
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
            threadgroup_lengths: BTreeMap::new(),
            bound: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            imageblock: (0, 0),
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
    }

    pub fn set_buffer(&mut self, buffer: &Buffer, offset: u64, index: u32) {
        self.set_slots |= 1u64 << (index & 63);
        let s = &mut self.s;
        if let Some(Bound::Buffer(b, o)) = s.bound.get(&index) {
            if Rc::ptr_eq(&b.0, &buffer.0) && *o == offset {
                return;
            }
        }
        s.bound.insert(index, Bound::Buffer(buffer.clone(), offset));
    }

    pub fn set_bytes(&mut self, bytes: &[u8], index: u32) {
        self.set_slots |= 1u64 << (index & 63);
        let s = &mut self.s;
        if let Some(Bound::Bytes(old)) = s.bound.get_mut(&index) {
            if old.len() == bytes.len() {
                old.copy_from_slice(bytes);
                return;
            }
        }
        s.bound.insert(index, Bound::Bytes(bytes.to_vec()));
    }

    /// `setTexture:atIndex:`
    pub fn set_texture(&mut self, texture: &Texture, index: u32) {
        self.set_tex |= 1u64 << (index & 63);
        let s = &mut self.s;
        if s.textures.get(&index) == Some(texture) {
            return;
        }
        s.textures.insert(index, texture.clone());
    }

    /// `setSamplerState:atIndex:`
    pub fn set_sampler_state(&mut self, sampler: &SamplerState, index: u32) {
        self.set_smp |= 1u64 << (index & 63);
        let s = &mut self.s;
        if s.samplers.get(&index).is_some_and(|x| Rc::ptr_eq(&x.0, &sampler.0)) {
            return;
        }
        s.samplers.insert(index, sampler.clone());
    }

    pub fn set_threadgroup_memory_length(&mut self, length: u32, index: u32) {
        self.set_tg |= 1u64 << (index & 63);
        self.s.threadgroup_lengths.insert(index, length);
    }

    pub fn set_imageblock_size(&mut self, width: u32, height: u32) {
        self.s.imageblock = (width.min(256), height.min(256));
    }

    /// The first dispatch of an encoder that started from the queue's last state: drop what this encoder did not set.
    fn prune(&mut self) {
        self.fresh = false;
        let s = &mut self.s;
        // (indices are below 64 here: Metal has 31 buffers, 128 textures of which no kernel here takes one past 63)
        let set = |mask: u64, i: &u32| mask & (1u64 << (i & 63)) != 0;
        s.bound.retain(|i, _| set(self.set_slots, i));
        s.threadgroup_lengths.retain(|i, _| set(self.set_tg, i));
        s.textures.retain(|i, _| set(self.set_tex, i));
        s.samplers.retain(|i, _| set(self.set_smp, i));
        if !self.set_pso {
            s.pso = None;
        }
    }

    pub fn dispatch_threads(&mut self, threads: [u32; 3], threads_per_group: [u32; 3]) {
        self.run(threads, threads_per_group, true);
    }

    /// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` (408)
    pub fn dispatch_threadgroups_indirect(&mut self, args: &Buffer, offset: u64, threads_per_group: [u32; 3]) {
        if self.fresh {
            self.prune();
        }
        let dev = self.cb.dev.0.raw;
        if let Err(e) = self.s.dispatch(dev, [1; 3], threads_per_group, false, Some((args, offset))) {
            self.fail(e);
        }
    }

    pub fn dispatch_threadgroups(&mut self, groups: [u32; 3], threads_per_group: [u32; 3]) {
        self.run(groups, threads_per_group, false);
    }

    fn run(&mut self, grid: [u32; 3], tpg: [u32; 3], threads: bool) {
        if self.fresh {
            self.prune();
        }
        let dev = self.cb.dev.0.raw;
        if let Err(e) = self.s.dispatch(dev, grid, tpg, threads, None) {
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
    /// A dispatch (391): what the kernel reads goes to its slots from the encoder's own tables.
    /// `indirect` (408): the grid is three words of this buffer, read by the GPU; `grid` is not looked at then.
    fn dispatch(&mut self, dev: *mut rg_device, grid: [u32; 3], tpg: [u32; 3], threads: bool, indirect: Option<(&Buffer, u64)>) -> Result<()> {
        let pso = self.pso.clone().ok_or("dispatch without a compute pipeline state")?;
        let k = pso.0.kernel.as_ref().map_err(|why| why.as_str())?;
        let tpg = tpg.map(|v| v.max(1));
        if tpg.iter().map(|v| *v as u64).product::<u64>() > 1024 {
            return Err(format!("a threadgroup of {tpg:?} threads (1024 is the most)").into());
        }
        if grid.contains(&0) {
            return Ok(()); // Metal's answer to an empty grid: nothing
        }
        if let Some((b, off)) = indirect {
            if off % 4 != 0 || off + 12 > b.length() {
                return Err(format!("an indirect dispatch's arguments at {off} of a {}-byte buffer", b.length()).into());
            }
        }
        let total = if indirect.is_some() { tpg } else if threads { grid } else { [0, 1, 2].map(|i| grid[i].saturating_mul(tpg[i])) };
        let i = &k.info;
        let tg: Vec<u32> = (0..32 - i.tg_args.leading_zeros())
            .map(|n| if i.tg_args >> n & 1 != 0 { (self.threadgroup_lengths.get(&n).copied().unwrap_or(0) + 15) & !15 } else { 0 })
            .collect();
        let images = &i.img[..i.nimg as usize];
        let mut srgb = 0u32;
        for (slot, metal) in images.iter().enumerate() {
            if self.textures.get(&i.at(1, *metal)).is_some_and(|t| unsafe { rg_texture_is_srgb(t.0.raw) }) {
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
            let state = k.state(size, &tg, srgb, ib).ok_or_else(|| format!("ir3 does not compile the kernel for threadgroups of {size:?}"))?;
            parts.push((base, groups, size, state));
        }
        let mut push = rg_air_cs_push::default();
        if i.addresses != 0 {
            for (index, b) in &self.bound {
                if let Some(word) = push.address.get_mut(*index as usize) {
                    *word = match b {
                        Bound::Buffer(buf, off) => address_word(buf, *off),
                        Bound::Bytes(_) => address_word_bytes(*index),
                    };
                }
            }
        }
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
                match self.bound.get(&i.at(0, *metal)) {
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
            let want = self.textures.get(&i.at(1, *metal)).map(|t| (t.clone(), if i.faces >> idx & 1 != 0 { -2 } else { -1 }));
            if want.is_none() || self.applied_tex[idx] != want {
                let raw = want.as_ref().map_or(std::ptr::null_mut(), |t| t.0 .0.raw);
                unsafe { rg_set_texture(dev, idx as u32, raw, want.as_ref().map_or(-1, |t| t.1)) };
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
            } else if let Some(s) = self.samplers.get(&i.at(2, *metal)) {
                let c = s.air_cso(i.smp_compare & (1 << idx) != 0)?;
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
            let want = self.textures.get(&i.at(1, *metal)).map(|t| (t.clone(), u32::MAX));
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
        if let Some((b, off)) = indirect {
            let (.., size, state) = &parts[0];
            push.threads[3] = 1;
            let bytes = unsafe { std::slice::from_raw_parts((&push as *const rg_air_cs_push).cast::<u8>(), std::mem::size_of::<rg_air_cs_push>()) };
            if i.grid != 0 {
                // the kernel reads the grid's size: the push block in a buffer, where the GPU puts the three words before it is read
                let block = Device(b.0.dev.clone()).new_buffer(bytes.len() as u64)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), block.contents(), bytes.len());
                    rg_copy_buffer(dev, b.0.raw, off, block.0.raw, std::mem::offset_of!(rg_air_cs_push, groups) as u64, 12);
                    rg_set_cbuf(dev, 0, block.0.raw, 0, bytes.len() as u64);
                }
                self.push.clear();
            } else if self.push != bytes {
                unsafe { rg_set_cbuf_bytes(dev, 0, bytes.as_ptr().cast(), bytes.len() as u32) };
                self.push.clear();
                self.push.extend_from_slice(bytes);
            }
            unsafe {
                rg_bind_compute(dev, state.raw);
                rg_dispatch_indirect(dev, b.0.raw, off, size.as_ptr());
            }
            self.applied_state = Some(state.clone());
            return Ok(());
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
    /// The buffer copies between `true` and `false` go to the GPU together (431); nothing but them in between.
    pub(crate) fn copy_run(&mut self, on: bool) {
        unsafe { rg_copy_run(self.cb.dev.0.raw, on) }
    }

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
