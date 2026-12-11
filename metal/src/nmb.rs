//! The `nmb_*` C interface on relish-metal: the interface UniXNU's Objective-C Metal frontend
//! (drivers/AdrenoMetal/NativeBridgeMetalFrontend.mm) drives its bridge through
//! (drivers/AdrenoMetal/bridge/NativeMetalObjects.h), so that frontend runs on the native driver.
//!
//! - One big lock: relish-metal's objects are single-threaded (Rc) and gallium has one context, while Metal is called
//!   from any thread. Every entry point holds it; nothing in here calls another entry point.
//! - Command buffers record: encoders keep their calls as a list, and `nmb_command_buffer_commit` replays them on
//!   relish-metal's encoders (which drive gallium directly) and flushes. Metal lets command buffers be encoded at
//!   once on several threads and committed in any order; recording keeps each one whole.
//! - Completion: a thread waits on each committed fence without the lock, then (with it) drops what the command
//!   buffer kept and marks it done, and (without it) runs its handlers.
//! - Callbacks into the frontend (completion handlers, no-copy deallocators) never run under the lock.
//! - What is not built yet answers as the bridge does when it refuses: 0/NULL/false and a reason in
//!   `nmb_last_error`; each such entry point says so once on stderr (nmb_stubs.rs).
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use crate::*;

// ---- the lock, errors, deferred callbacks ---------------------------------------------------------------------

static BIG: Mutex<()> = Mutex::new(());

fn big() -> MutexGuard<'static, ()> {
    BIG.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    /// callbacks into the frontend found under the lock, run once it is released
    static LATER: RefCell<Vec<Box<dyn FnOnce()>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn set_error(message: impl Into<String>) {
    let mut m = message.into().into_bytes();
    m.retain(|&b| b != 0);
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(m).unwrap_or_default());
}

fn later(f: impl FnOnce() + 'static) {
    LATER.with(|l| l.borrow_mut().push(Box::new(f)));
}

fn run_later() {
    let jobs = LATER.with(|l| std::mem::take(&mut *l.borrow_mut()));
    for j in jobs {
        j();
    }
}

/// Runs `f` under the lock; a refusal or a panic becomes `fail` and the reason. Deferred callbacks run after.
fn entry<T>(fail: T, f: impl FnOnce() -> Result<T>) -> T {
    let out = {
        let _g = big();
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                if debug() {
                    eprintln!("relish-nmb: refused: {e}");
                }
                set_error(e.to_string());
                fail
            }
            Err(p) => {
                let what = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
                set_error(format!("relish-metal panicked: {}", what.unwrap_or_default()));
                fail
            }
        }
    };
    run_later();
    out
}

unsafe fn obj<'a, T>(p: *const T, what: &str) -> Result<&'a T> {
    unsafe { p.as_ref() }.ok_or_else(|| format!("{what} is null").into())
}

unsafe fn obj_mut<'a, T>(p: *mut T, what: &str) -> Result<&'a mut T> {
    unsafe { p.as_mut() }.ok_or_else(|| format!("{what} is null").into())
}

fn boxed<T>(v: T) -> *mut T {
    Box::into_raw(Box::new(v))
}

unsafe fn release<T>(p: *mut T) {
    if !p.is_null() {
        entry((), || {
            drop(unsafe { Box::from_raw(p) });
            Ok(())
        })
    }
}

fn copy_out(text: &str, out: *mut c_char, size: usize) -> usize {
    if !out.is_null() && size > 0 {
        let n = text.len().min(size - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), out as *mut u8, n);
            *out.add(n) = 0;
        }
    }
    text.len()
}

/// Sends what it holds across threads. Only ever touched with the big lock held (or, for the fence words, by
/// calls that need no lock).
struct Locked<T>(T);
unsafe impl<T> Send for Locked<T> {}

// ---- objects ----------------------------------------------------------------------------------------------------

pub struct NmbDevice {
    dev: Device,
}
type Dealloc = (unsafe extern "C" fn(*mut c_void, *mut c_void, u64), usize, usize, u64);

pub struct NmbBuffer {
    buf: Buffer,
    /// a no-copy buffer's deallocator: (release, context, pointer, length)
    dealloc: Option<Dealloc>,
}
impl Drop for NmbBuffer {
    fn drop(&mut self) {
        // the pages must outlive every hold on them (textures over the buffer, command buffers that named it): the
        // deallocator runs once the Buffer is the last of its kind (sweep)
        if let Some(d) = self.dealloc.take() {
            PARKED.lock().unwrap_or_else(|e| e.into_inner()).push(Locked((self.buf.clone(), d)));
        }
    }
}
pub struct NmbTexture {
    tex: Texture,
}
pub struct NmbLibrary {
    lib: Library,
}
pub struct NmbFunction {
    lib: Library,
    name: String,
    stage: FunctionStage,
    desc: FunctionDescriptor,
}
pub struct NmbComputePipeline {
    pso: ComputePipelineState,
}
pub struct NmbRenderPipeline {
    pso: RenderPipelineState,
}
pub struct NmbSampler {
    smp: SamplerState,
}
pub struct NmbDepthStencil {
    dss: Option<DepthStencilState>,
}
pub struct NmbQueue {
    queue: CommandQueue,
}

/// no-copy buffers whose handle went while something still held their pages (touched with the big lock held)
static PARKED: Mutex<Vec<Locked<(Buffer, Dealloc)>>> = Mutex::new(Vec::new());

/// The deallocators of parked buffers nothing holds any more, to run after the lock.
fn sweep_all() {
    let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < parked.len() {
        if parked[i].0 .0.holders() == 1 {
            let Locked((buf, (f, ctx, ptr, len))) = parked.swap_remove(i);
            drop(buf);
            later(move || unsafe { f(ctx as *mut c_void, ptr as *mut c_void, len) });
        } else {
            i += 1;
        }
    }
}

// ---- recording --------------------------------------------------------------------------------------------------

enum Bind {
    Buffer(u32, Buffer, u64, u32),
    Bytes(u32, Vec<u8>, u32),
    Texture(u32, Texture, u32),
    Sampler(u32, SamplerState, u32),
}

enum ComputeCmd {
    Bind(Bind),
    Pipeline(ComputePipelineState),
    Threadgroup(u32, u32),
    Dispatch([u32; 3], [u32; 3], bool),
}

enum RenderCmd {
    Bind(Bind),
    Pipeline(RenderPipelineState),
    DepthStencil(Option<DepthStencilState>),
    Viewport([f64; 6]),
    Scissor([u32; 4]),
    Raster(CullMode, Winding, bool),
    StencilRef(u32, u32),
    BlendColor([f32; 4]),
    Draw(PrimitiveType, u32, u32, u32, u32),
    DrawIndexed(PrimitiveType, u32, IndexType, Buffer, u64, u32, i32, u32),
    DrawIndirect(PrimitiveType, Buffer, u64),
    DrawIndexedIndirect(PrimitiveType, IndexType, Buffer, u64, Buffer, u64),
}

enum BlitCmd {
    CopyBuffer(Buffer, u64, Buffer, u64, u64),
    Fill(Buffer, u64, u64, u8),
    CopyTexture(Texture, u32, u32, [u32; 3], [u32; 3], Texture, u32, u32, [u32; 3]),
}

enum Recorded {
    Compute(Vec<ComputeCmd>),
    Render(RenderPassDescriptor, Vec<RenderCmd>),
    Blit(Vec<BlitCmd>),
}

/// Metal's command buffer status and error, shared with the completion thread and waiters
struct CbShared {
    state: Mutex<(u64, Option<String>)>,
    done: Condvar,
}

type Handler = (unsafe extern "C" fn(*mut c_void), usize);

pub struct NmbCommandBuffer {
    queue: CommandQueue,
    recorded: Vec<Recorded>,
    shared: Arc<CbShared>,
    completed: Vec<Handler>,
    scheduled: Vec<Handler>,
    committed: bool,
    /// encoders open on it (Metal allows one at a time)
    open: bool,
}

pub struct NmbEncoder {
    cb: *mut NmbCommandBuffer,
    kind: EncKind,
    /// the buffer each (stage, index) slot was last given, for setBufferOffset
    slots: HashMap<(u32, u32), Buffer>,
}

enum EncKind {
    Compute(Vec<ComputeCmd>),
    Render(Option<RenderPassDescriptor>, Vec<RenderCmd>),
    Blit(Vec<BlitCmd>),
}

// ---- the completion thread -------------------------------------------------------------------------------------

struct InFlight {
    words: Option<(usize, usize)>,
    /// the replayed command buffer and what it named: dropped under the lock once the GPU is done
    cb: Locked<(CommandBuffer, Vec<Recorded>)>,
    shared: Arc<CbShared>,
    completed: Vec<Handler>,
    /// imported memory to flush from the CPU caches once the GPU is done (imported_ranges)
    ranges: Vec<(usize, u64)>,
}

fn completer() -> &'static Mutex<std::sync::mpsc::Sender<InFlight>> {
    static TX: OnceLock<Mutex<std::sync::mpsc::Sender<InFlight>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<InFlight>();
        std::thread::Builder::new()
            .name("relish-nmb-completion".into())
            .spawn(move || {
                for job in rx {
                    let signalled = job.words.is_none_or(|w| fence_wait_detached(w, u64::MAX));
                    // the pages are still held (the command buffer below keeps them) until this is done
                    flush_ranges(&job.ranges);
                    {
                        let _g = big();
                        let (mut cb, recorded) = job.cb.0;
                        if !signalled {
                            cb.set_error("the GPU did not finish (fence wait failed)".into());
                        }
                        let error = cb.error().map(str::to_string);
                        drop(recorded);
                        drop(cb);
                        let mut st = job.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        *st = (if error.is_some() { 5 } else { 4 }, error);
                        job.shared.done.notify_all();
                        drop(st);
                        sweep_all();
                    }
                    run_later();
                    for (f, ctx) in job.completed {
                        unsafe { f(ctx as *mut c_void) };
                    }
                }
            })
            .expect("the completion thread");
        Mutex::new(tx)
    })
}

// ---- device -----------------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn nmb_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_last_warning(out: *mut c_char, size: usize) -> usize {
    copy_out("", out, size)
}

#[no_mangle]
pub extern "C" fn nmb_runtime_build() -> *const c_char {
    c"relish-metal (gallium freedreno)".as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_open(_loader: *const c_char, _cache: *const c_char) -> *mut NmbDevice {
    entry(std::ptr::null_mut(), || Ok(boxed(NmbDevice { dev: Device::system_default()? })))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_release(d: *mut NmbDevice) {
    unsafe { release(d) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_name(d: *const NmbDevice, out: *mut c_char, size: usize) -> usize {
    entry(0, || Ok(copy_out(&unsafe { obj(d, "device") }?.dev.name(), out, size)))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_vendor_name(_d: *const NmbDevice, out: *mut c_char, size: usize) -> usize {
    copy_out("Qualcomm", out, size)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_max_buffer_length(_d: *const NmbDevice) -> u64 {
    256 << 20 // the kernel's largest BO (NativeAdrenoAbiMaxBoBytesShift)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_max_threads_per_threadgroup(_d: *const NmbDevice, out: *mut u64) -> bool {
    if out.is_null() {
        return false;
    }
    unsafe { std::ptr::copy_nonoverlapping([1024u64, 1024, 1024].as_ptr(), out, 3) };
    true
}

/// Linear rows the a6xx samples and renders: 64-byte aligned for 1-4 byte texels, 128 for 8, 256 for 16.
#[no_mangle]
pub unsafe extern "C" fn nmb_device_linear_bytes_per_row(_d: *const NmbDevice, format: u64, width: u64) -> u64 {
    let bpp = unsafe { ffi::rg_format_bytes(format as u32) } as u64;
    if bpp == 0 {
        set_error(format!("pixel format {format} is not supported yet"));
        return 0;
    }
    let align = match bpp {
        8 => 128,
        16 => 256,
        _ => 64,
    };
    (bpp * width).div_ceil(align) * align
}

// ---- buffers ----------------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_new(d: *mut NmbDevice, length: u64, _options: u64, bytes: *const c_void) -> *mut NmbBuffer {
    entry(std::ptr::null_mut(), || {
        let buf = unsafe { obj(d, "device") }?.dev.new_buffer(length)?;
        if !bytes.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(bytes as *const u8, buf.contents(), length as usize) };
        }
        Ok(boxed(NmbBuffer { buf, dealloc: None }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_new_no_copy(d: *mut NmbDevice, pointer: *mut c_void, length: u64, _options: u64) -> *mut NmbBuffer {
    entry(std::ptr::null_mut(), || {
        let buf = unsafe { obj(d, "device")?.dev.new_buffer_no_copy(pointer as *mut u8, length)? };
        if debug() {
            eprintln!("relish-nmb: no-copy buffer {pointer:p} +{length}");
        }
        Ok(boxed(NmbBuffer { buf, dealloc: None }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_new_no_copy_releasing(
    d: *mut NmbDevice,
    pointer: *mut c_void,
    length: u64,
    _options: u64,
    release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, u64)>,
    context: *mut c_void,
) -> *mut NmbBuffer {
    entry(std::ptr::null_mut(), || {
        let buf = unsafe { obj(d, "device")?.dev.new_buffer_no_copy(pointer as *mut u8, length)? };
        let dealloc = release.map(|f| (f, context as usize, pointer as usize, length));
        if debug() {
            eprintln!("relish-nmb: no-copy buffer {pointer:p} +{length} (with a deallocator)");
        }
        Ok(boxed(NmbBuffer { buf, dealloc }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_release(b: *mut NmbBuffer) {
    if !b.is_null() {
        entry((), || {
            drop(unsafe { Box::from_raw(b) });
            sweep_all();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_contents(b: *const NmbBuffer) -> *mut c_void {
    unsafe { b.as_ref() }.map_or(std::ptr::null_mut(), |b| b.buf.contents() as *mut c_void)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_length(b: *const NmbBuffer) -> u64 {
    unsafe { b.as_ref() }.map_or(0, |b| b.buf.length())
}

/// Nothing is discarded yet (no purgeable memory), so a hold has nothing to stop.
#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_hold(_b: *const NmbBuffer) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_unhold(_b: *const NmbBuffer) {}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_hold(_t: *const NmbTexture) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_unhold(_t: *const NmbTexture) {}

// ---- textures ---------------------------------------------------------------------------------------------------

#[repr(C)]
pub struct NmbTextureDescriptor {
    ty: u64,
    format: u64,
    width: u64,
    height: u64,
    depth: u64,
    levels: u64,
    samples: u64,
    array_length: u64,
    usage: u64,
    options: u64,
    rotation: u64,
    framebuffer_only: u64,
    is_drawable: u64,
    swizzle: u64,
    allow_gpu_optimized_contents: u64,
}

fn texture_desc(d: &NmbTextureDescriptor) -> Result<TextureDescriptor> {
    // MTLTextureType: 2 2D, 3 2DArray, 4 2DMultisample, 7 3D
    let texture_type = match d.ty {
        2 => TextureType::D2,
        3 => TextureType::D2Array,
        4 => TextureType::D2Multisample,
        7 => TextureType::D3,
        t => return Err(format!("texture type {t} is not supported yet").into()),
    };
    // MTLTextureSwizzle: 0 zero, 1 one, 2 red, 3 green, 4 blue, 5 alpha; identity is R G B A = 2 3 4 5
    if d.swizzle != 0 && d.swizzle & 0xffff_ffff != 0x0504_0302 {
        return Err(format!("texture swizzle {:#x} is not supported yet", d.swizzle).into());
    }
    Ok(TextureDescriptor {
        texture_type,
        pixel_format: d.format as u32,
        width: d.width.max(1) as u32,
        height: d.height.max(1) as u32,
        depth: d.depth.max(1) as u32,
        array_length: d.array_length.max(1) as u32,
        mipmap_level_count: d.levels.max(1) as u32,
        usage: (d.usage & 7) as u32,
        sample_count: d.samples.max(1) as u32,
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new(d: *mut NmbDevice, desc: *const NmbTextureDescriptor) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || {
        let desc = texture_desc(unsafe { obj(desc, "descriptor") }?)?;
        let tex = unsafe { obj(d, "device") }?.dev.new_texture(&desc)?;
        if debug() {
            eprintln!("relish-nmb: texture {:#x}: {:?} format {} {}x{} usage {}", tex.id(), desc.texture_type, desc.pixel_format,
                      desc.width, desc.height, desc.usage);
        }
        Ok(boxed(NmbTexture { tex }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_on_buffer(
    b: *mut NmbBuffer,
    desc: *const NmbTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
    _iosurface: bool,
) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || {
        let desc = texture_desc(unsafe { obj(desc, "descriptor") }?)?;
        let buf = &unsafe { obj(b, "buffer") }?.buf;
        let tex = buf.new_texture(&desc, offset, bytes_per_row as u32)?;
        if debug() {
            eprintln!("relish-nmb: texture {:#x} on buffer {:p}+{offset} rows {bytes_per_row}: format {} {}x{} usage {}", tex.id(),
                      buf.contents(), desc.pixel_format, desc.width, desc.height, desc.usage);
        }
        Ok(boxed(NmbTexture { tex }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_release(t: *mut NmbTexture) {
    if !t.is_null() {
        entry((), || {
            drop(unsafe { Box::from_raw(t) });
            sweep_all();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_describe(t: *const NmbTexture, out: *mut NmbTextureDescriptor) {
    let (Some(t), Some(out)) = (unsafe { t.as_ref() }, unsafe { out.as_mut() }) else { return };
    let d = t.tex.descriptor();
    *out = NmbTextureDescriptor {
        ty: match d.texture_type {
            TextureType::D2 => 2,
            TextureType::D2Array => 3,
            TextureType::D2Multisample => 4,
            TextureType::D3 => 7,
        },
        format: d.pixel_format as u64,
        width: d.width as u64,
        height: d.height as u64,
        depth: d.depth as u64,
        levels: d.mipmap_level_count as u64,
        samples: d.sample_count as u64,
        array_length: d.array_length as u64,
        usage: d.usage as u64,
        options: 0,
        rotation: 0,
        framebuffer_only: 0,
        is_drawable: 0,
        swizzle: 0,
        allow_gpu_optimized_contents: 1,
    };
}

fn region(r: *const u64) -> Result<Region> {
    let r = unsafe { std::slice::from_raw_parts(r.as_ref().ok_or("region is null")?, 6) };
    Ok(Region { origin: [r[0] as u32, r[1] as u32, r[2] as u32], size: [r[3] as u32, r[4] as u32, r[5] as u32] })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_replace(
    t: *mut NmbTexture,
    r: *const u64,
    level: u64,
    slice: u64,
    bytes: *const c_void,
    bytes_per_row: u64,
    bytes_per_image: u64,
    length: u64,
) -> bool {
    entry(false, || {
        let data = unsafe { std::slice::from_raw_parts(bytes as *const u8, length as usize) };
        unsafe { obj(t, "texture") }?.tex.replace_region(region(r)?, level as u32, slice as u32, data, bytes_per_row as u32, bytes_per_image as u32)?;
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_get_bytes(
    t: *const NmbTexture,
    bytes: *mut c_void,
    bytes_per_row: u64,
    bytes_per_image: u64,
    length: u64,
    r: *const u64,
    level: u64,
    slice: u64,
) -> bool {
    entry(false, || {
        let data = unsafe { std::slice::from_raw_parts_mut(bytes as *mut u8, length as usize) };
        unsafe { obj(t, "texture") }?.tex.get_bytes(data, bytes_per_row as u32, bytes_per_image as u32, region(r)?, level as u32, slice as u32)?;
        Ok(true)
    })
}

// ---- libraries and functions -----------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_library_new(d: *mut NmbDevice, bytes: *const c_void, length: usize, _air: bool) -> *mut NmbLibrary {
    entry(std::ptr::null_mut(), || {
        let data = unsafe { std::slice::from_raw_parts(bytes as *const u8, length) };
        Ok(boxed(NmbLibrary { lib: unsafe { obj(d, "device") }?.dev.new_library_with_data(data)? }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_library_release(l: *mut NmbLibrary) {
    unsafe { release(l) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_library_function_count(l: *const NmbLibrary) -> u32 {
    entry(0, || Ok(unsafe { obj(l, "library") }?.lib.function_list().len() as u32))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_library_function_name(l: *const NmbLibrary, index: u32, out: *mut c_char, size: usize) -> usize {
    entry(0, || {
        let list = unsafe { obj(l, "library") }?.lib.function_list();
        let (name, _) = list.get(index as usize).ok_or("no function at that index")?;
        Ok(copy_out(name, out, size))
    })
}

fn function(lib: &Library, name: *const c_char, constants: FunctionConstantValues) -> Result<NmbFunction> {
    let name = unsafe { CStr::from_ptr(name.as_ref().ok_or("function name is null")?) }.to_str()?.to_string();
    let stage = lib.function_list().into_iter().find(|(n, _)| *n == name).map(|(_, s)| s).ok_or_else(|| format!("no function {name}"))?;
    let desc = lib.function_descriptor(&name, constants)?;
    Ok(NmbFunction { lib: lib.clone(), name, stage, desc })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new(l: *mut NmbLibrary, name: *const c_char) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || Ok(boxed(function(&unsafe { obj(l, "library") }?.lib, name, FunctionConstantValues::defaults())?)))
}

#[repr(C)]
pub struct NmbConstant {
    ty: u64,
    index: u64,
    name: *const c_char,
    bytes: *const c_void,
    length: u64,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new_specialized(
    l: *mut NmbLibrary,
    name: *const c_char,
    constants: *const NmbConstant,
    count: u32,
) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || {
        let mut values = FunctionConstantValues::defaults();
        let list = if count == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(constants, count as usize) } };
        for c in list {
            let ty = mtl::DataType::try_from(c.ty as u32)?;
            let bytes = unsafe { std::slice::from_raw_parts(c.bytes as *const u8, c.length as usize) }.to_vec();
            let v = FunctionConstantValue::new(ty, bytes);
            values = if c.name.is_null() {
                values.with_index(c.index as u32, v)
            } else {
                values.with_name(unsafe { CStr::from_ptr(c.name) }.to_str()?, v)
            };
        }
        Ok(boxed(function(&unsafe { obj(l, "library") }?.lib, name, values)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_release(f: *mut NmbFunction) {
    unsafe { release(f) }
}

/// MTLFunctionType: 1 vertex, 2 fragment, 3 kernel, 5 visible, 7 mesh, 8 object
#[no_mangle]
pub unsafe extern "C" fn nmb_function_type(f: *const NmbFunction) -> u64 {
    match unsafe { f.as_ref() }.map(|f| f.stage) {
        Some(FunctionStage::Vertex) => 1,
        Some(FunctionStage::Fragment) => 2,
        Some(FunctionStage::Kernel) => 3,
        Some(FunctionStage::Visible) => 5,
        Some(FunctionStage::Mesh) => 7,
        Some(FunctionStage::Object) => 8,
        _ => 0,
    }
}

// ---- pipelines and states ----------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_new(d: *mut NmbDevice, f: *mut NmbFunction) -> *mut NmbComputePipeline {
    entry(std::ptr::null_mut(), || {
        let pso = unsafe { obj(d, "device") }?.dev.new_compute_pipeline_state_with(unsafe { obj(f, "function") }?.desc.clone())?;
        Ok(boxed(NmbComputePipeline { pso }))
    })
}

#[repr(C)]
pub struct NmbPipelineOptions {
    flags: u64,
    archives: *const *mut c_void,
    archive_count: usize,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_new_with_options(
    d: *mut NmbDevice,
    f: *mut NmbFunction,
    _options: *const NmbPipelineOptions,
) -> *mut NmbComputePipeline {
    unsafe { nmb_compute_pipeline_new(d, f) }
}

#[repr(C)]
pub struct NmbComputePipelineDescriptor {
    function: *mut NmbFunction,
    max_threads: u64,
    multiple_of_execution_width: u64,
    indirect: u64,
    max_call_stack_depth: u64,
    adding_binary_functions: u64,
    mutability: [u64; 31],
    linked: *const *mut NmbFunction,
    linked_count: u64,
    private_linked: *const *mut NmbFunction,
    private_linked_count: u64,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_new_with_descriptor(
    d: *mut NmbDevice,
    desc: *const NmbComputePipelineDescriptor,
    _options: *const NmbPipelineOptions,
) -> *mut NmbComputePipeline {
    entry(std::ptr::null_mut(), || {
        let desc = unsafe { obj(desc, "descriptor") }?;
        if desc.linked_count != 0 || desc.private_linked_count != 0 {
            return Err("linked functions are not supported yet".into());
        }
        let pso = unsafe { obj(d, "device") }?.dev.new_compute_pipeline_state_with(unsafe { obj(desc.function, "function") }?.desc.clone())?;
        Ok(boxed(NmbComputePipeline { pso }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_release(p: *mut NmbComputePipeline) {
    unsafe { release(p) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_max_threads(_p: *const NmbComputePipeline) -> u64 {
    1024
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_execution_width(_p: *const NmbComputePipeline) -> u64 {
    64
}

#[repr(C)]
pub struct NmbColorAttachment {
    format: u64,
    write_mask: u64,
    blending: u64,
    source_rgb: u64,
    destination_rgb: u64,
    rgb_operation: u64,
    source_alpha: u64,
    destination_alpha: u64,
    alpha_operation: u64,
}
#[repr(C)]
pub struct NmbVertexAttribute {
    format: u64,
    offset: u64,
    buffer: u64,
}
#[repr(C)]
pub struct NmbVertexLayout {
    stride: u64,
    step_function: u64,
    step_rate: u64,
}
#[repr(C)]
pub struct NmbTessellation {
    tessellates: u64,
    rest: [u64; 7],
}
#[repr(C)]
pub struct NmbRenderPipelineDescriptor {
    vertex: *mut NmbFunction,
    fragment: *mut NmbFunction,
    colors: [NmbColorAttachment; 8],
    depth_format: u64,
    stencil_format: u64,
    samples: u64,
    topology: u64,
    rasterization: u64,
    vertex_inputs: u64,
    attributes: [NmbVertexAttribute; 31],
    layouts: [NmbVertexLayout; 31],
    tessellation: NmbTessellation,
    vertex_linked: *const *mut NmbFunction,
    vertex_linked_count: u64,
    vertex_private_linked: *const *mut NmbFunction,
    vertex_private_linked_count: u64,
    fragment_linked: *const *mut NmbFunction,
    fragment_linked_count: u64,
    fragment_private_linked: *const *mut NmbFunction,
    fragment_private_linked_count: u64,
}

fn render_pipeline(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) -> Result<*mut NmbRenderPipeline> {
    let dev = &unsafe { obj(d, "device") }?.dev;
    let n = unsafe { obj(desc, "descriptor") }?;
    if n.tessellation.tessellates != 0 {
        return Err("tessellation is not supported yet".into());
    }
    if n.vertex_linked_count + n.vertex_private_linked_count + n.fragment_linked_count + n.fragment_private_linked_count != 0 {
        return Err("linked functions are not supported yet".into());
    }
    let vf = unsafe { obj(n.vertex, "vertex function") }?;
    let mut rd = RenderPipelineDescriptor { vertex: Some(vf.desc.clone()), vertex_function: vf.name.clone(), ..Default::default() };
    if let Some(ff) = unsafe { n.fragment.as_ref() } {
        rd.fragment = Some(ff.desc.clone());
        rd.fragment_function = Some(ff.name.clone());
    }
    for (i, c) in n.colors.iter().enumerate() {
        if c.format == 0 {
            continue;
        }
        rd.color_formats[i] = Some(c.format as u32);
        rd.write_mask[i] = Some(c.write_mask as u32);
        if c.blending != 0 {
            rd.blend[i] = Some(Blend {
                source_rgb: c.source_rgb as u32,
                destination_rgb: c.destination_rgb as u32,
                rgb_operation: c.rgb_operation as u32,
                source_alpha: c.source_alpha as u32,
                destination_alpha: c.destination_alpha as u32,
                alpha_operation: c.alpha_operation as u32,
            });
        }
    }
    rd.depth_format = (n.depth_format != 0).then_some(n.depth_format as u32);
    rd.stencil_format = (n.stencil_format != 0).then_some(n.stencil_format as u32);
    rd.sample_count = n.samples.max(1) as u32;
    if n.vertex_inputs != 0 {
        let mut vd = VertexDescriptor::default();
        let mut used = [false; 31];
        for (i, a) in n.attributes.iter().enumerate() {
            if a.format == 0 {
                continue; // MTLVertexFormatInvalid: no attribute there
            }
            vd.attributes.push(VertexAttribute { index: i as u32, format: a.format as u32, offset: a.offset as u32, buffer_index: a.buffer as u32 });
            if let Some(u) = used.get_mut(a.buffer as usize) {
                *u = true;
            }
        }
        for (i, l) in n.layouts.iter().enumerate() {
            if used[i] {
                vd.layouts.push(VertexLayout {
                    buffer_index: i as u32,
                    stride: l.stride as u32,
                    step_function: l.step_function as u32,
                    step_rate: l.step_rate.max(1) as u32,
                });
            }
        }
        rd.vertex_descriptor = Some(vd);
    }
    let pso = dev.new_render_pipeline_state(&vf.lib, &rd)?;
    Ok(boxed(NmbRenderPipeline { pso }))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_new(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) -> *mut NmbRenderPipeline {
    entry(std::ptr::null_mut(), || render_pipeline(d, desc))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_new_with_options(
    d: *mut NmbDevice,
    desc: *const NmbRenderPipelineDescriptor,
    _options: *const NmbPipelineOptions,
) -> *mut NmbRenderPipeline {
    entry(std::ptr::null_mut(), || render_pipeline(d, desc))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_release(p: *mut NmbRenderPipeline) {
    unsafe { release(p) }
}

#[repr(C)]
pub struct NmbSamplerDescriptor {
    min_filter: u64,
    mag_filter: u64,
    mip_filter: u64,
    s_address: u64,
    t_address: u64,
    r_address: u64,
    border_color: u64,
    normalized: u64,
    max_anisotropy: u64,
    compare: u64,
    lod_average: u64,
    lod_min: f32,
    lod_max: f32,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_sampler_new(d: *mut NmbDevice, desc: *const NmbSamplerDescriptor) -> *mut NmbSampler {
    entry(std::ptr::null_mut(), || {
        let n = unsafe { obj(desc, "descriptor") }?;
        let mut s = SamplerDescriptor::new();
        s.min_filter = mtl::SamplerMinMagFilter::try_from(n.min_filter as u32)?;
        s.mag_filter = mtl::SamplerMinMagFilter::try_from(n.mag_filter as u32)?;
        s.mip_filter = mtl::SamplerMipFilter::try_from(n.mip_filter as u32)?;
        s.s_address_mode = mtl::SamplerAddressMode::try_from(n.s_address as u32)?;
        s.t_address_mode = mtl::SamplerAddressMode::try_from(n.t_address as u32)?;
        s.r_address_mode = mtl::SamplerAddressMode::try_from(n.r_address as u32)?;
        s.border_color = mtl::SamplerBorderColor::try_from(n.border_color as u32)?;
        s.normalized_coordinates = n.normalized != 0;
        s.max_anisotropy = n.max_anisotropy.max(1) as u32;
        s.compare_function = mtl::CompareFunction::try_from(n.compare as u32)?;
        s.lod_average = n.lod_average != 0;
        s.lod_min_clamp = n.lod_min;
        s.lod_max_clamp = n.lod_max;
        Ok(boxed(NmbSampler { smp: unsafe { obj(d, "device") }?.dev.new_sampler_state(s) }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_sampler_release(s: *mut NmbSampler) {
    unsafe { release(s) }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NmbStencil {
    compare: u64,
    failure: u64,
    depth_failure: u64,
    pass: u64,
    read_mask: u64,
    write_mask: u64,
}
#[repr(C)]
pub struct NmbDepthStencilDescriptor {
    compare: u64,
    write: u64,
    front: NmbStencil,
    back: NmbStencil,
}

fn stencil(s: &NmbStencil) -> Option<StencilDescriptor> {
    // Metal's default stencil descriptor (always, keep, keep, keep): no stencil test
    if s.compare == 7 && s.failure == 0 && s.depth_failure == 0 && s.pass == 0 {
        return None;
    }
    Some(StencilDescriptor {
        compare: s.compare as u32,
        stencil_failure: s.failure as u32,
        depth_failure: s.depth_failure as u32,
        depth_stencil_pass: s.pass as u32,
        read_mask: s.read_mask as u32,
        write_mask: s.write_mask as u32,
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_depth_stencil_new(d: *mut NmbDevice, desc: *const NmbDepthStencilDescriptor) -> *mut NmbDepthStencil {
    entry(std::ptr::null_mut(), || {
        let n = unsafe { obj(desc, "descriptor") }?;
        let (front, back) = (stencil(&n.front), stencil(&n.back));
        let off = n.compare == 7 && n.write == 0 && front.is_none() && back.is_none();
        let dss = if off {
            None
        } else {
            let desc = DepthStencilDescriptor {
                depth_compare: n.compare as u32,
                depth_write: n.write != 0,
                front: front.or(back.map(|_| stencil_keep())),
                back: back.or(front.map(|_| stencil_keep())),
            };
            Some(unsafe { obj(d, "device") }?.dev.new_depth_stencil_state(&desc))
        };
        Ok(boxed(NmbDepthStencil { dss }))
    })
}

fn stencil_keep() -> StencilDescriptor {
    StencilDescriptor { compare: 7, stencil_failure: 0, depth_failure: 0, depth_stencil_pass: 0, read_mask: 0xff, write_mask: 0xff }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_depth_stencil_release(s: *mut NmbDepthStencil) {
    unsafe { release(s) }
}

// ---- queues and command buffers -------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_queue_new(d: *mut NmbDevice) -> *mut NmbQueue {
    entry(std::ptr::null_mut(), || Ok(boxed(NmbQueue { queue: unsafe { obj(d, "device") }?.dev.new_command_queue() })))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_queue_new_with_max_command_buffer_count(d: *mut NmbDevice, _count: usize) -> *mut NmbQueue {
    unsafe { nmb_queue_new(d) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_queue_release(q: *mut NmbQueue) {
    unsafe { release(q) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_new(q: *mut NmbQueue) -> *mut NmbCommandBuffer {
    entry(std::ptr::null_mut(), || {
        Ok(boxed(NmbCommandBuffer {
            queue: unsafe { obj(q, "queue") }?.queue.clone(),
            recorded: Vec::new(),
            shared: Arc::new(CbShared { state: Mutex::new((0, None)), done: Condvar::new() }),
            completed: Vec::new(),
            scheduled: Vec::new(),
            committed: false,
            open: false,
        }))
    })
}

/// A command buffer released without a commit drops what it recorded; a committed one lives on in the
/// completion thread until the GPU is done.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_release(c: *mut NmbCommandBuffer) {
    unsafe { release(c) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_on_completed(
    c: *mut NmbCommandBuffer,
    handler: Option<unsafe extern "C" fn(*mut c_void)>,
    context: *mut c_void,
) -> bool {
    entry(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        if cb.committed {
            return Err("a completed handler added after commit".into());
        }
        cb.completed.push((handler.ok_or("handler is null")?, context as usize));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_on_scheduled(
    c: *mut NmbCommandBuffer,
    handler: Option<unsafe extern "C" fn(*mut c_void)>,
    context: *mut c_void,
) -> bool {
    entry(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        if cb.committed {
            return Err("a scheduled handler added after commit".into());
        }
        cb.scheduled.push((handler.ok_or("handler is null")?, context as usize));
        Ok(true)
    })
}

fn bind_render(enc: &mut RenderCommandEncoder<'_>, b: Bind) {
    match b {
        Bind::Buffer(1, buf, off, i) => enc.set_vertex_buffer(&buf, off, i),
        Bind::Buffer(_, buf, off, i) => enc.set_fragment_buffer(&buf, off, i),
        Bind::Bytes(1, bytes, i) => enc.set_vertex_bytes(&bytes, i),
        Bind::Bytes(_, bytes, i) => enc.set_fragment_bytes(&bytes, i),
        Bind::Texture(1, t, i) => enc.set_vertex_texture(&t, i),
        Bind::Texture(_, t, i) => enc.set_fragment_texture(&t, i),
        Bind::Sampler(1, s, i) => enc.set_vertex_sampler_state(&s, i),
        Bind::Sampler(_, s, i) => enc.set_fragment_sampler_state(&s, i),
    }
}

fn bind_compute(enc: &mut ComputeCommandEncoder<'_>, b: Bind) {
    match b {
        Bind::Buffer(_, buf, off, i) => enc.set_buffer(&buf, off, i),
        Bind::Bytes(_, bytes, i) => enc.set_bytes(&bytes, i),
        Bind::Texture(_, t, i) => enc.set_texture(&t, i),
        Bind::Sampler(_, s, i) => enc.set_sampler_state(&s, i),
    }
}

/// The imported memory (IOSurfaces, no-copy buffers) a recording uses, each range once: the GPU sees those pages
/// uncached while the CPU caches them, so they are flushed from the CPU caches at commit (CPU writes reach memory
/// before the GPU reads) and again at completion (the CPU then reads what the GPU wrote).
fn imported_ranges(recorded: &[Recorded]) -> Vec<(usize, u64)> {
    let mut out: Vec<(usize, u64)> = Vec::new();
    let mut add = |b: &Buffer| {
        if b.is_imported() {
            let r = (b.contents() as usize, b.length());
            if !out.contains(&r) {
                out.push(r);
            }
        }
    };
    let mut tex = |t: &Texture, add: &mut dyn FnMut(&Buffer)| {
        if let Some(b) = t.backing() {
            add(b);
        }
    };
    let bind = |b: &Bind, add: &mut dyn FnMut(&Buffer), tex: &mut dyn FnMut(&Texture, &mut dyn FnMut(&Buffer))| match b {
        Bind::Buffer(_, buf, _, _) => add(buf),
        Bind::Texture(_, t, _) => tex(t, add),
        _ => {}
    };
    for r in recorded {
        match r {
            Recorded::Compute(cmds) => {
                for c in cmds {
                    if let ComputeCmd::Bind(b) = c {
                        bind(b, &mut add, &mut tex);
                    }
                }
            }
            Recorded::Render(pass, cmds) => {
                for c in pass.colors.iter().flatten() {
                    tex(&c.texture, &mut add);
                    if let Some((t, _, _)) = &c.resolve {
                        tex(t, &mut add);
                    }
                }
                if let Some(d) = &pass.depth {
                    tex(&d.texture, &mut add);
                }
                for c in cmds {
                    match c {
                        RenderCmd::Bind(b) => bind(b, &mut add, &mut tex),
                        RenderCmd::DrawIndexed(_, _, _, ib, ..) => add(ib),
                        RenderCmd::DrawIndirect(_, b, _) => add(b),
                        RenderCmd::DrawIndexedIndirect(_, _, ib, _, b, _) => {
                            add(ib);
                            add(b);
                        }
                        _ => {}
                    }
                }
            }
            Recorded::Blit(cmds) => {
                for c in cmds {
                    match c {
                        BlitCmd::CopyBuffer(s, _, d, _, _) => {
                            add(s);
                            add(d);
                        }
                        BlitCmd::Fill(b, ..) => add(b),
                        BlitCmd::CopyTexture(s, _, _, _, _, d, ..) => {
                            tex(s, &mut add);
                            tex(d, &mut add);
                        }
                    }
                }
            }
        }
    }
    out
}

fn flush_ranges(ranges: &[(usize, u64)]) {
    for &(p, n) in ranges {
        cpu_cache_flush(p as *const u8, n);
    }
}

/// Replays the recording on relish-metal (gallium) and flushes. The Recorded list is handed back so its objects
/// live until the GPU is done.
fn replay(queue: &CommandQueue, recorded: Vec<Recorded>) -> (CommandBuffer, Vec<Recorded>) {
    let mut cb = queue.command_buffer();
    let mut keep = Vec::with_capacity(recorded.len());
    for r in recorded {
        match r {
            Recorded::Compute(cmds) => {
                let mut enc = cb.compute_command_encoder();
                for c in &cmds {
                    match c {
                        ComputeCmd::Bind(b) => bind_compute(&mut enc, clone_bind(b)),
                        ComputeCmd::Pipeline(p) => enc.set_compute_pipeline_state(p),
                        ComputeCmd::Threadgroup(len, i) => enc.set_threadgroup_memory_length(*len, *i),
                        ComputeCmd::Dispatch(n, per, true) => enc.dispatch_threads(*n, *per),
                        ComputeCmd::Dispatch(n, per, false) => enc.dispatch_threadgroups(*n, *per),
                    }
                }
                enc.end_encoding();
                keep.push(Recorded::Compute(cmds));
            }
            Recorded::Render(pass, cmds) => {
                let mut refused = None;
                match cb.render_command_encoder(&pass) {
                    Ok(mut enc) => {
                        for c in &cmds {
                            match c {
                                RenderCmd::Bind(b) => bind_render(&mut enc, clone_bind(b)),
                                RenderCmd::Pipeline(p) => enc.set_render_pipeline_state(p),
                                RenderCmd::DepthStencil(d) => enc.set_depth_stencil_state(d.as_ref()),
                                RenderCmd::Viewport(v) => enc.set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]),
                                RenderCmd::Scissor(s) => enc.set_scissor_rect(s[0], s[1], s[2], s[3]),
                                RenderCmd::Raster(cull, winding, lines) => {
                                    enc.set_cull_mode(*cull);
                                    enc.set_front_facing_winding(*winding);
                                    enc.set_triangle_fill_lines(*lines);
                                }
                                RenderCmd::StencilRef(f, b) => enc.set_stencil_reference_values(*f, *b),
                                RenderCmd::BlendColor(c) => enc.set_blend_color(*c),
                                RenderCmd::Draw(ty, start, count, inst, base) => enc.draw_primitives(*ty, *start, *count, *inst, *base),
                                RenderCmd::DrawIndexed(ty, count, it, ib, off, inst, bv, bi) => {
                                    enc.draw_indexed_primitives(*ty, *count, *it, ib, *off, *inst, *bv, *bi)
                                }
                                RenderCmd::DrawIndirect(ty, b, off) => enc.draw_primitives_indirect(*ty, b, *off),
                                RenderCmd::DrawIndexedIndirect(ty, it, ib, ioff, b, off) => {
                                    enc.draw_indexed_primitives_indirect(*ty, *it, ib, *ioff, b, *off)
                                }
                            }
                        }
                        enc.end_encoding();
                    }
                    Err(e) => refused = Some(format!("render pass: {e}")),
                }
                if let Some(e) = refused {
                    cb.set_error(e);
                }
                keep.push(Recorded::Render(pass, cmds));
            }
            Recorded::Blit(cmds) => {
                let mut enc = cb.blit_command_encoder();
                for c in &cmds {
                    match c {
                        BlitCmd::CopyBuffer(s, so, d, dof, n) => enc.copy_from_buffer(s, *so, d, *dof, *n),
                        BlitCmd::Fill(b, start, end, v) => enc.fill_buffer(b, *start..*end, *v),
                        BlitCmd::CopyTexture(s, ss, sl, so, size, d, ds, dl, dorig) => {
                            enc.copy_from_texture(s, *ss, *sl, *so, *size, d, *ds, *dl, *dorig)
                        }
                    }
                }
                enc.end_encoding();
                keep.push(Recorded::Blit(cmds));
            }
        }
    }
    cb.commit();
    // start the GPU now: freedreno holds submits until a fence is first asked about
    if let Some(w) = cb.fence_words() {
        fence_wait_detached(w, 0);
    }
    (cb, keep)
}

fn clone_bind(b: &Bind) -> Bind {
    match b {
        Bind::Buffer(s, buf, off, i) => Bind::Buffer(*s, buf.clone(), *off, *i),
        Bind::Bytes(s, v, i) => Bind::Bytes(*s, v.clone(), *i),
        Bind::Texture(s, t, i) => Bind::Texture(*s, t.clone(), *i),
        Bind::Sampler(s, smp, i) => Bind::Sampler(*s, smp.clone(), *i),
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_commit(c: *mut NmbCommandBuffer) -> bool {
    entry(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        if cb.committed {
            return Err("commit of a committed command buffer".into());
        }
        if cb.open {
            return Err("commit with an encoder still open".into());
        }
        cb.committed = true;
        *cb.shared.state.lock().unwrap_or_else(|e| e.into_inner()) = (3, None); // scheduled
        let recorded = std::mem::take(&mut cb.recorded);
        let ranges = imported_ranges(&recorded);
        if debug() {
            eprintln!("relish-nmb: commit: {} encoders, imported memory {:?}", recorded.len(), ranges);
        }
        flush_ranges(&ranges);
        let (done, keep) = replay(&cb.queue, recorded);
        for (f, ctx) in std::mem::take(&mut cb.scheduled) {
            later(move || unsafe { f(ctx as *mut c_void) });
        }
        let job = InFlight {
            words: done.fence_words(),
            cb: Locked((done, keep)),
            shared: cb.shared.clone(),
            completed: std::mem::take(&mut cb.completed),
            ranges,
        };
        completer().lock().unwrap_or_else(|e| e.into_inner()).send(job).map_err(|_| "the completion thread is gone")?;
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_enqueue(c: *mut NmbCommandBuffer) -> bool {
    entry(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        let mut st = cb.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.0 == 0 {
            st.0 = 1; // enqueued
        }
        Ok(true)
    })
}

/// Scheduling happens inside commit, so once committed it has happened.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_wait_scheduled(c: *mut NmbCommandBuffer) -> bool {
    let shared = entry(None, || Ok(Some(unsafe { obj(c, "command buffer") }?.shared.clone())));
    shared.is_some_and(|s| s.state.lock().unwrap_or_else(|e| e.into_inner()).0 >= 3)
}

/// 0 completed in time, 1 timed out (timeout_ms 0: no bound). Waits without the lock.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_wait(c: *mut NmbCommandBuffer, timeout_ms: u64) -> i32 {
    let Some(shared) = entry(None, || {
        let cb = unsafe { obj(c, "command buffer") }?;
        if !cb.committed {
            return Err("wait on a command buffer that was not committed".into());
        }
        Ok(Some(cb.shared.clone()))
    }) else {
        return 1;
    };
    let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = (timeout_ms != 0).then(|| std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms));
    while st.0 < 4 {
        match deadline {
            None => st = shared.done.wait(st).unwrap_or_else(|e| e.into_inner()),
            Some(d) => {
                let now = std::time::Instant::now();
                if now >= d {
                    return 1;
                }
                st = shared.done.wait_timeout(st, d - now).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_status(c: *const NmbCommandBuffer) -> u64 {
    unsafe { c.as_ref() }.map_or(5, |cb| cb.shared.state.lock().unwrap_or_else(|e| e.into_inner()).0)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_error(c: *const NmbCommandBuffer, out: *mut c_char, size: usize) -> usize {
    let Some(cb) = (unsafe { c.as_ref() }) else { return 0 };
    let st = cb.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    st.1.as_deref().map_or(0, |e| copy_out(e, out, size))
}

/// MTLCommandBufferErrorInternal (1) for a failure, 0 for none
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_metal_error_code(c: *const NmbCommandBuffer) -> u64 {
    (unsafe { nmb_command_buffer_status(c) } == 5) as u64
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_gpu_time(_c: *const NmbCommandBuffer, _end: bool) -> f64 {
    0.0
}

/// Dependencies are not tracked per resource yet: "unknown, wait".
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_uses_buffer(_c: *const NmbCommandBuffer, _b: *const NmbBuffer) -> i32 {
    -1
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_uses_texture(_c: *const NmbCommandBuffer, _t: *const NmbTexture) -> i32 {
    -1
}

// ---- encoders ---------------------------------------------------------------------------------------------------

fn new_encoder(c: *mut NmbCommandBuffer, kind: EncKind) -> Result<*mut NmbEncoder> {
    let cb = unsafe { obj_mut(c, "command buffer") }?;
    if cb.committed {
        return Err("an encoder on a committed command buffer".into());
    }
    if cb.open {
        return Err("an encoder while another is open".into());
    }
    cb.open = true;
    Ok(boxed(NmbEncoder { cb: c, kind, slots: HashMap::new() }))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_encoder_new(c: *mut NmbCommandBuffer) -> *mut NmbEncoder {
    entry(std::ptr::null_mut(), || new_encoder(c, EncKind::Compute(Vec::new())))
}

/// MTLDispatchTypeConcurrent and Serial both run in order here.
#[no_mangle]
pub unsafe extern "C" fn nmb_compute_encoder_with_dispatch(c: *mut NmbCommandBuffer, _dispatch_type: u64) -> *mut NmbEncoder {
    entry(std::ptr::null_mut(), || new_encoder(c, EncKind::Compute(Vec::new())))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_encoder_new(c: *mut NmbCommandBuffer) -> *mut NmbEncoder {
    entry(std::ptr::null_mut(), || new_encoder(c, EncKind::Blit(Vec::new())))
}

#[repr(C)]
pub struct NmbPassAttachment {
    texture: *mut NmbTexture,
    level: u64,
    slice: u64,
    depth_plane: u64,
    load: u64,
    store: u64,
    clear: [f64; 4],
    resolve_texture: *mut NmbTexture,
    resolve_level: u64,
    resolve_slice: u64,
    resolve_depth_plane: u64,
    resolve_filter: u64,
}
#[repr(C)]
pub struct NmbRenderPassDescriptor {
    colors: [NmbPassAttachment; 8],
    depth: NmbPassAttachment,
    stencil: NmbPassAttachment,
    width: u64,
    height: u64,
    array_length: u64,
    samples: u64,
    visibility: *mut NmbBuffer,
    tile_width: u64,
    tile_height: u64,
    imageblock_sample_length: u64,
    threadgroup_memory_length: u64,
}

fn load(l: u64) -> LoadAction {
    match l {
        1 => LoadAction::Load,
        2 => LoadAction::Clear,
        _ => LoadAction::DontCare,
    }
}

fn pass(n: &NmbRenderPassDescriptor) -> Result<RenderPassDescriptor> {
    if !n.visibility.is_null() {
        return Err("visibility result buffers are not supported yet".into());
    }
    let mut colors = Vec::new();
    for a in &n.colors {
        let Some(t) = (unsafe { a.texture.as_ref() }) else {
            colors.push(None);
            continue;
        };
        // MTLStoreActionMultisampleResolve 2, StoreAndMultisampleResolve 3
        let resolve = match (unsafe { a.resolve_texture.as_ref() }, a.store) {
            (Some(r), 2 | 3) => Some((r.tex.clone(), a.resolve_level as u32, a.resolve_slice as u32)),
            _ => None,
        };
        colors.push(Some(ColorAttachment {
            texture: t.tex.clone(),
            level: a.level as u32,
            slice: (a.slice + a.depth_plane) as u32,
            load_action: load(a.load),
            clear_color: a.clear,
            resolve,
        }));
    }
    while colors.last().is_some_and(|c| c.is_none()) {
        colors.pop();
    }
    let ds = unsafe { n.depth.texture.as_ref() }.map(|t| (t, &n.depth)).or(unsafe { n.stencil.texture.as_ref() }.map(|t| (t, &n.stencil)));
    let depth = ds.map(|(t, a)| DepthAttachment {
        texture: t.tex.clone(),
        level: a.level as u32,
        slice: a.slice as u32,
        load_action: if n.depth.texture.is_null() { LoadAction::DontCare } else { load(n.depth.load) },
        clear_depth: n.depth.clear[0],
        stencil_load_action: if n.stencil.texture.is_null() { LoadAction::DontCare } else { load(n.stencil.load) },
        clear_stencil: n.stencil.clear[0] as u32,
    });
    Ok(RenderPassDescriptor { colors, depth })
}

fn debug() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RELISH_NMB_DEBUG").is_some())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_encoder_new(c: *mut NmbCommandBuffer, desc: *const NmbRenderPassDescriptor) -> *mut NmbEncoder {
    entry(std::ptr::null_mut(), || {
        let n = unsafe { obj(desc, "pass descriptor") }?;
        if debug() {
            let a = |x: &NmbPassAttachment| {
                let id = unsafe { x.texture.as_ref() }.map_or(0, |t| t.tex.id());
                format!("{id:#x} l{} s{} load {} store {}", x.level, x.slice, x.load, x.store)
            };
            eprintln!("relish-nmb: render pass {}x{} samples {}: c0 {} | c1 {} | depth {} | stencil {}", n.width, n.height, n.samples,
                      a(&n.colors[0]), a(&n.colors[1]), a(&n.depth), a(&n.stencil));
        }
        let p = pass(n)?;
        if p.colors.is_empty() && p.depth.is_none() {
            return Err("a render pass without attachments is not supported yet".into());
        }
        new_encoder(c, EncKind::Render(Some(p), Vec::new()))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_end(e: *mut NmbEncoder) -> bool {
    entry(false, || {
        if e.is_null() {
            return Err("encoder is null".into());
        }
        let enc = unsafe { Box::from_raw(e) };
        let cb = unsafe { obj_mut(enc.cb, "command buffer") }?;
        cb.open = false;
        cb.recorded.push(match enc.kind {
            EncKind::Compute(c) => Recorded::Compute(c),
            EncKind::Render(p, c) => Recorded::Render(p.ok_or("render encoder without its pass")?, c),
            EncKind::Blit(c) => Recorded::Blit(c),
        });
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_discard(e: *mut NmbEncoder) {
    entry((), || {
        if !e.is_null() {
            let enc = unsafe { Box::from_raw(e) };
            if let Some(cb) = unsafe { enc.cb.as_mut() } {
                cb.open = false;
            }
        }
        Ok(())
    })
}

fn push_bind(enc: &mut NmbEncoder, b: Bind) -> Result<bool> {
    match &mut enc.kind {
        EncKind::Compute(c) => c.push(ComputeCmd::Bind(b)),
        EncKind::Render(_, c) => c.push(RenderCmd::Bind(b)),
        EncKind::Blit(_) => return Err("a binding on a blit encoder".into()),
    }
    Ok(true)
}

fn stage_of(enc: &NmbEncoder, stage: u32) -> Result<u32> {
    match (&enc.kind, stage) {
        (EncKind::Compute(_), 0) | (EncKind::Render(..), 1 | 2) => Ok(stage),
        (EncKind::Render(..), 3) => Err("tile functions are not supported yet".into()),
        _ => Err(format!("stage {stage} on this encoder").into()),
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_buffer(e: *mut NmbEncoder, stage: u32, b: *mut NmbBuffer, offset: u64, index: u32) -> bool {
    entry(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let buf = unsafe { obj(b, "buffer") }?.buf.clone();
        enc.slots.insert((stage, index), buf.clone());
        push_bind(enc, Bind::Buffer(stage, buf, offset, index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_buffer_offset(e: *mut NmbEncoder, stage: u32, offset: u64, index: u32) -> bool {
    entry(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let buf = enc.slots.get(&(stage, index)).cloned().ok_or("setBufferOffset on a slot without a buffer")?;
        push_bind(enc, Bind::Buffer(stage, buf, offset, index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_bytes(e: *mut NmbEncoder, stage: u32, bytes: *const c_void, length: usize, index: u32) -> bool {
    entry(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let data = if length == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(bytes as *const u8, length) }.to_vec() };
        enc.slots.remove(&(stage, index));
        push_bind(enc, Bind::Bytes(stage, data, index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_texture(e: *mut NmbEncoder, stage: u32, t: *mut NmbTexture, index: u32) -> bool {
    entry(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let Some(t) = (unsafe { t.as_ref() }) else { return Ok(true) }; // unbinding: nothing to replay
        push_bind(enc, Bind::Texture(stage, t.tex.clone(), index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_sampler(e: *mut NmbEncoder, stage: u32, s: *mut NmbSampler, index: u32) -> bool {
    entry(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let Some(s) = (unsafe { s.as_ref() }) else { return Ok(true) };
        push_bind(enc, Bind::Sampler(stage, s.smp.clone(), index))
    })
}

fn compute_cmds(e: *mut NmbEncoder) -> Result<&'static mut Vec<ComputeCmd>> {
    match &mut unsafe { obj_mut(e, "encoder") }?.kind {
        EncKind::Compute(c) => Ok(c),
        _ => Err("not a compute encoder".into()),
    }
}

fn render_cmds(e: *mut NmbEncoder) -> Result<&'static mut Vec<RenderCmd>> {
    match &mut unsafe { obj_mut(e, "encoder") }?.kind {
        EncKind::Render(_, c) => Ok(c),
        _ => Err("not a render encoder".into()),
    }
}

fn blit_cmds(e: *mut NmbEncoder) -> Result<&'static mut Vec<BlitCmd>> {
    match &mut unsafe { obj_mut(e, "encoder") }?.kind {
        EncKind::Blit(c) => Ok(c),
        _ => Err("not a blit encoder".into()),
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_set_pipeline(e: *mut NmbEncoder, p: *mut NmbComputePipeline) -> bool {
    entry(false, || {
        let pso = unsafe { obj(p, "pipeline") }?.pso.clone();
        compute_cmds(e)?.push(ComputeCmd::Pipeline(pso));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_set_threadgroup_memory(e: *mut NmbEncoder, length: u32, index: u32) -> bool {
    entry(false, || {
        compute_cmds(e)?.push(ComputeCmd::Threadgroup(length, index));
        Ok(true)
    })
}

fn three(p: *const u64) -> Result<[u32; 3]> {
    let s = unsafe { std::slice::from_raw_parts(p.as_ref().ok_or("size is null")?, 3) };
    Ok([s[0] as u32, s[1] as u32, s[2] as u32])
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_dispatch(e: *mut NmbEncoder, size: *const u64, per_group: *const u64, threads: bool) -> bool {
    entry(false, || {
        let (n, per) = (three(size)?, three(per_group)?);
        compute_cmds(e)?.push(ComputeCmd::Dispatch(n, per, threads));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_pipeline(e: *mut NmbEncoder, p: *mut NmbRenderPipeline) -> bool {
    entry(false, || {
        let pso = unsafe { obj(p, "pipeline") }?.pso.clone();
        render_cmds(e)?.push(RenderCmd::Pipeline(pso));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_stencil(e: *mut NmbEncoder, s: *mut NmbDepthStencil) -> bool {
    entry(false, || {
        let dss = unsafe { s.as_ref() }.and_then(|s| s.dss.clone());
        render_cmds(e)?.push(RenderCmd::DepthStencil(dss));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_viewport(e: *mut NmbEncoder, v: *const f64) -> bool {
    entry(false, || {
        let v = unsafe { std::slice::from_raw_parts(v.as_ref().ok_or("viewport is null")?, 6) };
        render_cmds(e)?.push(RenderCmd::Viewport([v[0], v[1], v[2], v[3], v[4], v[5]]));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_viewports(e: *mut NmbEncoder, values: *const f64, count: usize) -> bool {
    if count > 1 {
        set_error("more than one viewport is not supported yet");
        return false;
    }
    if count == 0 {
        return true;
    }
    unsafe { nmb_render_set_viewport(e, values) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_scissor(e: *mut NmbEncoder, r: *const u64) -> bool {
    entry(false, || {
        let r = unsafe { std::slice::from_raw_parts(r.as_ref().ok_or("scissor is null")?, 4) };
        render_cmds(e)?.push(RenderCmd::Scissor([r[0] as u32, r[1] as u32, r[2] as u32, r[3] as u32]));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_scissors(e: *mut NmbEncoder, values: *const u64, count: usize) -> bool {
    if count > 1 {
        set_error("more than one scissor is not supported yet");
        return false;
    }
    if count == 0 {
        return true;
    }
    unsafe { nmb_render_set_scissor(e, values) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_raster(e: *mut NmbEncoder, cull: u64, winding: u64, fill: u64) -> bool {
    entry(false, || {
        let cull = match cull {
            1 => CullMode::Front,
            2 => CullMode::Back,
            _ => CullMode::None,
        };
        let winding = if winding == 1 { Winding::CounterClockwise } else { Winding::Clockwise };
        render_cmds(e)?.push(RenderCmd::Raster(cull, winding, fill == 1));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_stencil_reference(e: *mut NmbEncoder, front: u32, back: u32) -> bool {
    entry(false, || {
        render_cmds(e)?.push(RenderCmd::StencilRef(front, back));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_blend_color(e: *mut NmbEncoder, c: *const f32) -> bool {
    entry(false, || {
        let c = unsafe { std::slice::from_raw_parts(c.as_ref().ok_or("color is null")?, 4) };
        render_cmds(e)?.push(RenderCmd::BlendColor([c[0], c[1], c[2], c[3]]));
        Ok(true)
    })
}

/// Only no bias yet.
#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_bias(_e: *mut NmbEncoder, bias: f32, slope_scale: f32, _clamp: f32) -> bool {
    if bias != 0.0 || slope_scale != 0.0 {
        set_error("depth bias is not supported yet");
        return false;
    }
    true
}

/// The store actions: gallium always stores what a pass drew.
#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_color_store_action(_e: *mut NmbEncoder, _action: u64, _index: u32) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_store_action(_e: *mut NmbEncoder, _action: u64) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_stencil_store_action(_e: *mut NmbEncoder, _action: u64) -> bool {
    true
}

fn primitive(p: u64) -> Result<PrimitiveType> {
    Ok(match p {
        0 => PrimitiveType::Point,
        1 => PrimitiveType::Line,
        2 => PrimitiveType::LineStrip,
        3 => PrimitiveType::Triangle,
        4 => PrimitiveType::TriangleStrip,
        p => return Err(format!("primitive type {p}").into()),
    })
}

fn index_type(t: u64) -> IndexType {
    if t == 1 { IndexType::UInt32 } else { IndexType::UInt16 }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw(e: *mut NmbEncoder, prim: u64, start: u32, count: u32, instances: u32, base_instance: u32) -> bool {
    entry(false, || {
        render_cmds(e)?.push(RenderCmd::Draw(primitive(prim)?, start, count, instances, base_instance));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_indexed(
    e: *mut NmbEncoder,
    prim: u64,
    count: u32,
    it: u64,
    indices: *mut NmbBuffer,
    offset: u64,
    instances: u32,
    base_vertex: i32,
    base_instance: u32,
) -> bool {
    entry(false, || {
        let ib = unsafe { obj(indices, "index buffer") }?.buf.clone();
        render_cmds(e)?.push(RenderCmd::DrawIndexed(primitive(prim)?, count, index_type(it), ib, offset, instances, base_vertex, base_instance));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_indirect(e: *mut NmbEncoder, prim: u64, indirect: *mut NmbBuffer, offset: u64) -> bool {
    entry(false, || {
        let b = unsafe { obj(indirect, "indirect buffer") }?.buf.clone();
        render_cmds(e)?.push(RenderCmd::DrawIndirect(primitive(prim)?, b, offset));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_indexed_indirect(
    e: *mut NmbEncoder,
    prim: u64,
    it: u64,
    indices: *mut NmbBuffer,
    index_offset: u64,
    indirect: *mut NmbBuffer,
    indirect_offset: u64,
) -> bool {
    entry(false, || {
        let ib = unsafe { obj(indices, "index buffer") }?.buf.clone();
        let b = unsafe { obj(indirect, "indirect buffer") }?.buf.clone();
        render_cmds(e)?.push(RenderCmd::DrawIndexedIndirect(primitive(prim)?, index_type(it), ib, index_offset, b, indirect_offset));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_copy_buffer(
    e: *mut NmbEncoder,
    s: *mut NmbBuffer,
    so: u64,
    d: *mut NmbBuffer,
    dof: u64,
    size: u64,
) -> bool {
    entry(false, || {
        let (s, d) = (unsafe { obj(s, "source") }?.buf.clone(), unsafe { obj(d, "destination") }?.buf.clone());
        blit_cmds(e)?.push(BlitCmd::CopyBuffer(s, so, d, dof, size));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_fill_buffer(e: *mut NmbEncoder, b: *mut NmbBuffer, start: u64, end: u64, value: u8) -> bool {
    entry(false, || {
        let b = unsafe { obj(b, "buffer") }?.buf.clone();
        blit_cmds(e)?.push(BlitCmd::Fill(b, start, end, value));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_copy_texture(
    e: *mut NmbEncoder,
    s: *mut NmbTexture,
    ss: u64,
    sl: u64,
    so: *const u64,
    size: *const u64,
    d: *mut NmbTexture,
    ds: u64,
    dl: u64,
    dorig: *const u64,
) -> bool {
    entry(false, || {
        let (st, dt) = (unsafe { obj(s, "source") }?.tex.clone(), unsafe { obj(d, "destination") }?.tex.clone());
        if debug() {
            eprintln!("relish-nmb: blit texture {:#x} -> {:#x}", st.id(), dt.id());
        }
        blit_cmds(e)?.push(BlitCmd::CopyTexture(st, ss as u32, sl as u32, three(so)?, three(size)?, dt, ds as u32, dl as u32, three(dorig)?));
        Ok(true)
    })
}

// ---- answers with nothing behind them yet -----------------------------------------------------------------------

/// The frontend's command buffers name what they keep alive until completion; recorded commands already hold every
/// object they use, so there is nothing more to keep.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_keep(_c: *const NmbCommandBuffer, _what: *const c_void, _kind: u32) -> bool {
    true
}

/// IOSurface seeds tell the bridge when the CPU wrote a surface (to skip copies); relish-metal reads surfaces in
/// place, so it needs none.
#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_set_surface_seed_source(_b: *mut NmbBuffer, _seed: *const c_void, _context: *const c_void) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_set_surface_seed(_t: *const NmbTexture, _seed: u32) {}

/// MTLPatchTypeNone: no tessellation functions yet
#[no_mangle]
pub unsafe extern "C" fn nmb_function_patch_type(_f: *const NmbFunction) -> u64 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_patch_control_point_count(_f: *const NmbFunction) -> i64 {
    -1
}

/// What the texture's memory takes: texels of every level and slice (an estimate: the a6xx's tiling and UBWC metadata
/// add some).
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_allocated_size(t: *const NmbTexture) -> u64 {
    let Some(t) = (unsafe { t.as_ref() }) else { return 0 };
    let d = t.tex.descriptor();
    let mut total = 0u64;
    for l in 0..d.mipmap_level_count.max(1) {
        let s = t.tex.level_size(l);
        total += s[0] as u64 * s[1] as u64 * s[2] as u64;
    }
    total * t.tex.bytes_per_pixel() as u64 * d.array_length.max(1) as u64 * d.sample_count.max(1) as u64
}

/// The frontend asks this before committing a command buffer that presents (draws into a surface the display
/// shows): false refuses the commit. relish-metal submits at commit and its completion follows the GPU's own fence,
/// which is all the frontend's display fence snapshots need.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_native_presentation(_c: *const NmbCommandBuffer) -> bool {
    true
}

/// Nothing is purgeable yet
#[no_mangle]
pub unsafe extern "C" fn nmb_device_purge_pending(_d: *const NmbDevice) -> u64 {
    0
}

/// The texture's identity: the frontend keys its attachment memo by it, so no two live textures may share one.
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_native_image_id(t: *const NmbTexture) -> u64 {
    unsafe { t.as_ref() }.map_or(0, |t| t.tex.id())
}

/// No target family rows are waived (none are claimed yet).
#[no_mangle]
pub unsafe extern "C" fn nmb_device_family_waivers(_d: *const NmbDevice, out: *mut c_char, size: usize) -> usize {
    copy_out("", out, size)
}

/// No private selectors answered by the driver yet: the frontend answers them itself.
#[no_mangle]
pub unsafe extern "C" fn nmb_device_answer_selector(_index: usize, _kind: *mut u32) -> *const c_char {
    std::ptr::null()
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_answer(_d: *const NmbDevice, _selector: *const c_char, _arg: u64, _out: *mut u64) -> bool {
    set_error("relish-metal answers no device queries yet");
    false
}

/// A texture over an IOSurface plane: one-plane surfaces (and plane 0 without chroma) as a linear texture over the
/// surface's no-copy buffer; YCbCr two-plane surfaces are not handled yet.
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_on_surface(
    _d: *mut NmbDevice,
    b: *mut NmbBuffer,
    desc: *const NmbTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
    _pixel_format: u32,
    plane: u64,
    _width: u64,
    _height: u64,
    chroma_offset: u64,
    _chroma_bytes_per_row: u64,
    _ycbcr_matrix: u32,
    _seed: *const c_void,
    _seed_context: *const c_void,
) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || {
        if chroma_offset != 0 {
            return Err(format!("a YCbCr surface (plane {plane}, chroma at {chroma_offset}) is not supported yet").into());
        }
        let desc = texture_desc(unsafe { obj(desc, "descriptor") }?)?;
        let buf = &unsafe { obj(b, "buffer") }?.buf;
        let tex = buf.new_texture(&desc, offset, bytes_per_row as u32)?;
        if debug() {
            eprintln!("relish-nmb: texture {:#x} on surface buffer {:p}+{offset} rows {bytes_per_row} plane {plane}: format {} {}x{} usage {}",
                      tex.id(), buf.contents(), desc.pixel_format, desc.width, desc.height, desc.usage);
        }
        Ok(boxed(NmbTexture { tex }))
    })
}

// ---- self-test: the calls the frontend makes, from two threads -------------------------------------------------

/// What relish-metalbench checks through this interface (bench.rs): a textured quad drawn into a cleared target,
/// encoded and committed on another thread, a blit copy after it in the same command buffer, the completed handler,
/// and the result read back. (name, right, total)
pub fn selftest(air: &[u8]) -> Result<Vec<(&'static str, usize, usize)>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (w, h) = (64u64, 48u64);
    unsafe {
        let fail = |what: &str| -> Error { format!("{what}: {}", CStr::from_ptr(nmb_last_error()).to_string_lossy()).into() };
        let d = nmb_device_open(std::ptr::null(), std::ptr::null());
        if d.is_null() {
            return Err(fail("nmb_device_open"));
        }
        let lib = nmb_library_new(d, air.as_ptr().cast(), air.len(), false);
        if lib.is_null() {
            return Err(fail("nmb_library_new"));
        }
        let vf = nmb_function_new(lib, c"quad_vs".as_ptr());
        let ff = nmb_function_new(lib, c"tex_fs".as_ptr());
        if vf.is_null() || ff.is_null() || nmb_function_type(vf) != 1 || nmb_function_type(ff) != 2 {
            return Err(fail("nmb_function_new"));
        }
        let mut pd: NmbRenderPipelineDescriptor = std::mem::zeroed();
        pd.vertex = vf;
        pd.fragment = ff;
        pd.colors[0].format = 80; // BGRA8Unorm
        pd.colors[0].write_mask = 0xf;
        pd.samples = 1;
        let pso = nmb_render_pipeline_new(d, &pd);
        if pso.is_null() {
            return Err(fail("nmb_render_pipeline_new"));
        }
        let mut td: NmbTextureDescriptor = std::mem::zeroed();
        td.ty = 2;
        td.format = 80;
        td.width = w;
        td.height = h;
        td.depth = 1;
        td.levels = 1;
        td.samples = 1;
        td.array_length = 1;
        td.usage = 1;
        let src = nmb_texture_new(d, &td);
        td.usage = 5;
        let dst = nmb_texture_new(d, &td);
        if src.is_null() || dst.is_null() {
            return Err(fail("nmb_texture_new"));
        }
        let texels: Vec<u8> = (0..w * h).flat_map(|i| ((i as u32).wrapping_mul(2654435761) ^ 0xff00_0000).to_le_bytes()).collect();
        let whole = [0, 0, 0, w, h, 1];
        if !nmb_texture_replace(src, whole.as_ptr(), 0, 0, texels.as_ptr().cast(), w * 4, 0, texels.len() as u64) {
            return Err(fail("nmb_texture_replace"));
        }
        let mut sd: NmbSamplerDescriptor = std::mem::zeroed();
        sd.normalized = 1;
        sd.max_anisotropy = 1;
        sd.compare = 0; // never
        sd.lod_max = f32::MAX;
        let smp = nmb_sampler_new(d, &sd);
        if smp.is_null() {
            return Err(fail("nmb_sampler_new"));
        }
        let pattern: Vec<u8> = (0..4096u32).flat_map(|i| (i * 3 + 1).to_le_bytes()).collect();
        let b1 = nmb_buffer_new(d, 16384, 0, pattern.as_ptr().cast());
        let b2 = nmb_buffer_new(d, 16384, 0, std::ptr::null());
        let q = nmb_queue_new(d);
        if b1.is_null() || b2.is_null() || q.is_null() {
            return Err(fail("buffers and queue"));
        }

        // encode and commit on another thread, wait on this one
        static FIRED: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn completed(ctx: *mut c_void) {
            FIRED.fetch_add(ctx as usize, Ordering::SeqCst);
        }
        let words = [d as usize, q as usize, pso as usize, src as usize, dst as usize, smp as usize, b1 as usize, b2 as usize];
        let cbw = std::thread::spawn(move || -> std::result::Result<usize, String> {
            let [_, q, pso, src, dst, smp, b1, b2] = words;
            let err = |what: &str| format!("{what}: {}", CStr::from_ptr(nmb_last_error()).to_string_lossy());
            let cb = nmb_command_buffer_new(q as *mut NmbQueue);
            if cb.is_null() {
                return Err(err("nmb_command_buffer_new"));
            }
            let mut rp: NmbRenderPassDescriptor = std::mem::zeroed();
            rp.colors[0].texture = dst as *mut NmbTexture;
            rp.colors[0].load = 2;
            rp.colors[0].store = 1;
            rp.colors[0].clear = [0.0, 0.0, 1.0, 1.0];
            rp.width = 64;
            rp.height = 48;
            rp.array_length = 1;
            rp.samples = 1;
            let e = nmb_render_encoder_new(cb, &rp);
            if e.is_null() {
                return Err(err("nmb_render_encoder_new"));
            }
            let quad: Vec<u8> = [[-1.0f32, -1.0], [0.0, -1.0], [-1.0, 1.0], [-1.0, 1.0], [0.0, -1.0], [0.0, 1.0]]
                .iter()
                .flat_map(|[x, y]| [*x, *y, 0.0f32, 1.0f32])
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let col: Vec<u8> = (0..24).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let vp = [0.0, 0.0, 64.0, 48.0, 0.0, 1.0];
            let ok = nmb_render_set_pipeline(e, pso as *mut NmbRenderPipeline)
                && nmb_render_set_viewport(e, vp.as_ptr())
                && nmb_encoder_set_bytes(e, 1, quad.as_ptr().cast(), quad.len(), 0)
                && nmb_encoder_set_bytes(e, 1, col.as_ptr().cast(), col.len(), 1)
                && nmb_encoder_set_texture(e, 2, src as *mut NmbTexture, 0)
                && nmb_encoder_set_sampler(e, 2, smp as *mut NmbSampler, 0)
                && nmb_render_draw(e, 3, 0, 6, 1, 0)
                && nmb_encoder_end(e);
            if !ok {
                return Err(err("render encoding"));
            }
            let e = nmb_blit_encoder_new(cb);
            if e.is_null() || !nmb_blit_copy_buffer(e, b1 as *mut NmbBuffer, 0, b2 as *mut NmbBuffer, 0, 16384) || !nmb_encoder_end(e) {
                return Err(err("blit encoding"));
            }
            if !nmb_command_buffer_on_completed(cb, Some(completed), 1 as *mut c_void) || !nmb_command_buffer_commit(cb) {
                return Err(err("commit"));
            }
            Ok(cb as usize)
        });
        let cb = cbw.join().map_err(|_| "the encoding thread panicked")??  as *mut NmbCommandBuffer;
        if nmb_command_buffer_wait(cb, 5000) != 0 {
            return Err(fail("nmb_command_buffer_wait timed out"));
        }
        let status = nmb_command_buffer_status(cb);
        let mut fired = 0;
        for _ in 0..1000 {
            fired = FIRED.load(Ordering::SeqCst);
            if fired != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut msg = [0 as c_char; 256];
        nmb_command_buffer_error(cb, msg.as_mut_ptr(), msg.len());
        if status != 4 {
            return Err(format!("status {status}: {}", CStr::from_ptr(msg.as_ptr()).to_string_lossy()).into());
        }
        let mut back = vec![0u8; (w * h * 4) as usize];
        if !nmb_texture_get_bytes(dst, back.as_mut_ptr().cast(), w * 4, 0, back.len() as u64, whole.as_ptr(), 0, 0) {
            return Err(fail("nmb_texture_get_bytes"));
        }
        let mut good = 0;
        for i in 0..(w * h) as usize {
            let want: [u8; 4] = if (i as u64 % w) < w / 2 { texels[i * 4..i * 4 + 4].try_into().unwrap() } else { [255, 0, 0, 255] };
            if back[i * 4..i * 4 + 4] == want {
                good += 1;
            } else if good + 3 > i {
                println!("relish-metalbench:   nmbdraw pixel ({},{}) = {:?}, want {want:?}", i as u64 % w, i as u64 / w, &back[i * 4..i * 4 + 4]);
            }
        }
        let copied = std::slice::from_raw_parts(nmb_buffer_contents(b2) as *const u8, 16384) == &pattern[..];
        let out = vec![("nmbdraw", good, (w * h) as usize), ("nmbblit", copied as usize, 1), ("nmbdone", fired.min(1), 1)];
        nmb_command_buffer_release(cb);
        for t in [src, dst] {
            nmb_texture_release(t);
        }
        nmb_buffer_release(b1);
        nmb_buffer_release(b2);
        nmb_sampler_release(smp);
        nmb_render_pipeline_release(pso);
        nmb_function_release(vf);
        nmb_function_release(ff);
        nmb_library_release(lib);
        nmb_queue_release(q);
        nmb_device_release(d);
        Ok(out)
    }
}

include!("nmb_stubs.rs");
