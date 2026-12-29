//! The C side: src/gallium/relish_gallium.h, linked into the final executable from the Mesa build.
#![allow(non_camel_case_types)]
use std::ffi::c_char;
use std::ffi::c_void;

#[repr(C)]
pub struct rg_device {
    _p: [u8; 0],
}
#[repr(C)]
pub struct rg_buffer {
    _p: [u8; 0],
}
#[repr(C)]
pub struct rg_compute {
    _p: [u8; 0],
}
#[repr(C)]
pub struct rg_fence {
    _p: [u8; 0],
}

#[repr(C)]
pub struct rg_texture {
    _p: [u8; 0],
}

pub const RG_STAGE_VS: u32 = 1;
pub const RG_STAGE_FS: u32 = 2;
pub const RG_STAGE_CS: u32 = 4;
pub const RG_STAGE_DS: u32 = 8;
pub const RG_STAGE_HS: u32 = 16;

#[repr(C)]
pub struct rg_shader {
    _p: [u8; 0],
}
#[repr(C)]
pub struct rg_render_state {
    _p: [u8; 0],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_blend_rt {
    pub enable: u32,
    pub src_color: i32,
    pub dst_color: i32,
    pub color_op: i32,
    pub src_alpha: i32,
    pub dst_alpha: i32,
    pub alpha_op: i32,
    pub write_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_render_desc {
    pub ncolor: u32,
    pub rt: [rg_blend_rt; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_stencil_face {
    pub compare: u32,
    pub fail_op: u32,
    pub depth_fail_op: u32,
    pub pass_op: u32,
    pub read_mask: u32,
    pub write_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_dsa_desc {
    pub depth_compare: u32,
    pub depth_write: u32,
    pub stencil: u32,
    pub front: rg_stencil_face,
    pub back: rg_stencil_face,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_vertex_attr {
    pub location: u32,
    pub binding: u32,
    pub offset: u32,
    /// MTLVertexFormat
    pub mtl_format: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_vertex_binding {
    pub binding: u32,
    pub stride: u32,
    pub per_instance: u32,
    pub divisor: u32,
}

#[repr(C)]
pub struct rg_velems {
    _p: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rg_vb {
    pub buffer: *mut rg_buffer,
    pub offset: u64,
    pub bytes: *const c_void,
    pub size: u32,
}

#[repr(C)]
pub struct rg_dsa {
    _p: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rg_pass_color {
    pub texture: *mut rg_texture,
    pub level: u32,
    pub slice: u32,
    pub clear: u32,
    pub clear_color: [f64; 4],
    pub resolve: *mut rg_texture,
    pub resolve_level: u32,
    pub resolve_slice: u32,
    /// into it upside down (OpenGL's yInvert)
    pub resolve_flip: u32,
}

#[repr(C)]
pub struct rg_pass_desc {
    pub ncolor: u32,
    pub color: [rg_pass_color; 8],
    pub depth: *mut rg_texture,
    pub depth_level: u32,
    pub depth_slice: u32,
    pub depth_clear: u32,
    pub stencil_clear: u32,
    pub clear_depth: f64,
    pub clear_stencil: u32,
    /// the stencil attachment when it is a texture of its own
    pub stencil: *mut rg_texture,
}

/// Metal's private OpenGL state (relish_gallium.h rg_gl)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct rg_gl {
    pub flags: u32,
    pub alpha_func: u32,
    pub alpha_ref: f32,
    pub invert: u32,
}

#[repr(C)]
pub struct rg_sampler {
    _p: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct rg_sampler_desc {
    pub mag_filter: i32,
    pub min_filter: i32,
    pub mipmap_mode: i32,
    pub address: [i32; 3],
    pub lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub max_anisotropy: f32,
    pub compare: i32,
    pub border_color: i32,
    pub reduction: i32,
    pub unnormalized: u32,
}

extern "C" {
    pub fn rg_device_create() -> *mut rg_device;
    pub fn rg_device_destroy(dev: *mut rg_device);
    pub fn rg_device_name(dev: *mut rg_device) -> *const c_char;

    pub fn rg_buffer_create(dev: *mut rg_device, size: u64) -> *mut rg_buffer;
    pub fn rg_buffer_contents(buf: *mut rg_buffer) -> *mut c_void;
    pub fn rg_buffer_cpu_sync(dev: *mut rg_device, buf: *mut rg_buffer, write: bool);
    pub fn rg_buffer_destroy(dev: *mut rg_device, buf: *mut rg_buffer);
    pub fn rg_buffer_create_user(dev: *mut rg_device, ptr: *mut c_void, size: u64) -> *mut rg_buffer;
    pub fn rg_cpu_cache_flush(ptr: *const c_void, size: u64);
    pub fn rg_cpu_cache_flush_mapped(ptr: *const c_void, size: u64) -> u64;
    pub fn rg_set_force_sysmem(on: bool);
    pub fn rg_set_binning(on: bool);
    pub fn rg_fb_fetch_barrier(dev: *mut rg_device);
    pub fn rg_set_alias_sample_flush(on: bool);
    pub fn rg_fence_wait_detached(dev: *mut rg_device, fence: *mut rg_fence, timeout_ns: u64) -> bool;

    pub fn rg_compute_block(cs: *mut rg_compute, block: *mut u32);
    pub fn rg_compute_destroy(dev: *mut rg_device, cs: *mut rg_compute);

    pub fn rg_bind_compute(dev: *mut rg_device, cs: *mut rg_compute);
    pub fn rg_set_ssbo(dev: *mut rg_device, index: u32, buf: *mut rg_buffer, offset: u64, size: u64, writable: bool);
    pub fn rg_set_cbuf(dev: *mut rg_device, index: u32, buf: *mut rg_buffer, offset: u64, size: u64);
    pub fn rg_set_cbuf_bytes(dev: *mut rg_device, index: u32, bytes: *const c_void, size: u32);
    pub fn rg_set_ssbo_bytes(dev: *mut rg_device, index: u32, bytes: *const c_void, size: u32);
    pub fn rg_dispatch_barrier(dev: *mut rg_device);
    pub fn rg_set_tess(dev: *mut rg_device, d: *const rg_tess_draw);
    pub fn rg_dispatch_indirect(dev: *mut rg_device, args: *mut rg_buffer, offset: u64, block: *const u32);
    pub fn rg_dispatch(dev: *mut rg_device, groups: *const u32, block: *const u32);

    pub fn rg_copy_buffer(dev: *mut rg_device, src: *mut rg_buffer, src_offset: u64, dst: *mut rg_buffer, dst_offset: u64, size: u64);
    pub fn rg_copy_run(dev: *mut rg_device, on: bool);
    pub fn rg_fill_buffer(dev: *mut rg_device, buf: *mut rg_buffer, offset: u64, size: u64, value: u8);

    pub fn rg_format_bytes(mtl_pixel_format: u32) -> u32;
    pub fn rg_format_block(mtl_pixel_format: u32, w: *mut u32, h: *mut u32);
    /// linked-NIR cache hits, stores; ir3 variants created, disk cache hits, ns compiling, ns draws waited
    pub fn rg_shader_stats(out: *mut u64);
    /// a pipeline's shaders built or loaded on this thread, without the driver lock (384), kept under `key`: 1 ready, -1 refused, why says
    pub fn rg_air_prepare(
        dev: *mut rg_device,
        key: u64,
        vs: *const rg_air_stage_in,
        fs: *const rg_air_stage_in,
        locs: *const u32,
        nlocs: u32,
        why: *mut c_char,
        whylen: usize,
    ) -> i32;
    /// under the driver lock, once rg_air_prepare said ready: the shaders of `key` made now, the caller's to destroy: 1, else -1
    pub fn rg_air_render(dev: *mut rg_device, key: u64, vs_out: *mut *mut rg_shader, fs_out: *mut *mut rg_shader, native: *mut rg_air_native) -> i32;
    /// 403: a function's arguments for a pipeline's reflection, as JSON, and what a bare AIR module holds, as lines
    /// (relish_gallium.h); the caller frees them (libc free)
    pub fn rg_air_reflect(stage: *const rg_air_stage_in, why: *mut c_char, whylen: usize) -> *mut c_char;
    pub fn rg_air_describe(bc: *const u8, size: usize, why: *mut c_char, whylen: usize) -> *mut c_char;
    /// a Metal kernel from its AIR (391), translated or read from the cache; no driver lock needed
    pub fn rg_air_kernel_create(dev: *mut rg_device, stage: *const rg_air_stage_in, why: *mut c_char, whylen: usize) -> *mut rg_air_kernel;
    pub fn rg_air_kernel_destroy(k: *mut rg_air_kernel);
    /// it takes a state per threadgroup size (a barrier, threadgroup memory)
    pub fn rg_air_kernel_is_sized(k: *const rg_air_kernel) -> bool;
    pub fn rg_air_kernel_info(dev: *mut rg_device, k: *const rg_air_kernel, out: *mut rg_air_cs_info);
    pub fn rg_air_kernel_state(dev: *mut rg_device, k: *const rg_air_kernel, size: *const u32, tg_lens: *const u32, srgb: u32, ib: *const u32) -> *mut rg_compute;
    pub fn rg_set_image_view(dev: *mut rg_device, index: u32, tex: *mut rg_texture);
    pub fn rg_texture_is_srgb(tex: *mut rg_texture) -> bool;
    pub fn rg_texture_resource(tex: *mut rg_texture) -> *mut std::ffi::c_void;
    /// the freedreno darwin backend's kernel-call counts, wall ns and longest call per method since the last take
    pub fn darwin_stats_take(count: *mut u64, ns: *mut u64, max_ns: *mut u64) -> bool;
    pub fn darwin_method_name(method: u32) -> *const std::ffi::c_char;
    /// 334: this thread's time in kernel fence waits so far (ns)
    pub fn darwin_thread_wait_ns() -> u64;
    /// 336: the darwin backend's clock (os_time_get_nano), and other processes' kernel submits between this process's
    /// last submit at or before t0 and its first at or after t1 (u32::MAX: not known; ours: its own in that span)
    pub fn darwin_now_ns() -> u64;
    /// 353: freedreno's deferred submits to the kernel (the submit queue) now, without waiting for them
    pub fn darwin_flush_pending();
    /// 417: false while GPU memory is refused and the buffers kept back for that are not all there
    pub fn darwin_memory_ready() -> bool;
    pub fn darwin_others_between(t0_ns: u64, t1_ns: u64, ours: *mut u32) -> u32;
    /// 336: freedreno's BO cache: hits, misses (oldest busy, no flags match, no bucket), frees kept/refused, expired,
    /// -, last fence seen not passed, the pipe's completed fence then (patch 0031)
    pub fn fd_bo_cache_stats_take(out: *mut u64);
    /// this thread's CPU time in ns (CLOCK_THREAD_CPUTIME_ID = 16 on Darwin)
    pub fn clock_gettime_nsec_np(clock: u32) -> u64;
    pub fn rg_texture_create(
        dev: *mut rg_device,
        mtl_pixel_format: u32,
        ty: u32,
        width: u32,
        height: u32,
        depth: u32,
        array_length: u32,
        mip_levels: u32,
        usage: u32,
        samples: u32,
    ) -> *mut rg_texture;
    pub fn rg_texture_destroy(dev: *mut rg_device, tex: *mut rg_texture);
    pub fn rg_texture_view(
        dev: *mut rg_device,
        src: *mut rg_texture,
        mtl_pixel_format: u32,
        ty: u32,
        first_level: u32,
        levels: u32,
        first_slice: u32,
        slices: u32,
        swizzle: *const u32,
    ) -> *mut rg_texture;
    pub fn rg_texture_set_swizzle(dev: *mut rg_device, tex: *mut rg_texture, swizzle: *const u32);
    pub fn rg_generate_mipmaps(dev: *mut rg_device, tex: *mut rg_texture) -> bool;
    pub fn rg_device_limits(dev: *mut rg_device, out: *mut u32);
    pub fn rg_texture_over_buffer(
        dev: *mut rg_device,
        buf: *mut rg_buffer,
        mtl_pixel_format: u32,
        width: u32,
        height: u32,
        offset: u64,
        bytes_per_row: u32,
        usage: u32,
    ) -> *mut rg_texture;
    pub fn rg_texture_replace(
        dev: *mut rg_device,
        tex: *mut rg_texture,
        level: u32,
        slice: u32,
        origin: *const u32,
        size: *const u32,
        bytes: *const c_void,
        bytes_per_row: u32,
        bytes_per_image: u32,
    );
    pub fn rg_texture_read(
        dev: *mut rg_device,
        tex: *mut rg_texture,
        level: u32,
        slice: u32,
        origin: *const u32,
        size: *const u32,
        bytes: *mut c_void,
        bytes_per_row: u32,
        bytes_per_image: u32,
    );
    pub fn rg_copy_texture(
        dev: *mut rg_device,
        src: *mut rg_texture,
        src_slice: u32,
        src_level: u32,
        src_origin: *const u32,
        size: *const u32,
        dst: *mut rg_texture,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: *const u32,
    );

    pub fn rg_sampler_create(dev: *mut rg_device, desc: *const rg_sampler_desc) -> *mut rg_sampler;
    pub fn rg_sampler_destroy(dev: *mut rg_device, smp: *mut rg_sampler);
    pub fn rg_set_texture(dev: *mut rg_device, index: u32, tex: *mut rg_texture, level: i32);
    pub fn rg_set_sampler(dev: *mut rg_device, index: u32, smp: *mut rg_sampler);
    pub fn rg_set_image(dev: *mut rg_device, index: u32, tex: *mut rg_texture, level: u32);

    pub fn rg_bind_stages(dev: *mut rg_device, mask: u32);
    pub fn rg_shader_destroy(dev: *mut rg_device, sh: *mut rg_shader);
    pub fn rg_render_state_create(dev: *mut rg_device, desc: *const rg_render_desc) -> *mut rg_render_state;
    pub fn rg_render_state_destroy(dev: *mut rg_device, rs: *mut rg_render_state);
    pub fn rg_begin_render(dev: *mut rg_device, pass: *const rg_pass_desc);
    pub fn rg_end_render(dev: *mut rg_device);
    pub fn rg_draw_indirect(
        dev: *mut rg_device,
        mode: u32,
        args: *mut rg_buffer,
        offset: u64,
        draw_count: u32,
        stride: u32,
        indices: *mut rg_buffer,
        index_size: u32,
        first_index: u32,
    );
    pub fn rg_set_scissor(dev: *mut rg_device, x: u32, y: u32, w: u32, h: u32);
    pub fn rg_set_raster(dev: *mut rg_device, cull: u32, winding: u32, fill: u32, depth_clamp: u32);
    pub fn rg_set_gl(dev: *mut rg_device, gl: *const rg_gl);
    pub fn rg_set_depth_bias(dev: *mut rg_device, bias: f32, slope: f32, clamp: f32);
    pub fn rg_dsa_create(dev: *mut rg_device, desc: *const rg_dsa_desc) -> *mut rg_dsa;
    pub fn rg_dsa_destroy(dev: *mut rg_device, dsa: *mut rg_dsa);
    pub fn rg_bind_dsa(dev: *mut rg_device, dsa: *mut rg_dsa);
    pub fn rg_set_stencil_ref(dev: *mut rg_device, front: u32, back: u32);
    pub fn rg_set_blend_color(dev: *mut rg_device, rgba: *const f32);
    pub fn rg_draw_indexed(
        dev: *mut rg_device,
        mode: u32,
        indices: *mut rg_buffer,
        index_size: u32,
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
        instance_count: u32,
        base_instance: u32,
    );
    pub fn rg_set_viewport(dev: *mut rg_device, x: f64, y: f64, w: f64, h: f64, znear: f64, zfar: f64);
    pub fn rg_set_viewport_index(dev: *mut rg_device, index: u32, x: f64, y: f64, w: f64, h: f64, znear: f64, zfar: f64);
    pub fn rg_set_scissor_index(dev: *mut rg_device, index: u32, x: u32, y: u32, w: u32, h: u32);
    pub fn rg_bind_render(dev: *mut rg_device, vs: *mut rg_shader, fs: *mut rg_shader, rs: *mut rg_render_state, velems: *mut rg_velems);
    pub fn rg_velems_create(
        dev: *mut rg_device,
        attrs: *const rg_vertex_attr,
        nattrs: u32,
        bindings: *const rg_vertex_binding,
        nbindings: u32,
    ) -> *mut rg_velems;
    /// 402: what a fetch of an MTLVertexFormat gives: 0 floats, 1 unsigned, 2 signed integers; -1: it cannot be fetched
    pub fn rg_vertex_format_class(dev: *mut rg_device, mtl_format: u32) -> i32;
    pub fn rg_velems_destroy(dev: *mut rg_device, ve: *mut rg_velems);
    pub fn rg_set_vertex_buffers(dev: *mut rg_device, count: u32, vbs: *const rg_vb);
    pub fn rg_draw(dev: *mut rg_device, mode: u32, first_vertex: u32, vertex_count: u32, instance_count: u32, base_instance: u32);

    pub fn rg_flush(dev: *mut rg_device) -> *mut rg_fence;
    pub fn rg_fence_wait(dev: *mut rg_device, fence: *mut rg_fence, timeout_ns: u64) -> bool;
    pub fn rg_fence_destroy(dev: *mut rg_device, fence: *mut rg_fence);
}

/// a function constant's value for the AIR frontend (relish_gallium.h rg_air_const)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rg_air_const {
    pub index: u32,
    pub supplied: u32,
    pub bits: u64,
}

/// 416: relish_gallium.h's of the same names
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rg_air_tess_attr {
    pub there: u32,
    pub format: u32,
    pub buffer: u32,
    pub offset: u32,
    pub stride: u32,
    pub step: u32,
    pub rate: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rg_air_tess {
    pub partition: u32,
    pub ccw: u32,
    pub index_size: u32,
    pub factor_step: u32,
    pub scaled: u32,
    /// (a float's bits)
    pub max_factor: u32,
    pub attr: [rg_air_tess_attr; 31],
}
#[repr(C)]
pub struct rg_tess_draw {
    pub factors: *mut rg_buffer,
    pub patches: *mut rg_buffer,
    pub points: *mut rg_buffer,
    pub factors_at: u64,
    pub patches_at: u64,
    pub points_at: u64,
}

/// one stage's AIR for rg_air_prepare (relish_gallium.h rg_air_stage_in)
#[repr(C)]
pub struct rg_air_stage_in {
    pub bc: *const u8,
    pub size: usize,
    pub entry: *const std::ffi::c_char,
    pub consts: *const rg_air_const,
    pub nconsts: u32,
    pub nlinked: u32,
    pub linked: *const rg_air_linked,
    pub tess: *const rg_air_tess,
}

/// 402: a function linked with a stage (relish_gallium.h rg_air_linked)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rg_air_linked {
    pub name: *const std::ffi::c_char,
    pub bc: *const u8,
    pub size: usize,
    pub consts: *const rg_air_const,
    pub nconsts: u32,
}

/// 406: a member of an argument buffer (relish_gallium.h rg_air_member): kind 0 buffer, 1 texture, 2 sampler
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct rg_air_member {
    pub kind: u8,
    pub set: u8,
    pub index: u8,
    pub pad: u8,
    pub offset: u32,
}
pub const RG_AIR_MEMBERS: usize = 96;

/// what a pipeline's native-layout AIR shaders read, by Metal index per stage (relish_gallium.h rg_air_native)
#[repr(C)]
pub struct rg_air_native {
    pub cb: [u32; 2],
    pub sb: [u32; 2],
    pub tex: [u32; 2],
    pub smp: [u32; 2],
    pub img: [u32; 2],
    pub fbfetch: u32,
    pub fixed: [[*mut rg_sampler; 16]; 2],
    /// 384: the Metal vertex attributes read, those read as floats, the color attachments written, RG_AIR_FACT_*
    pub attrs: u32,
    pub attrs_float: u32,
    pub colors: u32,
    pub facts: u32,
    /// 393: the Metal texture in each slot of a stage
    pub tex_from: [[u8; 32]; 2],
    /// 402: the Metal buffer in each constant buffer (past the push block) of a stage
    pub cb_from: [[u8; 16]; 2],
    /// 403: the samplers of a stage whose state must compare
    pub smp_compare: [u32; 2],
    pub nmembers: [u32; 2],
    pub members: [[rg_air_member; RG_AIR_MEMBERS]; 2],
}

/// a kernel from its AIR (relish_gallium.h rg_air_kernel)
#[repr(C)]
pub struct rg_air_kernel {
    _p: [u8; 0],
}

/// what a kernel from its AIR has bound, by gallium slot (relish_gallium.h rg_air_cs_info)
#[repr(C)]
pub struct rg_air_cs_info {
    pub ncb: u32,
    pub nsb: u32,
    pub ntex: u32,
    pub nsmp: u32,
    pub nimg: u32,
    pub cb: [u8; 14],
    pub sb: [u8; 32],
    pub tex: [u8; 32],
    pub smp: [u8; 16],
    pub img: [u8; 16],
    pub sized: u32,
    pub tg_args: u32,
    pub simd: u32,
    pub ib_stride: u32,
    /// 402: it compares buffer addresses (rg_air_cs_push.address)
    pub addresses: u32,
    /// 403: the sampler slots whose state must compare
    pub smp_compare: u32,
    pub nmembers: u32,
    pub members: [rg_air_member; RG_AIR_MEMBERS],
    pub grid: u32,
    /// 421: the texture slots that take a cube as the array of its faces
    pub faces: u32,
    pub fixed: [*mut rg_sampler; 16],
}

/// a kernel's constant buffer 0 (relish_gallium.h rg_air_cs_push)
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct rg_air_cs_push {
    pub cb_offset: [u32; 16],
    pub sb_offset: [u32; 32],
    pub size: [u32; 4],
    pub groups: [u32; 4],
    pub threads: [u32; 4],
    pub base: [u32; 4],
    /// 402: 32 bits of each Metal buffer's address, 0 for none, when the kernel compares them
    pub address: [u32; 32],
}

pub const RG_AIR_FACT_DISCARD: u32 = 1;
pub const RG_AIR_FACT_SAMPLE_MASK: u32 = 2;
pub const RG_AIR_FACT_FS_WRITES: u32 = 4;
pub const RG_AIR_FACT_VS_WRITES: u32 = 8;
/// 402: buffer addresses follow the push block (relish_gallium.h)
pub const RG_AIR_FACT_ADDRESSES: u32 = 16;
/// 402: where a location's vertex format class begins (relish_gallium.c RG_AIR_LOC_CLASS)
pub const RG_AIR_LOC_CLASS: u32 = 8;
/// 402: in `nlocs`: rasterizationEnabled = NO (relish_gallium.c RG_AIR_NO_RASTER)
/// 418: constant buffers at any multiple of 4
pub const RG_AIR_LOOSE: u32 = 0x2000_0000;
pub const RG_AIR_NO_RASTER: u32 = 0x4000_0000;
/// in `nlocs`: the locations are the vertex descriptor's attributes, the shader's live ones become the elements
pub const RG_AIR_OWN_ATTRS: u32 = 0x8000_0000;

impl Default for rg_air_native {
    fn default() -> Self {
        rg_air_native {
            cb: [0; 2],
            sb: [0; 2],
            tex: [0; 2],
            smp: [0; 2],
            img: [0; 2],
            fbfetch: 0,
            attrs: 0,
            attrs_float: 0,
            colors: 0,
            facts: 0,
            tex_from: [[0; 32]; 2],
            cb_from: [[0; 16]; 2],
            smp_compare: [0; 2],
            nmembers: [0; 2],
            members: [[rg_air_member::default(); RG_AIR_MEMBERS]; 2],
            fixed: [[std::ptr::null_mut(); 16]; 2],
        }
    }
}
