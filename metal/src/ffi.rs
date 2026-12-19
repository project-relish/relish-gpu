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

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rg_binding {
    pub set: u32,
    pub binding: u32,
    pub index: u32,
    pub uniform: bool,
    pub kind: u32,
}

pub const RG_BIND_BUFFER: u32 = 0;
pub const RG_BIND_TEXTURE: u32 = 1;
pub const RG_BIND_SAMPLER: u32 = 2;
pub const RG_BIND_IMAGE: u32 = 3;
pub const RG_BIND_COMBINED: u32 = 4;
pub const RG_BIND_ATTACHMENT: u32 = 5;

pub const RG_STAGE_VS: u32 = 1;
pub const RG_STAGE_FS: u32 = 2;
pub const RG_STAGE_CS: u32 = 4;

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
    pub vk_format: u32,
    pub offset: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rg_spec {
    pub id: u32,
    pub size: u32,
    pub value: u64,
}

extern "C" {
    pub fn rg_device_create() -> *mut rg_device;
    pub fn rg_device_destroy(dev: *mut rg_device);
    pub fn rg_device_name(dev: *mut rg_device) -> *const c_char;

    pub fn rg_buffer_create(dev: *mut rg_device, size: u64) -> *mut rg_buffer;
    pub fn rg_buffer_contents(buf: *mut rg_buffer) -> *mut c_void;
    pub fn rg_buffer_destroy(dev: *mut rg_device, buf: *mut rg_buffer);
    pub fn rg_buffer_create_user(dev: *mut rg_device, ptr: *mut c_void, size: u64) -> *mut rg_buffer;
    pub fn rg_cpu_cache_flush(ptr: *const c_void, size: u64);
    pub fn rg_cpu_cache_flush_mapped(ptr: *const c_void, size: u64) -> u64;
    pub fn rg_set_force_sysmem(on: bool);
    pub fn rg_set_binning(on: bool);
    pub fn rg_fb_fetch_barrier(dev: *mut rg_device);
    pub fn rg_set_alias_sample_flush(on: bool);
    pub fn rg_fence_wait_detached(dev: *mut rg_device, fence: *mut rg_fence, timeout_ns: u64) -> bool;

    pub fn rg_compute_create(
        dev: *mut rg_device,
        words: *const u32,
        nwords: u32,
        entry: *const c_char,
        spec: *const rg_spec,
        nspec: u32,
        bindings: *const rg_binding,
        nbindings: u32,
    ) -> *mut rg_compute;
    pub fn rg_compute_block(cs: *mut rg_compute, block: *mut u32);
    pub fn rg_compute_destroy(dev: *mut rg_device, cs: *mut rg_compute);

    pub fn rg_bind_compute(dev: *mut rg_device, cs: *mut rg_compute);
    pub fn rg_set_ssbo(dev: *mut rg_device, index: u32, buf: *mut rg_buffer, offset: u64, size: u64, writable: bool);
    pub fn rg_set_cbuf(dev: *mut rg_device, index: u32, buf: *mut rg_buffer, offset: u64, size: u64);
    pub fn rg_set_cbuf_bytes(dev: *mut rg_device, index: u32, bytes: *const c_void, size: u32);
    pub fn rg_set_ssbo_bytes(dev: *mut rg_device, index: u32, bytes: *const c_void, size: u32);
    pub fn rg_dispatch(dev: *mut rg_device, groups: *const u32, block: *const u32);

    pub fn rg_copy_buffer(dev: *mut rg_device, src: *mut rg_buffer, src_offset: u64, dst: *mut rg_buffer, dst_offset: u64, size: u64);
    pub fn rg_fill_buffer(dev: *mut rg_device, buf: *mut rg_buffer, offset: u64, size: u64, value: u8);

    pub fn rg_format_bytes(mtl_pixel_format: u32) -> u32;
    pub fn rg_format_block(mtl_pixel_format: u32, w: *mut u32, h: *mut u32);
    /// linked-NIR cache hits, stores; ir3 variants created, disk cache hits, ns compiling, ns draws waited
    pub fn rg_shader_stats(out: *mut u64);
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
    pub fn rg_shader_create(
        dev: *mut rg_device,
        stage: u32,
        words: *const u32,
        nwords: u32,
        entry: *const c_char,
        spec: *const rg_spec,
        nspec: u32,
        bindings: *const rg_binding,
        nbindings: u32,
    ) -> *mut rg_shader;
    pub fn rg_shader_destroy(dev: *mut rg_device, sh: *mut rg_shader);
    pub fn rg_shaders_create_linked(
        dev: *mut rg_device,
        vs_words: *const u32,
        vs_nwords: u32,
        vs_entry: *const c_char,
        fs_words: *const u32,
        fs_nwords: u32,
        fs_entry: *const c_char,
        spec: *const rg_spec,
        nspec: u32,
        bindings: *const rg_binding,
        nbindings: u32,
        vs_out: *mut *mut rg_shader,
        fs_out: *mut *mut rg_shader,
    ) -> bool;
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
    );
    pub fn rg_set_scissor(dev: *mut rg_device, x: u32, y: u32, w: u32, h: u32);
    pub fn rg_set_raster(dev: *mut rg_device, cull: u32, winding: u32, fill: u32, depth_clamp: u32);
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
    pub fn rg_velems_destroy(dev: *mut rg_device, ve: *mut rg_velems);
    pub fn rg_set_vertex_buffers(dev: *mut rg_device, count: u32, vbs: *const rg_vb);
    pub fn rg_draw(dev: *mut rg_device, mode: u32, first_vertex: u32, vertex_count: u32, instance_count: u32, base_instance: u32);

    pub fn rg_flush(dev: *mut rg_device) -> *mut rg_fence;
    pub fn rg_fence_wait(dev: *mut rg_device, fence: *mut rg_fence, timeout_ns: u64) -> bool;
    pub fn rg_fence_destroy(dev: *mut rg_device, fence: *mut rg_fence);
}
