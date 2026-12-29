//! 403: Metal's enumerations as the C side takes them (relish_gallium.h: Vulkan's numbers for blending and samplers). Raw values in
//! and out, None for one Metal does not have. Checked against metal2vulkan's over every value (2026-12-28).
//! Copyright 2026 Project Relish. SPDX-License-Identifier: MIT

/// MTLBlendFactor -> VkBlendFactor
pub fn blend_factor(f: u32) -> Option<i32> {
    // zero, one, source color, 1 - it, source alpha, 1 - it, destination color, 1 - it, destination alpha, 1 - it, source alpha
    // saturated, blend color, 1 - it, blend alpha, 1 - it, source 1 color, 1 - it, source 1 alpha, 1 - it
    [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 14, 10, 11, 12, 13, 15, 16, 17, 18].get(f as usize).copied()
}

/// MTLBlendOperation -> VkBlendOp: add, subtract, reverse subtract, min, max
pub fn blend_operation(o: u32) -> Option<i32> {
    (o <= 4).then_some(o as i32)
}

/// MTLColorWriteMask (alpha 1, blue 2, green 4, red 8) -> VkColorComponentFlags (red 1, green 2, blue 4, alpha 8)
pub fn write_mask(m: u32) -> u32 {
    (m & 1) << 3 | (m & 2) << 1 | (m & 4) >> 1 | (m & 8) >> 3
}

/// MTLSamplerDescriptor, raw values
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerDescriptor {
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mip_filter: u32,
    /// s, t, r
    pub address: [u32; 3],
    pub border_color: u32,
    pub normalized_coordinates: bool,
    pub max_anisotropy: u32,
    pub compare_function: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
}

impl Default for SamplerDescriptor {
    fn default() -> Self {
        SamplerDescriptor {
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            address: [0; 3],
            border_color: 0,
            normalized_coordinates: true,
            max_anisotropy: 1,
            compare_function: 0,
            lod_min_clamp: 0.0,
            lod_max_clamp: f32::MAX,
        }
    }
}

impl SamplerDescriptor {
    pub fn new() -> SamplerDescriptor {
        SamplerDescriptor::default()
    }
    /// Whether every value is one Metal has. Filters: nearest, linear and bicubic (2, not in the public headers: RenderBox asks for it for
    /// app icons and aborts without a sampler; refused from 403 to 425, and iconservicesagent crashed at every icon).
    pub fn is_valid(&self) -> bool {
        self.min_filter <= 2 && self.mag_filter <= 2 && self.mip_filter <= 2 && self.address.iter().all(|a| *a <= 5) && self.border_color <= 2 && self.compare_function <= 7
    }
}

/// A sampler as rg_sampler_create takes it (rg_sampler_desc's fields).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    pub mag_filter: i32,
    pub min_filter: i32,
    pub mipmap_mode: i32,
    pub address: [i32; 3],
    pub min_lod: f32,
    pub max_lod: f32,
    pub max_anisotropy: f32,
    /// VkCompareOp, whose numbers are MTLCompareFunction's; -1: it does not compare
    pub compare: i32,
    /// VkBorderColor (the float ones)
    pub border_color: i32,
    pub unnormalized: u32,
}

/// `compare`: the shader samples with a comparison (sample_compare); one that does not must have none, since the hardware would
/// compare all the same.
pub fn sampler(d: &SamplerDescriptor, compare: bool) -> Sampler {
    // clamp to edge, mirror clamp to edge, repeat, mirror repeat, clamp to zero (a border of transparent black), clamp to border
    const ADDRESS: [i32; 6] = [2, 4, 0, 1, 3, 3];
    let address = d.address.map(|a| ADDRESS[a.min(5) as usize]);
    let zero = d.address.contains(&4);
    Sampler {
        // bicubic as linear: the Adreno 640 has no such filter
        mag_filter: d.mag_filter.min(1) as i32,
        min_filter: d.min_filter.min(1) as i32,
        // not mipmapped: the first level by a nearest filter, up to a level of detail of 0.25, which it still rounds to: with 0 the
        // texture would never count as minified, and min_filter never be used
        mipmap_mode: (d.mip_filter == 2) as i32,
        address,
        min_lod: if d.mip_filter == 0 { d.lod_min_clamp.min(0.25) } else { d.lod_min_clamp },
        max_lod: if d.mip_filter == 0 { 0.25 } else { d.lod_max_clamp },
        max_anisotropy: if d.max_anisotropy > 1 { d.max_anisotropy.min(16) as f32 } else { 0.0 },
        compare: if compare { d.compare_function as i32 } else { -1 },
        border_color: if zero { 0 } else { [0, 2, 4][d.border_color.min(2) as usize] },
        unnormalized: !d.normalized_coordinates as u32,
    }
}
