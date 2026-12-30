struct RasterUniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    env_color: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    tonemap_mode: u32,
    exposure_scale: f32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<uniform> ubo: RasterUniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) base_color: vec3<f32>,
    @location(3) emission: vec3<f32>,
    @location(4) pbr: vec2<f32>, // roughness, metallic
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) base_color: vec3<f32>,
    @location(3) emission: vec3<f32>,
    @location(4) pbr: vec2<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    out.clip = ubo.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_pos = v.pos;
    out.normal = v.normal;
    out.base_color = v.base_color;
    out.emission = v.emission;
    out.pbr = v.pbr;
    return out;
}

@fragment
fn fs_main(f: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(f.normal);
    let v = normalize(ubo.cam_pos.xyz - f.world_pos);
    let l = normalize(-ubo.light_dir.xyz);
    let h = normalize(v + l);
    let ndotl = max(dot(n, l), 0.0);
    let hemi = 0.5 + 0.5 * n.y;
    let ambient = max(ubo.env_color.xyz, vec3<f32>(0.08)) * (0.6 + 0.4 * hemi);
    let spec_pow = mix(64.0, 4.0, clamp(f.pbr.x, 0.04, 1.0));
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * mix(0.04, 0.85, f.pbr.y);
    var col = (f.emission + f.base_color * (ambient + ubo.light_color.xyz * ndotl) + ubo.light_color.xyz * spec) * ubo.exposure_scale;
    // Simple tone curve before Rgba8UnormSrgb conversion
    col = col / (vec3<f32>(1.0) + col * 0.65);
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
