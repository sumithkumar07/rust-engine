struct Params {
    cam_pos: vec3<f32>,
    fov_tan: f32,
    cam_forward: vec3<f32>,
    ortho_size: f32,
    cam_right: vec3<f32>,
    aperture: f32,
    cam_up: vec3<f32>,
    focus_distance: f32,
    env_color: vec3<f32>,
    env_strength: f32,
    sun_dir: vec3<f32>,
    turbidity: f32,
    width: u32,
    height: u32,
    samples: u32,
    seed: u32,
    max_bounces: u32,
    tonemap_mode: u32,
    light_count: u32,
    node_count: u32,
    tri_count: u32,
    hdri_tex_id: i32,
    has_ortho: u32,
    env_sky: u32,
    mat_offset: u32,
    light_offset: u32,
    tex_meta_offset: u32,
    tex_pix_offset: u32,
    mat_node_offset: u32,
    fog_density: f32,
    denoise_mode: u32,
    restir_mode: u32,
    sample_start: u32,
    chunk_samples: u32,
    ground_fade: f32,
    tlas_node_count: u32,
    tlas_node_offset: u32,
    tlas_inst_offset: u32,
    explicit_light_count: u32,
    accum_mode: u32,
};

struct BvhNode {
    min_xyz: vec3<f32>,
    left_first: u32,
    max_xyz: vec3<f32>,
    count: u32,
};

struct Tri {
    v0: vec3<f32>,
    mat_id: u32,
    e1: vec3<f32>,
    area: f32,
    e2: vec3<f32>,
    light_id: i32,
    n0: vec3<f32>,
    emissive: u32,
    n1: vec3<f32>,
    orig_tri_idx: u32,
    n2: vec3<f32>,
    pad2: u32,
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    pad3: vec2<f32>,
};

struct WorldTri {
    v0: vec3<f32>,
    e1: vec3<f32>,
    e2: vec3<f32>,
    n0: vec3<f32>,
    n1: vec3<f32>,
    n2: vec3<f32>,
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    mat_id: u32,
    area: f32,
    light_id: i32,
};

struct Material {
    base: vec3<f32>,
    opacity: f32,
    emission: vec3<f32>,
    ior: f32,
    rough_metal_cc_ccr: vec4<f32>, // x: roughness, y: metallic, z: clearcoat, w: clearcoat_roughness
    trans_flags: vec4<f32>,        // x: transmission, y: base_tex, z: rough_tex, w: metal_tex
    tex_extra: vec4<f32>,          // x: normal_tex, y: emission_tex, z: emission_strength, w: dispersion
    graph_meta: vec4<f32>,         // x: start_v4, y: count, z/w: 0
};

struct Light {
    kind_pos: vec4<f32>,   // x: kind (0 rect, 1 disk, 2 tri, 3 point, 4 dir), yzw: pos
    dir_power: vec4<f32>,  // xyz: dir/normal, w: area
    color_area: vec4<f32>, // xyz: radiance, w: 0
    u_pad: vec4<f32>,      // xyz: u or e1, w: 0
    v_pad: vec4<f32>,      // xyz: v or e2, w: 0
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> scene_data: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> accum_pixels: array<vec4<f32>>;

fn load_mat(id: u32) -> Material {
    let b = params.mat_offset + id * 6u;
    let c0 = scene_data[b];
    let c1 = scene_data[b + 1u];
    return Material(
        c0.xyz,
        c0.w,
        c1.xyz,
        c1.w,
        scene_data[b + 2u],
        scene_data[b + 3u],
        scene_data[b + 4u],
        scene_data[b + 5u],
    );
}

fn load_light(id: u32) -> Light {
    let b = params.light_offset + id * 5u;
    return Light(
        scene_data[b],
        scene_data[b + 1u],
        scene_data[b + 2u],
        scene_data[b + 3u],
        scene_data[b + 4u],
    );
}

const PI: f32 = 3.14159265359;

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) * (1.0 / 4294967296.0);
}

fn hash_seed(seed: u32, x: u32, y: u32, s: u32) -> u32 {
    var h = seed ^ (x * 1664525u + 1013904223u);
    h = (h ^ (y * 2246822519u)) * 3266489917u;
    h = (h ^ (s * 668265263u)) ^ (h >> 15u);
    return h | 1u;
}

fn safe_norm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if l2 > 1e-12 {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn tex_at(offset: u32, width: u32, height: u32, ix: i32, iy: i32) -> vec4<f32> {
    let iw = i32(width);
    let ih = i32(height);
    let ux = u32(((ix % iw) + iw) % iw);
    let uy = u32(((iy % ih) + ih) % ih);
    return scene_data[params.tex_pix_offset + offset + uy * width + ux];
}

fn sample_tex(tex_idx: i32, uv: vec2<f32>) -> vec4<f32> {
    if tex_idx < 0 {
        return vec4<f32>(1.0);
    }
    let m = scene_data[params.tex_meta_offset + u32(tex_idx)];
    let offset = u32(m.x + 0.5);
    let width = u32(m.y + 0.5);
    let height = u32(m.z + 0.5);
    if width == 0u || height == 0u {
        return vec4<f32>(1.0);
    }
    let u = uv.x - floor(uv.x);
    let vv = 1.0 - uv.y;
    let v = vv - floor(vv);
    let fx = u * f32(width) - 0.5;
    let fy = v * f32(height) - 0.5;
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = tex_at(offset, width, height, x0, y0);
    let c10 = tex_at(offset, width, height, x0 + 1, y0);
    let c01 = tex_at(offset, width, height, x0, y0 + 1);
    let c11 = tex_at(offset, width, height, x0 + 1, y0 + 1);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn eval_physical_sky(dir: vec3<f32>, sun_dir: vec3<f32>, turbidity: f32) -> vec3<f32> {
    let d = safe_norm(dir, vec3<f32>(0.0, 1.0, 0.0));
    let s = safe_norm(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let elev = max(d.y, 0.0);
    let horizon = pow(1.0 - elev, 4.0);
    let zenith = vec3<f32>(0.14, 0.34, 0.85) * (1.0 / (0.6 + 0.15 * turbidity));
    let haze = vec3<f32>(0.65, 0.72, 0.82) * (0.22 * turbidity);
    let rayleigh = zenith * (1.0 - horizon) + haze * horizon;
    let cos_sun = clamp(dot(d, s), -1.0, 1.0);
    let g = 0.76;
    let mie = ((1.0 - g * g) / max(pow(1.0 + g * g - 2.0 * g * cos_sun, 1.5), 1e-4)) * 0.08;
    let sun_glow = vec3<f32>(1.0, 0.9, 0.75) * mie;
    var sun_disk = vec3<f32>(0.0);
    if cos_sun > 0.9994 {
        sun_disk = vec3<f32>(14.0, 12.5, 9.5);
    }
    if d.y < 0.0 {
        if params.ground_fade > 1e-4 {
            let k = clamp(-d.y * 8.0, 0.0, 1.0);
            let deep = vec3<f32>(0.14, 0.15, 0.17);
            return haze * 0.85 * (1.0 - k) + deep * k;
        }
        return vec3<f32>(0.08, 0.075, 0.07) * max(1.0 + d.y * 0.5, 0.2);
    }
    return max(rayleigh + sun_glow + sun_disk, vec3<f32>(0.0));
}

fn env_radiance(dir: vec3<f32>) -> vec3<f32> {
    if params.env_sky != 0u {
        return eval_physical_sky(dir, params.sun_dir, params.turbidity) * params.env_color * params.env_strength;
    }
    if params.hdri_tex_id >= 0 {
        let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;
        let v = asin(clamp(dir.y, -1.0, 1.0)) / PI + 0.5;
        let c = sample_tex(params.hdri_tex_id, vec2<f32>(u, v)).xyz;
        return c * params.env_color * params.env_strength;
    }
    return params.env_color * params.env_strength;
}

// Procedural material-node noise matching umbra_scene::material_nodes.
fn hash3(x: i32, y: i32, z: i32) -> f32 {
    var h = (u32(x) * 374761393u) ^ (u32(y) * 668265263u) ^ (u32(z) * 2147483647u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return f32((h ^ (h >> 16u)) & 0x00ffffffu) / 16777215.0;
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let f = floor(p);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let iz = i32(f.z);
    let t = clamp(p - f, vec3<f32>(0.0), vec3<f32>(1.0));
    let s = t * t * (vec3<f32>(3.0) - 2.0 * t);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = mix(c000, c100, s.x);
    let x10 = mix(c010, c110, s.x);
    let x01 = mix(c001, c101, s.x);
    let x11 = mix(c011, c111, s.x);
    return mix(mix(x00, x10, s.y), mix(x01, x11, s.y), s.z);
}

fn fbm_3d(p_in: vec3<f32>, octaves_in: u32) -> f32 {
    let oct = clamp(octaves_in, 1u, 8u);
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0u; i < oct; i += 1u) {
        sum += amp * value_noise_3d(p);
        norm += amp;
        p = p * 2.03 + vec3<f32>(13.7, 7.1, 19.3);
        amp *= 0.5;
    }
    if norm > 0.0 {
        return clamp(sum / norm, 0.0, 1.0);
    }
    return 0.0;
}

fn voronoi_3d(p: vec3<f32>) -> f32 {
    let ix = i32(floor(p.x));
    let iy = i32(floor(p.y));
    let iz = i32(floor(p.z));
    var min_d2 = 9.0;
    for (var dz = -1; dz <= 1; dz += 1) {
        for (var dy = -1; dy <= 1; dy += 1) {
            for (var dx = -1; dx <= 1; dx += 1) {
                let cx = ix + dx;
                let cy = iy + dy;
                let cz = iz + dz;
                let jx = hash3(cx, cy, cz);
                let jy = hash3(cx + 17, cy + 31, cz + 7);
                let jz = hash3(cx + 43, cy + 11, cz + 59);
                let diff = vec3<f32>(f32(cx) + jx, f32(cy) + jy, f32(cz) + jz) - p;
                min_d2 = min(min_d2, dot(diff, diff));
            }
        }
    }
    return clamp(sqrt(min_d2), 0.0, 1.0);
}

fn eval_pattern_scalar(kind: u32, p: vec3<f32>, scale: f32, octaves: u32, distortion: f32) -> f32 {
    let q = p * max(scale, 1e-4);
    if kind == 0u {
        let s = i32(floor(q.x + 1e-4)) + i32(floor(q.y + 1e-4)) + i32(floor(q.z + 1e-4));
        return select(1.0, 0.0, (s & 1) == 0);
    }
    if kind == 1u {
        return fbm_3d(q, octaves);
    }
    if kind == 2u {
        let phase = q.x + distortion * (fbm_3d(q, octaves) * 2.0 - 1.0);
        return 0.5 + 0.5 * sin(phase * PI);
    }
    return voronoi_3d(q);
}

struct SurfProps {
    base: vec3<f32>,
    rough: f32,
    metal: f32,
    emission: vec3<f32>,
    normal: vec3<f32>,
};

fn eval_mat_graph(mat: Material, p: vec3<f32>, wo: vec3<f32>, props_in: SurfProps) -> SurfProps {
    var s = props_in;
    let count = u32(mat.graph_meta.y + 0.5);
    if count == 0u {
        return s;
    }
    var cursor = params.mat_node_offset + u32(mat.graph_meta.x + 0.5);
    for (var ni = 0u; ni < count; ni += 1u) {
        let h = scene_data[cursor];
        let op = u32(h.x + 0.5);
        let slot = u32(h.y + 0.5);
        if op == 0u {
            let v1 = scene_data[cursor + 1u];
            let v2 = scene_data[cursor + 2u];
            let kind = u32(h.z + 0.5);
            let t = eval_pattern_scalar(kind, p, h.w, u32(v1.x + 0.5), v1.y);
            let ca = vec3<f32>(v1.z, v1.w, v2.x);
            let cb = vec3<f32>(v2.y, v2.z, v2.w);
            let col = mix(ca, cb, t);
            if slot == 0u { s.base = col; }
            else if slot == 3u { s.emission = col; }
            else if slot == 1u { s.rough = clamp((col.x + col.y + col.z) / 3.0, 0.04, 1.0); }
            else if slot == 2u { s.metal = clamp((col.x + col.y + col.z) / 3.0, 0.0, 1.0); }
            cursor += 3u;
        } else if op == 1u {
            let sc = scene_data[cursor + 1u];
            let n_stops = u32(sc.x + 0.5);
            if n_stops > 0u {
                let t = fbm_3d(p * max(h.w, 1e-4), u32(h.z + 0.5));
                let first = scene_data[cursor + 2u];
                let last = scene_data[cursor + 1u + n_stops];
                var col = first.yzw;
                if t >= last.x {
                    col = last.yzw;
                } else if n_stops > 1u && t > first.x {
                    for (var k = 0u; k + 1u < n_stops; k += 1u) {
                        let st0 = scene_data[cursor + 2u + k];
                        let st1 = scene_data[cursor + 3u + k];
                        if t >= st0.x && t <= st1.x {
                            let f = clamp((t - st0.x) / max(st1.x - st0.x, 1e-6), 0.0, 1.0);
                            col = mix(st0.yzw, st1.yzw, f);
                            break;
                        }
                    }
                }
                if slot == 0u { s.base = col; }
                else if slot == 3u { s.emission = col; }
            }
            cursor += 2u + n_stops;
        } else if op == 2u {
            let v1 = scene_data[cursor + 1u];
            let v2 = scene_data[cursor + 2u];
            let f0_val = pow((1.0 - h.z) / (1.0 + h.z), 2.0);
            let cos_t = clamp(dot(props_in.normal, wo), 0.0, 1.0);
            let f = clamp(f0_val + (1.0 - f0_val) * pow(1.0 - cos_t, 5.0), 0.0, 1.0);
            let ca = vec3<f32>(v1.z, v1.w, v2.x);
            let cb = vec3<f32>(v2.y, v2.z, v2.w);
            let col = mix(ca, cb, f);
            if slot == 0u { s.base = col; }
            else if slot == 3u { s.emission = col; }
            cursor += 3u;
        } else if op == 3u {
            let v1 = scene_data[cursor + 1u];
            let kind = u32(h.z + 0.5);
            let t = eval_pattern_scalar(kind, p, h.w, u32(v1.x + 0.5), 2.0);
            let val = mix(v1.y, v1.z, t);
            if slot == 1u { s.rough = clamp(val, 0.04, 1.0); }
            else if slot == 2u { s.metal = clamp(val, 0.0, 1.0); }
            else if slot == 0u { s.base = vec3<f32>(max(val, 0.0)); }
            else if slot == 3u { s.emission = vec3<f32>(max(val, 0.0)); }
            cursor += 2u;
        } else {
            let v1 = scene_data[cursor + 1u];
            let kind = u32(h.z + 0.5);
            let oct = u32(v1.x + 0.5);
            let eps = 0.002;
            let hx = eval_pattern_scalar(kind, p + vec3<f32>(eps, 0.0, 0.0), h.w, oct, 2.0)
                   - eval_pattern_scalar(kind, p - vec3<f32>(eps, 0.0, 0.0), h.w, oct, 2.0);
            let hy = eval_pattern_scalar(kind, p + vec3<f32>(0.0, eps, 0.0), h.w, oct, 2.0)
                   - eval_pattern_scalar(kind, p - vec3<f32>(0.0, eps, 0.0), h.w, oct, 2.0);
            let hz = eval_pattern_scalar(kind, p + vec3<f32>(0.0, 0.0, eps), h.w, oct, 2.0)
                   - eval_pattern_scalar(kind, p - vec3<f32>(0.0, 0.0, eps), h.w, oct, 2.0);
            let grad = vec3<f32>(hx, hy, hz) * (v1.y / (2.0 * eps));
            let tang = grad - props_in.normal * dot(props_in.normal, grad);
            let pert = safe_norm(props_in.normal - tang, s.normal);
            if dot(pert, wo) > 0.05 {
                s.normal = pert;
            }
            cursor += 2u;
        }
    }
    return s;
}

fn aabb_hit(bmin: vec3<f32>, bmax: vec3<f32>, orig: vec3<f32>, inv_dir: vec3<f32>, t_max: f32) -> bool {
    let t0 = (bmin - orig) * inv_dir;
    let t1 = (bmax - orig) * inv_dir;
    let t_smaller = min(t0, t1);
    let t_bigger = max(t0, t1);
    let tmin = max(0.0, max(t_smaller.x, max(t_smaller.y, t_smaller.z)));
    let tmax = min(t_max, min(t_bigger.x, min(t_bigger.y, t_bigger.z)));
    return tmin <= tmax;
}

struct Hit {
    t: f32,
    u: f32,
    v: f32,
    tri_id: u32,
    inst_id: i32,
};

fn mul_mat4_point(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let p4 = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(r0, p4), dot(r1, p4), dot(r2, p4));
}

fn mul_mat4_vec(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v));
}

fn fetch_hit_tri(h: Hit) -> WorldTri {
    let local = tris[h.tri_id];
    if h.inst_id < 0 {
        return WorldTri(
            local.v0,
            local.e1,
            local.e2,
            local.n0,
            local.n1,
            local.n2,
            local.uv0,
            local.uv1,
            local.uv2,
            local.mat_id,
            local.area,
            local.light_id,
        );
    }
    let ib = params.tlas_inst_offset + u32(h.inst_id) * 10u;
    let m0 = scene_data[ib + 3u];
    let m1 = scene_data[ib + 4u];
    let m2 = scene_data[ib + 5u];
    let nm0 = scene_data[ib + 6u];
    let nm1 = scene_data[ib + 7u];
    let nm2 = scene_data[ib + 8u];
    let inst_meta = scene_data[ib + 9u];
    let v0 = mul_mat4_point(m0, m1, m2, local.v0);
    let e1 = mul_mat4_vec(m0, m1, m2, local.e1);
    let e2 = mul_mat4_vec(m0, m1, m2, local.e2);
    let n0 = safe_norm(mul_mat4_vec(nm0, nm1, nm2, local.n0), vec3<f32>(0.0, 1.0, 0.0));
    let n1 = safe_norm(mul_mat4_vec(nm0, nm1, nm2, local.n1), vec3<f32>(0.0, 1.0, 0.0));
    let n2 = safe_norm(mul_mat4_vec(nm0, nm1, nm2, local.n2), vec3<f32>(0.0, 1.0, 0.0));
    let mat_id = bitcast<u32>(inst_meta.z);
    let base_light = bitcast<i32>(inst_meta.w);
    let light_id = select(-1, base_light + i32(local.orig_tri_idx), base_light >= 0);
    let area = 0.5 * length(cross(e1, e2));
    return WorldTri(v0, e1, e2, n0, n1, n2, local.uv0, local.uv1, local.uv2, mat_id, area, light_id);
}

fn intersect_blas(
    root_node: u32,
    orig: vec3<f32>,
    dir: vec3<f32>,
    t_max_in: f32,
    inst_id: i32,
    hit: ptr<function, Hit>,
) -> bool {
    let inv_dir = vec3<f32>(
        select(1e12, 1.0 / dir.x, abs(dir.x) > 1e-12),
        select(1e12, 1.0 / dir.y, abs(dir.y) > 1e-12),
        select(1e12, 1.0 / dir.z, abs(dir.z) > 1e-12)
    );
    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = root_node;
    var limit = t_max_in;
    var found = false;

    loop {
        if sp == 0u {
            break;
        }
        sp -= 1u;
        let n = bvh_nodes[stack[sp]];
        if !aabb_hit(n.min_xyz, n.max_xyz, orig, inv_dir, limit) {
            continue;
        }
        if n.count > 0u {
            let start = n.left_first;
            let end = start + n.count;
            for (var tid = start; tid < end; tid += 1u) {
                let tri = tris[tid];
                let pvec = cross(dir, tri.e2);
                let det = dot(tri.e1, pvec);
                if abs(det) < 1e-10 {
                    continue;
                }
                let inv_det = 1.0 / det;
                let tvec = orig - tri.v0;
                let u = dot(tvec, pvec) * inv_det;
                if u < 0.0 || u > 1.0 {
                    continue;
                }
                let qvec = cross(tvec, tri.e1);
                let v = dot(dir, qvec) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = dot(tri.e2, qvec) * inv_det;
                if t > 1e-4 && t < limit {
                    limit = t;
                    (*hit).t = t;
                    (*hit).u = u;
                    (*hit).v = v;
                    (*hit).tri_id = tid;
                    (*hit).inst_id = inst_id;
                    found = true;
                }
            }
        } else if sp + 2u < 64u {
            stack[sp] = n.left_first;
            stack[sp + 1u] = n.left_first + 1u;
            sp += 2u;
        }
    }
    return found;
}

fn intersect_bvh(orig: vec3<f32>, dir: vec3<f32>, t_max: f32, hit: ptr<function, Hit>) -> bool {
    if params.tlas_node_count == 0u {
        if params.node_count == 0u {
            return false;
        }
        return intersect_blas(0u, orig, dir, t_max, -1, hit);
    }
    let inv_dir = vec3<f32>(
        select(1e12, 1.0 / dir.x, abs(dir.x) > 1e-12),
        select(1e12, 1.0 / dir.y, abs(dir.y) > 1e-12),
        select(1e12, 1.0 / dir.z, abs(dir.z) > 1e-12)
    );
    var tstack: array<u32, 64>;
    var tsp: u32 = 1u;
    tstack[0] = 0u;
    var limit = t_max;
    var found = false;

    loop {
        if tsp == 0u {
            break;
        }
        tsp -= 1u;
        let tn_off = params.tlas_node_offset + tstack[tsp] * 2u;
        let v0 = scene_data[tn_off];
        let v1 = scene_data[tn_off + 1u];
        if !aabb_hit(v0.xyz, v1.xyz, orig, inv_dir, limit) {
            continue;
        }
        let left_first = bitcast<u32>(v0.w);
        let count = bitcast<u32>(v1.w);
        if count > 0u {
            for (var k = 0u; k < count; k += 1u) {
                let inst_id = left_first + k;
                let ib = params.tlas_inst_offset + inst_id * 10u;
                let inv0 = scene_data[ib];
                let inv1 = scene_data[ib + 1u];
                let inv2 = scene_data[ib + 2u];
                let inst_meta = scene_data[ib + 9u];
                let blas_node_off = bitcast<u32>(inst_meta.x);
                let lorig = mul_mat4_point(inv0, inv1, inv2, orig);
                let ldir = mul_mat4_vec(inv0, inv1, inv2, dir);
                var cand: Hit;
                if intersect_blas(blas_node_off, lorig, ldir, limit, i32(inst_id), &cand) {
                    limit = cand.t;
                    *hit = cand;
                    found = true;
                }
            }
        } else if tsp + 2u < 64u {
            tstack[tsp] = left_first;
            tstack[tsp + 1u] = left_first + 1u;
            tsp += 2u;
        }
    }
    return found;
}

fn onb_to_world(n: vec3<f32>, local: vec3<f32>) -> vec3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return tangent * local.x + bitangent * local.y + n * local.z;
}

fn cosine_hemisphere(u1: f32, u2: f32, n: vec3<f32>) -> vec3<f32> {
    let r = sqrt(max(0.0, u1));
    let phi = 2.0 * PI * u2;
    let z = sqrt(max(0.0, 1.0 - u1));
    return onb_to_world(n, vec3<f32>(r * cos(phi), r * sin(phi), z));
}

fn sample_ggx(n: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let phi = 2.0 * PI * u1;
    let a2 = alpha * alpha;
    let cos_t = sqrt(max(0.0, (1.0 - u2) / (1.0 + (a2 - 1.0) * u2)));
    let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    return onb_to_world(n, vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t));
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let b2 = b * b;
    let d = a2 + b2;
    return select(0.0, a2 / d, d > 0.0);
}

fn d_ggx(cos_h: f32, a2: f32) -> f32 {
    let d = cos_h * cos_h * (a2 - 1.0) + 1.0;
    return a2 / max(1e-8, PI * d * d);
}

fn g_smith(cos_o: f32, cos_i: f32, alpha: f32) -> f32 {
    let k = ((alpha + 1.0) * (alpha + 1.0)) / 8.0;
    let go = cos_o / (cos_o * (1.0 - k) + k);
    let gi = cos_i / (cos_i * (1.0 - k) + k);
    return go * gi;
}

fn f_schlick(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * m;
}

struct Bsdf {
    alpha: f32,
    a2: f32,
    f0: vec3<f32>,
    kd: vec3<f32>,
    clearcoat: f32,
    alpha_cc: f32,
    a2_cc: f32,
    p_cc: f32,
    p_spec: f32,
};

fn eval_bsdf_rgb(wo: vec3<f32>, wi: vec3<f32>, n: vec3<f32>, bsdf: Bsdf) -> vec4<f32> {
    let cos_o = max(dot(n, wo), 1e-4);
    let cos_i = max(dot(n, wi), 1e-4);
    let h = safe_norm(wo + wi, n);
    let cos_h = max(dot(n, h), 1e-4);
    let vo_h = max(dot(wo, h), 0.0);

    let d = d_ggx(cos_h, bsdf.a2);
    let g = g_smith(cos_o, cos_i, bsdf.alpha);
    let f = f_schlick(vo_h, bsdf.f0);
    let spec = (d * g) / max(1e-6, 4.0 * cos_o * cos_i) * f;
    let diff = bsdf.kd * (vec3<f32>(1.0) - f) / PI;

    var val = spec + diff;
    var pdf_cc = 0.0;
    if bsdf.clearcoat > 0.0 {
        let d_c = d_ggx(cos_h, bsdf.a2_cc);
        let g_c = g_smith(cos_o, cos_i, bsdf.alpha_cc);
        let f_c = f_schlick(vo_h, vec3<f32>(0.04)).x;
        let cc_scale = bsdf.clearcoat * 0.25 * (d_c * g_c) / max(1e-6, 4.0 * cos_o * cos_i) * f_c;
        val = val * (1.0 - bsdf.clearcoat * f_c) + vec3<f32>(cc_scale);
        pdf_cc = d_c * cos_h / max(1e-6, 4.0 * vo_h);
    }

    let pdf_spec = d * cos_h / max(1e-6, 4.0 * vo_h);
    let pdf_diff = cos_i / PI;
    let p_diff = max(0.0, 1.0 - bsdf.p_cc - bsdf.p_spec);
    let pdf = max(1e-5, bsdf.p_cc * pdf_cc + bsdf.p_spec * pdf_spec + p_diff * pdf_diff);
    return vec4<f32>(val, pdf);
}

fn surface_opacity(m: Material, uv: vec2<f32>, p: vec3<f32>, gn_raw: vec3<f32>) -> f32 {
    var alpha = m.opacity;
    if m.trans_flags.y >= 0.0 {
        alpha *= sample_tex(i32(m.trans_flags.y), uv).w;
    }
    alpha = clamp(alpha, 0.0, 1.0);
    if params.ground_fade > 1e-4 && abs(p.y) < 0.05 && abs(gn_raw.y) > 0.92 {
        let fade_r = params.ground_fade;
        let r = length(vec2<f32>(p.x, p.z));
        let r0 = fade_r * 0.55;
        if r > r0 {
            let t = clamp((r - r0) / max(fade_r - r0, 1e-4), 0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            alpha *= 1.0 - s;
        }
    }
    return alpha;
}

fn shadow_transmittance(orig_in: vec3<f32>, wi: vec3<f32>, max_dist_in: f32) -> vec3<f32> {
    var orig = orig_in;
    var max_d = max_dist_in;
    var trans = vec3<f32>(1.0);
    for (var step_i = 0u; step_i < 8u; step_i += 1u) {
        var h: Hit;
        if !intersect_bvh(orig, wi, max_d, &h) {
            return trans;
        }
        let tri = fetch_hit_tri(h);
        let m = load_mat(tri.mat_id);
        let uv = tri.uv0 * (1.0 - h.u - h.v) + tri.uv1 * h.u + tri.uv2 * h.v;
        let hp = orig + wi * h.t;
        let h_gn = safe_norm(cross(tri.e1, tri.e2), vec3<f32>(0.0, 1.0, 0.0));
        let alpha = surface_opacity(m, uv, hp, h_gn);
        let is_glass = m.trans_flags.x > 0.5 && m.rough_metal_cc_ccr.y < 0.1;
        if alpha < 0.9999 || is_glass {
            var step_t = vec3<f32>(max(0.0, 1.0 - alpha));
            if is_glass {
                step_t += m.base * (m.trans_flags.x * alpha);
            }
            trans *= step_t;
            if max(trans.x, max(trans.y, trans.z)) < 1e-4 {
                return vec3<f32>(0.0);
            }
            let adv = h.t + 2e-4;
            max_d -= adv;
            if max_d <= 0.0 {
                return trans;
            }
            orig += wi * adv;
        } else {
            return vec3<f32>(0.0);
        }
    }
    return vec3<f32>(0.0);
}

fn eval_nee_light(
    l_idx: u32,
    origin_off: vec3<f32>,
    sn: vec3<f32>,
    wo: vec3<f32>,
    bsdf: Bsdf,
    rng: ptr<function, u32>,
) -> vec3<f32> {
    let lt = load_light(l_idx);
    let kind = u32(lt.kind_pos.x + 0.5);
    var wi = vec3<f32>(0.0, 1.0, 0.0);
    var geom = 1.0;
    var pdf_l = 0.0;
    var sh_max = 1e30;
    var use_mis = false;

    if kind == 4u {
        wi = safe_norm(-lt.dir_power.xyz, vec3<f32>(0.0, 1.0, 0.0));
    } else if kind == 3u {
        let to_l = lt.kind_pos.yzw - origin_off;
        let d2 = max(dot(to_l, to_l), 1e-6);
        let dist = sqrt(d2);
        wi = to_l / dist;
        geom = 1.0 / d2;
        sh_max = dist - 2e-4;
    } else {
        let u1 = pcg_next(rng);
        let u2 = pcg_next(rng);
        var sp = lt.kind_pos.yzw;
        if kind == 0u {
            sp = lt.kind_pos.yzw + lt.u_pad.xyz * (u1 - 0.5) + lt.v_pad.xyz * (u2 - 0.5);
        } else if kind == 1u {
            let rr = sqrt(u1);
            let ph = 2.0 * PI * u2;
            sp = lt.kind_pos.yzw + lt.u_pad.xyz * (rr * cos(ph)) + lt.v_pad.xyz * (rr * sin(ph));
        } else {
            let su = sqrt(u1);
            let b1 = 1.0 - su;
            let b2 = u2 * su;
            sp = lt.kind_pos.yzw + lt.u_pad.xyz * b1 + lt.v_pad.xyz * b2;
        }
        let to_l = sp - origin_off;
        let d2 = max(dot(to_l, to_l), 1e-8);
        let dist = sqrt(d2);
        wi = to_l / dist;
        let ln = lt.dir_power.xyz;
        var cos_l = dot(ln, -wi);
        if kind == 2u {
            cos_l = abs(cos_l);
        } else {
            cos_l = max(cos_l, 0.0);
        }
        let area = max(lt.dir_power.w, 1e-8);
        if cos_l > 1e-5 && dist > 2e-4 {
            pdf_l = d2 / (f32(params.light_count) * area * cos_l);
            geom = area * cos_l / d2;
            sh_max = dist - 2e-4;
            use_mis = true;
        } else {
            sh_max = -1.0;
        }
    }

    let cos_i = dot(sn, wi);
    if cos_i <= 1e-4 || sh_max <= 0.0 {
        return vec3<f32>(0.0);
    }
    let vis = shadow_transmittance(origin_off, wi, sh_max);
    if max(vis.x, max(vis.y, vis.z)) <= 1e-5 {
        return vec3<f32>(0.0);
    }
    let fp = eval_bsdf_rgb(wo, wi, sn, bsdf);
    var w_mis = 1.0;
    if use_mis {
        w_mis = power_heuristic(pdf_l, fp.w);
    }
    return fp.xyz * lt.color_area.xyz * vis * (cos_i * geom * w_mis);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let aspect = f32(params.width) / f32(params.height);
    let spp_chunk = max(params.chunk_samples, 1u);
    var acc = vec3<f32>(0.0);
    var acc_a = vec3<f32>(0.0);
    var acc_n = vec3<f32>(0.0);
    var acc_r = 0.0;
    var acc_m = 0.0;
    var acc_p = vec3<f32>(0.0);
    var acc_hit = 0.0;

    for (var local_s = 0u; local_s < spp_chunk; local_s += 1u) {
        let s = params.sample_start + local_s;
        var rng = hash_seed(params.seed, gid.x, gid.y, s);
        let px = f32(gid.x) + pcg_next(&rng);
        let py = f32(gid.y) + pcg_next(&rng);
        let ndc_x = (px / f32(params.width)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / f32(params.height)) * 2.0;

        var orig: vec3<f32>;
        var dir: vec3<f32>;
        if params.has_ortho != 0u {
            let hh = params.ortho_size * 0.5;
            let hw = hh * aspect;
            orig = params.cam_pos + params.cam_right * (ndc_x * hw) + params.cam_up * (ndc_y * hh);
            dir = params.cam_forward;
        } else {
            dir = normalize(params.cam_forward + params.cam_right * (ndc_x * params.fov_tan * aspect) + params.cam_up * (ndc_y * params.fov_tan));
            orig = params.cam_pos;
            if params.aperture > 1e-6 {
                let r = sqrt(pcg_next(&rng)) * params.aperture;
                let phi = 2.0 * PI * pcg_next(&rng);
                let off = params.cam_right * (r * cos(phi)) + params.cam_up * (r * sin(phi));
                let cos_p = max(dot(dir, params.cam_forward), 1e-4);
                let fp = orig + dir * (params.focus_distance / cos_p);
                orig = orig + off;
                dir = normalize(fp - orig);
            }
        }

        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);
        var prev_pdf = 0.0;
        var prev_delta = false;
        var first_a = vec3<f32>(0.0);
        var first_n = vec3<f32>(0.0, 1.0, 0.0);
        var first_r = 1.0;
        var first_m = 0.0;
        var first_p = vec3<f32>(0.0);
        var first_hit = 0.0;

        for (var bounce = 0u; bounce <= params.max_bounces; bounce += 1u) {
            var hit: Hit;
            var has_hit = false;
            for (var alpha_skip = 0u; alpha_skip < 8u; alpha_skip += 1u) {
                if !intersect_bvh(orig, dir, 1e30, &hit) {
                    has_hit = false;
                    break;
                }
                let tri_h = fetch_hit_tri(hit);
                let mat_h = load_mat(tri_h.mat_id);
                if mat_h.opacity < 0.9999 || mat_h.trans_flags.y >= 0.0 || params.ground_fade > 1e-4 {
                    let hp = orig + dir * hit.t;
                    let h_gn = safe_norm(cross(tri_h.e1, tri_h.e2), vec3<f32>(0.0, 1.0, 0.0));
                    let h_uv = tri_h.uv0 * (1.0 - hit.u - hit.v) + tri_h.uv1 * hit.u + tri_h.uv2 * hit.v;
                    let alpha = surface_opacity(mat_h, h_uv, hp, h_gn);
                    if alpha < 0.9999 && pcg_next(&rng) > alpha {
                        orig = hp + dir * 2e-4;
                        continue;
                    }
                }
                has_hit = true;
                break;
            }
            if params.fog_density > 1e-6 {
                let sig = params.fog_density;
                let hit_dist = select(50.0, hit.t, has_hit);
                let t_free = -log(max(pcg_next(&rng), 1e-6)) / sig;
                if t_free < hit_dist {
                    let scatter_p = orig + dir * t_free;
                    let phase = 1.0 / (4.0 * PI);
                    if bounce == 0u {
                        first_a = vec3<f32>(0.5);
                        first_n = -dir;
                        first_r = 1.0;
                        first_m = 0.0;
                        first_p = scatter_p;
                        first_hit = 0.0;
                    }
                    throughput *= vec3<f32>(0.85);
                    if params.light_count > 0u {
                        var li = 0u;
                        var inv_prob = f32(params.light_count);
                        let exp_n = params.explicit_light_count;
                        if exp_n > 0u && exp_n < params.light_count {
                            if pcg_next(&rng) < 0.5 {
                                li = u32(pcg_next(&rng) * f32(exp_n)) % exp_n;
                                inv_prob = 2.0 * f32(exp_n);
                            } else {
                                let tri_n = params.light_count - exp_n;
                                li = exp_n + (u32(pcg_next(&rng) * f32(tri_n)) % tri_n);
                                inv_prob = 2.0 * f32(tri_n);
                            }
                        } else {
                            li = u32(pcg_next(&rng) * f32(params.light_count)) % params.light_count;
                        }
                        let lt = load_light(li);
                        let kind = u32(lt.kind_pos.x + 0.5);
                        var to_l = vec3<f32>(0.0, 1.0, 0.0);
                        var sh_max = 40.0;
                        var atten_rad = vec3<f32>(0.0);
                        var trans = exp(-sig * 2.0);
                        if kind == 4u {
                            to_l = safe_norm(-lt.dir_power.xyz, vec3<f32>(0.0, 1.0, 0.0));
                            atten_rad = lt.color_area.xyz;
                        } else if kind == 3u {
                            let diff = lt.kind_pos.yzw - scatter_p;
                            let d2 = max(dot(diff, diff), 0.05);
                            let dist = sqrt(d2);
                            to_l = diff / dist;
                            sh_max = dist - 2e-4;
                            atten_rad = lt.color_area.xyz / d2;
                            trans = exp(-sig * dist);
                        } else {
                            let light_pos = select(
                                lt.kind_pos.yzw,
                                lt.kind_pos.yzw + (lt.u_pad.xyz + lt.v_pad.xyz) * 0.3333333,
                                kind == 2u,
                            );
                            let diff = light_pos - scatter_p;
                            let d2 = max(dot(diff, diff), 0.05);
                            let dist = sqrt(d2);
                            to_l = diff / dist;
                            sh_max = dist - 2e-4;
                            let cos_l = max(dot(lt.dir_power.xyz, -to_l), 0.0);
                            let area = max(lt.dir_power.w, 1e-6);
                            atten_rad = lt.color_area.xyz * (area * cos_l / d2);
                            trans = exp(-sig * dist);
                        }
                        if sh_max > 0.0 && max(atten_rad.x, max(atten_rad.y, atten_rad.z)) > 1e-6 {
                            let vis = shadow_transmittance(scatter_p, to_l, sh_max);
                            rad += throughput * atten_rad * vis * (phase * trans * inv_prob);
                        }
                    } else if params.env_sky != 0u {
                        rad += throughput * eval_physical_sky(vec3<f32>(0.0, 1.0, 0.0), params.sun_dir, params.turbidity) * (phase * params.env_strength);
                    }
                    let z_s = 1.0 - 2.0 * pcg_next(&rng);
                    let r_s = sqrt(max(0.0, 1.0 - z_s * z_s));
                    let ph_s = 2.0 * PI * pcg_next(&rng);
                    dir = vec3<f32>(r_s * cos(ph_s), z_s, r_s * sin(ph_s));
                    orig = scatter_p;
                    prev_delta = true;
                    continue;
                }
            }
            if !has_hit {
                let bg = env_radiance(dir);
                if bounce == 0u {
                    first_a = min(bg, vec3<f32>(1.0));
                    first_n = -dir;
                    first_r = 1.0;
                    first_m = 0.0;
                    first_p = orig + dir * 100.0;
                    first_hit = 0.0;
                }
                rad += throughput * bg;
                break;
            }
            let tri = fetch_hit_tri(hit);
            let mat = load_mat(tri.mat_id);
            let p = orig + dir * hit.t;
            let gn_raw = safe_norm(cross(tri.e1, tri.e2), vec3<f32>(0.0, 1.0, 0.0));
            let entering = dot(gn_raw, dir) < 0.0;
            var sn = safe_norm(tri.n0 * (1.0 - hit.u - hit.v) + tri.n1 * hit.u + tri.n2 * hit.v, gn_raw);
            if dot(sn, dir) > 0.0 {
                sn = -sn;
            }
            let uv = tri.uv0 * (1.0 - hit.u - hit.v) + tri.uv1 * hit.u + tri.uv2 * hit.v;
            let wo = -dir;

            var base = mat.base;
            if mat.trans_flags.y >= 0.0 {
                base *= sample_tex(i32(mat.trans_flags.y), uv).xyz;
            }
            var rough = mat.rough_metal_cc_ccr.x;
            if mat.trans_flags.z >= 0.0 {
                rough *= sample_tex(i32(mat.trans_flags.z), uv).y;
            }
            rough = clamp(rough, 0.04, 1.0);
            var metal = mat.rough_metal_cc_ccr.y;
            if mat.trans_flags.w >= 0.0 {
                metal *= sample_tex(i32(mat.trans_flags.w), uv).z;
            }
            metal = clamp(metal, 0.0, 1.0);

            var emission = mat.emission;
            if mat.tex_extra.y >= 0.0 {
                emission *= sample_tex(i32(mat.tex_extra.y), uv).xyz;
            }
            if mat.tex_extra.x >= 0.0 {
                let nc = sample_tex(i32(mat.tex_extra.x), uv).xyz * 2.0 - vec3<f32>(1.0);
                let ts = safe_norm(nc, vec3<f32>(0.0, 0.0, 1.0));
                let du1 = tri.uv1.x - tri.uv0.x;
                let dv1 = tri.uv1.y - tri.uv0.y;
                let du2 = tri.uv2.x - tri.uv0.x;
                let dv2 = tri.uv2.y - tri.uv0.y;
                let det = du1 * dv2 - du2 * dv1;
                if abs(det) > 1e-8 {
                    let inv = 1.0 / det;
                    let t_raw = (tri.e1 * dv2 - tri.e2 * dv1) * inv;
                    let b_raw = (tri.e2 * du1 - tri.e1 * du2) * inv;
                    let t_vec = safe_norm(t_raw - sn * dot(sn, t_raw), onb_to_world(sn, vec3<f32>(1.0, 0.0, 0.0)));
                    let b_vec = safe_norm(b_raw - sn * dot(b_raw, sn) - t_vec * dot(t_vec, b_raw), cross(sn, t_vec));
                    let mapped = safe_norm(t_vec * ts.x + b_vec * ts.y + sn * ts.z, sn);
                    if dot(mapped, wo) > 0.05 {
                        sn = mapped;
                    }
                }
            }
            if mat.graph_meta.y > 0.5 {
                let gs = eval_mat_graph(mat, p, wo, SurfProps(base, rough, metal, emission, sn));
                base = gs.base;
                rough = gs.rough;
                metal = gs.metal;
                emission = gs.emission;
                sn = gs.normal;
            }
            if bounce == 0u {
                first_a = base;
                first_n = sn;
                first_r = rough;
                first_m = metal;
                first_p = p;
                first_hit = 1.0;
            }

            if max(emission.x, max(emission.y, emission.z)) > 1e-4 && entering {
                var w_em = 1.0;
                if bounce > 0u && !prev_delta && tri.light_id >= 0 && params.light_count > 0u {
                    let cos_l = max(dot(-dir, gn_raw), 1e-6);
                    let pdf_l = (hit.t * hit.t) / (f32(params.light_count) * max(tri.area, 1e-8) * cos_l);
                    w_em = power_heuristic(prev_pdf, pdf_l);
                }
                rad += throughput * emission * w_em;
            }

            if mat.trans_flags.x > 0.0 && pcg_next(&rng) < mat.trans_flags.x {
                var base_ior = mat.ior;
                if mat.tex_extra.w > 1e-4 {
                    let ch = u32(pcg_next(&rng) * 3.0) % 3u;
                    var shift = 0.0;
                    if ch == 0u { shift = -0.03 * mat.tex_extra.w; throughput *= vec3<f32>(3.0, 0.0, 0.0); }
                    else if ch == 1u { throughput *= vec3<f32>(0.0, 3.0, 0.0); }
                    else { shift = 0.04 * mat.tex_extra.w; throughput *= vec3<f32>(0.0, 0.0, 3.0); }
                    base_ior = max(1.01, base_ior + shift);
                }
                let eta = select(base_ior, 1.0 / base_ior, entering);
                var h_vec = sn;
                if rough > 0.06 {
                    let mh = sample_ggx(sn, rough * rough, pcg_next(&rng), pcg_next(&rng));
                    if dot(mh, wo) > 0.0 {
                        h_vec = mh;
                    }
                }
                let cos_i = clamp(dot(wo, h_vec), 0.0, 1.0);
                let sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
                var refl = 1.0;
                if sin2_t < 1.0 {
                    let cos_t = sqrt(1.0 - sin2_t);
                    let rs = (eta * cos_i - cos_t) / max(1e-6, eta * cos_i + cos_t);
                    let rp = (cos_i - eta * cos_t) / max(1e-6, cos_i + eta * cos_t);
                    refl = clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
                }
                if pcg_next(&rng) < refl {
                    dir = normalize(reflect(dir, h_vec));
                    orig = p + sn * 2e-4;
                } else {
                    let cos_t = sqrt(1.0 - sin2_t);
                    dir = normalize(dir * eta + h_vec * (eta * cos_i - cos_t));
                    orig = p - sn * 2e-4;
                    throughput *= base;
                }
                prev_delta = true;
                continue;
            }

            let f0_d = pow((1.0 - mat.ior) / (1.0 + mat.ior), 2.0);
            let f0 = mix(vec3<f32>(f0_d), base, metal);
            let kd = base * (1.0 - metal);
            let alpha = rough * rough;
            let cc = clamp(mat.rough_metal_cc_ccr.z, 0.0, 1.0);
            let ccr = clamp(mat.rough_metal_cc_ccr.w, 0.04, 1.0);
            let p_cc = cc * 0.25;
            let spec_w = max(f0.x, max(f0.y, f0.z));
            let diff_w = max(kd.x, max(kd.y, kd.z));
            let p_spec = clamp(spec_w / max(spec_w + diff_w, 1e-4), 0.1, 0.95) * (1.0 - p_cc);
            let bsdf = Bsdf(alpha, alpha * alpha, f0, kd, cc, ccr * ccr, ccr * ccr * ccr * ccr, p_cc, p_spec);

            let origin_off = p + sn * 1e-4;
            if params.light_count > 0u {
                if params.restir_mode != 0u && params.light_count > 1u {
                    let m = min(params.light_count, 8u);
                    let exp_n = params.explicit_light_count;
                    let has_split = exp_n > 0u && exp_n < params.light_count;
                    var w_sum = 0.0;
                    var sel_idx = 0u;
                    var sel_target = 0.0;
                    for (var k = 0u; k < m; k += 1u) {
                        var ci = 0u;
                        var inv_q = f32(params.light_count);
                        if has_split {
                            if pcg_next(&rng) < 0.5 {
                                ci = u32(pcg_next(&rng) * f32(exp_n)) % exp_n;
                                inv_q = 2.0 * f32(exp_n);
                            } else {
                                let tri_n = params.light_count - exp_n;
                                ci = exp_n + (u32(pcg_next(&rng) * f32(tri_n)) % tri_n);
                                inv_q = 2.0 * f32(tri_n);
                            }
                        } else {
                            ci = u32(pcg_next(&rng) * f32(params.light_count)) % params.light_count;
                        }
                        let lt = load_light(ci);
                        let kind = u32(lt.kind_pos.x + 0.5);
                        var to_l = safe_norm(lt.kind_pos.yzw - origin_off, vec3<f32>(0.0, 1.0, 0.0));
                        let diff_v = lt.kind_pos.yzw - origin_off;
                        var dist2 = max(dot(diff_v, diff_v), 0.05);
                        if kind == 4u {
                            to_l = safe_norm(-lt.dir_power.xyz, vec3<f32>(0.0, 1.0, 0.0));
                            dist2 = 1.0;
                        }
                        let cos_ci = max(dot(sn, to_l), 0.0);
                        let area_scale = select(max(lt.dir_power.w, 1e-6), 1.0, kind >= 3u);
                        let rad_c = lt.color_area.xyz * area_scale;
                        let p_hat = max((rad_c.x + rad_c.y + rad_c.z) * cos_ci / dist2, 1e-6);
                        let w_cand = p_hat * inv_q;
                        w_sum += w_cand;
                        if pcg_next(&rng) * w_sum < w_cand {
                            sel_idx = ci;
                            sel_target = p_hat;
                        }
                    }
                    if sel_target > 1e-8 && w_sum > 0.0 {
                        let ris_weight = w_sum / (f32(m) * sel_target);
                        rad += throughput * eval_nee_light(sel_idx, origin_off, sn, wo, bsdf, &rng) * ris_weight;
                    }
                } else {
                    let l_idx = u32(pcg_next(&rng) * f32(params.light_count)) % params.light_count;
                    rad += throughput * eval_nee_light(l_idx, origin_off, sn, wo, bsdf, &rng) * f32(params.light_count);
                }
            }

            if bounce >= 3u {
                let surv = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
                if pcg_next(&rng) > surv {
                    break;
                }
                throughput /= surv;
            }

            let u_lobe = pcg_next(&rng);
            var wi_next: vec3<f32>;
            if u_lobe < p_cc {
                let h_c = sample_ggx(sn, bsdf.alpha_cc, pcg_next(&rng), pcg_next(&rng));
                wi_next = reflect(-wo, h_c);
            } else if u_lobe < p_cc + p_spec {
                let h_s = sample_ggx(sn, bsdf.alpha, pcg_next(&rng), pcg_next(&rng));
                wi_next = reflect(-wo, h_s);
            } else {
                wi_next = cosine_hemisphere(pcg_next(&rng), pcg_next(&rng), sn);
            }
            let cos_n = dot(wi_next, sn);
            if cos_n <= 1e-4 {
                break;
            }
            let fp_next = eval_bsdf_rgb(wo, wi_next, sn, bsdf);
            throughput *= fp_next.xyz * min(12.0, cos_n / fp_next.w);
            if max(throughput.x, max(throughput.y, throughput.z)) < 1e-5 {
                break;
            }
            prev_pdf = fp_next.w;
            prev_delta = false;
            orig = origin_off;
            dir = wi_next;
        }

        acc += min(rad, vec3<f32>(16.0));
        acc_a += first_a;
        acc_n += first_n;
        acc_r += first_r;
        acc_m += first_m;
        acc_p += first_p;
        acc_hit += first_hit;
    }

    let idx = gid.y * params.width + gid.x;
    let additive = params.sample_start != 0u || params.accum_mode != 0u;
    if params.denoise_mode != 0u {
        let base = idx * 4u;
        if !additive {
            accum_pixels[base] = vec4<f32>(acc, 1.0);
            accum_pixels[base + 1u] = vec4<f32>(acc_a, acc_r);
            accum_pixels[base + 2u] = vec4<f32>(acc_n, acc_m);
            accum_pixels[base + 3u] = vec4<f32>(acc_p, acc_hit);
        } else {
            accum_pixels[base] = vec4<f32>(accum_pixels[base].xyz + acc, 1.0);
            accum_pixels[base + 1u] = accum_pixels[base + 1u] + vec4<f32>(acc_a, acc_r);
            accum_pixels[base + 2u] = accum_pixels[base + 2u] + vec4<f32>(acc_n, acc_m);
            accum_pixels[base + 3u] = accum_pixels[base + 3u] + vec4<f32>(acc_p, acc_hit);
        }
    } else if !additive {
        accum_pixels[idx] = vec4<f32>(acc, 1.0);
    } else {
        let prev = accum_pixels[idx];
        accum_pixels[idx] = vec4<f32>(prev.xyz + acc, 1.0);
    }
}
