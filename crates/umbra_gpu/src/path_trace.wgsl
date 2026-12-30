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
    mat_offset: u32,
    light_offset: u32,
    tex_meta_offset: u32,
    tex_pix_offset: u32,
    sample_start: u32,
    chunk_samples: u32,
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
    pad1: u32,
    n2: vec3<f32>,
    pad2: u32,
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    pad3: vec2<f32>,
};

struct Material {
    base: vec3<f32>,
    opacity: f32,
    emission: vec3<f32>,
    ior: f32,
    rough_metal_cc_ccr: vec4<f32>, // x: roughness, y: metallic, z: clearcoat, w: clearcoat_roughness
    trans_flags: vec4<f32>,        // x: transmission, y: base_tex, z: rough_tex, w: metal_tex
    tex_extra: vec4<f32>,          // x: normal_tex, y: emission_tex, z: emission_strength, w: 0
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
    let b = params.mat_offset + id * 5u;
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
    let u = fract(uv.x);
    let v = fract(1.0 - uv.y);
    let x = min(u32(u * f32(width)), width - 1u);
    let y = min(u32(v * f32(height)), height - 1u);
    return scene_data[params.tex_pix_offset + offset + y * width + x];
}

fn env_radiance(dir: vec3<f32>) -> vec3<f32> {
    if params.hdri_tex_id >= 0 {
        let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;
        let v = 1.0 - acos(clamp(dir.y, -1.0, 1.0)) / PI;
        let c = sample_tex(params.hdri_tex_id, vec2<f32>(u, v)).xyz;
        return c * params.env_color * params.env_strength;
    }
    return params.env_color * params.env_strength;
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
};

fn intersect_bvh(orig: vec3<f32>, dir: vec3<f32>, t_max: f32, hit: ptr<function, Hit>) -> bool {
    if params.node_count == 0u {
        return false;
    }
    let inv_dir = vec3<f32>(
        select(1e12, 1.0 / dir.x, abs(dir.x) > 1e-12),
        select(1e12, 1.0 / dir.y, abs(dir.y) > 1e-12),
        select(1e12, 1.0 / dir.z, abs(dir.z) > 1e-12)
    );
    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    var limit = t_max;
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

fn shadow_transmittance(orig_in: vec3<f32>, wi: vec3<f32>, max_dist_in: f32) -> vec3<f32> {
    var orig = orig_in;
    var max_d = max_dist_in;
    var trans = vec3<f32>(1.0);
    for (var step_i = 0u; step_i < 4u; step_i += 1u) {
        var h: Hit;
        if !intersect_bvh(orig, wi, max_d, &h) {
            return trans;
        }
        let m = load_mat(tris[h.tri_id].mat_id);
        if m.trans_flags.x > 0.5 && m.rough_metal_cc_ccr.y < 0.1 {
            trans *= m.base * m.trans_flags.x;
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

fn aces(x: f32) -> f32 {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

fn agx(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(x_in, vec3<f32>(0.0));
    var v = vec3<f32>(
        0.842479 * x.x + 0.078434 * x.y + 0.079224 * x.z,
        0.042328 * x.x + 0.878469 * x.y + 0.079166 * x.z,
        0.042376 * x.x + 0.078434 * x.y + 0.879143 * x.z
    );
    v = clamp((log2(v + vec3<f32>(1e-6)) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let v2 = v * v;
    let v3 = v2 * v;
    let v4 = v2 * v2;
    let v5 = v4 * v;
    let v6 = v3 * v3;
    let p = 15.5 * v6 - 40.14 * v5 + 31.96 * v4 - 6.868 * v3 + 0.4298 * v2 + 0.1191 * v - 0.00232;
    let out = vec3<f32>(
        1.196879 * p.x - 0.052897 * p.y - 0.052972 * p.z,
        -0.098021 * p.x + 1.151903 * p.y - 0.098043 * p.z,
        -0.099030 * p.x - 0.098961 * p.y + 1.151074 * p.z
    );
    return pow(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let aspect = f32(params.width) / f32(params.height);
    let spp_chunk = max(params.chunk_samples, 1u);
    var acc = vec3<f32>(0.0);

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

        for (var bounce = 0u; bounce <= params.max_bounces; bounce += 1u) {
            var hit: Hit;
            if !intersect_bvh(orig, dir, 1e30, &hit) {
                rad += throughput * env_radiance(dir);
                break;
            }
            let tri = tris[hit.tri_id];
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
                emission = sample_tex(i32(mat.tex_extra.y), uv).xyz * mat.tex_extra.z;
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
                let eta = select(mat.ior, 1.0 / mat.ior, entering);
                var h_vec = sn;
                if rough > 0.06 {
                    h_vec = sample_ggx(sn, rough * rough, pcg_next(&rng), pcg_next(&rng));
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
                let l_idx = rng % params.light_count;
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
                    let u1 = pcg_next(&rng);
                    let u2 = pcg_next(&rng);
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
                if cos_i > 1e-4 && sh_max > 0.0 {
                    let vis = shadow_transmittance(origin_off, wi, sh_max);
                    if max(vis.x, max(vis.y, vis.z)) > 1e-5 {
                        let fp = eval_bsdf_rgb(wo, wi, sn, bsdf);
                        var w_mis = 1.0;
                        if use_mis {
                            w_mis = power_heuristic(pdf_l, fp.w);
                        }
                        rad += throughput * fp.xyz * lt.color_area.xyz * vis * (cos_i * geom * w_mis) * f32(params.light_count);
                    }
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
    }

    let idx = gid.y * params.width + gid.x;
    if params.sample_start == 0u {
        accum_pixels[idx] = vec4<f32>(acc, 1.0);
    } else {
        let prev = accum_pixels[idx];
        accum_pixels[idx] = vec4<f32>(prev.xyz + acc, 1.0);
    }
}
