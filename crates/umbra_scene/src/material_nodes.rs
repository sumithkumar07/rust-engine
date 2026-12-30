use umbra_math::{Vec2, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeSlot {
    Base,
    Roughness,
    Metallic,
    Emission,
    Bump,
}

impl NodeSlot {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "base" => Some(Self::Base),
            "roughness" => Some(Self::Roughness),
            "metallic" => Some(Self::Metallic),
            "emission" => Some(Self::Emission),
            "bump" => Some(Self::Bump),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    Checker,
    ValueFbm,
    Marble,
    Voronoi,
}

impl NoiseKind {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "checker" => Some(Self::Checker),
            "noise" | "fbm" => Some(Self::ValueFbm),
            "marble" | "wave" => Some(Self::Marble),
            "voronoi" | "cell" => Some(Self::Voronoi),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColorStop {
    pub t: f32,
    pub color: Vec3,
}

#[derive(Clone, Debug)]
pub enum ShaderNodeOp {
    Pattern {
        kind: NoiseKind,
        scale: f32,
        octaves: u32,
        distortion: f32,
        color_a: Vec3,
        color_b: Vec3,
    },
    ColorRamp {
        scale: f32,
        octaves: u32,
        stops: Vec<ColorStop>,
    },
    FresnelMix {
        ior: f32,
        a: Vec3,
        b: Vec3,
    },
    ScalarPattern {
        kind: NoiseKind,
        scale: f32,
        octaves: u32,
        min_v: f32,
        max_v: f32,
    },
    BumpNoise {
        kind: NoiseKind,
        scale: f32,
        octaves: u32,
        strength: f32,
    },
}

#[derive(Clone, Debug, Default)]
pub struct MaterialGraph {
    pub nodes: Vec<(NodeSlot, ShaderNodeOp)>,
}

fn hash3(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374761393)
        ^ (y as u32).wrapping_mul(668265263)
        ^ (z as u32).wrapping_mul(2147483647);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0x00ff_ffff) as f32 / 16777215.0
}

fn smoothstep(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

pub fn value_noise_3d(p: Vec3) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = smoothstep(p.x - ix as f32);
    let fy = smoothstep(p.y - iy as f32);
    let fz = smoothstep(p.z - iz as f32);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = lerp(c000, c100, fx);
    let x10 = lerp(c010, c110, fx);
    let x01 = lerp(c001, c101, fx);
    let x11 = lerp(c011, c111, fx);
    let y0 = lerp(x00, x10, fy);
    let y1 = lerp(x01, x11, fy);
    lerp(y0, y1, fz)
}

pub fn fbm_3d(mut p: Vec3, octaves: u32) -> f32 {
    let oct = octaves.clamp(1, 8);
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    for _ in 0..oct {
        sum += amp * value_noise_3d(p);
        norm += amp;
        p = p * 2.03 + Vec3::new(13.7, 7.1, 19.3);
        amp *= 0.5;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn voronoi_3d(p: Vec3) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let mut min_d2 = 9.0f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cx = ix + dx;
                let cy = iy + dy;
                let cz = iz + dz;
                let jx = hash3(cx, cy, cz);
                let jy = hash3(cx + 17, cy + 31, cz + 7);
                let jz = hash3(cx + 43, cy + 11, cz + 59);
                let diff = Vec3::new(cx as f32 + jx, cy as f32 + jy, cz as f32 + jz) - p;
                min_d2 = min_d2.min(diff.length_squared());
            }
        }
    }
    min_d2.sqrt().clamp(0.0, 1.0)
}

pub fn eval_pattern_scalar(
    kind: NoiseKind,
    p: Vec3,
    _uv: Vec2,
    scale: f32,
    octaves: u32,
    distortion: f32,
) -> f32 {
    let q = p * scale.max(1e-4);
    match kind {
        NoiseKind::Checker => {
            let cx = (q.x + 1e-4).floor() as i32;
            let cy = (q.y + 1e-4).floor() as i32;
            let cz = (q.z + 1e-4).floor() as i32;
            if (cx + cy + cz).rem_euclid(2) == 0 {
                0.0
            } else {
                1.0
            }
        }
        NoiseKind::ValueFbm => fbm_3d(q, octaves),
        NoiseKind::Marble => {
            let phase = q.x + distortion * (fbm_3d(q, octaves) * 2.0 - 1.0);
            0.5 + 0.5 * (phase * std::f32::consts::PI).sin()
        }
        NoiseKind::Voronoi => voronoi_3d(q),
    }
}

impl MaterialGraph {
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        p: Vec3,
        sn: Vec3,
        wo: Vec3,
        uv: Vec2,
        mut base: Vec3,
        mut roughness: f32,
        mut metallic: f32,
        mut emission: Vec3,
    ) -> (Vec3, f32, f32, Vec3, Vec3) {
        let mut normal = sn;
        for (slot, op) in &self.nodes {
            match op {
                ShaderNodeOp::Pattern {
                    kind,
                    scale,
                    octaves,
                    distortion,
                    color_a,
                    color_b,
                } => {
                    let t = eval_pattern_scalar(*kind, p, uv, *scale, *octaves, *distortion);
                    let col = *color_a * (1.0 - t) + *color_b * t;
                    match slot {
                        NodeSlot::Base => base = col,
                        NodeSlot::Emission => emission = col,
                        NodeSlot::Roughness => roughness = (col.x + col.y + col.z) / 3.0,
                        NodeSlot::Metallic => metallic = (col.x + col.y + col.z) / 3.0,
                        NodeSlot::Bump => {}
                    }
                }
                ShaderNodeOp::ColorRamp {
                    scale,
                    octaves,
                    stops,
                } => {
                    if !stops.is_empty() {
                        let t = fbm_3d(p * scale.max(1e-4), *octaves);
                        let col = sample_ramp(stops, t);
                        match slot {
                            NodeSlot::Base => base = col,
                            NodeSlot::Emission => emission = col,
                            _ => {}
                        }
                    }
                }
                ShaderNodeOp::FresnelMix { ior, a, b } => {
                    let f0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
                    let cos_t = sn.dot(wo).clamp(0.0, 1.0);
                    let f = (f0 + (1.0 - f0) * (1.0 - cos_t).powi(5)).clamp(0.0, 1.0);
                    let col = *a * (1.0 - f) + *b * f;
                    match slot {
                        NodeSlot::Base => base = col,
                        NodeSlot::Emission => emission = col,
                        _ => {}
                    }
                }
                ShaderNodeOp::ScalarPattern {
                    kind,
                    scale,
                    octaves,
                    min_v,
                    max_v,
                } => {
                    let t = eval_pattern_scalar(*kind, p, uv, *scale, *octaves, 2.0);
                    let v = lerp(*min_v, *max_v, t);
                    match slot {
                        NodeSlot::Roughness => roughness = v.clamp(0.04, 1.0),
                        NodeSlot::Metallic => metallic = v.clamp(0.0, 1.0),
                        NodeSlot::Base => base = Vec3::splat(v.max(0.0)),
                        NodeSlot::Emission => emission = Vec3::splat(v.max(0.0)),
                        NodeSlot::Bump => {}
                    }
                }
                ShaderNodeOp::BumpNoise {
                    kind,
                    scale,
                    octaves,
                    strength,
                } => {
                    let eps = 0.002f32;
                    let hx = eval_pattern_scalar(
                        *kind,
                        p + Vec3::new(eps, 0.0, 0.0),
                        uv,
                        *scale,
                        *octaves,
                        2.0,
                    ) - eval_pattern_scalar(
                        *kind,
                        p - Vec3::new(eps, 0.0, 0.0),
                        uv,
                        *scale,
                        *octaves,
                        2.0,
                    );
                    let hy = eval_pattern_scalar(
                        *kind,
                        p + Vec3::new(0.0, eps, 0.0),
                        uv,
                        *scale,
                        *octaves,
                        2.0,
                    ) - eval_pattern_scalar(
                        *kind,
                        p - Vec3::new(0.0, eps, 0.0),
                        uv,
                        *scale,
                        *octaves,
                        2.0,
                    );
                    let hz = eval_pattern_scalar(
                        *kind,
                        p + Vec3::new(0.0, 0.0, eps),
                        uv,
                        *scale,
                        *octaves,
                        2.0,
                    ) - eval_pattern_scalar(
                        *kind,
                        p - Vec3::new(0.0, 0.0, eps),
                        uv,
                        *scale,
                        *octaves,
                        2.0,
                    );
                    let grad = Vec3::new(hx, hy, hz) * (*strength / (2.0 * eps));
                    let tang = grad - sn * sn.dot(grad);
                    let perturbed = (sn - tang).normalize_or(sn);
                    if perturbed.dot(wo) > 0.05 {
                        normal = perturbed;
                    }
                }
            }
        }
        (base, roughness, metallic, emission, normal)
    }
}

fn sample_ramp(stops: &[ColorStop], t: f32) -> Vec3 {
    if t <= stops[0].t || stops.len() == 1 {
        return stops[0].color;
    }
    let last = stops.len() - 1;
    if t >= stops[last].t {
        return stops[last].color;
    }
    for w in stops.windows(2) {
        if t >= w[0].t && t <= w[1].t {
            let dt = (w[1].t - w[0].t).max(1e-6);
            let f = ((t - w[0].t) / dt).clamp(0.0, 1.0);
            return w[0].color * (1.0 - f) + w[1].color * f;
        }
    }
    stops[last].color
}
