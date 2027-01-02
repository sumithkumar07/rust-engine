#![forbid(unsafe_code)]

pub mod neural_cpu;
pub mod raster;
pub use neural_cpu::run_neural_cpu;
pub use raster::SoftRasterBackend;

use std::fmt;

use rayon::prelude::*;
use umbra_math::{cosine_hemisphere, Onb, Ray, Rng, Vec2, Vec3};
use umbra_scene::{CompiledScene, LightKind, Material, RenderSettings, Texture, Tonemap};

#[derive(Debug)]
pub struct RenderError(pub String);

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for RenderError {}

#[derive(Clone, Debug)]
pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub rays: u64,
    pub non_finite_pixels: u64,
}

pub trait RenderBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn render(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError>;

    /// Renders raw scene-referred linear radiance + albedo/normal guides (before denoising/tonemapping).
    fn render_linear(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<(Vec<PixelAccum>, u64), RenderError> {
        let fb = self.render(scene, settings)?;
        let inv_exp = 2.0f32.powf(-settings.exposure.clamp(-20.0, 20.0));
        let mut accum = Vec::with_capacity((fb.width as usize) * (fb.height as usize));
        for px in fb.rgb.as_chunks::<3>().0 {
            let r = ((px[0] as f32 / 255.0).powf(2.2)) * inv_exp;
            let g = ((px[1] as f32 / 255.0).powf(2.2)) * inv_exp;
            let b = ((px[2] as f32 / 255.0).powf(2.2)) * inv_exp;
            accum.push(PixelAccum {
                color: Vec3::new(r, g, b),
                albedo: Vec3::new(r, g, b).min(Vec3::ONE),
                normal: Vec3::Y,
                ..Default::default()
            });
        }
        Ok((accum, fb.rays))
    }
}

/// Applies optional À-Trous denoising, exposure EV scaling, and tone mapping to linear `PixelAccum` data.
pub fn finalize_framebuffer(
    accum: &[PixelAccum],
    width: u32,
    height: u32,
    settings: &RenderSettings,
    rays: u64,
    extra_non_finite: u64,
) -> Framebuffer {
    let w = width as usize;
    let h = height as usize;
    // Neural is resolved before finalize on CPU/GPU path-tracer paths;
    // reaching finalize with `neural` set (e.g. raster backend, tiny
    // frames) falls back to the À-Trous denoiser.
    let final_colors: Vec<Vec3> = if (settings.denoise || settings.neural) && w >= 3 && h >= 3 {
        atrous_denoise(accum, w, h)
    } else {
        accum.iter().map(|p| p.color).collect()
    };
    let non_finite_pixels =
        extra_non_finite + final_colors.iter().filter(|c| !c.is_finite()).count() as u64;
    let exp_scale = 2.0f32.powf(settings.exposure.clamp(-20.0, 20.0));

    let mut rgb = vec![0u8; w * h * 3];
    rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        let src = &final_colors[y * w..(y + 1) * w];
        for (x, &color) in src.iter().enumerate() {
            let mapped = tonemap(color * exp_scale, settings.tonemap);
            let base = x * 3;
            row[base] = to_byte(mapped.x);
            row[base + 1] = to_byte(mapped.y);
            row[base + 2] = to_byte(mapped.z);
        }
    });

    Framebuffer {
        width,
        height,
        rgb,
        rays,
        non_finite_pixels,
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CpuPathTracer;

/// Per-pixel linear radiance plus first-hit G-buffer guides (averaged
/// over samples), mirroring the GPU path tracer's guide channels:
/// `roughness`/`metallic`/`world_pos`/`hit` feed the neural denoiser.
#[derive(Clone, Copy, Debug)]
pub struct PixelAccum {
    pub color: Vec3,
    pub albedo: Vec3,
    pub normal: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub world_pos: Vec3,
    pub hit: f32,
}

impl Default for PixelAccum {
    fn default() -> Self {
        Self {
            color: Vec3::ZERO,
            albedo: Vec3::ZERO,
            normal: Vec3::Y,
            roughness: 1.0,
            metallic: 0.0,
            world_pos: Vec3::ZERO,
            hit: 0.0,
        }
    }
}

struct TraceCtx<'a> {
    env_cdf: Option<&'a EnvCdf>,
    has_transmissive: bool,
    has_alpha: bool,
    explicit_count: usize,
}

struct TraceResult {
    radiance: Vec3,
    albedo: Vec3,
    normal: Vec3,
    roughness: f32,
    metallic: f32,
    world_pos: Vec3,
    hit: f32,
}

struct EnvCdf {
    width: usize,
    height: usize,
    marginal: Vec<f32>,
    conditional: Vec<f32>,
    total: f32,
}

impl EnvCdf {
    fn build(tex: &Texture) -> Option<Self> {
        let w = tex.width as usize;
        let h = tex.height as usize;
        if w == 0 || h == 0 || tex.pixels.len() != w * h {
            return None;
        }
        let mut marginal = Vec::with_capacity(h);
        let mut conditional = vec![0.0f32; w * h];
        let mut total = 0.0f32;
        for y in 0..h {
            let theta = std::f32::consts::PI * ((y as f32 + 0.5) / h as f32);
            let sin_t = theta.sin().max(1e-4);
            let mut row_sum = 0.0f32;
            for x in 0..w {
                let p = tex.pixels[y * w + x];
                let lum = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0) * sin_t;
                row_sum += lum;
                conditional[y * w + x] = row_sum;
            }
            if row_sum > 0.0 {
                for x in 0..w {
                    conditional[y * w + x] /= row_sum;
                }
            } else {
                for x in 0..w {
                    conditional[y * w + x] = (x + 1) as f32 / w as f32;
                }
            }
            total += row_sum;
            marginal.push(total);
        }
        if total <= 1e-8 {
            return None;
        }
        for m in &mut marginal {
            *m /= total;
        }
        Some(Self {
            width: w,
            height: h,
            marginal,
            conditional,
            total,
        })
    }

    fn sample(&self, tex: &Texture, u1: f32, u2: f32) -> (Vec3, Vec3, f32) {
        let y = binary_search_cdf(&self.marginal, u1).min(self.height - 1);
        let row = &self.conditional[y * self.width..(y + 1) * self.width];
        let x = binary_search_cdf(row, u2).min(self.width - 1);

        let u = (x as f32 + 0.5) / self.width as f32;
        let v_img = (y as f32 + 0.5) / self.height as f32;
        let theta = std::f32::consts::PI * v_img;
        let sin_t = theta.sin().max(1e-4);
        let phi = (u - 0.5) * 2.0 * std::f32::consts::PI;
        let dir = Vec3::new(sin_t * phi.cos(), theta.cos(), sin_t * phi.sin()).normalize();

        let p = tex.pixels[y * self.width + x];
        let lum = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0) * sin_t;
        let pdf = (lum / self.total) * ((self.width * self.height) as f32)
            / (2.0 * std::f32::consts::PI * std::f32::consts::PI * sin_t);
        (dir, Vec3::new(p[0], p[1], p[2]), pdf.max(1e-8))
    }

    fn pdf(&self, tex: &Texture, dir: Vec3) -> f32 {
        let u = dir.z.atan2(dir.x) / (2.0 * std::f32::consts::PI) + 0.5;
        let theta = dir.y.clamp(-1.0, 1.0).acos();
        let sin_t = theta.sin().max(1e-4);
        let v_img = theta / std::f32::consts::PI;
        let x = ((u * self.width as f32) as usize).min(self.width - 1);
        let y = ((v_img * self.height as f32) as usize).min(self.height - 1);
        let p = tex.pixels[y * self.width + x];
        let lum = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(0.0) * sin_t;
        ((lum / self.total) * ((self.width * self.height) as f32)
            / (2.0 * std::f32::consts::PI * std::f32::consts::PI * sin_t))
            .max(1e-8)
    }
}

fn binary_search_cdf(cdf: &[f32], u: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = cdf.len().saturating_sub(1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if cdf[mid] < u {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

impl RenderBackend for CpuPathTracer {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn render(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError> {
        let (accum, rays) = self.render_linear(scene, settings)?;
        Ok(finalize_framebuffer(
            &accum,
            settings.width,
            settings.height,
            settings,
            rays,
            0,
        ))
    }

    fn render_linear(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<(Vec<PixelAccum>, u64), RenderError> {
        let w = settings.width as usize;
        let h = settings.height as usize;
        validate_render_budget(settings)?;
        let aspect = w as f32 / h as f32;
        let samples = settings.samples.max(1);
        let env_cdf = scene
            .environment
            .hdri
            .and_then(|id| scene.textures.get(id))
            .and_then(EnvCdf::build);
        let has_alpha = scene
            .materials
            .iter()
            .any(|m| m.opacity < 0.9999 || m.base_texture.is_some())
            || scene.environment.ground_fade > 1e-4;
        let has_transmissive = scene
            .materials
            .iter()
            .any(|m| m.transmission > 0.5 && m.metallic < 0.1)
            || has_alpha;
        let explicit_count = scene
            .lights
            .iter()
            .take_while(|l| !l.name.ends_with(":emitter"))
            .count();
        let ctx = TraceCtx {
            env_cdf: env_cdf.as_ref(),
            has_transmissive,
            has_alpha,
            explicit_count,
        };
        let mut accum = vec![PixelAccum::default(); w * h];

        accum.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, cell) in row.iter_mut().enumerate() {
                let mut acc_c = Vec3::ZERO;
                let mut acc_a = Vec3::ZERO;
                let mut acc_n = Vec3::ZERO;
                let mut acc_r = 0.0f32;
                let mut acc_m = 0.0f32;
                let mut acc_p = Vec3::ZERO;
                let mut acc_hit = 0.0f32;
                for s in 0..samples {
                    let mut rng = Rng::for_pixel(settings.seed, x as u32, y as u32, s);
                    let px = x as f32 + rng.next_f32();
                    let py = y as f32 + rng.next_f32();
                    let ndc_x = (px / w as f32) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (py / h as f32) * 2.0;
                    let ray = if scene.camera.aperture > 1e-6 {
                        scene.camera.ray_with_lens(
                            ndc_x,
                            ndc_y,
                            aspect,
                            rng.next_f32(),
                            rng.next_f32(),
                        )
                    } else {
                        scene.camera.ray(ndc_x, ndc_y, aspect)
                    };
                    let res = trace(scene, &ctx, ray, settings, &mut rng);
                    acc_c += res.radiance.min(Vec3::splat(16.0));
                    acc_a += res.albedo;
                    acc_n += res.normal;
                    acc_r += res.roughness;
                    acc_m += res.metallic;
                    acc_p += res.world_pos;
                    acc_hit += res.hit;
                }
                let inv = 1.0 / samples as f32;
                *cell = PixelAccum {
                    color: acc_c * inv,
                    albedo: acc_a * inv,
                    normal: acc_n.normalize_or(Vec3::Y),
                    roughness: acc_r * inv,
                    metallic: acc_m * inv,
                    world_pos: acc_p * inv,
                    hit: acc_hit * inv,
                };
            }
        });

        let rays = (w as u64) * (h as u64) * (samples as u64);
        Ok((accum, rays))
    }
}

/// Backend-level work caps, aligned with DSL/facade limits so direct
/// library callers cannot request unbounded work (4096 spp x 33M px).
pub fn validate_render_budget(settings: &RenderSettings) -> Result<(), RenderError> {
    let (w, h) = (settings.width as u64, settings.height as u64);
    if w == 0 || h == 0 || w > 8192 || h > 8192 || w * h > 33_177_600 {
        return Err(RenderError(
            "invalid render resolution (1..=8192 per side, <=33,177,600 pixels)".into(),
        ));
    }
    if settings.samples == 0 || settings.samples > 4096 {
        return Err(RenderError("samples must be in 1..=4096".into()));
    }
    if settings.max_bounces > 64 {
        return Err(RenderError("max_bounces must be <= 64".into()));
    }
    if w * h * settings.samples as u64 > (1u64 << 31) {
        return Err(RenderError(
            "render work budget exceeded: pixels*samples > 2^31; reduce resolution or samples"
                .into(),
        ));
    }
    Ok(())
}

pub fn atrous_denoise(buf: &[PixelAccum], w: usize, h: usize) -> Vec<Vec3> {
    const KERNEL: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mut curr: Vec<Vec3> = (0..w * h)
        .into_par_iter()
        .map(|idx| {
            let x = idx % w;
            let y = idx / w;
            let c0 = buf[idx].color;
            let lum0 = 0.2126 * c0.x + 0.7152 * c0.y + 0.0722 * c0.z;
            let mut lums = [0.0f32; 9];
            let mut sum_nb = Vec3::ZERO;
            let mut n = 0usize;
            for dy in -1..=1isize {
                let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -1..=1isize {
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let c = buf[ny * w + nx].color;
                    lums[n] = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
                    if dx != 0 || dy != 0 {
                        sum_nb += c;
                    }
                    n += 1;
                }
            }
            lums.sort_by(|a, b| a.total_cmp(b));
            let med = lums[4];
            if lum0 > med * 2.5 + 0.2 {
                sum_nb * (1.0 / 8.0)
            } else {
                c0
            }
        })
        .collect();
    let mut next = vec![Vec3::ZERO; w * h];

    for pass in 0..4 {
        let step = 1isize << pass;
        let c_phi = 0.45f32 / (1u32 << pass) as f32;
        next.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let center_idx = y * w + x;
                let c0 = curr[center_idx];
                let a0 = buf[center_idx].albedo;
                let n0 = buf[center_idx].normal;
                let mut sum = Vec3::ZERO;
                let mut w_sum = 0.0f32;
                for ky in -2..=2isize {
                    let ny = (y as isize + ky * step).clamp(0, h as isize - 1) as usize;
                    let wy = KERNEL[(ky + 2) as usize];
                    for kx in -2..=2isize {
                        let nx = (x as isize + kx * step).clamp(0, w as isize - 1) as usize;
                        let wx = KERNEL[(kx + 2) as usize];
                        let q_idx = ny * w + nx;
                        let c1 = curr[q_idx];
                        let dc = (c0 - c1).length_squared();
                        let da = (a0 - buf[q_idx].albedo).length_squared();
                        let dn = n0.dot(buf[q_idx].normal).max(0.0).powi(16);
                        let wc = (-dc / (c_phi + 1e-4)).exp();
                        let wa = (-da / 0.08).exp();
                        let weight = wx * wy * wc * wa * dn;
                        sum += c1 * weight;
                        w_sum += weight;
                    }
                }
                *out = if w_sum > 1e-6 { sum / w_sum } else { c0 };
            }
        });
        std::mem::swap(&mut curr, &mut next);
    }
    curr
}

fn eval_physical_sky(dir: Vec3, sun_dir: Vec3, turbidity: f32, ground_fade: f32) -> Vec3 {
    let d = dir.normalize_or(Vec3::Y);
    let s = sun_dir.normalize_or(Vec3::Y);
    let elev = d.y.max(0.0);
    let horizon = (1.0 - elev).powf(4.0);
    let zenith = Vec3::new(0.14, 0.34, 0.85) * (1.0 / (0.6 + 0.15 * turbidity));
    let haze = Vec3::new(0.65, 0.72, 0.82) * (0.22 * turbidity);
    let rayleigh = zenith * (1.0 - horizon) + haze * horizon;
    let cos_sun = d.dot(s).clamp(-1.0, 1.0);
    let g = 0.76f32;
    let mie = ((1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_sun).powf(1.5).max(1e-4)) * 0.08;
    let sun_glow = Vec3::new(1.0, 0.9, 0.75) * mie;
    let sun_disk = if cos_sun > 0.9994 {
        Vec3::new(14.0, 12.5, 9.5)
    } else {
        Vec3::ZERO
    };
    let ground = if d.y < 0.0 {
        if ground_fade > 1e-4 {
            let k = (-d.y * 8.0).clamp(0.0, 1.0);
            let deep = Vec3::new(0.14, 0.15, 0.17);
            haze * 0.85 * (1.0 - k) + deep * k
        } else {
            Vec3::new(0.08, 0.075, 0.07) * (1.0 + d.y * 0.5).max(0.2)
        }
    } else {
        rayleigh + sun_glow + sun_disk
    };
    ground.max(Vec3::ZERO)
}

fn env_radiance(scene: &CompiledScene, dir: Vec3) -> Vec3 {
    if scene.environment.sky {
        return eval_physical_sky(
            dir,
            scene.environment.sun_direction,
            scene.environment.turbidity,
            scene.environment.ground_fade,
        ) * scene.environment.color
            * scene.environment.strength;
    }
    if let Some(tex_id) = scene.environment.hdri {
        if let Some(tex) = scene.textures.get(tex_id) {
            let u = dir.z.atan2(dir.x) / (2.0 * std::f32::consts::PI) + 0.5;
            let v = dir.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5;
            let c = tex.sample(Vec2::new(u, v));
            return Vec3::new(c[0], c[1], c[2])
                * scene.environment.color
                * scene.environment.strength;
        }
    }
    scene.environment.color * scene.environment.strength
}

fn trace(
    scene: &CompiledScene,
    ctx: &TraceCtx<'_>,
    ray: Ray,
    settings: &RenderSettings,
    rng: &mut Rng,
) -> TraceResult {
    let mut ray = ray;
    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;
    let mut prev_bsdf_pdf = 0.0f32;
    let mut prev_was_delta = false;
    let mut first_albedo = Vec3::ZERO;
    let mut first_normal = Vec3::Y;
    let mut first_roughness = 1.0f32;
    let mut first_metallic = 0.0f32;
    let mut first_pos = Vec3::ZERO;
    let mut first_hit = 0.0f32;

    for bounce in 0..=settings.max_bounces {
        let mut hit_opt = None;
        for _alpha_skip in 0..8 {
            let Some(cand) = intersect_scene(scene, ray, f32::MAX) else {
                break;
            };
            if ctx.has_alpha {
                let mat_h = &scene.materials[cand.tri.material_id as usize];
                if mat_h.opacity < 0.9999
                    || mat_h.base_texture.is_some()
                    || scene.environment.ground_fade > 1e-4
                {
                    let hp = ray.at(cand.t);
                    let h_gn = cand.tri.geometric_normal().normalize();
                    let h_uv = Vec2::new(
                        cand.tri.uv0.x * (1.0 - cand.u - cand.v)
                            + cand.tri.uv1.x * cand.u
                            + cand.tri.uv2.x * cand.v,
                        cand.tri.uv0.y * (1.0 - cand.u - cand.v)
                            + cand.tri.uv1.y * cand.u
                            + cand.tri.uv2.y * cand.v,
                    );
                    let alpha = surface_opacity(scene, mat_h, h_uv, hp, h_gn);
                    if alpha < 0.9999 && rng.next_f32() > alpha {
                        ray = Ray::new(hp + ray.dir * 2e-4, ray.dir);
                        continue;
                    }
                }
            }
            hit_opt = Some(cand);
            break;
        }
        if scene.environment.fog_density > 1e-6 {
            let sig = scene.environment.fog_density;
            let hit_dist = hit_opt.as_ref().map(|h| h.t).unwrap_or(50.0);
            let t_free = -rng.next_f32().max(1e-6).ln() / sig;
            if t_free < hit_dist {
                let scatter_p = ray.at(t_free);
                let phase = 1.0 / (4.0 * std::f32::consts::PI);
                if bounce == 0 {
                    first_albedo = Vec3::splat(0.5);
                    first_normal = -ray.dir;
                    first_roughness = 1.0;
                    first_metallic = 0.0;
                    first_pos = scatter_p;
                    first_hit = 0.0;
                }
                throughput *= Vec3::splat(0.85);
                if !scene.lights.is_empty() {
                    let (li, inv_prob) =
                        if ctx.explicit_count > 0 && ctx.explicit_count < scene.lights.len() {
                            if rng.next_f32() < 0.5 {
                                (
                                    rng.next_u32() as usize % ctx.explicit_count,
                                    2.0 * ctx.explicit_count as f32,
                                )
                            } else {
                                let tri_n = scene.lights.len() - ctx.explicit_count;
                                (
                                    ctx.explicit_count + (rng.next_u32() as usize % tri_n),
                                    2.0 * tri_n as f32,
                                )
                            }
                        } else {
                            (
                                rng.next_u32() as usize % scene.lights.len(),
                                scene.lights.len() as f32,
                            )
                        };
                    let lt = &scene.lights[li];
                    let (to_l, sh_max, atten_rad, trans) = match &lt.kind {
                        LightKind::Directional { direction, .. } => (
                            (-*direction).normalize(),
                            40.0,
                            lt.radiance,
                            (-sig * 2.0).exp(),
                        ),
                        LightKind::Point { .. } => {
                            let diff = lt.position - scatter_p;
                            let d2 = diff.length_squared().max(0.05);
                            let d = d2.sqrt();
                            let intensity = lt.color * (lt.power / (4.0 * std::f32::consts::PI));
                            (
                                diff / d,
                                (d - 1e-3).max(0.0),
                                intensity / d2,
                                (-sig * d).exp(),
                            )
                        }
                        LightKind::Area { normal, .. } => {
                            let diff = lt.position - scatter_p;
                            let d2 = diff.length_squared().max(0.05);
                            let d = d2.sqrt();
                            let wi = diff / d;
                            let cos_l = normal.dot(-wi).max(0.0);
                            let area = lt.source_area();
                            (
                                wi,
                                (d - 1e-3).max(0.0),
                                lt.radiance * (area * cos_l / d2),
                                (-sig * d).exp(),
                            )
                        }
                    };
                    if sh_max > 0.0 && atten_rad.max_elem() > 1e-6 {
                        let vis = trace_shadow_transmittance(
                            scene,
                            ctx.has_transmissive,
                            scatter_p,
                            to_l,
                            sh_max,
                        );
                        radiance += throughput * atten_rad * vis * (phase * trans * inv_prob);
                    }
                } else if scene.environment.sky {
                    radiance += throughput
                        * eval_physical_sky(
                            Vec3::Y,
                            scene.environment.sun_direction,
                            scene.environment.turbidity,
                            scene.environment.ground_fade,
                        )
                        * (phase * scene.environment.strength);
                }
                let wi = uniform_sphere(rng.next_f32(), rng.next_f32());
                ray = Ray::new(scatter_p, wi);
                prev_was_delta = true;
                continue;
            }
        }
        let Some(hit) = hit_opt else {
            let bg = env_radiance(scene, ray.dir);
            let w_env = if bounce > 0 && !prev_was_delta {
                if let (Some(cdf), Some(tex_id)) = (ctx.env_cdf, scene.environment.hdri) {
                    if let Some(tex) = scene.textures.get(tex_id) {
                        power_heuristic(prev_bsdf_pdf, cdf.pdf(tex, ray.dir))
                    } else {
                        1.0
                    }
                } else {
                    1.0
                }
            } else {
                1.0
            };
            radiance += throughput * bg * w_env;
            if bounce == 0 {
                first_albedo = bg.min(Vec3::ONE);
                first_normal = -ray.dir;
                first_roughness = 1.0;
                first_metallic = 0.0;
                first_pos = ray.at(100.0);
                first_hit = 0.0;
            }
            break;
        };
        let tri = &hit.tri;
        let mat = &scene.materials[tri.material_id as usize];

        let p = ray.at(hit.t);
        let gn_raw = tri.geometric_normal().normalize();
        let entering = gn_raw.dot(ray.dir) < 0.0;
        let mut sn =
            (tri.n0 * (1.0 - hit.u - hit.v) + tri.n1 * hit.u + tri.n2 * hit.v).normalize_or(gn_raw);
        if sn.dot(ray.dir) > 0.0 {
            sn = -sn;
        }
        let wo = -ray.dir;
        let (bsdf, emission, sn, base_color) =
            sample_surface(scene, tri, mat, p, hit.u, hit.v, sn, wo);

        if bounce == 0 {
            first_albedo = base_color;
            first_normal = sn;
            first_roughness = mat.roughness;
            first_metallic = mat.metallic;
            first_pos = p;
            first_hit = 1.0;
        }

        if emission.max_elem() > 1e-4 && entering {
            let weight = if bounce == 0 || prev_was_delta {
                1.0
            } else {
                let light_id = hit.light_id;
                if light_id >= 0 && !scene.lights.is_empty() {
                    let cos_light = (-ray.dir).dot(gn_raw).max(1e-6);
                    // Grouped mesh lights sample area-uniformly over the
                    // whole mesh, so the pdf uses total mesh area.
                    let light_area = scene
                        .lights
                        .get(light_id as usize)
                        .map(|l| l.source_area())
                        .unwrap_or(tri.area)
                        .max(1e-8);
                    let pdf_light =
                        (hit.t * hit.t) / (scene.lights.len() as f32 * light_area * cos_light);
                    power_heuristic(prev_bsdf_pdf, pdf_light)
                } else {
                    1.0
                }
            };
            radiance += throughput * emission * weight;
        }

        if mat.transmission > 0.0 && rng.next_f32() < mat.transmission {
            let mut base_ior = mat.ior;
            if mat.dispersion > 1e-4 {
                let ch = (rng.next_u32() % 3) as usize;
                let shift = [-0.03f32, 0.0, 0.04][ch] * mat.dispersion;
                base_ior = (base_ior + shift).max(1.01);
                let mut spec_w = Vec3::ZERO;
                let slot = match ch {
                    0 => &mut spec_w.x,
                    1 => &mut spec_w.y,
                    _ => &mut spec_w.z,
                };
                *slot = 3.0;
                throughput *= spec_w;
            }
            let eta = if entering { 1.0 / base_ior } else { base_ior };
            let h = if mat.roughness <= 0.06 {
                sn
            } else {
                let mh = sample_ggx(sn, bsdf.alpha, rng.next_f32(), rng.next_f32());
                if mh.dot(wo) > 0.0 {
                    mh
                } else {
                    sn
                }
            };
            let cos_i = wo.dot(h).clamp(0.0, 1.0);
            let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
            let fres = fresnel_dielectric(cos_i, eta, sin2_t);
            if sin2_t >= 1.0 || rng.next_f32() < fres {
                let wi = (-wo).reflect(h).normalize();
                if wi.dot(sn) <= 1e-4 {
                    break;
                }
                ray = Ray::new(p + sn * 1e-4, wi);
            } else {
                let cos_t = (1.0 - sin2_t).sqrt();
                let wi = (ray.dir * eta + h * (eta * cos_i - cos_t)).normalize();
                throughput *= base_color;
                ray = Ray::new(p - sn * 1e-4, wi);
            }
            prev_was_delta = true;
            prev_bsdf_pdf = 0.0;
            if throughput.max_elem() < 1e-5 {
                break;
            }
            continue;
        }

        let origin = p + sn * 1e-4;
        if !scene.lights.is_empty() {
            if settings.restir && scene.lights.len() > 1 {
                radiance += throughput
                    * sample_light_ris(scene, ctx.has_transmissive, origin, sn, wo, &bsdf, rng);
            } else {
                let light_idx = rng.next_u32() as usize % scene.lights.len();
                let direct = sample_light(
                    scene,
                    ctx.has_transmissive,
                    light_idx,
                    origin,
                    sn,
                    wo,
                    &bsdf,
                    rng,
                );
                radiance += throughput * direct * (scene.lights.len() as f32);
            }
        }
        if let (Some(cdf), Some(tex_id)) = (ctx.env_cdf, scene.environment.hdri) {
            if let Some(tex) = scene.textures.get(tex_id) {
                let (wi, rad, pdf_env) = cdf.sample(tex, rng.next_f32(), rng.next_f32());
                let cos_i = sn.dot(wi);
                if cos_i > 1e-4 {
                    let vis = trace_shadow_transmittance(
                        scene,
                        ctx.has_transmissive,
                        origin,
                        wi,
                        f32::MAX,
                    );
                    if vis.max_elem() > 1e-5 {
                        let (f, pdf_bsdf) = eval_bsdf(wo, wi, sn, &bsdf);
                        let w_env = power_heuristic(pdf_env, pdf_bsdf);
                        let env_rad = rad * scene.environment.color * scene.environment.strength;
                        radiance += throughput * f * env_rad * vis * (cos_i * w_env / pdf_env);
                    }
                }
            }
        }

        if bounce >= 3 {
            let survive = throughput.max_elem().clamp(0.05, 0.95);
            if rng.next_f32() > survive {
                break;
            }
            throughput /= survive;
        }

        let u_lobe = rng.next_f32();
        let wi = if u_lobe < bsdf.p_cc {
            let h = sample_ggx(sn, bsdf.alpha_cc, rng.next_f32(), rng.next_f32());
            (-wo).reflect(h)
        } else if u_lobe < bsdf.p_cc + bsdf.p_spec {
            let h = sample_ggx(sn, bsdf.alpha, rng.next_f32(), rng.next_f32());
            (-wo).reflect(h)
        } else {
            cosine_hemisphere(rng.next_f32(), rng.next_f32(), sn)
        };
        let cos_i = wi.dot(sn);
        if cos_i <= 1e-4 {
            break;
        }
        let (f, pdf) = eval_bsdf(wo, wi, sn, &bsdf);
        throughput *= f * (cos_i / pdf).min(12.0);
        if throughput.max_elem() < 1e-5 {
            break;
        }
        prev_bsdf_pdf = pdf;
        prev_was_delta = false;
        ray = Ray::new(origin, wi);
    }

    TraceResult {
        radiance,
        albedo: first_albedo,
        normal: first_normal,
        roughness: first_roughness,
        metallic: first_metallic,
        world_pos: first_pos,
        hit: first_hit,
    }
}

fn fresnel_dielectric(cos_i: f32, eta: f32, sin2_t: f32) -> f32 {
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t).max(1e-6);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t).max(1e-6);
    (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0)
}

struct Bsdf {
    alpha: f32,
    a2: f32,
    f0: Vec3,
    kd: Vec3,
    clearcoat: f32,
    alpha_cc: f32,
    a2_cc: f32,
    p_cc: f32,
    p_spec: f32,
}

impl Bsdf {
    fn from_params(
        base: Vec3,
        metallic: f32,
        roughness: f32,
        clearcoat: f32,
        clearcoat_roughness: f32,
    ) -> Self {
        let alpha = roughness.clamp(0.05, 1.0).powi(2);
        let metallic = metallic.clamp(0.0, 1.0);
        let clearcoat = clearcoat.clamp(0.0, 1.0);
        let alpha_cc = clearcoat_roughness.clamp(0.03, 1.0).powi(2);
        let kd = base * (1.0 - metallic);
        let f0 = Vec3::splat(0.04) * (1.0 - metallic) + base * metallic;
        let p_cc = if clearcoat > 1e-4 {
            (0.25 * clearcoat).clamp(0.1, 0.35)
        } else {
            0.0
        };
        let p_spec = if kd.max_elem() < 1e-5 {
            1.0 - p_cc
        } else {
            ((0.04 * (1.0 - metallic) + base.max_elem() * metallic).clamp(0.15, 0.9)) * (1.0 - p_cc)
        };
        Self {
            alpha,
            a2: alpha * alpha,
            f0,
            kd,
            clearcoat,
            alpha_cc,
            a2_cc: alpha_cc * alpha_cc,
            p_cc,
            p_spec,
        }
    }
}

fn sample_tex(scene: &CompiledScene, id: Option<usize>, uv: Vec2) -> Option<[f32; 4]> {
    let idx = id?;
    scene.textures.get(idx).map(|t| t.sample(uv))
}

fn surface_opacity(scene: &CompiledScene, mat: &Material, uv: Vec2, p: Vec3, gn_raw: Vec3) -> f32 {
    let mut alpha = (mat.opacity * sample_tex(scene, mat.base_texture, uv).map_or(1.0, |c| c[3]))
        .clamp(0.0, 1.0);
    if scene.environment.ground_fade > 1e-4 && p.y.abs() < 0.05 && gn_raw.y.abs() > 0.92 {
        let fade_r = scene.environment.ground_fade;
        let r = (p.x * p.x + p.z * p.z).sqrt();
        let r0 = fade_r * 0.55;
        if r > r0 {
            let t = ((r - r0) / (fade_r - r0).max(1e-4)).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            alpha *= 1.0 - s;
        }
    }
    alpha
}

#[allow(clippy::too_many_arguments)]
fn sample_surface(
    scene: &CompiledScene,
    tri: &umbra_scene::Triangle,
    mat: &Material,
    p: Vec3,
    hit_u: f32,
    hit_v: f32,
    sn: Vec3,
    wo: Vec3,
) -> (Bsdf, Vec3, Vec3, Vec3) {
    if mat.base_texture.is_none()
        && mat.roughness_texture.is_none()
        && mat.metallic_texture.is_none()
        && mat.emission_texture.is_none()
        && mat.normal_texture.is_none()
        && mat.graph.is_none()
    {
        let emission = mat.radiance();
        return (
            Bsdf::from_params(
                mat.base,
                mat.metallic,
                mat.roughness,
                mat.clearcoat,
                mat.clearcoat_roughness,
            ),
            emission,
            sn,
            mat.base,
        );
    }
    let uv = Vec2::new(
        tri.uv0.x * (1.0 - hit_u - hit_v) + tri.uv1.x * hit_u + tri.uv2.x * hit_v,
        tri.uv0.y * (1.0 - hit_u - hit_v) + tri.uv1.y * hit_u + tri.uv2.y * hit_v,
    );
    let mut base = match sample_tex(scene, mat.base_texture, uv) {
        Some(c) => mat.base * Vec3::new(c[0], c[1], c[2]),
        None => mat.base,
    };
    let mut roughness = match sample_tex(scene, mat.roughness_texture, uv) {
        Some(c) => mat.roughness * c[1],
        None => mat.roughness,
    };
    let mut metallic = match sample_tex(scene, mat.metallic_texture, uv) {
        Some(c) => mat.metallic * c[2],
        None => mat.metallic,
    };
    let mut emission = match sample_tex(scene, mat.emission_texture, uv) {
        Some(c) => mat.radiance() * Vec3::new(c[0], c[1], c[2]),
        None => mat.radiance(),
    };
    let mut shaded_n = sn;
    if let Some(nc) = sample_tex(scene, mat.normal_texture, uv) {
        let ts = Vec3::new(nc[0] * 2.0 - 1.0, nc[1] * 2.0 - 1.0, nc[2] * 2.0 - 1.0).normalize();
        let du1 = tri.uv1.x - tri.uv0.x;
        let dv1 = tri.uv1.y - tri.uv0.y;
        let du2 = tri.uv2.x - tri.uv0.x;
        let dv2 = tri.uv2.y - tri.uv0.y;
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            let t_raw = (tri.e1 * dv2 - tri.e2 * dv1) * inv;
            let b_raw = (tri.e2 * du1 - tri.e1 * du2) * inv;
            let t = (t_raw - sn * sn.dot(t_raw)).normalize_or(Onb::from_normal(sn).tangent);
            let b = (b_raw - sn * sn.dot(b_raw) - t * t.dot(b_raw)).normalize_or(sn.cross(t));
            let mapped = (t * ts.x + b * ts.y + sn * ts.z).normalize_or(sn);
            if mapped.dot(wo) > 0.05 {
                shaded_n = mapped;
            }
        }
    }
    if let Some(graph) = &mat.graph {
        let (nb, nr, nm, ne, nn) =
            graph.evaluate(p, shaded_n, wo, uv, base, roughness, metallic, emission);
        base = nb;
        roughness = nr;
        metallic = nm;
        emission = ne;
        shaded_n = nn;
    }
    (
        Bsdf::from_params(
            base,
            metallic,
            roughness,
            mat.clearcoat,
            mat.clearcoat_roughness,
        ),
        emission,
        shaded_n,
        base,
    )
}

fn eval_bsdf(wo: Vec3, wi: Vec3, n: Vec3, bsdf: &Bsdf) -> (Vec3, f32) {
    let cos_o = wo.dot(n).max(1e-4);
    let cos_i = wi.dot(n).max(1e-4);
    let h = (wo + wi).normalize();
    let cos_h = h.dot(n).max(1e-4);
    let cos_oh = wo.dot(h).abs().max(1e-4);

    let d = d_ggx(cos_h, bsdf.a2);
    let g = g_smith(cos_o, cos_i, bsdf.alpha);
    let fres = f_schlick(cos_oh, bsdf.f0);
    let spec = d * g * fres / (4.0 * cos_o * cos_i).max(1e-5);
    let mut f = bsdf.kd * (1.0 / std::f32::consts::PI) + spec;

    let mut pdf_cc = 0.0f32;
    if bsdf.clearcoat > 1e-4 {
        let d_cc = d_ggx(cos_h, bsdf.a2_cc);
        let g_cc = g_smith(cos_o, cos_i, bsdf.alpha_cc);
        let fres_cc = f_schlick(cos_oh, Vec3::splat(0.04));
        let coat =
            fres_cc * (0.25 * bsdf.clearcoat * d_cc * g_cc / (4.0 * cos_o * cos_i).max(1e-5));
        f = f * (Vec3::ONE - fres_cc * (0.25 * bsdf.clearcoat)) + coat;
        pdf_cc = bsdf.p_cc * d_cc * cos_h / (4.0 * cos_oh);
    }

    let p_diff = (1.0 - bsdf.p_cc - bsdf.p_spec).max(0.0);
    let pdf_diffuse = p_diff * cos_i / std::f32::consts::PI;
    let pdf_spec = bsdf.p_spec * d * cos_h / (4.0 * cos_oh);
    let pdf = (pdf_diffuse + pdf_spec + pdf_cc).max(1e-6);
    (f, pdf)
}

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if denom > 0.0 {
        a2 / denom
    } else {
        0.0
    }
}

struct SceneHit {
    t: f32,
    u: f32,
    v: f32,
    tri: umbra_scene::Triangle,
    light_id: i32,
}

fn intersect_scene(scene: &CompiledScene, ray: Ray, max_dist: f32) -> Option<SceneHit> {
    if scene.use_tlas {
        let hit = scene.tlas.intersect(&scene.blases, ray, max_dist)?;
        let inst = &scene.tlas.instances[hit.instance_id as usize];
        let local = &scene.blases[inst.blas_id as usize].tris[hit.local_tri_id as usize];
        let v0 = inst.transform.transform_point(local.v0);
        let e1 = inst.transform.transform_vec(local.e1);
        let e2 = inst.transform.transform_vec(local.e2);
        let n0 = inst
            .normal_matrix
            .transform_vec(local.n0)
            .normalize_or(Vec3::Y);
        let n1 = inst
            .normal_matrix
            .transform_vec(local.n1)
            .normalize_or(Vec3::Y);
        let n2 = inst
            .normal_matrix
            .transform_vec(local.n2)
            .normalize_or(Vec3::Y);
        let area = 0.5 * e1.cross(e2).length();
        let light_id = inst
            .emissive_tri_light_ids
            .get(hit.local_tri_id as usize)
            .copied()
            .unwrap_or(-1);
        Some(SceneHit {
            t: hit.t,
            u: hit.u,
            v: hit.v,
            tri: umbra_scene::Triangle {
                v0,
                e1,
                e2,
                n0,
                n1,
                n2,
                uv0: local.uv0,
                uv1: local.uv1,
                uv2: local.uv2,
                material_id: inst.material_id,
                area,
                emissive: inst.emissive,
            },
            light_id,
        })
    } else {
        let hit = scene.bvh.intersect(&scene.triangles, ray, max_dist)?;
        let tri = scene.triangles[hit.tri_id as usize];
        let light_id = scene
            .tri_light_ids
            .get(hit.tri_id as usize)
            .copied()
            .unwrap_or(-1);
        Some(SceneHit {
            t: hit.t,
            u: hit.u,
            v: hit.v,
            tri,
            light_id,
        })
    }
}

fn intersect_scene_any(scene: &CompiledScene, ray: Ray, max_dist: f32) -> bool {
    if scene.use_tlas {
        scene.tlas.intersect_any(&scene.blases, ray, max_dist)
    } else {
        scene.bvh.intersect_any(&scene.triangles, ray, max_dist)
    }
}

fn trace_shadow_transmittance(
    scene: &CompiledScene,
    has_transmissive: bool,
    mut origin: Vec3,
    wi: Vec3,
    mut max_dist: f32,
) -> Vec3 {
    if !has_transmissive {
        return if intersect_scene_any(scene, Ray::new(origin, wi), max_dist) {
            Vec3::ZERO
        } else {
            Vec3::ONE
        };
    }
    let mut transmittance = Vec3::ONE;
    for _ in 0..8 {
        let Some(hit) = intersect_scene(scene, Ray::new(origin, wi), max_dist) else {
            return transmittance;
        };
        let mat = &scene.materials[hit.tri.material_id as usize];
        let uv = Vec2::new(
            hit.tri.uv0.x * (1.0 - hit.u - hit.v) + hit.tri.uv1.x * hit.u + hit.tri.uv2.x * hit.v,
            hit.tri.uv0.y * (1.0 - hit.u - hit.v) + hit.tri.uv1.y * hit.u + hit.tri.uv2.y * hit.v,
        );
        let hp = origin + wi * hit.t;
        let h_gn = hit.tri.geometric_normal().normalize();
        let alpha = surface_opacity(scene, mat, uv, hp, h_gn);
        let is_glass = mat.transmission > 0.5 && mat.metallic < 0.1;
        if alpha < 0.9999 || is_glass {
            let mut step_trans = Vec3::splat((1.0 - alpha).max(0.0));
            if is_glass {
                step_trans += mat.base * (mat.transmission * alpha);
            }
            transmittance *= step_trans;
            if transmittance.max_elem() < 1e-4 {
                return Vec3::ZERO;
            }
            let step = hit.t + 2e-4;
            if max_dist.is_finite() {
                max_dist -= step;
                if max_dist <= 0.0 {
                    return transmittance;
                }
            }
            origin += wi * step;
        } else {
            return Vec3::ZERO;
        }
    }
    Vec3::ZERO
}

fn uniform_sphere(u1: f32, u2: f32) -> Vec3 {
    let z = 1.0 - 2.0 * u1;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    Vec3::new(r * phi.cos(), z, r * phi.sin())
}

fn sample_light_ris(
    scene: &CompiledScene,
    has_transmissive: bool,
    p: Vec3,
    n: Vec3,
    wo: Vec3,
    bsdf: &Bsdf,
    rng: &mut Rng,
) -> Vec3 {
    let n_lights = scene.lights.len();
    let m = n_lights.min(8);
    let explicit_n = scene
        .lights
        .iter()
        .take_while(|l| {
            !matches!(
                l.kind,
                LightKind::Area {
                    shape: umbra_scene::AreaShape::Triangle { .. }
                        | umbra_scene::AreaShape::Mesh { .. },
                    ..
                }
            )
        })
        .count();
    let has_split = explicit_n > 0 && explicit_n < n_lights;
    let mut w_sum = 0.0f32;
    let mut sel_idx = 0usize;
    let mut sel_target = 0.0f32;
    for _ in 0..m {
        let (idx, inv_q) = if has_split {
            if rng.next_f32() < 0.5 {
                (
                    (rng.next_u32() as usize) % explicit_n,
                    2.0 * (explicit_n as f32),
                )
            } else {
                let tri_n = n_lights - explicit_n;
                (
                    explicit_n + ((rng.next_u32() as usize) % tri_n),
                    2.0 * (tri_n as f32),
                )
            }
        } else {
            ((rng.next_u32() as usize) % n_lights, n_lights as f32)
        };
        let lt = &scene.lights[idx];
        let (to_l, dist2, power_vec) = match &lt.kind {
            LightKind::Directional { direction, .. } => {
                ((-*direction).normalize_or(Vec3::Y), 1.0, lt.radiance)
            }
            LightKind::Point { .. } => (
                (lt.position - p).normalize_or(Vec3::Y),
                (lt.position - p).length_squared().max(0.05),
                lt.color * lt.power / (4.0 * std::f32::consts::PI),
            ),
            LightKind::Area { shape, .. } => {
                let a = shape.area().max(1e-6);
                (
                    (lt.position - p).normalize_or(Vec3::Y),
                    (lt.position - p).length_squared().max(0.05),
                    lt.radiance * a,
                )
            }
        };
        let cos_i = n.dot(to_l).max(0.0);
        let p_hat = ((power_vec.x + power_vec.y + power_vec.z) * cos_i / dist2).max(1e-6);
        let w = p_hat * inv_q;
        w_sum += w;
        if rng.next_f32() * w_sum < w {
            sel_idx = idx;
            sel_target = p_hat;
        }
    }
    if sel_target <= 1e-8 || w_sum <= 0.0 {
        return Vec3::ZERO;
    }
    let ris_weight = w_sum / ((m as f32) * sel_target);
    sample_light(scene, has_transmissive, sel_idx, p, n, wo, bsdf, rng) * ris_weight
}

#[allow(clippy::too_many_arguments)]
fn sample_light(
    scene: &CompiledScene,
    has_transmissive: bool,
    idx: usize,
    p: Vec3,
    n: Vec3,
    wo: Vec3,
    bsdf: &Bsdf,
    rng: &mut Rng,
) -> Vec3 {
    let light = &scene.lights[idx];
    let num_lights = scene.lights.len() as f32;
    let (wi, radiance, geometry, pdf_light, shadow_max, use_mis) = match &light.kind {
        LightKind::Area { shape, normal } => {
            let (u1, u2) = (rng.next_f32(), rng.next_f32());
            let (sample_pos, sample_normal, area) = match shape {
                umbra_scene::AreaShape::Rect { u, v, area } => (
                    light.position + *u * (u1 - 0.5) + *v * (u2 - 0.5),
                    *normal,
                    area.max(1e-8),
                ),
                umbra_scene::AreaShape::Disk { u, v, area } => {
                    let r = u1.sqrt();
                    let phi = 2.0 * std::f32::consts::PI * u2;
                    (
                        light.position + *u * (r * phi.cos()) + *v * (r * phi.sin()),
                        *normal,
                        area.max(1e-8),
                    )
                }
                umbra_scene::AreaShape::Triangle { v0, e1, e2, area } => {
                    let (bu, bv) = if u1 + u2 > 1.0 {
                        (1.0 - u1, 1.0 - u2)
                    } else {
                        (u1, u2)
                    };
                    (*v0 + *e1 * bu + *e2 * bv, *normal, area.max(1e-8))
                }
                umbra_scene::AreaShape::Mesh { area, .. } => {
                    // Area-CDF triangle pick + barycentric point; pdf is
                    // 1/total_area, matching the MIS hit pdf.
                    let u3 = rng.next_f32();
                    match shape.sample_mesh(u1, u2, u3) {
                        Some((pos, n)) => (pos, n, area.max(1e-8)),
                        None => return Vec3::ZERO,
                    }
                }
            };
            let to_light = sample_pos - p;
            let dist2 = to_light.length_squared();
            if dist2 < 1e-8 {
                return Vec3::ZERO;
            }
            let dist = dist2.sqrt();
            let wi = to_light / dist;
            let cos_light = sample_normal.dot(-wi);
            if cos_light <= 1e-4 {
                return Vec3::ZERO;
            }
            let pdf_l = dist2 / (num_lights * area * cos_light);
            (
                wi,
                light.radiance,
                area * cos_light / dist2,
                pdf_l,
                dist - 1e-3,
                true,
            )
        }
        LightKind::Point { radius } => {
            let radius = *radius;
            let to_center = light.position - p;
            let d_center = to_center.length();
            if d_center <= radius + 1e-4 {
                return Vec3::ZERO;
            }
            let axis = (-to_center) / d_center;
            let z = rng.next_f32();
            let r_hemi = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * std::f32::consts::PI * rng.next_f32();
            let dir = Onb::from_normal(axis).to_world(Vec3::new(
                r_hemi * phi.cos(),
                r_hemi * phi.sin(),
                z,
            ));
            let sample_pos = light.position + dir * radius;
            let to_light = sample_pos - p;
            let dist2 = to_light.length_squared();
            if dist2 < 1e-8 {
                return Vec3::ZERO;
            }
            let dist = dist2.sqrt();
            let wi = to_light / dist;
            let cos_light = dir.dot(-wi);
            if cos_light <= 1e-4 {
                return Vec3::ZERO;
            }
            let half_area = 0.5 * light.source_area().max(1e-8);
            let pdf_l = dist2 / (num_lights * half_area * cos_light);
            (
                wi,
                light.radiance,
                half_area * cos_light / dist2,
                pdf_l,
                dist - 1e-3,
                false,
            )
        }
        LightKind::Directional { direction, angle } => {
            let base = (-*direction).normalize();
            let onb = Onb::from_normal(base);
            let max_cos = angle.to_radians().min(std::f32::consts::FRAC_PI_2).cos();
            let z = max_cos + (1.0 - max_cos) * rng.next_f32();
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * std::f32::consts::PI * rng.next_f32();
            let wi = onb.to_world(Vec3::new(r * phi.cos(), r * phi.sin(), z));
            // Irradiance over the cone integrates to `light.radiance`; L / pdf cancels the cone solid angle.
            (wi, light.radiance, 1.0, 0.0, f32::MAX, false)
        }
    };

    let cos_i = n.dot(wi);
    if cos_i <= 1e-4 || shadow_max <= 0.0 {
        return Vec3::ZERO;
    }
    let vis = trace_shadow_transmittance(scene, has_transmissive, p, wi, shadow_max);
    if vis.max_elem() <= 1e-5 {
        return Vec3::ZERO;
    }
    let (f, pdf_bsdf) = eval_bsdf(wo, wi, n, bsdf);
    let weight = if use_mis {
        power_heuristic(pdf_light, pdf_bsdf)
    } else {
        1.0
    };
    f * radiance * vis * (cos_i * geometry * weight)
}

fn d_ggx(cos_h: f32, a2: f32) -> f32 {
    let denom = cos_h * cos_h * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * denom * denom).max(1e-8)
}

fn g_smith(cos_o: f32, cos_i: f32, alpha: f32) -> f32 {
    let k = (alpha + 1.0).powi(2) / 8.0;
    let g_o = cos_o / (cos_o * (1.0 - k) + k);
    let g_i = cos_i / (cos_i * (1.0 - k) + k);
    g_o * g_i
}

fn f_schlick(cos_theta: f32, f0: Vec3) -> Vec3 {
    let m = (1.0 - cos_theta).powi(5);
    f0 + (Vec3::ONE - f0) * m
}

fn sample_ggx(n: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let phi = 2.0 * std::f32::consts::PI * u1;
    let a2 = alpha * alpha;
    let cos_theta = ((1.0 - u2) / (1.0 + (a2 - 1.0) * u2)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    Onb::from_normal(n).to_world(Vec3::new(
        sin_theta * phi.cos(),
        sin_theta * phi.sin(),
        cos_theta,
    ))
}

/// Applies the selected tone mapper to a linear HDR color and converts to 8-bit sRGB.
pub fn tonemap_to_srgb_bytes(c: Vec3, mode: Tonemap) -> [u8; 3] {
    let tm = tonemap(c, mode);
    [to_byte(tm.x), to_byte(tm.y), to_byte(tm.z)]
}

fn tonemap(c: Vec3, mode: Tonemap) -> Vec3 {
    let x = c.max(Vec3::ZERO);
    match mode {
        Tonemap::None => x,
        Tonemap::Aces => Vec3::new(aces(x.x), aces(x.y), aces(x.z)),
        Tonemap::Agx => agx(x),
    }
}

fn aces(x: f32) -> f32 {
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

fn agx(x: Vec3) -> Vec3 {
    const INPUT: [f64; 9] = [
        0.842479062253094,
        0.0784335999999992,
        0.0792237451477643,
        0.0423282422610123,
        0.878468636469772,
        0.0791661274605434,
        0.0423756549057051,
        0.0784336,
        0.879142973793104,
    ];
    const OUTPUT: [f64; 9] = [
        1.19687900512017,
        -0.0528968517574562,
        -0.0529716355144438,
        -0.0980208811401368,
        1.15190312990417,
        -0.0980434501171241,
        -0.0990297440797205,
        -0.0989611768448433,
        1.15107367264116,
    ];
    let (x, y, z) = (x.x as f64, x.y as f64, x.z as f64);
    let mut v = [
        INPUT[0] * x + INPUT[1] * y + INPUT[2] * z,
        INPUT[3] * x + INPUT[4] * y + INPUT[5] * z,
        INPUT[6] * x + INPUT[7] * y + INPUT[8] * z,
    ];
    for c in &mut v {
        let t = (((*c + 1e-6).log2() + 12.47393) / 16.5).clamp(0.0, 1.0);
        *c = 15.5 * t.powi(6) - 40.14 * t.powi(5) + 31.96 * t.powi(4) - 6.868 * t.powi(3)
            + 0.4298 * t.powi(2)
            + 0.1191 * t
            - 0.00232;
    }
    let r = (OUTPUT[0] * v[0] + OUTPUT[1] * v[1] + OUTPUT[2] * v[2])
        .clamp(0.0, 1.0)
        .powf(2.2);
    let g = (OUTPUT[3] * v[0] + OUTPUT[4] * v[1] + OUTPUT[5] * v[2])
        .clamp(0.0, 1.0)
        .powf(2.2);
    let b = (OUTPUT[6] * v[0] + OUTPUT[7] * v[1] + OUTPUT[8] * v[2])
        .clamp(0.0, 1.0)
        .powf(2.2);
    Vec3::new(r as f32, g as f32, b as f32)
}

fn to_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use umbra_scene::{
        build_from_document, build_from_document_with_loader, compile, AssetLoader, ImportedPart,
    };

    const SCENE: &str = r#"
        scene "Test" {
            camera main { pos [0, 1, 3]; target [0, 1, 0]; fov 40; }
            material white { base [0.8, 0.8, 0.8]; roughness 0.9; }
            material lamp { emission [12.0, 11.0, 9.0]; }
            part "floor" { mesh plane 6; material white; }
            part "bulb" { mesh box 1.0 0.05 1.0; material lamp; pos [0, 2.9, 0]; }
            environment { color [0.02, 0.02, 0.025]; strength 1.0; }
        }
    "#;

    fn compiled() -> CompiledScene {
        let doc = umbra_dsl::parse(SCENE).unwrap();
        let (graph, _) = build_from_document(&doc);
        compile(&graph).unwrap()
    }

    #[test]
    fn render_is_deterministic_and_non_black() {
        let scene = compiled();
        let mut settings = scene.render.clone();
        settings.width = 48;
        settings.height = 36;
        settings.samples = 8;
        settings.seed = 7;
        let a = CpuPathTracer.render(&scene, &settings).unwrap();
        let b = CpuPathTracer.render(&scene, &settings).unwrap();
        assert_eq!(a.rgb, b.rgb);
        let sum: u64 = a.rgb.iter().map(|&v| v as u64).sum();
        let mean = sum as f64 / a.rgb.len() as f64;
        assert!(
            mean > 15.0 && mean < 245.0,
            "unexpected mean brightness {mean}"
        );
    }

    #[test]
    fn agx_maps_high_dynamic_range() {
        assert_eq!(tonemap(Vec3::ZERO, Tonemap::Agx), Vec3::ZERO);
        let mut prev = 0.0f32;
        for i in 0..=20 {
            let x = (i as f32) * 0.5;
            let y = tonemap(Vec3::splat(x), Tonemap::Agx).x;
            assert!(y >= prev, "AgX curve dipped at x={x}: {y} < {prev}");
            prev = y;
        }
        let m = tonemap(Vec3::splat(10.0), Tonemap::Agx).max_elem();
        assert!(m > 0.2 && m <= 1.0, "unexpected AgX output {m}");
        assert!(to_byte(tonemap(Vec3::splat(10.0), Tonemap::Agx).x) > 120);
    }

    #[test]
    fn base_and_normal_textures_modulate_render() {
        struct MockLoader;
        impl AssetLoader for MockLoader {
            fn load(
                &self,
                _path: &str,
                span: umbra_dsl::Span,
            ) -> Result<Vec<ImportedPart>, umbra_dsl::Diagnostic> {
                Err(umbra_dsl::Diagnostic::error("IO001", "unused", span))
            }
            fn load_texture(
                &self,
                path: &str,
                _srgb: bool,
                _span: umbra_dsl::Span,
            ) -> Result<Texture, umbra_dsl::Diagnostic> {
                if path == "red.png" {
                    Ok(Texture {
                        width: 2,
                        height: 2,
                        pixels: vec![[0.9, 0.05, 0.05, 1.0]; 4],
                    })
                } else {
                    Ok(Texture {
                        width: 2,
                        height: 2,
                        pixels: vec![[0.85, 0.5, 0.85, 1.0]; 4],
                    })
                }
            }
        }

        let src = r#"
            camera main { pos [0, 0.8, 2.5]; target [0, 0, 0]; fov 40; }
            material textured {
                base_texture "red.png";
                normal_texture "bump.png";
                roughness 0.7;
            }
            part "floor" { mesh plane 4; material textured; }
            light sun { type directional; direction [0, -1, -0.3]; power 3.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document_with_loader(&doc, Some(&MockLoader));
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        let mut settings = scene.render.clone();
        settings.width = 32;
        settings.height = 24;
        settings.samples = 4;
        let fb = CpuPathTracer.render(&scene, &settings).unwrap();
        let mid = (16 + 18 * 32) * 3;
        assert!(
            fb.rgb[mid] > fb.rgb[mid + 1] + 20,
            "expected red channel dominance from base_texture, got {:?}",
            &fb.rgb[mid..mid + 3]
        );
    }

    #[test]
    fn hdri_transmission_clearcoat_dof_and_denoise_render_cleanly() {
        struct HdriLoader;
        impl AssetLoader for HdriLoader {
            fn load(
                &self,
                _path: &str,
                span: umbra_dsl::Span,
            ) -> Result<Vec<ImportedPart>, umbra_dsl::Diagnostic> {
                Err(umbra_dsl::Diagnostic::error("IO001", "unused", span))
            }
            fn load_texture(
                &self,
                _path: &str,
                _srgb: bool,
                _span: umbra_dsl::Span,
            ) -> Result<Texture, umbra_dsl::Diagnostic> {
                Ok(Texture {
                    width: 4,
                    height: 2,
                    pixels: vec![
                        [0.4, 0.7, 1.4, 1.0],
                        [2.0, 1.8, 1.2, 1.0],
                        [0.4, 0.7, 1.4, 1.0],
                        [0.4, 0.7, 1.4, 1.0],
                        [0.15, 0.15, 0.18, 1.0],
                        [0.15, 0.15, 0.18, 1.0],
                        [0.15, 0.15, 0.18, 1.0],
                        [0.15, 0.15, 0.18, 1.0],
                    ],
                })
            }
        }

        let src = r#"
            render { width 48; height 36; samples 8; seed 11; denoise true; }
            camera main { pos [0, 0.9, 3.2]; target [0, 0.4, 0]; fov 40; aperture 0.04; focus_distance 3.2; }
            material floor_m { base [0.75, 0.75, 0.75]; roughness 0.8; }
            material glass { base [0.95, 0.98, 1.0]; roughness 0.05; ior 1.5; transmission 0.95; }
            material carpaint { base [0.65, 0.08, 0.08]; roughness 0.35; clearcoat 1.0; clearcoat_roughness 0.04; }
            part "floor" { mesh plane 8; material floor_m; }
            part "orb"   { mesh sphere 0.45; material glass; pos [-0.5, 0.45, 0]; }
            part "paint" { mesh sphere 0.45; material carpaint; pos [0.55, 0.45, -0.3]; }
            environment { hdri "sky.exr"; strength 1.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document_with_loader(&doc, Some(&HdriLoader));
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        let a = CpuPathTracer.render(&scene, &scene.render).unwrap();
        let b = CpuPathTracer.render(&scene, &scene.render).unwrap();
        assert_eq!(a.rgb, b.rgb);
        let mean: f64 = a.rgb.iter().map(|&v| v as f64).sum::<f64>() / a.rgb.len() as f64;
        assert!(
            mean > 25.0 && mean < 245.0,
            "unexpected HDRI/glass mean {mean}"
        );
    }

    #[test]
    fn tlas_matches_flat_bvh_and_renders_100_instances() {
        let cornell_src = include_str!("../../../examples/cornell.umbra");
        let doc = umbra_dsl::parse(cornell_src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let flat = compile(&graph).unwrap();
        assert!(!flat.use_tlas);
        let mut tlas_scene = flat.clone();
        tlas_scene.use_tlas = true;

        let mut settings = flat.render.clone();
        settings.width = 64;
        settings.height = 48;
        settings.samples = 4;
        let img_flat = CpuPathTracer.render(&flat, &settings).unwrap();
        let img_tlas = CpuPathTracer.render(&tlas_scene, &settings).unwrap();
        let diff: f64 = img_flat
            .rgb
            .iter()
            .zip(&img_tlas.rgb)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / img_flat.rgb.len() as f64;
        assert!(diff < 0.25, "TLAS vs flat BVH mean diff too high: {diff}");

        let mut inst_src = String::from(
            r#"
            render { width 64; height 48; samples 4; seed 7; }
            camera main { pos [11, 8, 28]; target [11, 0, 11]; fov 45; }
            material chrome { base [0.85, 0.85, 0.9]; metallic 0.8; roughness 0.2; }
            material floor_m { base [0.6, 0.6, 0.65]; roughness 0.8; }
            part "floor" { mesh plane 40; material floor_m; pos [11, -0.5, 11]; }
            part "orb_proto" { mesh sphere 0.45; material chrome; pos [0, 0, 0]; }
            light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
            "#,
        );
        for i in 1..100 {
            let x = (i % 10) as f32 * 2.4;
            let z = (i / 10) as f32 * 2.4;
            inst_src.push_str(&format!(
                "instance \"orb_proto\" {{ pos [{x:.2}, 0.0, {z:.2}]; }}\n"
            ));
        }
        let doc = umbra_dsl::parse(&inst_src).unwrap();
        let (g, d) = build_from_document(&doc);
        assert!(d.is_empty(), "{d:?}");
        let compiled = compile(&g).unwrap();
        assert!(compiled.use_tlas);
        assert!(compiled.triangles.is_empty());
        assert_eq!(compiled.stats.tlas_instances, 101);
        let fb = CpuPathTracer.render(&compiled, &compiled.render).unwrap();
        let mean: f64 = fb.rgb.iter().map(|&v| v as f64).sum::<f64>() / fb.rgb.len() as f64;
        assert!(mean > 15.0 && mean < 245.0, "100-instance mean {mean}");
    }

    #[test]
    fn procedural_material_node_graph_renders_deterministically() {
        let src = r#"
            render { width 64; height 48; samples 8; seed 19; }
            camera main { pos [0, 2.0, 4.0]; target [0, 0.4, 0]; fov 42; }
            material checker_m {
                roughness 0.5;
                node base checker 2.5 [0.95, 0.95, 0.95] [0.1, 0.1, 0.15];
                node roughness voronoi 4.0 0.1 0.8;
            }
            material marble_m {
                node base marble 5.0 [0.9, 0.85, 0.8] [0.15, 0.25, 0.35];
                node bump noise 8.0 0.04;
            }
            part "floor" { mesh plane 8; material checker_m; }
            part "block" { mesh box 1 1 1; bevel 0.08; material marble_m; pos [0, 0.5, 0]; }
            light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        let a = CpuPathTracer.render(&compiled, &compiled.render).unwrap();
        let b = CpuPathTracer.render(&compiled, &compiled.render).unwrap();
        assert_eq!(a.rgb, b.rgb);
        let mean: f64 = a.rgb.iter().map(|&v| v as f64).sum::<f64>() / a.rgb.len() as f64;
        assert!(mean > 15.0 && mean < 245.0, "node graph mean {mean}");
    }

    #[test]
    fn soft_raster_backend_with_shadow_map_is_deterministic_and_non_black() {
        let cornell_src = include_str!("../../../examples/cornell.umbra");
        let doc = umbra_dsl::parse(cornell_src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let scene = compile(&graph).unwrap();
        let mut settings = scene.render.clone();
        settings.width = 96;
        settings.height = 64;
        let a = SoftRasterBackend.render(&scene, &settings).unwrap();
        let b = SoftRasterBackend.render(&scene, &settings).unwrap();
        assert_eq!(a.rgb, b.rgb);
        let mean: f64 = a.rgb.iter().map(|&v| v as f64).sum::<f64>() / a.rgb.len() as f64;
        assert!(mean > 15.0 && mean < 245.0, "soft raster mean {mean}");
    }

    #[test]
    fn phase4_physical_sky_volumetric_fog_dispersion_and_restir_render() {
        let src = r#"
            render { width 64; height 48; samples 8; seed 17; restir true; }
            camera main { pos [0, 1.4, 4.2]; target [0, 0.5, 0]; fov 42; }
            material crystal {
                base [0.95, 0.98, 1.0];
                roughness 0.03;
                ior 1.52;
                transmission 0.96;
                dispersion 0.6;
            }
            material floor_m { base [0.7, 0.7, 0.72]; roughness 0.8; }
            part "floor" { mesh plane 12; material floor_m; }
            part "prism" { mesh sphere 0.55; material crystal; pos [0, 0.6, 0]; }
            light l1 { type point; pos [-2, 2.5, 1]; power 40; }
            light l2 { type point; pos [2, 2.5, 1]; power 40; }
            environment { sky true; sun_direction [0.4, 0.6, 0.3]; turbidity 2.5; fog_density 0.03; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        let a = CpuPathTracer.render(&scene, &scene.render).unwrap();
        let b = CpuPathTracer.render(&scene, &scene.render).unwrap();
        assert_eq!(a.rgb, b.rgb);
        let mean: f64 = a.rgb.iter().map(|&v| v as f64).sum::<f64>() / a.rgb.len() as f64;
        assert!(mean > 20.0 && mean < 250.0, "phase4 mean {mean}");
    }

    #[test]
    fn atrous_denoiser_improves_psnr_against_reference() {
        let cornell_src = include_str!("../../../examples/cornell.umbra");
        let doc = umbra_dsl::parse(cornell_src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let scene = compile(&graph).unwrap();

        let mut base = scene.render.clone();
        base.width = 96;
        base.height = 54;
        base.seed = 42;

        let mut s_noisy = base.clone();
        s_noisy.samples = 8;
        s_noisy.denoise = false;
        let noisy = CpuPathTracer.render(&scene, &s_noisy).unwrap();

        let mut s_den = base.clone();
        s_den.samples = 8;
        s_den.denoise = true;
        let denoised = CpuPathTracer.render(&scene, &s_den).unwrap();

        let mut s_ref = base;
        s_ref.samples = 128;
        s_ref.denoise = false;
        let reference = CpuPathTracer.render(&scene, &s_ref).unwrap();

        let psnr = |img: &[u8]| -> f64 {
            let mse = img
                .iter()
                .zip(&reference.rgb)
                .map(|(&a, &b)| {
                    let d = a as f64 - b as f64;
                    d * d
                })
                .sum::<f64>()
                / reference.rgb.len() as f64;
            10.0 * (255.0_f64 * 255.0_f64 / mse.max(1e-9)).log10()
        };

        let p_noisy = psnr(&noisy.rgb);
        let p_den = psnr(&denoised.rgb);
        assert!(
            p_den > p_noisy + 2.0,
            "expected À-Trous denoiser to raise PSNR: noisy={p_noisy:.2}dB, denoised={p_den:.2}dB"
        );
    }

    #[test]
    fn opacity_stochastic_cutout_reveals_background_and_softens_shadow() {
        let make = |opacity: f32| {
            let src = format!(
                r#"
                render {{ width 32; height 24; samples 16; seed 9; }}
                camera main {{ pos [0, 0.5, 3.0]; target [0, 0.5, 0]; fov 45; }}
                material veil {{ base [0.05, 0.05, 0.05]; opacity {opacity}; }}
                material bright {{ base [0.95, 0.95, 0.95]; emission [0.9, 0.9, 0.9]; emission_strength 2.0; }}
                part screen {{ mesh box 4 4 0.1; material veil; pos [0, 0.5, 1.0]; }}
                part back {{ mesh box 4 4 0.1; material bright; pos [0, 0.5, -1.0]; }}
                environment {{ color [0.4, 0.4, 0.4]; strength 1.0; }}
                "#
            );
            let doc = umbra_dsl::parse(&src).unwrap();
            let (graph, _) = build_from_document(&doc);
            let scene = compile(&graph).unwrap();
            let fb = CpuPathTracer.render(&scene, &scene.render).unwrap();
            fb.rgb.iter().map(|&v| v as f64).sum::<f64>() / fb.rgb.len() as f64
        };
        let opaque_mean = make(1.0);
        let semi_mean = make(0.25);
        assert!(
            semi_mean > opaque_mean + 60.0,
            "expected partial opacity to reveal emissive backdrop: opaque={opaque_mean:.1}, semi={semi_mean:.1}"
        );
    }

    #[test]
    fn fog_with_emissive_sphere_does_not_explode() {
        let src = r#"
            render { width 48; height 32; samples 4; seed 7; }
            camera main { pos [0, 1.5, 5.0]; target [0, 1.0, 0]; fov 45; }
            material glow { base [0.2, 0.8, 1.0]; emission [0.2, 0.8, 1.0]; emission_strength 3.0; }
            part core { mesh sphere 0.45; material glow; pos [0, 1.0, 0]; }
            light rim { type directional; direction [-0.5, -0.7, -0.5]; power 3.0; }
            environment { color [0.02, 0.03, 0.06]; strength 1.0; fog_density 0.025; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, _) = build_from_document(&doc);
        let scene = compile(&graph).unwrap();
        let fb = CpuPathTracer.render(&scene, &scene.render).unwrap();
        let mean: f64 = fb.rgb.iter().map(|&v| v as f64).sum::<f64>() / fb.rgb.len() as f64;
        assert!(
            mean > 5.0 && mean < 180.0,
            "fog with multi-tri emitter should remain bounded, got mean={mean:.1}"
        );
    }
}
