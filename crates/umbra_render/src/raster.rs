use rayon::prelude::*;
use umbra_math::{Aabb, Mat4, Vec3};
use umbra_scene::{CompiledScene, LightKind, RenderSettings};

use crate::{
    d_ggx, f_schlick, g_smith, sample_surface, to_byte, tonemap, Framebuffer, RenderBackend,
    RenderError,
};

/// Pure headless, deterministic CPU PBR raster renderer with directional shadow mapping and multi-light shading.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftRasterBackend;

#[derive(Clone, Copy)]
struct FragVert {
    clip: [f32; 4],
    world_pos: Vec3,
    normal: Vec3,
}

struct ShadowMap {
    size: usize,
    depths: Vec<f32>,
    view_proj: Mat4,
    light_dir: Vec3,
    light_rad: Vec3,
}

struct ProjTri {
    ti: usize,
    world_pos: [Vec3; 3],
    normals: [Vec3; 3],
    sx: [f32; 3],
    sy: [f32; 3],
    sz: [f32; 3],
    inv_w: [f32; 3],
    inv_area: f32,
    dw0_dx: f32,
    dw1_dx: f32,
    dw2_dx: f32,
    dz_dx: f32,
    min_x: usize,
    max_x: usize,
}

impl RenderBackend for SoftRasterBackend {
    fn name(&self) -> &'static str {
        "raster"
    }

    fn render(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError> {
        let w = settings.width as usize;
        let h = settings.height as usize;
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(RenderError("invalid render resolution".into()));
        }

        let world_tris = collect_world_tris(scene);
        let shadow = build_shadow_map(scene, &world_tris);
        let aspect = w as f32 / h as f32;
        let vp = camera_view_proj(scene, aspect);

        // Scanline-binned parallel row rasterization: preserves strict triangle order & determinism.
        let bg = scene.environment.color * scene.environment.strength;
        let mut color_buf = vec![bg; w * h];
        let mut depth_buf = vec![1.0f32; w * h];

        let mut proj_tris = Vec::with_capacity(world_tris.len());
        let mut row_bins: Vec<Vec<usize>> = vec![Vec::new(); h];

        for (ti, tri) in world_tris.iter().enumerate() {
            let v0 = project_vert(&vp, tri.v0, tri.n0);
            let v1 = project_vert(&vp, tri.v0 + tri.e1, tri.n1);
            let v2 = project_vert(&vp, tri.v0 + tri.e2, tri.n2);
            if v0.clip[3] <= 1e-4 && v1.clip[3] <= 1e-4 && v2.clip[3] <= 1e-4 {
                continue;
            }
            let Some((sx0, sy0, sz0, inv_w0)) = ndc_to_screen(v0.clip, w, h) else {
                continue;
            };
            let Some((sx1, sy1, sz1, inv_w1)) = ndc_to_screen(v1.clip, w, h) else {
                continue;
            };
            let Some((sx2, sy2, sz2, inv_w2)) = ndc_to_screen(v2.clip, w, h) else {
                continue;
            };
            let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
            if area.abs() < 1e-5 {
                continue;
            }
            let min_y_f = sy0.min(sy1).min(sy2).floor().max(0.0);
            let max_y_f = sy0.max(sy1).max(sy2).ceil().min((h - 1) as f32);
            if max_y_f < min_y_f {
                continue;
            }
            let min_x_f = sx0.min(sx1).min(sx2).floor().max(0.0);
            let max_x_f = sx0.max(sx1).max(sx2).ceil().min((w - 1) as f32);
            if max_x_f < min_x_f {
                continue;
            }
            let min_x = min_x_f as usize;
            let max_x = max_x_f as usize;
            let min_y = min_y_f as usize;
            let max_y = max_y_f as usize;
            let inv_area = 1.0 / area;
            let dw0_dx = (sy2 - sy1) * inv_area;
            let dw1_dx = (sy0 - sy2) * inv_area;
            let dw2_dx = (sy1 - sy0) * inv_area;
            let dz_dx = sz0 * dw0_dx + sz1 * dw1_dx + sz2 * dw2_dx;

            let idx = proj_tris.len();
            proj_tris.push(ProjTri {
                ti,
                world_pos: [v0.world_pos, v1.world_pos, v2.world_pos],
                normals: [v0.normal, v1.normal, v2.normal],
                sx: [sx0, sx1, sx2],
                sy: [sy0, sy1, sy2],
                sz: [sz0, sz1, sz2],
                inv_w: [inv_w0, inv_w1, inv_w2],
                inv_area,
                dw0_dx,
                dw1_dx,
                dw2_dx,
                dz_dx,
                min_x,
                max_x,
            });
            for bin in &mut row_bins[min_y..=max_y] {
                bin.push(idx);
            }
        }

        color_buf
            .par_chunks_mut(w)
            .zip(depth_buf.par_chunks_mut(w))
            .zip(row_bins.par_iter())
            .enumerate()
            .for_each(|(y, ((row_c, row_d), bin))| {
                let py = y as f32 + 0.5;
                for &pi in bin {
                    let pt = &proj_tris[pi];
                    let tri = &world_tris[pt.ti];
                    let px0 = pt.min_x as f32 + 0.5;
                    let mut w0 =
                        edge_fn(pt.sx[1], pt.sy[1], pt.sx[2], pt.sy[2], px0, py) * pt.inv_area;
                    let mut w1 =
                        edge_fn(pt.sx[2], pt.sy[2], pt.sx[0], pt.sy[0], px0, py) * pt.inv_area;
                    let mut w2 =
                        edge_fn(pt.sx[0], pt.sy[0], pt.sx[1], pt.sy[1], px0, py) * pt.inv_area;
                    let mut depth = pt.sz[0] * w0 + pt.sz[1] * w1 + pt.sz[2] * w2;

                    for x in pt.min_x..=pt.max_x {
                        if w0 >= -1e-4
                            && w1 >= -1e-4
                            && w2 >= -1e-4
                            && depth >= 0.0
                            && depth < row_d[x]
                        {
                            let pw = w0 * pt.inv_w[0] + w1 * pt.inv_w[1] + w2 * pt.inv_w[2];
                            if pw > 1e-8 {
                                let inv_pw = 1.0 / pw;
                                let b0 = (w0 * pt.inv_w[0]) * inv_pw;
                                let b1 = (w1 * pt.inv_w[1]) * inv_pw;
                                let b2 = (w2 * pt.inv_w[2]) * inv_pw;
                                let u = b1.clamp(0.0, 1.0);
                                let v = b2.clamp(0.0, 1.0);
                                let p = pt.world_pos[0] * b0
                                    + pt.world_pos[1] * b1
                                    + pt.world_pos[2] * b2;
                                let mut sn =
                                    (pt.normals[0] * b0 + pt.normals[1] * b1 + pt.normals[2] * b2)
                                        .normalize_or(tri.geometric_normal().normalize_or(Vec3::Y));
                                let wo = (scene.camera.pos - p).normalize_or(Vec3::Z);
                                if sn.dot(wo) < 0.0 {
                                    sn = -sn;
                                }
                                let mat = &scene.materials[tri.material_id as usize];
                                let (bsdf, emission, sn, base_c) =
                                    sample_surface(scene, tri, mat, p, u, v, sn, wo);
                                let lit = shade_raster(
                                    scene, &shadow, p, sn, wo, &bsdf, base_c, emission,
                                );
                                row_d[x] = depth;
                                row_c[x] = lit.min(Vec3::splat(16.0));
                            }
                        }
                        w0 += pt.dw0_dx;
                        w1 += pt.dw1_dx;
                        w2 += pt.dw2_dx;
                        depth += pt.dz_dx;
                    }
                }
            });

        let non_finite_pixels = color_buf.iter().filter(|c| !c.is_finite()).count() as u64;
        let exp_scale = 2.0f32.powf(settings.exposure.clamp(-20.0, 20.0));
        let mut rgb = vec![0u8; w * h * 3];
        rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let src = &color_buf[y * w..(y + 1) * w];
            for (x, &c) in src.iter().enumerate() {
                let mapped = tonemap(c * exp_scale, settings.tonemap);
                row[x * 3] = to_byte(mapped.x);
                row[x * 3 + 1] = to_byte(mapped.y);
                row[x * 3 + 2] = to_byte(mapped.z);
            }
        });

        Ok(Framebuffer {
            width: settings.width,
            height: settings.height,
            rgb,
            rays: (w as u64) * (h as u64),
            non_finite_pixels,
        })
    }
}

fn collect_world_tris(scene: &CompiledScene) -> Vec<umbra_scene::Triangle> {
    if !scene.use_tlas && !scene.triangles.is_empty() {
        return scene.triangles.clone();
    }
    let mut tris = Vec::new();
    for inst in &scene.tlas.instances {
        if inst.singular {
            continue;
        }
        let Some(blas) = scene.blases.get(inst.blas_id as usize) else {
            continue;
        };
        for local in &blas.tris {
            let v0 = inst.transform.transform_point(local.v0);
            let e1 = inst.transform.transform_vec(local.e1);
            let e2 = inst.transform.transform_vec(local.e2);
            let area = 0.5 * e1.cross(e2).length();
            if area < 1e-12 {
                continue;
            }
            tris.push(umbra_scene::Triangle {
                v0,
                e1,
                e2,
                n0: inst
                    .normal_matrix
                    .transform_vec(local.n0)
                    .normalize_or(Vec3::Y),
                n1: inst
                    .normal_matrix
                    .transform_vec(local.n1)
                    .normalize_or(Vec3::Y),
                n2: inst
                    .normal_matrix
                    .transform_vec(local.n2)
                    .normalize_or(Vec3::Y),
                uv0: local.uv0,
                uv1: local.uv1,
                uv2: local.uv2,
                material_id: inst.material_id,
                area,
                emissive: inst.emissive,
            });
        }
    }
    tris
}

fn build_shadow_map(scene: &CompiledScene, tris: &[umbra_scene::Triangle]) -> Option<ShadowMap> {
    let mut key_dir = None;
    let mut key_rad = Vec3::ZERO;
    for lt in &scene.lights {
        if let LightKind::Directional { direction, .. } = lt.kind {
            key_dir = Some(direction.normalize_or(-Vec3::Y));
            key_rad = lt.radiance;
            break;
        }
    }
    let light_dir = key_dir?;
    let mut bounds = Aabb::empty();
    for t in tris {
        bounds = bounds
            .expand_point(t.v0)
            .expand_point(t.v0 + t.e1)
            .expand_point(t.v0 + t.e2);
    }
    let center = bounds.center();
    let radius = ((bounds.max - bounds.min).length() * 0.55).max(1.0);
    let forward = light_dir;
    let up_hint = if forward.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let right = forward.cross(up_hint).normalize_or(Vec3::X);
    let up = right.cross(forward).normalize_or(Vec3::Y);
    let eye = center - forward * (radius * 2.0);
    let vp = ortho_view_proj(eye, forward, right, up, radius * 2.2, 0.05, radius * 4.5);

    let size = 256usize;
    let mut depths = vec![1.0f32; size * size];
    for tri in tris {
        let p0 = mul_vec4(&vp, tri.v0);
        let p1 = mul_vec4(&vp, tri.v0 + tri.e1);
        let p2 = mul_vec4(&vp, tri.v0 + tri.e2);
        let sx0 = (p0[0] * 0.5 + 0.5) * size as f32;
        let sy0 = (0.5 - p0[1] * 0.5) * size as f32;
        let sx1 = (p1[0] * 0.5 + 0.5) * size as f32;
        let sy1 = (0.5 - p1[1] * 0.5) * size as f32;
        let sx2 = (p2[0] * 0.5 + 0.5) * size as f32;
        let sy2 = (0.5 - p2[1] * 0.5) * size as f32;
        let area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
        if area.abs() < 1e-5 {
            continue;
        }
        let inv_area = 1.0 / area;
        let dw0_dx = (sy2 - sy1) * inv_area;
        let dw1_dx = (sy0 - sy2) * inv_area;
        let dw2_dx = (sy1 - sy0) * inv_area;
        let dz_dx = p0[2] * dw0_dx + p1[2] * dw1_dx + p2[2] * dw2_dx;
        let min_x = (sx0.min(sx1).min(sx2).floor() as isize).max(0) as usize;
        let max_x = (sx0.max(sx1).max(sx2).ceil() as isize).min(size as isize - 1) as usize;
        let min_y = (sy0.min(sy1).min(sy2).floor() as isize).max(0) as usize;
        let max_y = (sy0.max(sy1).max(sy2).ceil() as isize).min(size as isize - 1) as usize;
        let px0 = min_x as f32 + 0.5;
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            let mut w0 = edge_fn(sx1, sy1, sx2, sy2, px0, py) * inv_area;
            let mut w1 = edge_fn(sx2, sy2, sx0, sy0, px0, py) * inv_area;
            let mut w2 = edge_fn(sx0, sy0, sx1, sy1, px0, py) * inv_area;
            let mut z = p0[2] * w0 + p1[2] * w1 + p2[2] * w2;
            let row = &mut depths[y * size..(y + 1) * size];
            for d_cell in &mut row[min_x..=max_x] {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && z >= 0.0 && z < *d_cell {
                    *d_cell = z;
                }
                w0 += dw0_dx;
                w1 += dw1_dx;
                w2 += dw2_dx;
                z += dz_dx;
            }
        }
    }

    Some(ShadowMap {
        size,
        depths,
        view_proj: vp,
        light_dir,
        light_rad: key_rad,
    })
}

fn sample_shadow_pcf(sm: &ShadowMap, p: Vec3, n: Vec3) -> f32 {
    let biased = p + n * 0.015;
    let c = mul_vec4(&sm.view_proj, biased);
    let u = c[0] * 0.5 + 0.5;
    let v = 0.5 - c[1] * 0.5;
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return 1.0;
    }
    let sx = (u * sm.size as f32) as isize;
    let sy = (v * sm.size as f32) as isize;
    let mut lit = 0.0f32;
    for dy in -1..=1isize {
        let yy = (sy + dy).clamp(0, sm.size as isize - 1) as usize;
        for dx in -1..=1isize {
            let xx = (sx + dx).clamp(0, sm.size as isize - 1) as usize;
            if c[2] - 0.004 <= sm.depths[yy * sm.size + xx] {
                lit += 1.0;
            }
        }
    }
    lit / 9.0
}

#[allow(clippy::too_many_arguments)]
fn shade_raster(
    scene: &CompiledScene,
    shadow: &Option<ShadowMap>,
    p: Vec3,
    n: Vec3,
    wo: Vec3,
    bsdf: &crate::Bsdf,
    base_c: Vec3,
    emission: Vec3,
) -> Vec3 {
    let hemi = 0.5 + 0.5 * n.y;
    let ambient_rad = scene.environment.color.max(Vec3::splat(0.06)) * scene.environment.strength;
    let mut out = emission + base_c * ambient_rad * (0.6 + 0.4 * hemi);

    if let Some(sm) = shadow {
        let wi = -sm.light_dir;
        let cos_i = n.dot(wi).max(0.0);
        if cos_i > 1e-4 {
            let vis = sample_shadow_pcf(sm, p, n);
            out += pbr_direct(n, wo, wi, bsdf) * sm.light_rad * (cos_i * vis);
        }
    }

    for lt in &scene.lights {
        match lt.kind {
            LightKind::Directional { .. } => {
                // Already handled with shadow map when matching primary, add others lightly if multiple.
            }
            LightKind::Point { .. } => {
                let to_l = lt.position - p;
                let d2 = to_l.length_squared().max(1e-4);
                let wi = to_l / d2.sqrt();
                let cos_i = n.dot(wi).max(0.0);
                if cos_i > 1e-4 {
                    out += pbr_direct(n, wo, wi, bsdf) * (lt.radiance * (cos_i / d2));
                }
            }
            LightKind::Area { shape, .. } => {
                let to_l = lt.position - p;
                let d2 = to_l.length_squared().max(0.25);
                let wi = to_l / d2.sqrt();
                let cos_i = n.dot(wi).max(0.0);
                let area = match shape {
                    umbra_scene::AreaShape::Rect { area, .. }
                    | umbra_scene::AreaShape::Disk { area, .. }
                    | umbra_scene::AreaShape::Triangle { area, .. } => area,
                };
                if cos_i > 1e-4 {
                    out += pbr_direct(n, wo, wi, bsdf) * (lt.radiance * (cos_i * area / d2));
                }
            }
        }
    }

    out
}

fn pbr_direct(n: Vec3, wo: Vec3, wi: Vec3, bsdf: &crate::Bsdf) -> Vec3 {
    let cos_o = n.dot(wo).max(1e-4);
    let cos_i = n.dot(wi).max(1e-4);
    let h = (wo + wi).normalize_or(n);
    let cos_h = n.dot(h).max(1e-4);
    let vo_h = wo.dot(h).max(0.0);
    let d = d_ggx(cos_h, bsdf.a2);
    let g = g_smith(cos_o, cos_i, bsdf.alpha);
    let f = f_schlick(vo_h, bsdf.f0);
    let spec = f * (d * g / (4.0 * cos_o * cos_i).max(1e-6));
    let diff = bsdf.kd * (Vec3::ONE - f) * (1.0 / std::f32::consts::PI);
    spec + diff
}

fn project_vert(vp: &Mat4, p: Vec3, n: Vec3) -> FragVert {
    FragVert {
        clip: mul_vec4(vp, p),
        world_pos: p,
        normal: n,
    }
}

fn mul_vec4(m: &Mat4, v: Vec3) -> [f32; 4] {
    [
        m.m[0] * v.x + m.m[4] * v.y + m.m[8] * v.z + m.m[12],
        m.m[1] * v.x + m.m[5] * v.y + m.m[9] * v.z + m.m[13],
        m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z + m.m[14],
        m.m[3] * v.x + m.m[7] * v.y + m.m[11] * v.z + m.m[15],
    ]
}

fn ndc_to_screen(clip: [f32; 4], w: usize, h: usize) -> Option<(f32, f32, f32, f32)> {
    if clip[3] <= 1e-5 {
        return None;
    }
    let inv_w = 1.0 / clip[3];
    let sx = (clip[0] * inv_w * 0.5 + 0.5) * w as f32;
    let sy = (0.5 - clip[1] * inv_w * 0.5) * h as f32;
    let sz = clip[2] * inv_w;
    Some((sx, sy, sz, inv_w))
}

fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

fn camera_view_proj(scene: &CompiledScene, aspect: f32) -> Mat4 {
    let cam = &scene.camera;
    if let Some(ortho) = cam.orthographic_size {
        return ortho_view_proj(
            cam.pos,
            cam.forward,
            cam.right,
            cam.up,
            ortho * aspect,
            0.05,
            500.0,
        );
    }
    let view = Mat4 {
        m: [
            cam.right.x,
            cam.up.x,
            cam.forward.x,
            0.0,
            cam.right.y,
            cam.up.y,
            cam.forward.y,
            0.0,
            cam.right.z,
            cam.up.z,
            cam.forward.z,
            0.0,
            -cam.right.dot(cam.pos),
            -cam.up.dot(cam.pos),
            -cam.forward.dot(cam.pos),
            1.0,
        ],
    };
    let near = 0.05f32;
    let far = 500.0f32;
    let f = 1.0 / (cam.fov_y.to_radians() * 0.5).tan();
    let proj = Mat4 {
        m: [
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            far / (far - near),
            1.0,
            0.0,
            0.0,
            -(near * far) / (far - near),
            0.0,
        ],
    };
    proj * view
}

fn ortho_view_proj(
    pos: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    size: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let view = Mat4 {
        m: [
            right.x,
            up.x,
            forward.x,
            0.0,
            right.y,
            up.y,
            forward.y,
            0.0,
            right.z,
            up.z,
            forward.z,
            0.0,
            -right.dot(pos),
            -up.dot(pos),
            -forward.dot(pos),
            1.0,
        ],
    };
    let half = size * 0.5;
    let proj = Mat4 {
        m: [
            1.0 / half,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0 / half,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0 / (far - near),
            0.0,
            0.0,
            0.0,
            -near / (far - near),
            1.0,
        ],
    };
    proj * view
}
