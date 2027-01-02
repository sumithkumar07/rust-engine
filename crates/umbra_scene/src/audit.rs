use std::fmt::Write as _;

use umbra_geom::repair::triangles_intersect;
use umbra_math::{obb_overlap, Aabb, Obb, Ray, Vec3};

use crate::{CompiledScene, Triangle};

#[derive(Clone, Debug)]
pub struct PartAudit {
    pub name: String,
    pub triangles: usize,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub is_ground: bool,
    pub is_emissive: bool,
    pub in_frustum: bool,
    pub visible_rays: usize,
    pub coverage_pct: f32,
}

#[derive(Clone, Debug)]
pub struct SpatialIssue {
    pub kind: &'static str,
    pub severity: &'static str,
    pub parts: Vec<String>,
    pub value: f32,
    pub mtv: Option<[f32; 3]>,
    pub message: String,
    pub hint: String,
}

#[derive(Clone, Debug)]
pub struct SpatialAudit {
    pub parts: Vec<PartAudit>,
    pub issues: Vec<SpatialIssue>,
    pub camera_clearance: f32,
    pub camera_inside_solid: bool,
    pub visible_hero_parts: usize,
    /// Parts eligible for pairwise penetration/near-miss checks.
    pub pair_total_parts: usize,
    /// Candidate pairs actually evaluated after broadphase pruning.
    pub pair_checked: usize,
    /// True when the pair-evaluation budget was exhausted before every
    /// broadphase candidate could be checked (never silent: an
    /// `audit_truncated` issue is also emitted).
    pub audit_truncated: bool,
}

#[derive(Clone, Debug)]
pub struct RenderQualityAudit {
    pub mean_luminance: f32,
    pub luma_p10: f32,
    pub luma_p50: f32,
    pub luma_p99: f32,
    pub black_pct: f32,
    pub blown_pct: f32,
    pub non_finite_pixels: u64,
    pub visible_parts: usize,
    pub strict_passed: bool,
    pub strict_failures: Vec<String>,
}

pub fn audit_scene(scene: &CompiledScene, aspect: f32) -> SpatialAudit {
    let mesh_nodes: Vec<_> = scene
        .instances
        .iter()
        .filter(|n| n.mesh_id.is_some_and(|id| id < scene.blases.len()))
        .collect();

    let count = scene.tlas.instances.len().min(mesh_nodes.len());
    let mut visible_counts = vec![0usize; count];

    const GRID_W: usize = 96;
    const GRID_H: usize = 54;
    let total_rays = (GRID_W * GRID_H) as f32;
    let aspect = aspect.max(0.1);

    for gy in 0..GRID_H {
        let ndc_y = 1.0 - ((gy as f32 + 0.5) / GRID_H as f32) * 2.0;
        for gx in 0..GRID_W {
            let ndc_x = ((gx as f32 + 0.5) / GRID_W as f32) * 2.0 - 1.0;
            let ray = scene.camera.ray(ndc_x, ndc_y, aspect);
            if let Some(hit) = scene.tlas.intersect(&scene.blases, ray, f32::MAX) {
                let id = hit.instance_id as usize;
                if id < visible_counts.len() {
                    visible_counts[id] += 1;
                }
            }
        }
    }

    let mut parts = Vec::with_capacity(count);
    let mut world_bounds_list = Vec::with_capacity(count);
    for idx in 0..count {
        let node = mesh_nodes[idx];
        let inst = &scene.tlas.instances[idx];
        let blas = &scene.blases[inst.blas_id as usize];
        let wb = inst.world_bounds;
        let sz = wb.max - wb.min;
        let is_ground = !inst.singular
            && ((sz.y < 1e-3 && sz.x > 1.5 && sz.z > 1.5)
                || node.name.eq_ignore_ascii_case("floor")
                || node.name.eq_ignore_ascii_case("ground")
                || node.name.eq_ignore_ascii_case("table"));
        let in_frustum = !inst.singular && aabb_in_frustum(scene, wb, aspect);
        let vis = visible_counts[idx];
        parts.push(PartAudit {
            name: node.name.clone(),
            triangles: blas.tris.len(),
            bbox_min: [wb.min.x, wb.min.y, wb.min.z],
            bbox_max: [wb.max.x, wb.max.y, wb.max.z],
            is_ground,
            is_emissive: inst.emissive,
            in_frustum,
            visible_rays: vis,
            coverage_pct: (vis as f32 * 100.0) / total_rays,
        });
        world_bounds_list.push(wb);
    }

    let cam_dirs = [
        scene.camera.forward,
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
    ];
    let mut camera_clearance = f32::MAX;
    for dir in cam_dirs {
        let d = dir.normalize_or(Vec3::Z);
        if let Some(hit) =
            scene
                .tlas
                .intersect(&scene.blases, Ray::new(scene.camera.pos, d), 1000.0)
        {
            camera_clearance = camera_clearance.min(hit.t);
        }
    }
    if camera_clearance == f32::MAX {
        camera_clearance = 1000.0;
    }

    let mut camera_inside_solid = false;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_ground || scene.tlas.instances[idx].singular {
            continue;
        }
        let wb = world_bounds_list[idx];
        let p = scene.camera.pos;
        if p.x >= wb.min.x
            && p.x <= wb.max.x
            && p.y >= wb.min.y
            && p.y <= wb.max.y
            && p.z >= wb.min.z
            && p.z <= wb.max.z
        {
            let inst = &scene.tlas.instances[idx];
            let blas = &scene.blases[inst.blas_id as usize];
            let local_o = inst.inv_transform.transform_point(p);
            let local_d = inst
                .inv_transform
                .transform_vec(Vec3::new(0.37, 0.81, 0.45).normalize());
            let mut hits = 0usize;
            let mut t_cur = 1e-4f32;
            for _ in 0..32 {
                let r = Ray::new(local_o + local_d * t_cur, local_d);
                if let Some(h) = blas.bvh8.intersect(&blas.tris, r, f32::MAX) {
                    hits += 1;
                    t_cur += h.t + 1e-4;
                } else {
                    break;
                }
            }
            if hits % 2 == 1 {
                camera_inside_solid = true;
                break;
            }
        }
    }

    let mut issues = Vec::new();
    if camera_inside_solid {
        issues.push(SpatialIssue {
            kind: "camera_inside_solid",
            severity: "error",
            parts: Vec::new(),
            value: camera_clearance,
            mtv: None,
            message: "active camera position lies inside solid geometry".into(),
            hint: "move camera.pos outside enclosing mesh bounds".into(),
        });
    }

    for part in &parts {
        if !part.in_frustum && !part.is_ground && !part.is_emissive {
            issues.push(SpatialIssue {
                kind: "out_of_view",
                severity: "warning",
                parts: vec![part.name.clone()],
                value: 0.0,
                mtv: None,
                message: format!(
                    "part '{}' lies outside the active camera frustum",
                    part.name
                ),
                hint: "adjust camera pos/target/fov or part position".into(),
            });
        } else if part.in_frustum && part.visible_rays == 0 && !part.is_ground && !part.is_emissive
        {
            issues.push(SpatialIssue {
                kind: "occluded",
                severity: "info",
                parts: vec![part.name.clone()],
                value: 0.0,
                mtv: None,
                message: format!(
                    "part '{}' projects into the camera frustum but was not hit by primary visibility rays",
                    part.name
                ),
                hint: "check if another object occludes it or if it is smaller than 1% of view".into(),
            });
        }
    }

    // Pairwise penetration / near-miss checks. Broadphase: sweep parts
    // sorted by min.x, keeping only those whose x-interval (plus the
    // near-miss margin) can still reach the current part. There is no
    // silent part cap; a generous pair-evaluation budget guards pathological
    // scenes and reports `audit_truncated` instead of skipping quietly.
    const NEAR_MISS_MARGIN: f32 = 0.015;
    const MAX_PAIR_EVALUATIONS: usize = 2_000_000;
    let eligible: Vec<usize> = (0..count)
        .filter(|&i| !parts[i].is_ground && !scene.tlas.instances[i].singular)
        .collect();
    let pair_total_parts = eligible.len();
    let mut sweep: Vec<usize> = eligible.clone();
    sweep.sort_by(|&a, &b| {
        world_bounds_list[a]
            .min
            .x
            .total_cmp(&world_bounds_list[b].min.x)
            .then(a.cmp(&b))
    });
    let mut candidate_pairs: Vec<(usize, usize)> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    for &idx in &sweep {
        let min_x = world_bounds_list[idx].min.x;
        active.retain(|&a| world_bounds_list[a].max.x + NEAR_MISS_MARGIN >= min_x);
        for &a in &active {
            candidate_pairs.push((a.min(idx), a.max(idx)));
        }
        active.push(idx);
    }
    // Deterministic issue order regardless of sweep order.
    candidate_pairs.sort_unstable();
    candidate_pairs.dedup();
    let audit_truncated = candidate_pairs.len() > MAX_PAIR_EVALUATIONS;
    if audit_truncated {
        candidate_pairs.truncate(MAX_PAIR_EVALUATIONS);
    }
    let pair_checked = candidate_pairs.len();
    if audit_truncated {
        issues.push(SpatialIssue {
            kind: "audit_truncated",
            severity: "warning",
            parts: Vec::new(),
            value: pair_total_parts as f32,
            mtv: None,
            message: format!(
                "spatial audit pair budget exhausted: checked {pair_checked} candidate pairs across {pair_total_parts} parts; remaining pairs were not penetration-checked"
            ),
            hint: "split the scene into assemblies or reduce part count for a complete audit"
                .into(),
        });
    }
    let mut world_tri_cache: Vec<Option<Vec<Triangle>>> = vec![None; count];
    for (i, j) in candidate_pairs {
        let a = world_bounds_list[i];
        let b = world_bounds_list[j];
        let ov_x = a.max.x.min(b.max.x) - a.min.x.max(b.min.x);
        let ov_y = a.max.y.min(b.max.y) - a.min.y.max(b.min.y);
        let ov_z = a.max.z.min(b.max.z) - a.min.z.max(b.min.z);

        if ov_x > 0.002 && ov_y > 0.002 && ov_z > 0.002 {
            let inter = Aabb {
                min: Vec3::new(
                    a.min.x.max(b.min.x),
                    a.min.y.max(b.min.y),
                    a.min.z.max(b.min.z),
                ),
                max: Vec3::new(
                    a.max.x.min(b.max.x),
                    a.max.y.min(b.max.y),
                    a.max.z.min(b.max.z),
                ),
            };
            if world_tri_cache[i].is_none() {
                world_tri_cache[i] = Some(extract_world_tris(scene, i));
            }
            if world_tri_cache[j].is_none() {
                world_tri_cache[j] = Some(extract_world_tris(scene, j));
            }
            let ta = world_tri_cache[i].as_deref().unwrap_or(&[]);
            let tb = world_tri_cache[j].as_deref().unwrap_or(&[]);
            if narrowphase_pierce(ta, tb, inter) {
                // Rotation-aware OBB MTV; AABB MTV only as degenerate fallback.
                let (depth, mtv) =
                    obb_mtv(scene, i, j).unwrap_or_else(|| min_overlap_mtv(a, b, ov_x, ov_y, ov_z));
                issues.push(SpatialIssue {
                    kind: "penetration",
                    severity: "warning",
                    parts: vec![parts[i].name.clone(), parts[j].name.clone()],
                    value: depth,
                    mtv: Some(mtv),
                    message: format!(
                        "'{}' intersects '{}' (penetration {depth:.4}m, MTV=[{:.4}, {:.4}, {:.4}])",
                        parts[i].name, parts[j].name, mtv[0], mtv[1], mtv[2]
                    ),
                    hint: "separate parts along the MTV or combine them with CSG union/subtract"
                        .into(),
                });
            }
        } else {
            let gx = (a.min.x.max(b.min.x) - a.max.x.min(b.max.x)).max(0.0);
            let gy = (a.min.y.max(b.min.y) - a.max.y.min(b.max.y)).max(0.0);
            let gz = (a.min.z.max(b.min.z) - a.max.z.min(b.max.z)).max(0.0);
            let gap = (gx * gx + gy * gy + gz * gz).sqrt();
            if gap > 0.0005 && gap < NEAR_MISS_MARGIN {
                issues.push(SpatialIssue {
                    kind: "near_miss",
                    severity: "warning",
                    parts: vec![parts[i].name.clone(), parts[j].name.clone()],
                    value: gap,
                    mtv: None,
                    message: format!(
                        "'{}' and '{}' nearly touch (gap {gap:.4}m)",
                        parts[i].name, parts[j].name
                    ),
                    hint: "overlap slightly and CSG union if intended as one solid, or widen the clearance"
                        .into(),
                });
            }
        }
    }

    let ground_y = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_ground)
        .map(|(i, _)| world_bounds_list[i].max.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let support_floor = if ground_y.is_finite() {
        ground_y
    } else if scene.bounds.min.y.is_finite() {
        scene.bounds.min.y
    } else {
        0.0
    };

    for i in 0..count {
        if parts[i].is_ground || parts[i].is_emissive || scene.tlas.instances[i].singular {
            continue;
        }
        let a = world_bounds_list[i];
        if a.min.y <= support_floor + 0.02 {
            continue;
        }
        let supported = (0..count).any(|j| {
            if i == j || scene.tlas.instances[j].singular {
                return false;
            }
            let b = world_bounds_list[j];
            let xz_ov = a.max.x.min(b.max.x) > a.min.x.max(b.min.x) - 0.005
                && a.max.z.min(b.max.z) > a.min.z.max(b.min.z) - 0.005;
            xz_ov && b.min.y <= a.min.y + 0.02 && b.max.y >= a.min.y - 0.02
        });
        if !supported {
            let clearance = a.min.y - support_floor;
            issues.push(SpatialIssue {
                kind: "floating",
                severity: "info",
                parts: vec![parts[i].name.clone()],
                value: clearance,
                mtv: None,
                message: format!(
                    "part '{}' floats {clearance:.4}m above the lowest support surface",
                    parts[i].name
                ),
                hint: "lower pos.y or align onto the supporting surface if unintended".into(),
            });
        }
    }

    let visible_hero_parts = parts
        .iter()
        .filter(|p| !p.is_ground && !p.is_emissive && p.visible_rays > 0)
        .count();

    SpatialAudit {
        parts,
        issues,
        camera_clearance,
        camera_inside_solid,
        visible_hero_parts,
        pair_total_parts,
        pair_checked,
        audit_truncated,
    }
}

pub fn analyze_framebuffer_quality(
    rgb: &[u8],
    width: u32,
    height: u32,
    non_finite_pixels: u64,
    spatial: &SpatialAudit,
) -> RenderQualityAudit {
    let pixel_count = (width as usize) * (height as usize);
    let mut lumas = Vec::with_capacity(pixel_count);
    let mut sum_luma = 0.0f64;
    let mut black = 0usize;
    let mut blown = 0usize;

    for px in rgb.as_chunks::<3>().0.iter().take(pixel_count) {
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lumas.push(y);
        sum_luma += y as f64;
        if y < 0.01 {
            black += 1;
        }
        if r.max(g).max(b) > 0.99 {
            blown += 1;
        }
    }

    lumas.sort_by(f32::total_cmp);
    let pct = |q: f32| -> f32 {
        if lumas.is_empty() {
            0.0
        } else {
            let idx = ((lumas.len() - 1) as f32 * q).round() as usize;
            lumas[idx]
        }
    };
    let n = pixel_count.max(1) as f32;
    let mean_luminance = (sum_luma / n as f64) as f32;
    let luma_p10 = pct(0.10);
    let luma_p50 = pct(0.50);
    let luma_p99 = pct(0.99);
    let black_pct = (black as f32 * 100.0) / n;
    let blown_pct = (blown as f32 * 100.0) / n;

    let mut strict_failures = Vec::new();
    if non_finite_pixels > 0 {
        strict_failures.push(format!(
            "render produced {non_finite_pixels} non-finite (NaN/Inf) pixel(s)"
        ));
    }
    if black_pct > 95.0 && luma_p99 < 0.02 {
        strict_failures.push(format!(
            "render is nearly black (black={black_pct:.1}%, p99={luma_p99:.3}); check lights/environment/occlusion"
        ));
    }
    if blown_pct > 80.0 && luma_p10 > 0.85 {
        strict_failures.push(format!(
            "render is blown out (blown={blown_pct:.1}%, p10={luma_p10:.3}); reduce light power/emission"
        ));
    }
    if spatial.camera_inside_solid {
        strict_failures.push("active camera lies inside solid geometry".into());
    }
    let has_hero = spatial.parts.iter().any(|p| !p.is_ground && !p.is_emissive);
    if has_hero && spatial.visible_hero_parts == 0 {
        strict_failures.push("no non-ground geometry is visible in the camera view".into());
    }

    RenderQualityAudit {
        mean_luminance,
        luma_p10,
        luma_p50,
        luma_p99,
        black_pct,
        blown_pct,
        non_finite_pixels,
        visible_parts: spatial.visible_hero_parts,
        strict_passed: strict_failures.is_empty(),
        strict_failures,
    }
}

pub fn format_audit_summary(audit: &SpatialAudit) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "audit: parts={} visible_hero={} camera_clearance={:.3}m issues={}",
        audit.parts.len(),
        audit.visible_hero_parts,
        audit.camera_clearance,
        audit.issues.len()
    );
    for iss in &audit.issues {
        let _ = writeln!(s, "  - [{}|{}] {}", iss.severity, iss.kind, iss.message);
    }
    s
}

fn aabb_in_frustum(scene: &CompiledScene, wb: Aabb, aspect: f32) -> bool {
    let cam = &scene.camera;
    if cam.pos.x >= wb.min.x
        && cam.pos.x <= wb.max.x
        && cam.pos.y >= wb.min.y
        && cam.pos.y <= wb.max.y
        && cam.pos.z >= wb.min.z
        && cam.pos.z <= wb.max.z
    {
        return true;
    }
    let (half_x, half_y, ortho) = match cam.orthographic_size {
        Some(size) => (size * 0.5 * aspect, size * 0.5, true),
        None => {
            let hy = (cam.fov_y.to_radians() * 0.5).tan().max(1e-4);
            (hy * aspect, hy, false)
        }
    };
    let xs = [wb.min.x, (wb.min.x + wb.max.x) * 0.5, wb.max.x];
    let ys = [wb.min.y, (wb.min.y + wb.max.y) * 0.5, wb.max.y];
    let zs = [wb.min.z, (wb.min.z + wb.max.z) * 0.5, wb.max.z];
    let mut min_nx = f32::INFINITY;
    let mut max_nx = f32::NEG_INFINITY;
    let mut min_ny = f32::INFINITY;
    let mut max_ny = f32::NEG_INFINITY;
    let mut any_in_front = false;

    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let d = Vec3::new(x, y, z) - cam.pos;
                let fwd = d.dot(cam.forward);
                if fwd <= 0.01 {
                    continue;
                }
                any_in_front = true;
                let rx = d.dot(cam.right);
                let ry = d.dot(cam.up);
                let (nx, ny) = if ortho {
                    (rx / half_x, ry / half_y)
                } else {
                    (rx / (fwd * half_x), ry / (fwd * half_y))
                };
                min_nx = min_nx.min(nx);
                max_nx = max_nx.max(nx);
                min_ny = min_ny.min(ny);
                max_ny = max_ny.max(ny);
            }
        }
    }
    any_in_front && max_nx >= -1.02 && min_nx <= 1.02 && max_ny >= -1.02 && min_ny <= 1.02
}

fn extract_world_tris(scene: &CompiledScene, idx: usize) -> Vec<Triangle> {
    let inst = &scene.tlas.instances[idx];
    let blas = &scene.blases[inst.blas_id as usize];
    blas.tris
        .iter()
        .map(|lt| {
            let v0 = inst.transform.transform_point(lt.v0);
            let e1 = inst.transform.transform_vec(lt.e1);
            let e2 = inst.transform.transform_vec(lt.e2);
            Triangle {
                v0,
                e1,
                e2,
                n0: lt.n0,
                n1: lt.n1,
                n2: lt.n2,
                uv0: lt.uv0,
                uv1: lt.uv1,
                uv2: lt.uv2,
                material_id: lt.material_id,
                area: 0.5 * e1.cross(e2).length(),
                emissive: lt.emissive,
            }
        })
        .collect()
}

fn tri_bounds(t: &Triangle) -> Aabb {
    Aabb::from_point(t.v0)
        .expand_point(t.v0 + t.e1)
        .expand_point(t.v0 + t.e2)
}

fn aabb_hits_aabb(a: Aabb, b: Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

fn narrowphase_pierce(ta: &[Triangle], tb: &[Triangle], inter: Aabb) -> bool {
    let sub_a: Vec<&Triangle> = ta
        .iter()
        .filter(|t| aabb_hits_aabb(tri_bounds(t), inter))
        .take(512)
        .collect();
    let sub_b: Vec<&Triangle> = tb
        .iter()
        .filter(|t| aabb_hits_aabb(tri_bounds(t), inter))
        .take(512)
        .collect();
    for a in &sub_a {
        let ba = tri_bounds(a);
        for b in &sub_b {
            if aabb_hits_aabb(ba, tri_bounds(b)) && triangles_intersect(a, b) {
                return true;
            }
        }
    }
    false
}

fn min_overlap_mtv(a: Aabb, b: Aabb, ov_x: f32, ov_y: f32, ov_z: f32) -> (f32, [f32; 3]) {
    let ca = (a.min + a.max) * 0.5;
    let cb = (b.min + b.max) * 0.5;
    if ov_x <= ov_y && ov_x <= ov_z {
        let s = if ca.x < cb.x { -ov_x } else { ov_x };
        (ov_x, [s, 0.0, 0.0])
    } else if ov_y <= ov_z {
        let s = if ca.y < cb.y { -ov_y } else { ov_y };
        (ov_y, [0.0, s, 0.0])
    } else {
        let s = if ca.z < cb.z { -ov_z } else { ov_z };
        (ov_z, [0.0, 0.0, s])
    }
}

/// OBB for an instance from its world transform + local mesh bounds.
/// Columns carry rotation*scale, so axis length scales the half extents.
fn instance_obb(scene: &CompiledScene, idx: usize) -> Option<Obb> {
    let inst = &scene.tlas.instances[idx];
    let blas = &scene.blases[inst.blas_id as usize];
    let lb = blas.bounds;
    if lb.min.x > lb.max.x {
        return None;
    }
    let local_center = (lb.min + lb.max) * 0.5;
    let local_half = (lb.max - lb.min) * 0.5;
    let m = inst.transform.m;
    let cols = [
        Vec3::new(m[0], m[1], m[2]),
        Vec3::new(m[4], m[5], m[6]),
        Vec3::new(m[8], m[9], m[10]),
    ];
    let mut axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let mut half = [0.0f32; 3];
    let lh = [local_half.x, local_half.y, local_half.z];
    for k in 0..3 {
        let len = cols[k].length();
        if len < 1e-8 {
            return None;
        }
        axes[k] = cols[k] / len;
        half[k] = lh[k] * len;
    }
    Some(Obb {
        center: inst.transform.transform_point(local_center),
        axes,
        half: Vec3::new(half[0], half[1], half[2]),
    })
}

/// Penetration depth + MTV (move part `i` by MTV to separate) from OBB SAT.
fn obb_mtv(scene: &CompiledScene, i: usize, j: usize) -> Option<(f32, [f32; 3])> {
    let a = instance_obb(scene, i)?;
    let b = instance_obb(scene, j)?;
    let (normal, pen) = obb_overlap(&a, &b)?;
    // normal points i -> j; MTV moves i away from j.
    let mtv = normal * -pen;
    Some((pen, [mtv.x, mtv.y, mtv.z]))
}

/// Structured image description for text-only / no-vision agents: what a
/// vision model would report at a glance, computed deterministically from
/// pixels + the spatial audit (no ML, no guessing at semantics).
#[derive(Clone, Debug)]
pub struct ImageDescription {
    /// One-line summary, e.g. "balanced exposure; brightest center;
    /// dominant #3a5f8a; hero 'robot' center, 18.2% of frame".
    pub summary: String,
    /// nearly_black | dark | balanced | bright | blown_out
    pub exposure: &'static str,
    pub mean_luminance: f32,
    /// Mean luminance of each cell of a 3x3 grid, row-major from top-left.
    pub brightness_grid: [f32; 9],
    /// Brightest grid cell: top-left|top|...|bottom-right.
    pub brightest_region: &'static str,
    /// Up to 5 dominant colors as (hex, pct of pixels), quantized 4 bits/ch.
    pub dominant_colors: Vec<(String, f32)>,
    /// Visible parts by coverage: (name, screen region, coverage_pct).
    pub layout: Vec<(String, &'static str, f32)>,
}

const REGION_NAMES: [&str; 9] = [
    "top-left",
    "top",
    "top-right",
    "left",
    "center",
    "right",
    "bottom-left",
    "bottom",
    "bottom-right",
];

pub fn describe_frame(
    scene: &CompiledScene,
    rgb: &[u8],
    width: u32,
    height: u32,
    spatial: &SpatialAudit,
) -> ImageDescription {
    let (w, h) = (width.max(1) as usize, height.max(1) as usize);
    let mut grid_sum = [0.0f64; 9];
    let mut grid_n = [0usize; 9];
    let mut buckets = std::collections::BTreeMap::<(u8, u8, u8), (usize, [u64; 3])>::new();
    let mut total_luma = 0.0f64;
    let mut n = 0usize;
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        if i >= w * h {
            break;
        }
        let (x, y) = (i % w, i / w);
        let cell = (y * 3 / h).min(2) * 3 + (x * 3 / w).min(2);
        let luma =
            0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
        grid_sum[cell] += luma / 255.0;
        grid_n[cell] += 1;
        total_luma += luma / 255.0;
        n += 1;
        let key = (px[0] >> 4, px[1] >> 4, px[2] >> 4);
        let e = buckets.entry(key).or_default();
        e.0 += 1;
        for c in 0..3 {
            e.1[c] += u64::from(px[c]);
        }
    }
    let mean = if n > 0 {
        (total_luma / n as f64) as f32
    } else {
        0.0
    };
    let mut grid = [0.0f32; 9];
    for c in 0..9 {
        if grid_n[c] > 0 {
            grid[c] = (grid_sum[c] / grid_n[c] as f64) as f32;
        }
    }
    let brightest = (0..9)
        .max_by(|&a, &b| grid[a].total_cmp(&grid[b]).then(b.cmp(&a)))
        .unwrap_or(4);
    let exposure = if mean < 0.02 {
        "nearly_black"
    } else if mean < 0.18 {
        "dark"
    } else if mean > 0.92 {
        "blown_out"
    } else if mean > 0.65 {
        "bright"
    } else {
        "balanced"
    };
    let mut colors: Vec<(usize, String)> = buckets
        .values()
        .map(|(count, sum)| {
            let avg = |c: usize| (sum[c] / (*count).max(1) as u64) as u8;
            (
                *count,
                format!("#{:02x}{:02x}{:02x}", avg(0), avg(1), avg(2)),
            )
        })
        .collect();
    colors.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let dominant_colors: Vec<(String, f32)> = colors
        .into_iter()
        .take(5)
        .map(|(count, hex)| (hex, count as f32 * 100.0 / n.max(1) as f32))
        .collect();

    // Layout: project each visible part's bbox center into screen thirds.
    let cam = &scene.camera;
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let tan_hy = (cam.fov_y.to_radians() * 0.5).tan().max(1e-4);
    let mut layout: Vec<(String, &'static str, f32)> = spatial
        .parts
        .iter()
        .filter(|p| p.visible_rays > 0 && !p.is_ground)
        .map(|p| {
            let center = Vec3::new(
                (p.bbox_min[0] + p.bbox_max[0]) * 0.5,
                (p.bbox_min[1] + p.bbox_max[1]) * 0.5,
                (p.bbox_min[2] + p.bbox_max[2]) * 0.5,
            );
            let d = center - cam.pos;
            let fwd = d.dot(cam.forward).max(1e-4);
            let nx = d.dot(cam.right) / (fwd * tan_hy * aspect);
            let ny = d.dot(cam.up) / (fwd * tan_hy);
            let col = if nx < -0.33 {
                0
            } else if nx > 0.33 {
                2
            } else {
                1
            };
            let row = if ny > 0.33 {
                0
            } else if ny < -0.33 {
                2
            } else {
                1
            };
            (p.name.clone(), REGION_NAMES[row * 3 + col], p.coverage_pct)
        })
        .collect();
    layout.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    layout.truncate(12);

    let hero = layout
        .first()
        .map(|(name, region, cov)| format!("; hero '{name}' {region}, {cov:.1}% of frame"))
        .unwrap_or_else(|| "; no hero part visible".to_string());
    let dom = dominant_colors
        .first()
        .map(|(hex, pct)| format!("; dominant {hex} ({pct:.0}%)"))
        .unwrap_or_default();
    let summary = format!(
        "{exposure} exposure (mean luma {mean:.2}); brightest {}{dom}{hero}",
        REGION_NAMES[brightest]
    );
    ImageDescription {
        summary,
        exposure,
        mean_luminance: mean,
        brightness_grid: grid,
        brightest_region: REGION_NAMES[brightest],
        dominant_colors,
        layout,
    }
}
