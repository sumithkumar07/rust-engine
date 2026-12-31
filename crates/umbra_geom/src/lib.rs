#![forbid(unsafe_code)]

pub mod csg;
pub mod modeling;
pub mod repair;
pub mod sdf;

use std::collections::HashMap;

use umbra_dsl::{Diagnostic, Severity, Span};
use umbra_math::{Aabb, Mat3, Mat4, Ray, Vec2, Vec3};

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        for &p in &self.positions {
            b = b.expand_point(p);
        }
        b
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn apply_transform(&mut self, m: umbra_math::Mat4, normal_m: umbra_math::Mat3) {
        for p in &mut self.positions {
            *p = m.transform_point(*p);
        }
        for n in &mut self.normals {
            *n = normal_m.transform_vec(*n).normalize_or(Vec3::Y);
        }
    }

    pub fn add_vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        let id = self.positions.len() as u32;
        self.positions.push(p);
        self.normals.push(n);
        self.uvs.push(uv);
        id
    }

    pub fn add_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    fn add_quad(&mut self, p: [Vec3; 4], n: Vec3) {
        let uv = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let a = self.add_vertex(p[0], n, uv[0]);
        let b = self.add_vertex(p[1], n, uv[1]);
        let c = self.add_vertex(p[2], n, uv[2]);
        let d = self.add_vertex(p[3], n, uv[3]);
        self.add_tri(a, b, c);
        self.add_tri(a, c, d);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Primitive {
    Plane,
    Box,
    Sphere,
    Cylinder,
    Cone,
    Torus,
    Disk,
    Cyclorama,
}

impl Primitive {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "plane" => Some(Self::Plane),
            "box" => Some(Self::Box),
            "sphere" => Some(Self::Sphere),
            "cylinder" => Some(Self::Cylinder),
            "cone" => Some(Self::Cone),
            "torus" => Some(Self::Torus),
            "disk" => Some(Self::Disk),
            "cyclorama" => Some(Self::Cyclorama),
            _ => None,
        }
    }
}

pub fn make_primitive(prim: Primitive, args: &[f32], span: Span) -> Result<Mesh, Diagnostic> {
    match prim {
        Primitive::Plane => {
            let size = expect_arg(args, 0, "size", span)?;
            if size <= 0.0 {
                return Err(Diagnostic::error("DSL004", "plane size must be > 0", span));
            }
            Ok(plane(size))
        }
        Primitive::Box => {
            let (w, h, d) = if args.len() == 1 {
                (args[0], args[0], args[0])
            } else if args.len() >= 3 {
                (args[0], args[1], args[2])
            } else {
                return Err(Diagnostic::error(
                    "DSL004",
                    "box expects <size> or <width> <height> <depth>",
                    span,
                ));
            };
            if w <= 0.0 || h <= 0.0 || d <= 0.0 {
                return Err(Diagnostic::error(
                    "DSL004",
                    "box dimensions must be > 0",
                    span,
                ));
            }
            Ok(box_mesh(w, h, d))
        }
        Primitive::Sphere => {
            let r = expect_arg(args, 0, "radius", span)?;
            if r <= 0.0 {
                return Err(Diagnostic::error(
                    "DSL004",
                    "sphere radius must be > 0",
                    span,
                ));
            }
            Ok(sphere(r, 32, 16))
        }
        Primitive::Cylinder => {
            let r = expect_arg(args, 0, "radius", span)?;
            let h = expect_arg(args, 1, "height", span)?;
            if r <= 0.0 || h <= 0.0 {
                return Err(Diagnostic::error(
                    "DSL004",
                    "cylinder radius and height must be > 0",
                    span,
                ));
            }
            Ok(cylinder(r, h, 32))
        }
        Primitive::Cone => {
            let r = expect_arg(args, 0, "radius", span)?;
            let h = expect_arg(args, 1, "height", span)?;
            if r <= 0.0 || h <= 0.0 {
                return Err(Diagnostic::error(
                    "DSL004",
                    "cone radius and height must be > 0",
                    span,
                ));
            }
            Ok(cone(r, h, 32))
        }
        Primitive::Torus => {
            let major = expect_arg(args, 0, "major_radius", span)?;
            let minor = expect_arg(args, 1, "minor_radius", span)?;
            if major <= 0.0 || minor <= 0.0 {
                return Err(Diagnostic::error("DSL004", "torus radii must be > 0", span));
            }
            Ok(torus(major, minor, 48, 16))
        }
        Primitive::Disk => {
            let r = expect_arg(args, 0, "radius", span)?;
            if r <= 0.0 {
                return Err(Diagnostic::error("DSL004", "disk radius must be > 0", span));
            }
            Ok(disk(r, 32))
        }
        Primitive::Cyclorama => {
            let w = expect_arg(args, 0, "width", span)?;
            let h = args.get(1).copied().unwrap_or(w * 0.5);
            let r = args.get(2).copied().unwrap_or(h * 0.35);
            if w <= 0.0 || h <= 0.0 || r <= 0.0 {
                return Err(Diagnostic::error(
                    "DSL004",
                    "cyclorama width, height, and radius must be > 0",
                    span,
                ));
            }
            Ok(modeling::cyclorama_cove(w, h, r))
        }
    }
}

fn expect_arg(args: &[f32], idx: usize, name: &str, span: Span) -> Result<f32, Diagnostic> {
    args.get(idx).copied().ok_or_else(|| {
        Diagnostic::error(
            "DSL004",
            format!("missing {name} argument for primitive"),
            span,
        )
    })
}

pub fn plane(size: f32) -> Mesh {
    let h = size * 0.5;
    let mut m = Mesh::default();
    m.add_quad(
        [
            Vec3::new(-h, 0.0, -h),
            Vec3::new(-h, 0.0, h),
            Vec3::new(h, 0.0, h),
            Vec3::new(h, 0.0, -h),
        ],
        Vec3::Y,
    );
    m
}

pub fn box_mesh(w: f32, h: f32, d: f32) -> Mesh {
    let (x, y, z) = (w * 0.5, h * 0.5, d * 0.5);
    let mut m = Mesh::default();
    m.add_quad(
        [
            Vec3::new(-x, -y, z),
            Vec3::new(x, -y, z),
            Vec3::new(x, y, z),
            Vec3::new(-x, y, z),
        ],
        Vec3::Z,
    );
    m.add_quad(
        [
            Vec3::new(x, -y, -z),
            Vec3::new(-x, -y, -z),
            Vec3::new(-x, y, -z),
            Vec3::new(x, y, -z),
        ],
        -Vec3::Z,
    );
    m.add_quad(
        [
            Vec3::new(x, -y, z),
            Vec3::new(x, -y, -z),
            Vec3::new(x, y, -z),
            Vec3::new(x, y, z),
        ],
        Vec3::X,
    );
    m.add_quad(
        [
            Vec3::new(-x, -y, -z),
            Vec3::new(-x, -y, z),
            Vec3::new(-x, y, z),
            Vec3::new(-x, y, -z),
        ],
        -Vec3::X,
    );
    m.add_quad(
        [
            Vec3::new(-x, y, z),
            Vec3::new(x, y, z),
            Vec3::new(x, y, -z),
            Vec3::new(-x, y, -z),
        ],
        Vec3::Y,
    );
    m.add_quad(
        [
            Vec3::new(-x, -y, -z),
            Vec3::new(x, -y, -z),
            Vec3::new(x, -y, z),
            Vec3::new(-x, -y, z),
        ],
        -Vec3::Y,
    );
    m
}

pub fn sphere(r: f32, segments: u32, rings: u32) -> Mesh {
    let mut m = Mesh::default();
    let top = m.add_vertex(Vec3::new(0.0, r, 0.0), Vec3::Y, Vec2::new(0.5, 0.0));
    let mut ring_ids = Vec::with_capacity((rings as usize - 1) * segments as usize);
    for j in 1..rings {
        let phi = std::f32::consts::PI * (j as f32) / (rings as f32);
        let sp = phi.sin();
        let cp = phi.cos();
        for i in 0..segments {
            let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
            let n = Vec3::new(sp * theta.cos(), cp, sp * theta.sin());
            ring_ids.push(m.add_vertex(
                n * r,
                n,
                Vec2::new(i as f32 / segments as f32, j as f32 / rings as f32),
            ));
        }
    }
    let bottom = m.add_vertex(Vec3::new(0.0, -r, 0.0), -Vec3::Y, Vec2::new(0.5, 1.0));
    let at =
        |j: usize, i: usize| -> u32 { ring_ids[j * segments as usize + i % segments as usize] };
    for i in 0..segments as usize {
        m.add_tri(top, at(0, i + 1), at(0, i));
    }
    for j in 0..rings as usize - 2 {
        for i in 0..segments as usize {
            let (a, b, c, d) = (at(j, i), at(j, i + 1), at(j + 1, i), at(j + 1, i + 1));
            m.add_tri(a, b, c);
            m.add_tri(b, d, c);
        }
    }
    let last = rings as usize - 2;
    for i in 0..segments as usize {
        m.add_tri(bottom, at(last, i), at(last, i + 1));
    }
    m
}

pub fn cylinder(r: f32, h: f32, segments: u32) -> Mesh {
    let mut m = Mesh::default();
    let half = h * 0.5;
    for i in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
        let n = Vec3::new(theta.cos(), 0.0, theta.sin());
        let p = n * r;
        m.add_vertex(
            Vec3::new(p.x, -half, p.z),
            n,
            Vec2::new(i as f32 / segments as f32, 0.0),
        );
        m.add_vertex(
            Vec3::new(p.x, half, p.z),
            n,
            Vec2::new(i as f32 / segments as f32, 1.0),
        );
    }
    for i in 0..segments {
        let b0 = i * 2;
        let t0 = b0 + 1;
        let b1 = (i + 1) * 2;
        let t1 = b1 + 1;
        m.add_tri(b0, t0, b1);
        m.add_tri(b1, t0, t1);
    }
    let top_center = m.add_vertex(Vec3::new(0.0, half, 0.0), Vec3::Y, Vec2::new(0.5, 0.5));
    let top_start = m.positions.len() as u32;
    for i in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
        m.add_vertex(
            Vec3::new(r * theta.cos(), half, r * theta.sin()),
            Vec3::Y,
            Vec2::new(0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()),
        );
    }
    for i in 0..segments {
        m.add_tri(top_center, top_start + i + 1, top_start + i);
    }
    let bot_center = m.add_vertex(Vec3::new(0.0, -half, 0.0), -Vec3::Y, Vec2::new(0.5, 0.5));
    let bot_start = m.positions.len() as u32;
    for i in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
        m.add_vertex(
            Vec3::new(r * theta.cos(), -half, r * theta.sin()),
            -Vec3::Y,
            Vec2::new(0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()),
        );
    }
    for i in 0..segments {
        m.add_tri(bot_center, bot_start + i, bot_start + i + 1);
    }
    m
}

pub fn cone(r: f32, h: f32, segments: u32) -> Mesh {
    let mut m = Mesh::default();
    let half = h * 0.5;
    let apex = Vec3::new(0.0, half, 0.0);
    let slant = (r * r + h * h).sqrt();
    let base_start = m.positions.len() as u32;
    for i in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
        let c = theta.cos();
        let s = theta.sin();
        let n = Vec3::new(c * h / slant, r / slant, s * h / slant).normalize();
        m.add_vertex(
            Vec3::new(r * c, -half, r * s),
            n,
            Vec2::new(i as f32 / segments as f32, 0.0),
        );
    }
    let apex_id = m.add_vertex(apex, Vec3::Y, Vec2::new(0.5, 1.0));
    for i in 0..segments {
        m.add_tri(base_start + i, apex_id, base_start + i + 1);
    }
    let center = m.add_vertex(Vec3::new(0.0, -half, 0.0), -Vec3::Y, Vec2::new(0.5, 0.5));
    let cap_start = m.positions.len() as u32;
    for i in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
        m.add_vertex(
            Vec3::new(r * theta.cos(), -half, r * theta.sin()),
            -Vec3::Y,
            Vec2::new(0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()),
        );
    }
    for i in 0..segments {
        m.add_tri(center, cap_start + i, cap_start + i + 1);
    }
    m
}

pub fn torus(major: f32, minor: f32, major_seg: u32, minor_seg: u32) -> Mesh {
    let mut m = Mesh::default();
    for i in 0..=major_seg {
        let u = 2.0 * std::f32::consts::PI * (i as f32) / (major_seg as f32);
        let cu = u.cos();
        let su = u.sin();
        for j in 0..=minor_seg {
            let v = 2.0 * std::f32::consts::PI * (j as f32) / (minor_seg as f32);
            let cv = v.cos();
            let sv = v.sin();
            let n = Vec3::new(cv * cu, sv, cv * su);
            let p = Vec3::new(
                (major + minor * cv) * cu,
                minor * sv,
                (major + minor * cv) * su,
            );
            m.add_vertex(
                p,
                n,
                Vec2::new(i as f32 / major_seg as f32, j as f32 / minor_seg as f32),
            );
        }
    }
    let stride = minor_seg + 1;
    for i in 0..major_seg {
        for j in 0..minor_seg {
            let a = i * stride + j;
            let b = a + 1;
            let c = (i + 1) * stride + j;
            let d = c + 1;
            m.add_tri(a, b, c);
            m.add_tri(b, d, c);
        }
    }
    m
}

pub fn disk(r: f32, segments: u32) -> Mesh {
    let mut m = Mesh::default();
    let center = m.add_vertex(Vec3::ZERO, Vec3::Y, Vec2::new(0.5, 0.5));
    let start = m.positions.len() as u32;
    for i in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * (i as f32) / (segments as f32);
        m.add_vertex(
            Vec3::new(r * theta.cos(), 0.0, r * theta.sin()),
            Vec3::Y,
            Vec2::new(0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()),
        );
    }
    for i in 0..segments {
        m.add_tri(center, start + i + 1, start + i);
    }
    m
}

pub fn validate_mesh(mesh: &Mesh, label: &str, span: Span, expect_closed: bool) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let mut push = |code: &'static str, severity: Severity, msg: String, hint: &str| {
        out.push(Diagnostic {
            code,
            severity,
            message: format!("{label}: {msg}"),
            span,
            hint: Some(hint.to_string()),
        });
    };

    for (i, &p) in mesh.positions.iter().enumerate() {
        if !p.is_finite() {
            push(
                "GEO001",
                Severity::Error,
                format!("non-finite position at vertex {i}"),
                "check transform scale and primitive arguments",
            );
            break;
        }
    }
    for (i, &n) in mesh.normals.iter().enumerate() {
        if !n.is_finite() {
            push(
                "GEO001",
                Severity::Error,
                format!("non-finite normal at vertex {i}"),
                "check transform scale",
            );
            break;
        }
    }
    if mesh.positions.len() != mesh.normals.len() || mesh.positions.len() != mesh.uvs.len() {
        push(
            "GEO001",
            Severity::Error,
            "mismatched vertex attribute lengths".into(),
            "regenerate the mesh",
        );
    }

    let mut degenerate = 0usize;
    let mut flipped = 0usize;
    let mut oob = 0usize;
    let mut edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut used = vec![false; mesh.positions.len()];
    let mut weld: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let quant = |i: usize| -> (i32, i32, i32) {
        let p = mesh.positions[i];
        (
            (p.x * 1e5).round() as i32,
            (p.y * 1e5).round() as i32,
            (p.z * 1e5).round() as i32,
        )
    };
    let mut welded_id = |i: usize| -> u32 {
        let k = quant(i);
        let next = weld.len() as u32;
        *weld.entry(k).or_insert(next)
    };

    for tri in mesh.indices.as_chunks::<3>().0 {
        if tri.iter().any(|&i| i as usize >= mesh.positions.len()) {
            oob += 1;
            continue;
        }
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        used[a as usize] = true;
        used[b as usize] = true;
        used[c as usize] = true;
        let (p0, p1, p2) = (
            mesh.positions[a as usize],
            mesh.positions[b as usize],
            mesh.positions[c as usize],
        );
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let gn = e1.cross(e2);
        if gn.length_squared() < 1e-14 {
            degenerate += 1;
            continue;
        }
        let avg_n = [a, b, c]
            .iter()
            .filter_map(|&i| mesh.normals.get(i as usize).copied())
            .fold(Vec3::ZERO, |acc, n| acc + n);
        if avg_n.dot(gn) < -1e-6 {
            flipped += 1;
        }
        let (wa, wb, wc) = (
            welded_id(a as usize),
            welded_id(b as usize),
            welded_id(c as usize),
        );
        let key = |u: u32, v: u32| -> (u32, u32) {
            if u < v {
                (u, v)
            } else {
                (v, u)
            }
        };
        *edges.entry(key(wa, wb)).or_insert(0) += 1;
        *edges.entry(key(wb, wc)).or_insert(0) += 1;
        *edges.entry(key(wc, wa)).or_insert(0) += 1;
    }

    if oob > 0 {
        push(
            "GEO003",
            Severity::Error,
            format!("{oob} triangles with out-of-range indices"),
            "check mesh generation",
        );
    }
    if degenerate > 0 {
        push(
            "GEO002",
            Severity::Error,
            format!("{degenerate} degenerate triangles (zero area)"),
            "check primitive dimensions for zero scale",
        );
    }
    if flipped > 0 {
        push(
            "GEO006",
            Severity::Warning,
            format!("{flipped} triangles with inverted shading normals"),
            "check winding order and negative scale",
        );
    }
    let open = edges.values().filter(|&&c| c == 1).count();
    let non_manifold = edges.values().filter(|&&c| c > 2).count();
    if non_manifold > 0 {
        push(
            "GEO004",
            Severity::Error,
            format!("{non_manifold} non-manifold edges"),
            "mesh is not watertight",
        );
    }
    if open > 0 && expect_closed {
        push(
            "GEO004",
            Severity::Error,
            format!("{open} open boundary edges"),
            "closed solids require all edges shared by exactly two triangles",
        );
    }
    let loose = used.iter().filter(|&&u| !u).count();
    if loose > 0 {
        push(
            "GEO005",
            Severity::Warning,
            format!("{loose} loose vertices"),
            "no triangle references these vertices",
        );
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub v0: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub n0: Vec3,
    pub n1: Vec3,
    pub n2: Vec3,
    pub uv0: Vec2,
    pub uv1: Vec2,
    pub uv2: Vec2,
    pub material_id: u32,
    pub area: f32,
    pub emissive: bool,
}

impl Triangle {
    pub fn geometric_normal(&self) -> Vec3 {
        self.e1.cross(self.e2)
    }

    pub fn intersect(&self, ray: Ray, t_max: f32) -> Option<(f32, f32, f32)> {
        let pvec = ray.dir.cross(self.e2);
        let det = self.e1.dot(pvec);
        if det.abs() < 1e-10 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = ray.origin - self.v0;
        let u = tvec.dot(pvec) * inv_det;
        if u < 0.0 || u > 1.0 {
            return None;
        }
        let qvec = tvec.cross(self.e1);
        let v = ray.dir.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = self.e2.dot(qvec) * inv_det;
        if t > 1e-4 && t < t_max {
            Some((t, u, v))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    left_first: u32,
    count: u32,
}

#[derive(Clone, Debug)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_id: u32,
}

const LEAF_SIZE: usize = 4;
const BINS: usize = 12;

#[derive(Clone, Copy, Debug)]
pub struct BvhNodeView {
    pub bounds: Aabb,
    pub left_first: u32,
    pub count: u32,
}

impl Bvh {
    pub fn build(tris: &[Triangle]) -> Self {
        let item_bounds: Vec<Aabb> = tris
            .iter()
            .map(|t| {
                Aabb::from_point(t.v0)
                    .expand_point(t.v0 + t.e1)
                    .expand_point(t.v0 + t.e2)
            })
            .collect();
        let (nodes, order) = build_bvh_from_bounds(&item_bounds, LEAF_SIZE);
        Self { nodes, order }
    }

    pub fn build_aabbs(item_bounds: &[Aabb], leaf_size: usize) -> Self {
        let (nodes, order) = build_bvh_from_bounds(item_bounds, leaf_size.max(1));
        Self { nodes, order }
    }

    pub fn bounds(&self) -> Aabb {
        self.nodes
            .first()
            .map(|n| n.bounds)
            .unwrap_or_else(Aabb::empty)
    }

    pub fn intersect(&self, tris: &[Triangle], ray: Ray, t_max: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Aabb::ray_inv_dir(ray.dir);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        let mut best: Option<Hit> = None;
        let mut limit = t_max;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node
                .bounds
                .intersect_ray_inv(ray.origin, inv_dir, limit)
                .is_none()
            {
                continue;
            }
            if node.count > 0 {
                let start = node.left_first as usize;
                for &tri_id in &self.order[start..start + node.count as usize] {
                    if let Some((t, u, v)) = tris[tri_id as usize].intersect(ray, limit) {
                        limit = t;
                        best = Some(Hit { t, u, v, tri_id });
                    }
                }
            } else {
                let left = node.left_first as usize;
                let right = left + 1;
                let l_hit = self.nodes[left]
                    .bounds
                    .intersect_ray_inv(ray.origin, inv_dir, limit)
                    .map(|x| x.0);
                let r_hit = self.nodes[right]
                    .bounds
                    .intersect_ray_inv(ray.origin, inv_dir, limit)
                    .map(|x| x.0);
                if sp + 2 < stack.len() {
                    match (l_hit, r_hit) {
                        (Some(tl), Some(tr)) => {
                            if tl <= tr {
                                stack[sp] = right as u32;
                                stack[sp + 1] = left as u32;
                            } else {
                                stack[sp] = left as u32;
                                stack[sp + 1] = right as u32;
                            }
                            sp += 2;
                        }
                        (Some(_), None) => {
                            stack[sp] = left as u32;
                            sp += 1;
                        }
                        (None, Some(_)) => {
                            stack[sp] = right as u32;
                            sp += 1;
                        }
                        (None, None) => {}
                    }
                }
            }
        }
        best
    }

    pub fn intersect_any(&self, tris: &[Triangle], ray: Ray, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = Aabb::ray_inv_dir(ray.dir);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node
                .bounds
                .intersect_ray_inv(ray.origin, inv_dir, t_max)
                .is_none()
            {
                continue;
            }
            if node.count > 0 {
                let start = node.left_first as usize;
                for &tri_id in &self.order[start..start + node.count as usize] {
                    if tris[tri_id as usize].intersect(ray, t_max).is_some() {
                        return true;
                    }
                }
            } else if sp + 2 < stack.len() {
                let left = node.left_first;
                stack[sp] = left;
                stack[sp + 1] = left + 1;
                sp += 2;
            }
        }
        false
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn nodes_view(&self) -> Vec<BvhNodeView> {
        self.nodes
            .iter()
            .map(|n| BvhNodeView {
                bounds: n.bounds,
                left_first: n.left_first,
                count: n.count,
            })
            .collect()
    }

    pub fn order(&self) -> &[u32] {
        &self.order
    }
}

fn build_bvh_from_bounds(item_bounds: &[Aabb], leaf_size: usize) -> (Vec<BvhNode>, Vec<u32>) {
    let mut order: Vec<u32> = (0..item_bounds.len() as u32).collect();
    let mut nodes = Vec::new();
    if !item_bounds.is_empty() {
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            left_first: 0,
            count: 0,
        });
        build_range_bounds(
            item_bounds,
            &mut order,
            0,
            item_bounds.len(),
            0,
            leaf_size,
            &mut nodes,
            0,
        );
    }
    (nodes, order)
}

#[allow(clippy::too_many_arguments)]
fn build_range_bounds(
    item_bounds: &[Aabb],
    order: &mut [u32],
    start: usize,
    end: usize,
    depth: usize,
    leaf_size: usize,
    nodes: &mut Vec<BvhNode>,
    slot: u32,
) {
    let mut bounds = Aabb::empty();
    let mut centroids = Aabb::empty();
    for &idx in &order[start..end] {
        let tb = item_bounds[idx as usize];
        bounds = bounds.union(tb);
        centroids = centroids.expand_point(tb.center());
    }
    let count = end - start;
    if count <= leaf_size || depth >= 60 {
        nodes[slot as usize] = BvhNode {
            bounds,
            left_first: start as u32,
            count: count as u32,
        };
        return;
    }

    let axis = centroids.longest_axis();
    let cmin = centroids.min.to_array()[axis];
    let cmax = centroids.max.to_array()[axis];
    let extent = cmax - cmin;
    if extent < 1e-8 {
        nodes[slot as usize] = BvhNode {
            bounds,
            left_first: start as u32,
            count: count as u32,
        };
        return;
    }

    let mut bin_count = [0usize; BINS];
    let mut bin_bounds = [Aabb::empty(); BINS];
    for &idx in &order[start..end] {
        let tb = item_bounds[idx as usize];
        let c = tb.center().to_array()[axis];
        let b = (((c - cmin) / extent) * BINS as f32) as usize;
        let b = b.min(BINS - 1);
        bin_count[b] += 1;
        bin_bounds[b] = bin_bounds[b].union(tb);
    }

    let mut best_cost = f32::INFINITY;
    let mut best_split = 0usize;
    for split in 1..BINS {
        let left_count: usize = bin_count[..split].iter().sum();
        let right_count: usize = bin_count[split..].iter().sum();
        if left_count == 0 || right_count == 0 {
            continue;
        }
        let left_area = bin_bounds[..split]
            .iter()
            .fold(Aabb::empty(), |a, &b| a.union(b))
            .surface_area();
        let right_area = bin_bounds[split..]
            .iter()
            .fold(Aabb::empty(), |a, &b| a.union(b))
            .surface_area();
        let cost = left_count as f32 * left_area + right_count as f32 * right_area;
        if cost < best_cost {
            best_cost = cost;
            best_split = split;
        }
    }

    let split_val = cmin + extent * (best_split as f32 / BINS as f32);
    let mut i = start;
    let mut j = end;
    while i < j {
        let c = item_bounds[order[i] as usize].center().to_array()[axis];
        if c < split_val {
            i += 1;
        } else {
            j -= 1;
            order.swap(i, j);
        }
    }
    let mid = i;
    if mid == start || mid == end {
        nodes[slot as usize] = BvhNode {
            bounds,
            left_first: start as u32,
            count: count as u32,
        };
        return;
    }
    let left_slot = nodes.len() as u32;
    nodes.push(BvhNode {
        bounds: Aabb::empty(),
        left_first: 0,
        count: 0,
    });
    let right_slot = nodes.len() as u32;
    nodes.push(BvhNode {
        bounds: Aabb::empty(),
        left_first: 0,
        count: 0,
    });
    nodes[slot as usize] = BvhNode {
        bounds,
        left_first: left_slot,
        count: 0,
    };
    build_range_bounds(
        item_bounds,
        order,
        start,
        mid,
        depth + 1,
        leaf_size,
        nodes,
        left_slot,
    );
    build_range_bounds(
        item_bounds,
        order,
        mid,
        end,
        depth + 1,
        leaf_size,
        nodes,
        right_slot,
    );
}

#[derive(Clone, Copy, Debug)]
struct Bvh8Node {
    bounds: [Aabb; 8],
    child_or_first: [u32; 8],
    counts: [u32; 8],
    valid: u8,
}

impl Default for Bvh8Node {
    fn default() -> Self {
        Self {
            bounds: [Aabb::empty(); 8],
            child_or_first: [0; 8],
            counts: [0; 8],
            valid: 0,
        }
    }
}

/// Cache-friendly 8-wide BVH collapsed from a binary binned-SAH `Bvh`.
#[derive(Clone, Debug)]
pub struct Bvh8 {
    nodes: Vec<Bvh8Node>,
    order: Vec<u32>,
    bounds: Aabb,
}

impl Bvh8 {
    pub fn from_bvh(bvh: &Bvh) -> Self {
        if bvh.nodes.is_empty() {
            return Self {
                nodes: Vec::new(),
                order: Vec::new(),
                bounds: Aabb::empty(),
            };
        }
        let mut nodes = Vec::new();
        let root_bounds = bvh.nodes[0].bounds;
        if bvh.nodes[0].count > 0 {
            let mut n = Bvh8Node::default();
            n.bounds[0] = bvh.nodes[0].bounds;
            n.child_or_first[0] = bvh.nodes[0].left_first;
            n.counts[0] = bvh.nodes[0].count;
            n.valid = 1;
            nodes.push(n);
        } else {
            Self::collapse(&bvh.nodes, 0, &mut nodes);
        }
        Self {
            nodes,
            order: bvh.order.clone(),
            bounds: root_bounds,
        }
    }

    fn collapse(src: &[BvhNode], root_idx: u32, out: &mut Vec<Bvh8Node>) -> u32 {
        let slot = out.len() as u32;
        out.push(Bvh8Node::default());

        // Greedily expand largest surface-area internal children until up to 8 slots are filled.
        let mut frontier = vec![
            src[root_idx as usize].left_first,
            src[root_idx as usize].left_first + 1,
        ];
        while frontier.len() < 8 {
            let mut best_pos = None;
            let mut best_area = -1.0f32;
            for (pos, &idx) in frontier.iter().enumerate() {
                let n = src[idx as usize];
                if n.count == 0 {
                    let area = n.bounds.surface_area();
                    if area > best_area {
                        best_area = area;
                        best_pos = Some(pos);
                    }
                }
            }
            let Some(pos) = best_pos else {
                break;
            };
            let idx = frontier.swap_remove(pos);
            let left = src[idx as usize].left_first;
            frontier.push(left);
            frontier.push(left + 1);
        }

        let mut node = Bvh8Node {
            valid: frontier.len() as u8,
            ..Default::default()
        };
        for (i, &c_idx) in frontier.iter().enumerate() {
            let cn = src[c_idx as usize];
            node.bounds[i] = cn.bounds;
            if cn.count > 0 {
                node.child_or_first[i] = cn.left_first;
                node.counts[i] = cn.count;
            } else {
                node.child_or_first[i] = Self::collapse(src, c_idx, out);
                node.counts[i] = 0;
            }
        }
        out[slot as usize] = node;
        slot
    }

    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn intersect(&self, tris: &[Triangle], ray: Ray, t_max: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Aabb::ray_inv_dir(ray.dir);
        let mut stack = [0u32; 96];
        let mut sp = 1usize;
        stack[0] = 0;
        let mut best: Option<Hit> = None;
        let mut limit = t_max;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let count = node.valid as usize;
            let mut hits = [(0usize, 0.0f32); 8];
            let mut hit_n = 0usize;
            for (i, b) in node.bounds.iter().enumerate().take(count) {
                if let Some((t_near, _)) = b.intersect_ray_inv(ray.origin, inv_dir, limit) {
                    hits[hit_n] = (i, t_near);
                    hit_n += 1;
                }
            }
            // Sort farthest-first so popping from stack visits nearest children first.
            hits[..hit_n].sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(i, t_near) in &hits[..hit_n] {
                if t_near > limit {
                    continue;
                }
                if node.counts[i] > 0 {
                    let start = node.child_or_first[i] as usize;
                    for &tri_id in &self.order[start..start + node.counts[i] as usize] {
                        if let Some((t, u, v)) = tris[tri_id as usize].intersect(ray, limit) {
                            limit = t;
                            best = Some(Hit { t, u, v, tri_id });
                        }
                    }
                } else if sp < stack.len() {
                    stack[sp] = node.child_or_first[i];
                    sp += 1;
                }
            }
        }
        best
    }

    pub fn intersect_any(&self, tris: &[Triangle], ray: Ray, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = Aabb::ray_inv_dir(ray.dir);
        let mut stack = [0u32; 96];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let count = node.valid as usize;
            for (i, b) in node.bounds.iter().enumerate().take(count) {
                if b.intersect_ray_inv(ray.origin, inv_dir, t_max).is_none() {
                    continue;
                }
                if node.counts[i] > 0 {
                    let start = node.child_or_first[i] as usize;
                    for &tri_id in &self.order[start..start + node.counts[i] as usize] {
                        if tris[tri_id as usize].intersect(ray, t_max).is_some() {
                            return true;
                        }
                    }
                } else if sp < stack.len() {
                    stack[sp] = node.child_or_first[i];
                    sp += 1;
                }
            }
        }
        false
    }
}

/// Bottom-Level Acceleration Structure (local-space mesh triangles + BVH8).
#[derive(Clone, Debug)]
pub struct Blas {
    pub tris: Vec<Triangle>,
    pub bvh8: Bvh8,
    pub bounds: Aabb,
}

impl Blas {
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let mut tris = Vec::with_capacity(mesh.triangle_count());
        let mut bounds = Aabb::empty();
        for c in mesh.indices.as_chunks::<3>().0 {
            let (ia, ib, ic) = (c[0] as usize, c[1] as usize, c[2] as usize);
            let p0 = mesh.positions[ia];
            let p1 = mesh.positions[ib];
            let p2 = mesh.positions[ic];
            let n0 = mesh.normals.get(ia).copied().unwrap_or(Vec3::Y);
            let n1 = mesh.normals.get(ib).copied().unwrap_or(Vec3::Y);
            let n2 = mesh.normals.get(ic).copied().unwrap_or(Vec3::Y);
            let uv0 = mesh.uvs.get(ia).copied().unwrap_or(Vec2::new(0.0, 0.0));
            let uv1 = mesh.uvs.get(ib).copied().unwrap_or(Vec2::new(0.0, 0.0));
            let uv2 = mesh.uvs.get(ic).copied().unwrap_or(Vec2::new(0.0, 0.0));
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let area = 0.5 * e1.cross(e2).length();
            if area < 1e-12 {
                continue;
            }
            bounds = bounds.expand_point(p0).expand_point(p1).expand_point(p2);
            tris.push(Triangle {
                v0: p0,
                e1,
                e2,
                n0,
                n1,
                n2,
                uv0,
                uv1,
                uv2,
                material_id: 0,
                area,
                emissive: false,
            });
        }
        let bvh = Bvh::build(&tris);
        let bvh8 = Bvh8::from_bvh(&bvh);
        Self { tris, bvh8, bounds }
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    pub fn node_count(&self) -> usize {
        self.bvh8.node_count()
    }
}

pub fn world_aabb(local: Aabb, transform: Mat4) -> Aabb {
    if local.min.x > local.max.x {
        return Aabb::empty();
    }
    let xs = [local.min.x, local.max.x];
    let ys = [local.min.y, local.max.y];
    let zs = [local.min.z, local.max.z];
    let mut out = Aabb::empty();
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                out = out.expand_point(transform.transform_point(Vec3::new(x, y, z)));
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct TlasInstance {
    pub blas_id: u32,
    pub material_id: u32,
    pub transform: Mat4,
    pub inv_transform: Mat4,
    pub normal_matrix: Mat3,
    pub world_bounds: Aabb,
    pub emissive: bool,
    pub singular: bool,
    pub emissive_tri_light_ids: Vec<i32>,
}

impl TlasInstance {
    pub fn new(
        blas_id: u32,
        material_id: u32,
        transform: Mat4,
        local_bounds: Aabb,
        emissive: bool,
    ) -> Self {
        let (inv_transform, singular) = match transform.inverse() {
            Some(inv) => (inv, false),
            None => (Mat4::IDENTITY, true),
        };
        let world_bounds = if singular {
            Aabb::empty()
        } else {
            world_aabb(local_bounds, transform)
        };
        Self {
            blas_id,
            material_id,
            transform,
            inv_transform,
            normal_matrix: transform.normal_matrix(),
            world_bounds,
            emissive,
            singular,
            emissive_tri_light_ids: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TlasHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub instance_id: u32,
    pub local_tri_id: u32,
}

/// Top-Level Acceleration Structure over transformed BLAS instances.
#[derive(Clone, Debug, Default)]
pub struct Tlas {
    pub instances: Vec<TlasInstance>,
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
}

impl Tlas {
    pub fn build(instances: Vec<TlasInstance>) -> Self {
        let bounds: Vec<Aabb> = instances.iter().map(|i| i.world_bounds).collect();
        let (nodes, order) = build_bvh_from_bounds(&bounds, 2);
        Self {
            instances,
            nodes,
            order,
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn bounds(&self) -> Aabb {
        self.nodes
            .first()
            .map(|n| n.bounds)
            .unwrap_or_else(Aabb::empty)
    }

    pub fn intersect(&self, blases: &[Blas], ray: Ray, t_max: f32) -> Option<TlasHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Aabb::ray_inv_dir(ray.dir);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        let mut best: Option<TlasHit> = None;
        let mut limit = t_max;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            let Some((t_node, _)) = node.bounds.intersect_ray_inv(ray.origin, inv_dir, limit)
            else {
                continue;
            };
            if t_node > limit {
                continue;
            }
            if node.count > 0 {
                let start = node.left_first as usize;
                for &inst_id in &self.order[start..start + node.count as usize] {
                    let inst = &self.instances[inst_id as usize];
                    if inst.singular
                        || inst
                            .world_bounds
                            .intersect_ray_inv(ray.origin, inv_dir, limit)
                            .is_none()
                    {
                        continue;
                    }
                    let Some(blas) = blases.get(inst.blas_id as usize) else {
                        continue;
                    };
                    if blas.tris.is_empty() {
                        continue;
                    }
                    let local_ray = Ray::new(
                        inst.inv_transform.transform_point(ray.origin),
                        inst.inv_transform.transform_vec(ray.dir),
                    );
                    if let Some(hit) = blas.bvh8.intersect(&blas.tris, local_ray, limit) {
                        limit = hit.t;
                        best = Some(TlasHit {
                            t: hit.t,
                            u: hit.u,
                            v: hit.v,
                            instance_id: inst_id,
                            local_tri_id: hit.tri_id,
                        });
                    }
                }
            } else {
                let left = node.left_first as usize;
                let right = left + 1;
                let l_hit = self.nodes[left]
                    .bounds
                    .intersect_ray_inv(ray.origin, inv_dir, limit)
                    .map(|x| x.0);
                let r_hit = self.nodes[right]
                    .bounds
                    .intersect_ray_inv(ray.origin, inv_dir, limit)
                    .map(|x| x.0);
                if sp + 2 < stack.len() {
                    match (l_hit, r_hit) {
                        (Some(tl), Some(tr)) => {
                            // Push farther first so nearer pops first.
                            if tl <= tr {
                                stack[sp] = right as u32;
                                stack[sp + 1] = left as u32;
                            } else {
                                stack[sp] = left as u32;
                                stack[sp + 1] = right as u32;
                            }
                            sp += 2;
                        }
                        (Some(_), None) => {
                            stack[sp] = left as u32;
                            sp += 1;
                        }
                        (None, Some(_)) => {
                            stack[sp] = right as u32;
                            sp += 1;
                        }
                        (None, None) => {}
                    }
                }
            }
        }
        best
    }

    pub fn intersect_any(&self, blases: &[Blas], ray: Ray, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_dir = Aabb::ray_inv_dir(ray.dir);
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node
                .bounds
                .intersect_ray_inv(ray.origin, inv_dir, t_max)
                .is_none()
            {
                continue;
            }
            if node.count > 0 {
                let start = node.left_first as usize;
                for &inst_id in &self.order[start..start + node.count as usize] {
                    let inst = &self.instances[inst_id as usize];
                    if inst.singular
                        || inst
                            .world_bounds
                            .intersect_ray_inv(ray.origin, inv_dir, t_max)
                            .is_none()
                    {
                        continue;
                    }
                    let Some(blas) = blases.get(inst.blas_id as usize) else {
                        continue;
                    };
                    if blas.tris.is_empty() {
                        continue;
                    }
                    let local_ray = Ray::new(
                        inst.inv_transform.transform_point(ray.origin),
                        inst.inv_transform.transform_vec(ray.dir),
                    );
                    if blas.bvh8.intersect_any(&blas.tris, local_ray, t_max) {
                        return true;
                    }
                }
            } else if sp + 2 < stack.len() {
                let left = node.left_first;
                stack[sp] = left;
                stack[sp + 1] = left + 1;
                sp += 2;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_are_non_empty() {
        let span = Span::default();
        for (prim, args) in [
            (Primitive::Plane, vec![2.0]),
            (Primitive::Box, vec![1.0, 2.0, 3.0]),
            (Primitive::Sphere, vec![1.0]),
            (Primitive::Cylinder, vec![0.5, 2.0]),
            (Primitive::Cone, vec![0.5, 2.0]),
            (Primitive::Torus, vec![1.0, 0.2]),
            (Primitive::Disk, vec![1.0]),
        ] {
            let m = make_primitive(prim, &args, span).unwrap();
            assert!(m.triangle_count() > 0);
            let diags = validate_mesh(&m, "test", span, false);
            assert!(
                diags.iter().all(|d| d.severity != Severity::Error),
                "{prim:?}: {diags:?}"
            );
        }
    }

    #[test]
    fn box_mesh_is_watertight() {
        let m = box_mesh(1.0, 2.0, 3.0);
        let diags = validate_mesh(&m, "box", Span::default(), true);
        assert!(diags.is_empty(), "{diags:?}");
    }

    #[test]
    fn bvh_hits_sphere() {
        let m = sphere(1.0, 16, 8);
        let tris: Vec<Triangle> = m
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| {
                let (p0, p1, p2) = (
                    m.positions[c[0] as usize],
                    m.positions[c[1] as usize],
                    m.positions[c[2] as usize],
                );
                let e1 = p1 - p0;
                let e2 = p2 - p0;
                Triangle {
                    v0: p0,
                    e1,
                    e2,
                    n0: m.normals[c[0] as usize],
                    n1: m.normals[c[1] as usize],
                    n2: m.normals[c[2] as usize],
                    uv0: m.uvs[c[0] as usize],
                    uv1: m.uvs[c[1] as usize],
                    uv2: m.uvs[c[2] as usize],
                    material_id: 0,
                    area: 0.5 * e1.cross(e2).length(),
                    emissive: false,
                }
            })
            .collect();
        let bvh = Bvh::build(&tris);
        let hit = bvh.intersect(&tris, Ray::new(Vec3::new(0.13, 0.07, 5.0), -Vec3::Z), 100.0);
        assert!(hit.is_some());
        assert!((hit.unwrap().t - 4.0).abs() < 0.15);

        let bvh8 = Bvh8::from_bvh(&bvh);
        for ox in [-0.75f32, -0.2, 0.13, 0.45, 1.5] {
            for oy in [-0.6f32, 0.07, 0.4] {
                let r = Ray::new(
                    Vec3::new(ox, oy, 5.0),
                    Vec3::new(-0.04, -0.02, -1.0).normalize(),
                );
                let h2 = bvh.intersect(&tris, r, 100.0);
                let h8 = bvh8.intersect(&tris, r, 100.0);
                assert_eq!(h2.is_some(), h8.is_some());
                if let (Some(a), Some(b)) = (h2, h8) {
                    assert!((a.t - b.t).abs() < 1e-5);
                    assert_eq!(a.tri_id, b.tri_id);
                }
            }
        }
    }

    #[test]
    fn tlas_handles_transformed_and_100_instances() {
        let blas = Blas::from_mesh(&box_mesh(1.0, 1.0, 1.0));
        let mut instances = Vec::with_capacity(101);
        for i in 0..100 {
            let x = (i % 10) as f32 * 2.5;
            let z = (i / 10) as f32 * 2.5;
            let m = Mat4::from_translation(Vec3::new(x, 0.0, z))
                * Mat4::from_euler_xyz_deg(Vec3::new(0.0, (i as f32) * 15.0, 0.0))
                * Mat4::from_scale(Vec3::new(1.0, 2.0, 0.5));
            instances.push(TlasInstance::new(0, i as u32, m, blas.bounds, false));
        }
        // Zero-scale singular instance must not crash or trigger false hits.
        instances.push(TlasInstance::new(
            0,
            999,
            Mat4::from_scale(Vec3::ZERO),
            blas.bounds,
            false,
        ));
        let blases = [blas];
        let tlas = Tlas::build(instances);
        assert!(tlas.node_count() > 1);

        let ray = Ray::new(Vec3::new(5.0, 0.0, -5.0), Vec3::Z);
        let hit = tlas
            .intersect(&blases, ray, 100.0)
            .expect("must hit column x=5");
        assert_eq!(tlas.instances[hit.instance_id as usize].material_id, 2);
    }

    #[test]
    fn modeling_operators_are_manifold_and_valid() {
        let span = Span::default();
        let prof = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 0.4),
            Vec2::new(0.4, 0.4),
            Vec2::new(0.4, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        let ext = modeling::extrude_polygon(&prof, 0.5);
        assert!(ext.triangle_count() >= 12);
        let d_ext = validate_mesh(&ext, "extrude", span, true);
        assert!(d_ext.is_empty(), "{d_ext:?}");

        let lathe_prof = [
            Vec2::new(0.3, 0.0),
            Vec2::new(0.6, 0.2),
            Vec2::new(0.5, 0.8),
            Vec2::new(0.25, 1.0),
        ];
        let lathe = modeling::revolve_profile(&lathe_prof, 16, 360.0);
        assert!(lathe.triangle_count() > 40);
        let d_lathe = validate_mesh(&lathe, "lathe", span, true);
        assert!(d_lathe.is_empty(), "{d_lathe:?}");

        let beveled = modeling::bevel_mesh(&box_mesh(1.0, 1.0, 1.0), 0.1);
        assert!(beveled.triangle_count() > 12);
        let d_bev = validate_mesh(&beveled, "bevel", span, true);
        assert!(d_bev.is_empty(), "{d_bev:?}");

        let mirrored = modeling::mirror_mesh(&ext, Vec3::X);
        assert!(repair::signed_volume(&mirrored) > 0.0);
        let d_mir = validate_mesh(&mirrored, "mirror", span, true);
        assert!(d_mir.is_empty(), "{d_mir:?}");

        let arr = modeling::array_linear(&box_mesh(0.2, 0.2, 0.2), 3, Vec3::new(0.5, 0.0, 0.0));
        assert_eq!(arr.triangle_count(), 36);

        let sub = modeling::subdiv_mesh(&box_mesh(1.0, 1.0, 1.0), 2);
        assert!(sub.triangle_count() >= 192);
        let d_sub = validate_mesh(&sub, "subdiv", span, true);
        assert!(d_sub.is_empty(), "{d_sub:?}");

        let tube = modeling::sweep_spline_tube(
            0.12,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.4, 0.6, 0.2),
                Vec3::new(1.0, 0.9, -0.3),
                Vec3::new(1.5, 0.3, 0.0),
            ],
            20,
            12,
        );
        assert!(tube.triangle_count() > 200);
        let d_tube = validate_mesh(&tube, "tube", span, true);
        assert!(d_tube.is_empty(), "{d_tube:?}");
        assert!(repair::signed_volume(&tube) > 0.0);

        let bent = modeling::bend_mesh(&modeling::taper_mesh(&cylinder(0.3, 2.0, 16), 0.25), 55.0);
        assert!(bent.triangle_count() > 100);
        let d_bent = validate_mesh(&bent, "bent", span, true);
        assert!(d_bent.is_empty(), "{d_bent:?}");

        let cove = modeling::cyclorama_cove(10.0, 5.0, 2.0);
        let d_cove = validate_mesh(&cove, "cyclorama", span, true);
        assert!(d_cove.is_empty(), "{d_cove:?}");
        assert!(repair::signed_volume(&cove) > 0.1);
    }

    #[test]
    fn csg_booleans_and_mesh_repair_are_watertight() {
        let span = Span::default();
        let a = box_mesh(2.0, 2.0, 2.0);
        let mut b = box_mesh(1.0, 3.0, 1.0);
        b.apply_transform(
            Mat4::from_translation(Vec3::new(0.2, 0.0, 0.2)),
            Mat3::IDENTITY,
        );

        for op in [
            csg::CsgOp::Union,
            csg::CsgOp::Subtract,
            csg::CsgOp::Intersect,
        ] {
            let res = csg::csg_op(&a, &b, op);
            assert!(res.triangle_count() > 10, "{op:?} empty");
            let vol = repair::signed_volume(&res);
            assert!(vol > 0.1, "{op:?} invalid signed volume {vol}");
            let diags = repair::validate_mesh_extended(&res, "csg", span, true, true, Some(0.05));
            let errors: Vec<_> = diags
                .iter()
                .filter(|d| d.severity == Severity::Error)
                .collect();
            assert!(errors.is_empty(), "{op:?} errors: {errors:?}");
        }

        // Flip box inside out and split vertices, verify repair_mesh restores outward manifold.
        let mut broken = box_mesh(1.0, 1.0, 1.0);
        for tri in broken.indices.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
        let d_bad = repair::validate_mesh_extended(&broken, "bad", span, true, false, None);
        assert!(d_bad.iter().any(|d| d.code == "GEO010"));

        let fixed = repair::repair_mesh(&broken, 1e-4);
        let d_fixed = repair::validate_mesh_extended(&fixed, "fixed", span, true, true, Some(0.2));
        assert!(d_fixed.is_empty(), "{d_fixed:?}");

        // Thin wall triggers GEO011 warning cleanly.
        let thin = box_mesh(2.0, 0.02, 2.0);
        let d_thin = repair::validate_mesh_extended(&thin, "thin", span, true, false, Some(0.1));
        assert!(d_thin.iter().any(|d| d.code == "GEO011"));

        // Cylinder CSG boolean preserves hard top/bottom cap crease normals while staying manifold.
        let outer = cylinder(1.0, 0.8, 24);
        let inner = cylinder(0.4, 1.4, 24);
        let drilled = csg::csg_op(&outer, &inner, csg::CsgOp::Subtract);
        let d_drilled = validate_mesh(&drilled, "drilled", span, true);
        assert!(d_drilled.is_empty(), "{d_drilled:?}");
        assert!(
            drilled.normals.iter().any(|n| n.y > 0.98),
            "expected preserved flat cap normal near +Y after CSG"
        );
    }
}
