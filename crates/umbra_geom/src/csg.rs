use umbra_math::{Vec2, Vec3};

use crate::repair::{fix_winding_and_normals, weld_vertices};
use crate::Mesh;

const PLANE_EPS: f32 = 1e-5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsgOp {
    Union,
    Subtract,
    Intersect,
}

impl CsgOp {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "union" => Some(Self::Union),
            "subtract" | "difference" => Some(Self::Subtract),
            "intersect" | "intersection" => Some(Self::Intersect),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct PolyVert {
    pos: Vec3,
    uv: Vec2,
}

#[derive(Clone, Debug)]
struct Polygon {
    verts: Vec<PolyVert>,
    normal: Vec3,
    w: f32,
}

impl Polygon {
    fn from_verts(verts: Vec<PolyVert>) -> Option<Self> {
        if verts.len() < 3 {
            return None;
        }
        let mut normal = Vec3::ZERO;
        for i in 1..(verts.len() - 1) {
            normal += (verts[i].pos - verts[0].pos).cross(verts[i + 1].pos - verts[0].pos);
        }
        let len = normal.length();
        if len < 1e-10 {
            return None;
        }
        let n = normal / len;
        let w = n.dot(verts[0].pos);
        Some(Self {
            verts,
            normal: n,
            w,
        })
    }

    fn invert(&mut self) {
        self.verts.reverse();
        self.normal = -self.normal;
        self.w = -self.w;
    }

    fn split(
        &self,
        plane_n: Vec3,
        plane_w: f32,
        coplanar: Option<&mut Vec<Polygon>>,
        front: &mut Vec<Polygon>,
        back: &mut Vec<Polygon>,
    ) {
        let mut types = Vec::with_capacity(self.verts.len());
        let mut ptype = 0u8;
        for v in &self.verts {
            let t = plane_n.dot(v.pos) - plane_w;
            let c = if t < -PLANE_EPS {
                2
            } else if t > PLANE_EPS {
                1
            } else {
                0
            };
            ptype |= c;
            types.push((c, t));
        }
        match ptype {
            0 => {
                if let Some(c) = coplanar {
                    c.push(self.clone());
                } else if plane_n.dot(self.normal) > 0.0 {
                    front.push(self.clone());
                } else {
                    back.push(self.clone());
                }
            }
            1 => front.push(self.clone()),
            2 => back.push(self.clone()),
            _ => {
                let mut f = Vec::new();
                let mut b = Vec::new();
                let n = self.verts.len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    let (ti, dist_i) = types[i];
                    let (tj, dist_j) = types[j];
                    let vi = &self.verts[i];
                    let vj = &self.verts[j];
                    if ti != 2 {
                        f.push(vi.clone());
                    }
                    if ti != 1 {
                        b.push(vi.clone());
                    }
                    if (ti | tj) == 3 {
                        let denom = (dist_i - dist_j).abs().max(1e-12);
                        let t = (dist_i.abs() / denom).clamp(0.0, 1.0);
                        let pos = vi.pos + (vj.pos - vi.pos) * t;
                        let uv = Vec2::new(
                            vi.uv.x + (vj.uv.x - vi.uv.x) * t,
                            vi.uv.y + (vj.uv.y - vi.uv.y) * t,
                        );
                        let mid = PolyVert { pos, uv };
                        f.push(mid.clone());
                        b.push(mid);
                    }
                }
                if let Some(p) = Polygon::from_verts(f) {
                    front.push(p);
                }
                if let Some(p) = Polygon::from_verts(b) {
                    back.push(p);
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
struct BspNode {
    plane_n: Vec3,
    plane_w: f32,
    has_plane: bool,
    polygons: Vec<Polygon>,
    front: Option<Box<BspNode>>,
    back: Option<Box<BspNode>>,
}

impl BspNode {
    fn from_polygons(polygons: Vec<Polygon>) -> Self {
        let mut node = Self::default();
        node.build(polygons, 0);
        node
    }

    fn build(&mut self, polygons: Vec<Polygon>, depth: usize) {
        if polygons.is_empty() {
            return;
        }
        if !self.has_plane {
            self.plane_n = polygons[0].normal;
            self.plane_w = polygons[0].w;
            self.has_plane = true;
        }
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polygons {
            p.split(
                self.plane_n,
                self.plane_w,
                Some(&mut self.polygons),
                &mut front,
                &mut back,
            );
        }
        if depth >= 64 {
            self.polygons.extend(front);
            self.polygons.extend(back);
            return;
        }
        if !front.is_empty() {
            self.front
                .get_or_insert_with(|| Box::new(Self::default()))
                .build(front, depth + 1);
        }
        if !back.is_empty() {
            self.back
                .get_or_insert_with(|| Box::new(Self::default()))
                .build(back, depth + 1);
        }
    }

    fn invert(&mut self) {
        for p in &mut self.polygons {
            p.invert();
        }
        if self.has_plane {
            self.plane_n = -self.plane_n;
            self.plane_w = -self.plane_w;
        }
        if let Some(f) = &mut self.front {
            f.invert();
        }
        if let Some(b) = &mut self.back {
            b.invert();
        }
        std::mem::swap(&mut self.front, &mut self.back);
    }

    fn clip_polygons(&self, polygons: Vec<Polygon>) -> Vec<Polygon> {
        if !self.has_plane {
            return polygons;
        }
        let mut front = Vec::new();
        let mut back = Vec::new();
        for p in polygons {
            p.split(self.plane_n, self.plane_w, None, &mut front, &mut back);
        }
        let mut out = if let Some(f) = &self.front {
            f.clip_polygons(front)
        } else {
            front
        };
        if let Some(b) = &self.back {
            out.extend(b.clip_polygons(back));
        }
        out
    }

    fn clip_to(&mut self, bsp: &BspNode) {
        self.polygons = bsp.clip_polygons(std::mem::take(&mut self.polygons));
        if let Some(f) = &mut self.front {
            f.clip_to(bsp);
        }
        if let Some(b) = &mut self.back {
            b.clip_to(bsp);
        }
    }

    fn all_polygons(&self, out: &mut Vec<Polygon>) {
        out.extend(self.polygons.iter().cloned());
        if let Some(f) = &self.front {
            f.all_polygons(out);
        }
        if let Some(b) = &self.back {
            b.all_polygons(out);
        }
    }
}

fn mesh_to_polygons(mesh: &Mesh) -> Vec<Polygon> {
    let mut polys = Vec::with_capacity(mesh.triangle_count());
    for tri in mesh.indices.as_chunks::<3>().0 {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let verts = vec![
            PolyVert {
                pos: mesh.positions[ia],
                uv: mesh.uvs.get(ia).copied().unwrap_or(Vec2::new(0.0, 0.0)),
            },
            PolyVert {
                pos: mesh.positions[ib],
                uv: mesh.uvs.get(ib).copied().unwrap_or(Vec2::new(0.0, 0.0)),
            },
            PolyVert {
                pos: mesh.positions[ic],
                uv: mesh.uvs.get(ic).copied().unwrap_or(Vec2::new(0.0, 0.0)),
            },
        ];
        if let Some(p) = Polygon::from_verts(verts) {
            polys.push(p);
        }
    }
    polys
}

fn polygons_to_mesh(polys: Vec<Polygon>) -> Mesh {
    let mut mesh = Mesh::default();
    for poly in polys {
        if poly.verts.len() < 3 {
            continue;
        }
        let n = poly.normal;
        let v0 = mesh.add_vertex(poly.verts[0].pos, n, poly.verts[0].uv);
        for i in 1..(poly.verts.len() - 1) {
            let v1 = mesh.add_vertex(poly.verts[i].pos, n, poly.verts[i].uv);
            let v2 = mesh.add_vertex(poly.verts[i + 1].pos, n, poly.verts[i + 1].uv);
            mesh.add_tri(v0, v1, v2);
        }
    }
    let mut welded = weld_vertices(&mesh, 2e-4);
    resolve_t_junctions(&mut welded, 2e-4);
    fix_winding_and_normals(&mut welded);
    welded
}

/// Splits triangles whose edges pass strictly through another existing vertex (T-junctions) so CSG seams are manifold.
fn resolve_t_junctions(mesh: &mut Mesh, tol: f32) {
    let tol2 = tol * tol;
    let nv = mesh.positions.len();
    let max_tris = (mesh.indices.len() / 3).saturating_mul(6).max(64);
    let mut pass = 0usize;
    while pass < 8 {
        pass += 1;
        let mut changed = false;
        let mut new_indices = Vec::with_capacity(mesh.indices.len());
        let nt = mesh.indices.len() / 3;
        for ti in 0..nt {
            let a = mesh.indices[ti * 3];
            let b = mesh.indices[ti * 3 + 1];
            let c = mesh.indices[ti * 3 + 2];
            let mut split_done = false;
            for &(u, v, opp) in &[(a, b, c), (b, c, a), (c, a, b)] {
                let pu = mesh.positions[u as usize];
                let pv = mesh.positions[v as usize];
                let edge = pv - pu;
                let len2 = edge.length_squared();
                if len2 < tol2 * 4.0 {
                    continue;
                }
                let inv_len2 = 1.0 / len2;
                let mut best_t = 0.0f32;
                let mut best_vid = None;
                for vid in 0..nv as u32 {
                    if vid == u || vid == v || vid == opp {
                        continue;
                    }
                    let px = mesh.positions[vid as usize];
                    let t = (px - pu).dot(edge) * inv_len2;
                    if t > 1e-3 && t < 1.0 - 1e-3 {
                        let proj = pu + edge * t;
                        if (px - proj).length_squared() < tol2 {
                            best_t = t;
                            best_vid = Some(vid);
                            break;
                        }
                    }
                }
                if let Some(vid) = best_vid {
                    let _ = best_t;
                    new_indices.extend_from_slice(&[u, vid, opp]);
                    new_indices.extend_from_slice(&[vid, v, opp]);
                    split_done = true;
                    changed = true;
                    break;
                }
            }
            if !split_done {
                new_indices.extend_from_slice(&[a, b, c]);
            }
        }
        mesh.indices = new_indices;
        if !changed || (mesh.indices.len() / 3) > max_tris {
            break;
        }
    }
}

/// Evaluates an exact BSP CSG boolean operation (`Union`, `Subtract`, `Intersect`) on two meshes.
pub fn csg_op(a_mesh: &Mesh, b_mesh: &Mesh, op: CsgOp) -> Mesh {
    let polys_a = mesh_to_polygons(a_mesh);
    let polys_b = mesh_to_polygons(b_mesh);
    if polys_a.is_empty() {
        return match op {
            CsgOp::Union => b_mesh.clone(),
            CsgOp::Subtract | CsgOp::Intersect => Mesh::default(),
        };
    }
    if polys_b.is_empty() {
        return match op {
            CsgOp::Union | CsgOp::Subtract => a_mesh.clone(),
            CsgOp::Intersect => Mesh::default(),
        };
    }

    let mut a = BspNode::from_polygons(polys_a);
    let mut b = BspNode::from_polygons(polys_b);
    match op {
        CsgOp::Union => {
            a.clip_to(&b);
            b.clip_to(&a);
            b.invert();
            b.clip_to(&a);
            b.invert();
            let mut out = Vec::new();
            a.all_polygons(&mut out);
            b.all_polygons(&mut out);
            polygons_to_mesh(out)
        }
        CsgOp::Subtract => {
            a.invert();
            a.clip_to(&b);
            b.clip_to(&a);
            b.invert();
            b.clip_to(&a);
            b.invert();
            let mut out = Vec::new();
            a.all_polygons(&mut out);
            b.all_polygons(&mut out);
            let mut combined = BspNode::from_polygons(out);
            combined.invert();
            let mut final_polys = Vec::new();
            combined.all_polygons(&mut final_polys);
            polygons_to_mesh(final_polys)
        }
        CsgOp::Intersect => {
            a.invert();
            b.clip_to(&a);
            b.invert();
            a.clip_to(&b);
            b.clip_to(&a);
            let mut out = Vec::new();
            a.all_polygons(&mut out);
            b.all_polygons(&mut out);
            let mut combined = BspNode::from_polygons(out);
            combined.invert();
            let mut final_polys = Vec::new();
            combined.all_polygons(&mut final_polys);
            polygons_to_mesh(final_polys)
        }
    }
}
