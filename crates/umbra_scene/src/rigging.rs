use umbra_geom::Mesh;
use umbra_math::{Mat3, Mat4, Quat, Vec3};

#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_pos: Vec3,
    pub rest_rot_deg: Vec3,
    pub inv_bind: Mat4,
    pub local_pos: Vec3,
    pub local_rot_deg: Vec3,
    pub local_rot_quat: Option<Quat>,
    pub global_pos: Vec3,
}

#[derive(Clone, Debug)]
pub struct IkChain {
    pub name: String,
    pub upper_bone: usize,
    pub lower_bone: usize,
    pub end_bone: usize,
    pub pole: Vec3,
}

#[derive(Clone, Debug, Default)]
pub struct Skeleton {
    pub name: String,
    pub bones: Vec<Bone>,
    pub ik_chains: Vec<IkChain>,
}

impl Skeleton {
    pub fn recompute_bind_poses(&mut self) {
        let n = self.bones.len();
        let mut globals = vec![Mat4::IDENTITY; n];
        for i in 0..n {
            let b = &self.bones[i];
            let local =
                Mat4::from_translation(b.rest_pos) * Mat4::from_euler_xyz_deg(b.rest_rot_deg);
            let parent = match b.parent {
                Some(p) if p < i => globals[p],
                _ => Mat4::IDENTITY,
            };
            let g = parent * local;
            globals[i] = g;
        }
        for i in 0..n {
            self.bones[i].inv_bind = globals[i].inverse().unwrap_or(Mat4::IDENTITY);
            self.bones[i].global_pos = globals[i].transform_point(Vec3::ZERO);
            self.bones[i].local_pos = self.bones[i].rest_pos;
            self.bones[i].local_rot_deg = self.bones[i].rest_rot_deg;
            self.bones[i].local_rot_quat = None;
        }
    }

    pub fn reset_to_rest(&mut self) {
        for b in &mut self.bones {
            b.local_pos = b.rest_pos;
            b.local_rot_deg = b.rest_rot_deg;
            b.local_rot_quat = None;
        }
    }

    pub fn global_bone_matrices(&self) -> Vec<Mat4> {
        let n = self.bones.len();
        let mut globals = vec![Mat4::IDENTITY; n];
        for i in 0..n {
            let b = &self.bones[i];
            let rot = b
                .local_rot_quat
                .map(Quat::to_mat4)
                .unwrap_or_else(|| Mat4::from_euler_xyz_deg(b.local_rot_deg));
            let local = Mat4::from_translation(b.local_pos) * rot;
            let parent = match b.parent {
                Some(p) if p < i => globals[p],
                _ => Mat4::IDENTITY,
            };
            globals[i] = parent * local;
        }
        globals
    }

    pub fn skin_matrices(&self) -> Vec<Mat4> {
        let globals = self.global_bone_matrices();
        globals
            .into_iter()
            .enumerate()
            .map(|(i, g)| g * self.bones[i].inv_bind)
            .collect()
    }
}

pub fn solve_two_bone_ik(skel: &mut Skeleton, chain_idx: usize, target_skel_space: Vec3) {
    let Some(chain) = skel.ik_chains.get(chain_idx).cloned() else {
        return;
    };
    let n = skel.bones.len();
    if chain.upper_bone >= n || chain.lower_bone >= n || chain.end_bone >= n {
        return;
    }

    let globals = skel.global_bone_matrices();
    let p_base = globals[chain.upper_bone].transform_point(Vec3::ZERO);

    let parent_q = match skel.bones[chain.upper_bone].parent {
        Some(pi) if pi < n => mat3_to_quat(globals[pi].normal_matrix()),
        _ => Quat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        },
    };

    let v1_rest = skel.bones[chain.lower_bone].local_pos;
    let v2_rest = skel.bones[chain.end_bone].local_pos;
    let l1 = v1_rest.length().max(1e-4);
    let l2 = v2_rest.length().max(1e-4);
    let min_reach = (l1 - l2).abs() + 1e-4;
    let max_reach = (l1 + l2) * 0.9999;

    let to_t = target_skel_space - p_base;
    let dist = to_t.length().clamp(min_reach, max_reach);
    let dir = to_t.normalize_or(v1_rest.normalize_or(Vec3::Y));

    let to_pole = chain.pole - p_base;
    let ortho_pole = to_pole - dir * to_pole.dot(dir);
    let bend_up = if ortho_pole.length_squared() > 1e-8 {
        ortho_pole.normalize()
    } else if dir.dot(Vec3::Z).abs() < 0.9 {
        dir.cross(Vec3::Z).cross(dir).normalize()
    } else {
        dir.cross(Vec3::X).cross(dir).normalize()
    };

    let cos_a = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let d1_world = (dir * cos_a + bend_up * sin_a).normalize();
    let p_elbow = p_base + d1_world * l1;
    let p_target_eff = p_base + dir * dist;
    let d2_world = (p_target_eff - p_elbow).normalize_or(d1_world);

    let q_upper_world = quat_from_two_vectors(v1_rest.normalize_or(Vec3::Y), d1_world);
    let q_upper_local = quat_conjugate(parent_q).mul_quat(q_upper_world).normalize();
    skel.bones[chain.upper_bone].local_rot_quat = Some(q_upper_local);

    let q_lower_world = quat_from_two_vectors(v2_rest.normalize_or(Vec3::Y), d2_world);
    let q_lower_local = quat_conjugate(q_upper_world)
        .mul_quat(q_lower_world)
        .normalize();
    skel.bones[chain.lower_bone].local_rot_quat = Some(q_lower_local);
}

fn quat_conjugate(q: Quat) -> Quat {
    Quat {
        x: -q.x,
        y: -q.y,
        z: -q.z,
        w: q.w,
    }
}

pub fn quat_from_two_vectors(u_raw: Vec3, v_raw: Vec3) -> Quat {
    let u = u_raw.normalize_or(Vec3::Y);
    let v = v_raw.normalize_or(Vec3::Y);
    let dot = u.dot(v).clamp(-1.0, 1.0);
    if dot > 0.99999 {
        return Quat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        };
    }
    if dot < -0.99999 {
        let axis = if u.dot(Vec3::X).abs() < 0.9 {
            u.cross(Vec3::X).normalize()
        } else {
            u.cross(Vec3::Z).normalize()
        };
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }
    let axis = u.cross(v);
    let s = ((1.0 + dot) * 2.0).sqrt();
    let inv_s = 1.0 / s;
    Quat {
        x: axis.x * inv_s,
        y: axis.y * inv_s,
        z: axis.z * inv_s,
        w: s * 0.5,
    }
    .normalize()
}

pub fn mat3_to_quat(m: Mat3) -> Quat {
    let m00 = m.m[0];
    let m10 = m.m[1];
    let m20 = m.m[2];
    let m01 = m.m[3];
    let m11 = m.m[4];
    let m21 = m.m[5];
    let m02 = m.m[6];
    let m12 = m.m[7];
    let m22 = m.m[8];
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat {
            w: 0.25 * s,
            x: (m21 - m12) / s,
            y: (m02 - m20) / s,
            z: (m10 - m01) / s,
        }
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat {
            w: (m21 - m12) / s,
            x: 0.25 * s,
            y: (m01 + m10) / s,
            z: (m02 + m20) / s,
        }
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat {
            w: (m02 - m20) / s,
            x: (m01 + m10) / s,
            y: 0.25 * s,
            z: (m12 + m21) / s,
        }
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat {
            w: (m10 - m01) / s,
            x: (m02 + m20) / s,
            y: (m12 + m21) / s,
            z: 0.25 * s,
        }
    };
    q.normalize()
}

#[derive(Clone, Debug)]
pub struct SkinWeights {
    pub skeleton_idx: usize,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[derive(Clone, Debug)]
pub struct MorphTarget {
    pub name: String,
    pub deltas: Vec<Vec3>,
    pub base_weight: f32,
    pub anim_weight: f32,
}

/// Computes normalized smooth 4-bone inverse-distance weights binding mesh vertices to skeleton bones.
pub fn compute_auto_skin_weights(
    mesh: &Mesh,
    skeleton: &Skeleton,
    skeleton_idx: usize,
) -> SkinWeights {
    let nb = skeleton.bones.len();
    if nb == 0 {
        return SkinWeights {
            skeleton_idx,
            joints: vec![[0; 4]; mesh.positions.len()],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; mesh.positions.len()],
        };
    }
    let mut joints = Vec::with_capacity(mesh.positions.len());
    let mut weights = Vec::with_capacity(mesh.positions.len());
    for &p in &mesh.positions {
        let mut dists: Vec<(usize, f32)> = (0..nb)
            .map(|bi| {
                let d2 = (p - skeleton.bones[bi].global_pos).length_squared();
                (bi, 1.0 / (d2 + 0.02))
            })
            .collect();
        dists.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut j = [0u16; 4];
        let mut w = [0.0f32; 4];
        let take = dists.len().min(4);
        let mut sum = 0.0f32;
        for k in 0..take {
            j[k] = dists[k].0 as u16;
            w[k] = dists[k].1;
            sum += w[k];
        }
        if sum > 1e-8 {
            for wk in &mut w[..take] {
                *wk /= sum;
            }
        } else {
            w[0] = 1.0;
        }
        joints.push(j);
        weights.push(w);
    }
    SkinWeights {
        skeleton_idx,
        joints,
        weights,
    }
}

/// Applies additive morph targets followed by 4-bone linear blend skinning to produce the deformed mesh.
pub fn deform_skinned_morph_mesh(
    base: &Mesh,
    morphs: &[MorphTarget],
    skin: Option<&SkinWeights>,
    skeletons: &[Skeleton],
) -> Mesh {
    let mut out = base.clone();
    for m in morphs {
        if m.anim_weight.abs() <= 1e-6 {
            continue;
        }
        for (i, &delta) in m.deltas.iter().enumerate().take(out.positions.len()) {
            out.positions[i] += delta * m.anim_weight;
        }
    }
    if let Some(sk_w) = skin {
        if let Some(skel) = skeletons.get(sk_w.skeleton_idx) {
            let mats = skel.skin_matrices();
            let norm_mats: Vec<Mat3> = mats.iter().map(|m| m.normal_matrix()).collect();
            for i in 0..out.positions.len() {
                let p = out.positions[i];
                let n = out.normals.get(i).copied().unwrap_or(Vec3::Y);
                let j = sk_w.joints.get(i).copied().unwrap_or([0; 4]);
                let w = sk_w.weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                let mut sp = Vec3::ZERO;
                let mut sn = Vec3::ZERO;
                for k in 0..4 {
                    let wk = w[k];
                    if wk <= 1e-6 {
                        continue;
                    }
                    let bi = (j[k] as usize).min(mats.len().saturating_sub(1));
                    sp += mats[bi].transform_point(p) * wk;
                    sn += norm_mats[bi].transform_vec(n) * wk;
                }
                out.positions[i] = sp;
                if let Some(dst_n) = out.normals.get_mut(i) {
                    *dst_n = sn.normalize_or(Vec3::Y);
                }
            }
        }
    } else if !morphs.is_empty() {
        umbra_geom::modeling::recompute_vertex_normals(&mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_two_bone_ik_reaches_target_precisely() {
        let mut skel = Skeleton {
            name: "arm".into(),
            bones: vec![
                Bone {
                    name: "upper".into(),
                    parent: None,
                    rest_pos: Vec3::ZERO,
                    rest_rot_deg: Vec3::ZERO,
                    inv_bind: Mat4::IDENTITY,
                    local_pos: Vec3::ZERO,
                    local_rot_deg: Vec3::ZERO,
                    local_rot_quat: None,
                    global_pos: Vec3::ZERO,
                },
                Bone {
                    name: "lower".into(),
                    parent: Some(0),
                    rest_pos: Vec3::new(0.0, 1.0, 0.0),
                    rest_rot_deg: Vec3::ZERO,
                    inv_bind: Mat4::IDENTITY,
                    local_pos: Vec3::ZERO,
                    local_rot_deg: Vec3::ZERO,
                    local_rot_quat: None,
                    global_pos: Vec3::ZERO,
                },
                Bone {
                    name: "hand".into(),
                    parent: Some(1),
                    rest_pos: Vec3::new(0.0, 0.9, 0.0),
                    rest_rot_deg: Vec3::ZERO,
                    inv_bind: Mat4::IDENTITY,
                    local_pos: Vec3::ZERO,
                    local_rot_deg: Vec3::ZERO,
                    local_rot_quat: None,
                    global_pos: Vec3::ZERO,
                },
            ],
            ik_chains: vec![IkChain {
                name: "reach".into(),
                upper_bone: 0,
                lower_bone: 1,
                end_bone: 2,
                pole: Vec3::new(0.0, 1.0, 2.0),
            }],
        };
        skel.recompute_bind_poses();
        let target = Vec3::new(0.8, 1.1, 0.35);
        solve_two_bone_ik(&mut skel, 0, target);
        let globals = skel.global_bone_matrices();
        let end_pos = globals[2].transform_point(Vec3::ZERO);
        assert!(
            (end_pos - target).length() < 1e-3,
            "IK missed target: end={end_pos:?}, target={target:?}"
        );
    }
}
