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

#[derive(Clone, Debug, Default)]
pub struct Skeleton {
    pub name: String,
    pub bones: Vec<Bone>,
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

    /// World matrix of every bone under the current local pose.
    pub fn bone_globals(&self) -> Vec<Mat4> {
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
        let n = self.bones.len();
        let mut globals = vec![Mat4::IDENTITY; n];
        let mut out = vec![Mat4::IDENTITY; n];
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
            out[i] = globals[i] * b.inv_bind;
        }
        out
    }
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
