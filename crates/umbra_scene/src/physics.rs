use umbra_dsl::Span;
use umbra_geom::Mesh;
use umbra_math::{obb_overlap, Aabb, Mat4, Obb, Onb, Quat, Vec3};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhysicsMode {
    #[default]
    None,
    Static,
    Dynamic,
}

#[derive(Clone, Copy, Debug)]
pub struct PhysicsProps {
    pub mode: PhysicsMode,
    pub mass: f32,
    pub restitution: f32,
    pub friction: f32,
    pub init_velocity: Vec3,
    pub half_extents: Vec3,
    pub radius: f32,
    pub is_plane: bool,
    pub is_sphere: bool,
}

impl Default for PhysicsProps {
    fn default() -> Self {
        Self {
            mode: PhysicsMode::None,
            mass: 1.0,
            restitution: 0.45,
            friction: 0.5,
            init_velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            radius: 0.5,
            is_plane: false,
            is_sphere: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BodyPose {
    pub translation: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Debug)]
pub struct PhysInputBody {
    pub node_idx: usize,
    pub pos: Vec3,
    pub rot_deg: Vec3,
    pub scale: Vec3,
    pub props: PhysicsProps,
}

#[derive(Clone, Debug)]
struct SimBody {
    node_idx: usize,
    mode: PhysicsMode,
    pos: Vec3,
    vel: Vec3,
    rot: Quat,
    ang_vel: Vec3,
    inv_mass: f32,
    restitution: f32,
    friction: f32,
    half: Vec3,
    radius: f32,
    is_plane: bool,
    is_sphere: bool,
}

pub fn compute_physics_collider(
    mesh: &Mesh,
    scale: Vec3,
    is_plane: bool,
    is_sphere: bool,
) -> (Vec3, f32) {
    let b: Aabb = mesh.bounds();
    if b.min.x > b.max.x {
        return (Vec3::splat(0.5), 0.5);
    }
    let ext = (b.max - b.min) * 0.5;
    let abs_s = Vec3::new(scale.x.abs(), scale.y.abs(), scale.z.abs()).max(Vec3::splat(1e-4));
    let scaled_half = Vec3::new(
        (ext.x * abs_s.x).max(0.005),
        if is_plane {
            0.01
        } else {
            (ext.y * abs_s.y).max(0.005)
        },
        (ext.z * abs_s.z).max(0.005),
    );
    let r = if is_sphere {
        scaled_half.x.max(scaled_half.y).max(scaled_half.z)
    } else {
        scaled_half.y.max(0.01)
    };
    (scaled_half, r)
}

fn bodies_from_inputs(inputs: &[PhysInputBody]) -> Vec<SimBody> {
    inputs
        .iter()
        .map(|b| SimBody {
            node_idx: b.node_idx,
            mode: b.props.mode,
            pos: b.pos,
            vel: b.props.init_velocity,
            rot: Quat::from_euler_xyz_deg(b.rot_deg),
            ang_vel: Vec3::ZERO,
            inv_mass: if b.props.mode == PhysicsMode::Dynamic {
                1.0 / b.props.mass.max(0.01)
            } else {
                0.0
            },
            restitution: b.props.restitution.clamp(0.0, 1.0),
            friction: b.props.friction.clamp(0.0, 1.0),
            half: b.props.half_extents,
            radius: b.props.radius.max(0.01),
            is_plane: b.props.is_plane,
            is_sphere: b.props.is_sphere,
        })
        .collect()
}
fn poses_of(bodies: &[SimBody]) -> Vec<(usize, BodyPose)> {
    bodies
        .iter()
        .filter(|b| b.mode == PhysicsMode::Dynamic)
        .map(|b| {
            (
                b.node_idx,
                BodyPose {
                    translation: b.pos,
                    rotation: b.rot,
                },
            )
        })
        .collect()
}
fn step_bodies(bodies: &mut [SimBody], gravity: Vec3, dt: f32) {
    let linear_damp = (1.0 - 0.015 * dt).clamp(0.95, 1.0);
    let ang_damp = (1.0 - 0.04 * dt).clamp(0.92, 1.0);
    for b in bodies.iter_mut() {
        if b.mode != PhysicsMode::Dynamic {
            continue;
        }
        b.vel = (b.vel + gravity * dt) * linear_damp;
        b.ang_vel *= ang_damp;
        b.pos += b.vel * dt;
        let w_len = b.ang_vel.length();
        if w_len > 1e-5 {
            let dq = Quat::from_axis_angle(b.ang_vel / w_len, w_len * dt);
            b.rot = dq.mul_quat(b.rot).normalize();
        }
    }

    // 1. Dynamic vs Static colliders (planes + boxes)
    for i in 0..bodies.len() {
        if bodies[i].mode != PhysicsMode::Dynamic {
            continue;
        }
        for j in 0..bodies.len() {
            if i == j || bodies[j].mode != PhysicsMode::Static {
                continue;
            }
            if bodies[j].is_plane {
                let top_y = bodies[j].pos.y;
                let half_x = bodies[j].half.x;
                let half_z = bodies[j].half.z;
                // Rotation-aware support height: a tumbling box rests on
                // its actual lowest extent, not its unrotated half.y.
                let dyn_half_y = if bodies[i].is_sphere {
                    bodies[i].radius
                } else {
                    Obb::from_quat(bodies[i].pos, bodies[i].rot, bodies[i].half)
                        .radius_along(Vec3::Y)
                };
                let inside_xz = (bodies[i].pos.x - bodies[j].pos.x).abs()
                    <= half_x + bodies[i].half.x
                    && (bodies[i].pos.z - bodies[j].pos.z).abs() <= half_z + bodies[i].half.z;
                if inside_xz
                    && bodies[i].pos.y - dyn_half_y < top_y
                    && bodies[i].pos.y >= top_y - 2.0
                {
                    bodies[i].pos.y = top_y + dyn_half_y;
                    if bodies[i].vel.y < 0.0 {
                        let e = bodies[i].restitution.min(bodies[j].restitution);
                        if bodies[i].vel.y.abs() > 0.25 {
                            bodies[i].vel.y = -bodies[i].vel.y * e;
                        } else {
                            bodies[i].vel.y = 0.0;
                        }
                        let mu = 0.5 * (bodies[i].friction + bodies[j].friction);
                        let slip = (1.0 - mu * 0.35).clamp(0.0, 1.0);
                        bodies[i].vel.x *= slip;
                        bodies[i].vel.z *= slip;
                        if bodies[i].is_sphere {
                            let r = bodies[i].radius;
                            bodies[i].ang_vel =
                                Vec3::new(bodies[i].vel.z / r, 0.0, -bodies[i].vel.x / r);
                        }
                    } else if bodies[i].is_sphere {
                        let mu = 0.5 * (bodies[i].friction + bodies[j].friction);
                        let roll_drag = (1.0 - mu * 0.2 * dt).clamp(0.9, 1.0);
                        bodies[i].vel.x *= roll_drag;
                        bodies[i].vel.z *= roll_drag;
                        let r = bodies[i].radius;
                        bodies[i].ang_vel =
                            Vec3::new(bodies[i].vel.z / r, 0.0, -bodies[i].vel.x / r);
                    }
                }
            } else {
                let s_pos = bodies[j].pos;
                let s_half = bodies[j].half;
                let s_rot = bodies[j].rot;
                let s_rest = bodies[j].restitution;
                let s_fric = bodies[j].friction;
                resolve_pair_static(&mut bodies[i], s_pos, s_rot, s_half, s_rest, s_fric);
            }
        }
    }

    // 2. Dynamic vs Dynamic collisions
    for i in 0..bodies.len() {
        if bodies[i].mode != PhysicsMode::Dynamic {
            continue;
        }
        for j in (i + 1)..bodies.len() {
            if bodies[j].mode != PhysicsMode::Dynamic {
                continue;
            }
            let (left, right) = bodies.split_at_mut(j);
            resolve_pair_dynamic(&mut left[i], &mut right[0]);
        }
    }
}

/// Incremental trajectory cache: stepping forward reuses simulated state
/// instead of replaying from frame 0 (O(frames^2) -> O(frames) per sequence).
/// Keyed by a hash of the initial inputs/gravity/fps; a changed key or a
/// backwards frame resets deterministically to the initial state.
#[derive(Clone, Debug, Default)]
pub struct PhysicsCache {
    key: u64,
    step: usize,
    bodies: Vec<SimBody>,
}
impl PhysicsCache {
    pub fn poses_at(
        &mut self,
        inputs: &[PhysInputBody],
        gravity: Vec3,
        fps: u32,
        frame: f32,
    ) -> Vec<(usize, BodyPose)> {
        if !inputs.iter().any(|b| b.props.mode == PhysicsMode::Dynamic) {
            return Vec::new();
        }
        let key = physics_key(inputs, gravity, fps);
        let target = target_steps(frame);
        if key != self.key || target < self.step || self.bodies.is_empty() {
            self.key = key;
            self.step = 0;
            self.bodies = bodies_from_inputs(inputs);
        }
        let dt = 1.0 / (fps.clamp(1, 120) as f32 * 4.0);
        while self.step < target {
            step_bodies(&mut self.bodies, gravity, dt);
            self.step += 1;
        }
        poses_of(&self.bodies)
    }
}
fn target_steps(frame: f32) -> usize {
    (frame.max(0.0) * 4.0).round().clamp(0.0, 20_000.0) as usize
}
fn physics_key(inputs: &[PhysInputBody], gravity: Vec3, fps: u32) -> u64 {
    // FNV-1a over bit patterns; deterministic across runs/platforms.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(fps as u64);
    for v in [gravity.x, gravity.y, gravity.z] {
        mix(v.to_bits() as u64);
    }
    for b in inputs {
        mix(b.node_idx as u64);
        mix(b.props.mode as u64);
        for v in [
            b.pos.x,
            b.pos.y,
            b.pos.z,
            b.rot_deg.x,
            b.rot_deg.y,
            b.rot_deg.z,
            b.scale.x,
            b.scale.y,
            b.scale.z,
            b.props.mass,
            b.props.restitution,
            b.props.friction,
            b.props.init_velocity.x,
            b.props.init_velocity.y,
            b.props.init_velocity.z,
            b.props.half_extents.x,
            b.props.half_extents.y,
            b.props.half_extents.z,
            b.props.radius,
        ] {
            mix(v.to_bits() as u64);
        }
        mix(b.props.is_plane as u64);
        mix(b.props.is_sphere as u64);
    }
    h
}
pub fn simulate_physics_at_frame(
    inputs: &[PhysInputBody],
    gravity: Vec3,
    fps: u32,
    frame: f32,
) -> Vec<(usize, BodyPose)> {
    PhysicsCache::default().poses_at(inputs, gravity, fps, frame)
}

fn resolve_pair_static(
    d: &mut SimBody,
    s_pos: Vec3,
    s_rot: Quat,
    s_half: Vec3,
    s_rest: f32,
    s_fric: f32,
) {
    // Rotation-aware OBB SAT (scoped: box colliders only; spheres keep
    // their radius path via a cube of half=radius, planes handled above).
    let d_half = if d.is_sphere {
        Vec3::splat(d.radius)
    } else {
        d.half
    };
    let a = Obb::from_quat(s_pos, s_rot, s_half);
    let b = Obb::from_quat(d.pos, d.rot, d_half);
    let Some((normal, pen)) = obb_overlap(&a, &b) else {
        return;
    };
    d.pos += normal * pen;
    let vn = d.vel.dot(normal);
    if vn < 0.0 {
        let e = d.restitution.min(s_rest);
        let bounce = if vn.abs() > 0.25 {
            -(1.0 + e) * vn
        } else {
            -vn
        };
        d.vel += normal * bounce;
        let vt = d.vel - normal * d.vel.dot(normal);
        let mu = 0.5 * (d.friction + s_fric);
        d.vel = d.vel - vt * (mu * 0.35).clamp(0.0, 1.0);
        if d.is_sphere {
            d.ang_vel = normal.cross(vt) / d.radius;
        }
    }
}

fn resolve_pair_dynamic(a: &mut SimBody, b: &mut SimBody) {
    let total_inv = a.inv_mass + b.inv_mass;
    if total_inv <= 1e-8 {
        return;
    }
    let diff = b.pos - a.pos;
    let (normal, pen) = if a.is_sphere && b.is_sphere {
        let r_sum = a.radius + b.radius;
        let dist2 = diff.length_squared();
        if dist2 >= r_sum * r_sum {
            return;
        }
        let dist = dist2.sqrt();
        let n = if dist > 1e-5 { diff / dist } else { Vec3::Y };
        (n, r_sum - dist)
    } else {
        // Rotation-aware OBB SAT for box-involved pairs.
        let ah = if a.is_sphere {
            Vec3::splat(a.radius)
        } else {
            a.half
        };
        let bh = if b.is_sphere {
            Vec3::splat(b.radius)
        } else {
            b.half
        };
        let oa = Obb::from_quat(a.pos, a.rot, ah);
        let ob = Obb::from_quat(b.pos, b.rot, bh);
        match obb_overlap(&oa, &ob) {
            Some(v) => v,
            None => return,
        }
    };

    a.pos = a.pos - normal * (pen * (a.inv_mass / total_inv));
    b.pos += normal * (pen * (b.inv_mass / total_inv));

    let rel_v = b.vel - a.vel;
    let rel_vn = rel_v.dot(normal);
    if rel_vn >= 0.0 {
        return;
    }
    let e = a.restitution.min(b.restitution);
    let j = -(1.0 + e) * rel_vn / total_inv;
    a.vel = a.vel - normal * (j * a.inv_mass);
    b.vel += normal * (j * b.inv_mass);

    let tangent = rel_v - normal * rel_vn;
    let t_len = tangent.length();
    if t_len > 1e-5 {
        let t_dir = tangent / t_len;
        let mu = 0.5 * (a.friction + b.friction);
        let jt = (-rel_v.dot(t_dir) / total_inv).clamp(-j.abs() * mu, j.abs() * mu);
        a.vel = a.vel - t_dir * (jt * a.inv_mass);
        b.vel += t_dir * (jt * b.inv_mass);
    }
}

#[derive(Clone, Debug)]
pub struct EmitterSpec {
    pub name: String,
    pub proto_mesh_id: usize,
    pub material_id: u32,
    pub material_ref: Option<(String, Span)>,
    pub pos: Vec3,
    pub dir: Vec3,
    pub spread_deg: f32,
    pub speed: f32,
    pub gravity: f32,
    pub rate: f32,
    pub max_count: u32,
    pub lifetime_frames: f32,
    pub start_frame: f32,
    pub size: f32,
    pub seed: u64,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct ParticleInstance {
    pub mesh_id: usize,
    pub material_id: u32,
    pub transform: Mat4,
}

pub fn evaluate_emitter_instances(
    emitters: &[EmitterSpec],
    fps: u32,
    frame: f32,
) -> Vec<ParticleInstance> {
    let mut out = Vec::new();
    let fps_f = fps.clamp(1, 120) as f32;
    let pi = std::f32::consts::PI;

    for em in emitters {
        if frame < em.start_frame
            || em.rate <= 0.0
            || em.lifetime_frames <= 0.0
            || em.max_count == 0
        {
            continue;
        }
        let particles_per_frame = em.rate / fps_f;
        let step_frames = 1.0 / particles_per_frame.max(1e-5);
        let max_spawned = ((frame - em.start_frame) / step_frames).floor() as i64;
        let keep = em.max_count.clamp(1, 512) as i64;
        let first_idx = (max_spawned - keep + 1).max(0);
        let onb = Onb::from_normal(em.dir.normalize_or(Vec3::Y));
        let cos_max = em.spread_deg.clamp(0.0, 180.0).to_radians().cos();

        for idx in first_idx..=max_spawned {
            let born_f = em.start_frame + idx as f32 * step_frames;
            let age_frames = frame - born_f;
            if age_frames < 0.0 || age_frames >= em.lifetime_frames {
                continue;
            }
            let age_sec = age_frames / fps_f;
            let u_life = (age_frames / em.lifetime_frames).clamp(0.0, 1.0);

            let r1 = hash01(em.seed, idx as u64, 1);
            let r2 = hash01(em.seed, idx as u64, 2);
            let r3 = hash01(em.seed, idx as u64, 3);
            let r4 = hash01(em.seed, idx as u64, 4);

            let cos_theta = cos_max + (1.0 - cos_max) * r1;
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            let phi = 2.0 * pi * r2;
            let local_dir = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta);
            let world_dir = onb.to_world(local_dir).normalize_or(Vec3::Y);
            let v0 = world_dir * (em.speed * (0.7 + 0.6 * r3));

            let mut p =
                em.pos + v0 * age_sec + Vec3::new(0.0, 0.5 * em.gravity * age_sec * age_sec, 0.0);
            let env_scale = ((u_life * 5.0).min(1.0) * (1.0 - u_life).powf(0.45)).max(0.05);
            let rad = em.size * env_scale * (0.75 + 0.5 * r4);
            if p.y < rad && em.gravity < -0.1 {
                let depth = rad - p.y;
                p.y = rad + depth * 0.45;
            }

            let spin = Vec3::new(
                r1 * 360.0 + age_sec * 180.0,
                r2 * 360.0 + age_sec * 240.0,
                r3 * 360.0 + age_sec * 140.0,
            );
            let xf = Mat4::from_trs(p, spin, Vec3::splat(rad.max(1e-4)));
            out.push(ParticleInstance {
                mesh_id: em.proto_mesh_id,
                material_id: em.material_id,
                transform: xf,
            });
        }
    }
    out
}

fn hash01(seed: u64, idx: u64, channel: u64) -> f32 {
    let mut x = seed
        ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ channel.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32) / 16_777_215.0
}

#[cfg(test)]
mod tests {
    use super::*;
    fn body(idx: usize, mode: PhysicsMode, pos: Vec3) -> PhysInputBody {
        PhysInputBody {
            node_idx: idx,
            pos,
            rot_deg: Vec3::ZERO,
            scale: Vec3::ONE,
            props: PhysicsProps {
                mode,
                is_plane: mode == PhysicsMode::Static,
                is_sphere: mode == PhysicsMode::Dynamic,
                ..Default::default()
            },
        }
    }
    #[test]
    fn cache_matches_replay_and_resets_backwards() {
        let inputs = vec![
            body(0, PhysicsMode::Static, Vec3::ZERO),
            body(1, PhysicsMode::Dynamic, Vec3::new(0.0, 3.0, 0.0)),
        ];
        let g = Vec3::new(0.0, -9.8, 0.0);
        let mut cache = PhysicsCache::default();
        for f in [0.0, 10.0, 25.0, 60.0] {
            let cached = cache.poses_at(&inputs, g, 24, f);
            let replay = simulate_physics_at_frame(&inputs, g, 24, f);
            assert_eq!(cached.len(), replay.len());
            assert_eq!(cached[0].1.translation, replay[0].1.translation);
        }
        // Backwards seek resets and still matches replay exactly.
        let back = cache.poses_at(&inputs, g, 24, 10.0);
        assert_eq!(
            back[0].1.translation,
            simulate_physics_at_frame(&inputs, g, 24, 10.0)[0]
                .1
                .translation
        );
    }
}
