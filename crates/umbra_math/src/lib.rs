#![forbid(unsafe_code)]

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 {
            Self::new(self.x / len, self.y / len, self.z / len)
        } else {
            Self::ZERO
        }
    }

    pub fn normalize_or(self, fallback: Self) -> Self {
        let len = self.length();
        if len > 0.0 {
            Self::new(self.x / len, self.y / len, self.z / len)
        } else {
            fallback
        }
    }

    pub fn reflect(self, n: Self) -> Self {
        self - n * (2.0 * self.dot(n))
    }

    pub fn min_elem(self) -> f32 {
        self.x.min(self.y).min(self.z)
    }

    pub fn max_elem(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }

    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;
    fn mul(self, rhs: Vec3) -> Vec3 {
        rhs * self
    }
}

impl Mul for Vec3 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}

impl MulAssign<Vec3> for Vec3 {
    fn mul_assign(&mut self, rhs: Vec3) {
        *self = *self * rhs;
    }
}

impl MulAssign<f32> for Vec3 {
    fn mul_assign(&mut self, rhs: f32) {
        *self = *self * rhs;
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl DivAssign<f32> for Vec3 {
    fn div_assign(&mut self, rhs: f32) {
        *self = *self / rhs;
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub m: [f32; 16],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };

    pub fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3, c3: Vec3) -> Self {
        Self {
            m: [
                c0.x, c0.y, c0.z, 0.0, c1.x, c1.y, c1.z, 0.0, c2.x, c2.y, c2.z, 0.0, c3.x, c3.y,
                c3.z, 1.0,
            ],
        }
    }

    pub fn from_translation(t: Vec3) -> Self {
        let mut r = Self::IDENTITY;
        r.m[12] = t.x;
        r.m[13] = t.y;
        r.m[14] = t.z;
        r
    }

    pub fn from_scale(s: Vec3) -> Self {
        let mut r = Self::IDENTITY;
        r.m[0] = s.x;
        r.m[5] = s.y;
        r.m[10] = s.z;
        r
    }

    pub fn from_rotation_x(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            m: [
                1.0, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn from_rotation_y(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            m: [
                c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn from_rotation_z(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            m: [
                c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn from_euler_xyz_deg(deg: Vec3) -> Self {
        let deg = deg * (std::f32::consts::PI / 180.0);
        Self::from_rotation_z(deg.z) * Self::from_rotation_y(deg.y) * Self::from_rotation_x(deg.x)
    }

    pub fn from_trs(pos: Vec3, rot_deg: Vec3, scale: Vec3) -> Self {
        Self::from_translation(pos) * Self::from_euler_xyz_deg(rot_deg) * Self::from_scale(scale)
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let x = self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12];
        let y = self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13];
        let z = self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14];
        let w = self.m[3] * p.x + self.m[7] * p.y + self.m[11] * p.z + self.m[15];
        if w != 0.0 && w != 1.0 {
            Vec3::new(x / w, y / w, z / w)
        } else {
            Vec3::new(x, y, z)
        }
    }

    pub fn transform_vec(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * v.x + self.m[4] * v.y + self.m[8] * v.z,
            self.m[1] * v.x + self.m[5] * v.y + self.m[9] * v.z,
            self.m[2] * v.x + self.m[6] * v.y + self.m[10] * v.z,
        )
    }

    pub fn inverse(self) -> Option<Self> {
        let mut a = self.m;
        let mut inv = Self::IDENTITY.m;
        for col in 0..4 {
            let pivot_row = (col..4)
                .max_by(|&r1, &r2| a[r1 * 4 + col].abs().total_cmp(&a[r2 * 4 + col].abs()))?;
            let pivot = a[pivot_row * 4 + col];
            if pivot.abs() < 1e-12 {
                return None;
            }
            if pivot_row != col {
                for k in 0..4 {
                    a.swap(col * 4 + k, pivot_row * 4 + k);
                    inv.swap(col * 4 + k, pivot_row * 4 + k);
                }
            }
            let inv_pivot = 1.0 / a[col * 4 + col];
            for k in 0..4 {
                a[col * 4 + k] *= inv_pivot;
                inv[col * 4 + k] *= inv_pivot;
            }
            for row in 0..4 {
                if row == col {
                    continue;
                }
                let factor = a[row * 4 + col];
                if factor == 0.0 {
                    continue;
                }
                for k in 0..4 {
                    a[row * 4 + k] -= factor * a[col * 4 + k];
                    inv[row * 4 + k] -= factor * inv[col * 4 + k];
                }
            }
        }
        Some(Self { m: inv })
    }

    pub fn normal_matrix(self) -> Mat3 {
        match self.inverse() {
            Some(inv) => {
                let t = inv.transpose();
                Mat3 {
                    m: [
                        t.m[0], t.m[1], t.m[2], t.m[4], t.m[5], t.m[6], t.m[8], t.m[9], t.m[10],
                    ],
                }
            }
            None => Mat3::IDENTITY,
        }
    }

    fn transpose(self) -> Self {
        Self {
            m: [
                self.m[0], self.m[4], self.m[8], self.m[12], self.m[1], self.m[5], self.m[9],
                self.m[13], self.m[2], self.m[6], self.m[10], self.m[14], self.m[3], self.m[7],
                self.m[11], self.m[15],
            ],
        }
    }
}

impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[k * 4 + row] * rhs.m[col * 4 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        Self { m: out }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub m: [f32; 9],
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };

    pub fn transform_vec(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * v.x + self.m[3] * v.y + self.m[6] * v.z,
            self.m[1] * v.x + self.m[4] * v.y + self.m[7] * v.z,
            self.m[2] * v.x + self.m[5] * v.y + self.m[8] * v.z,
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        Self { origin, dir }
    }

    pub fn at(self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    pub fn from_point(p: Vec3) -> Self {
        Self { min: p, max: p }
    }

    pub fn expand_point(mut self, p: Vec3) -> Self {
        self.min = Vec3::new(
            self.min.x.min(p.x),
            self.min.y.min(p.y),
            self.min.z.min(p.z),
        );
        self.max = Vec3::new(
            self.max.x.max(p.x),
            self.max.y.max(p.y),
            self.max.z.max(p.z),
        );
        self
    }

    pub fn union(self, rhs: Self) -> Self {
        Self {
            min: Vec3::new(
                self.min.x.min(rhs.min.x),
                self.min.y.min(rhs.min.y),
                self.min.z.min(rhs.min.z),
            ),
            max: Vec3::new(
                self.max.x.max(rhs.max.x),
                self.max.y.max(rhs.max.y),
                self.max.z.max(rhs.max.z),
            ),
        }
    }

    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn surface_area(self) -> f32 {
        let d = self.max - self.min;
        if d.x.is_infinite() || d.y.is_infinite() || d.z.is_infinite() {
            return 0.0;
        }
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    pub fn longest_axis(self) -> usize {
        let d = self.max - self.min;
        if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        }
    }

    pub fn intersect_ray(self, ray: Ray, t_max: f32) -> Option<(f32, f32)> {
        let mut t_min: f32 = 0.0;
        let mut t_hi: f32 = t_max;
        for axis in 0..3 {
            let o = ray.origin.to_array()[axis];
            let d = ray.dir.to_array()[axis];
            let lo = self.min.to_array()[axis];
            let hi = self.max.to_array()[axis];
            if d.abs() < 1e-12 {
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            let inv = 1.0 / d;
            let mut t0 = (lo - o) * inv;
            let mut t1 = (hi - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_hi = t_hi.min(t1);
            if t_min > t_hi {
                return None;
            }
        }
        Some((t_min, t_hi))
    }

    #[inline(always)]
    pub fn ray_inv_dir(dir: Vec3) -> Vec3 {
        let inv = |d: f32| {
            if d.abs() < 1e-12 {
                if d < 0.0 {
                    -1e30
                } else {
                    1e30
                }
            } else {
                1.0 / d
            }
        };
        Vec3::new(inv(dir.x), inv(dir.y), inv(dir.z))
    }

    #[inline(always)]
    pub fn intersect_ray_inv(self, orig: Vec3, inv_dir: Vec3, t_max: f32) -> Option<(f32, f32)> {
        let tx0 = (self.min.x - orig.x) * inv_dir.x;
        let tx1 = (self.max.x - orig.x) * inv_dir.x;
        let ty0 = (self.min.y - orig.y) * inv_dir.y;
        let ty1 = (self.max.y - orig.y) * inv_dir.y;
        let tz0 = (self.min.z - orig.z) * inv_dir.z;
        let tz1 = (self.max.z - orig.z) * inv_dir.z;
        let t_min = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
        let t_hi = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(t_max);
        (t_min <= t_hi).then_some((t_min, t_hi))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Onb {
    pub tangent: Vec3,
    pub bitangent: Vec3,
    pub normal: Vec3,
}

impl Onb {
    pub fn from_normal(n: Vec3) -> Self {
        let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + n.z);
        let b = n.x * n.y * a;
        let tangent = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
        let bitangent = Vec3::new(b, sign + n.y * n.y * a, -n.y);
        Self {
            tangent,
            bitangent,
            normal: n,
        }
    }

    pub fn to_world(self, local: Vec3) -> Vec3 {
        self.tangent * local.x + self.bitangent * local.y + self.normal * local.z
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e3779b97f4a7c15),
        }
    }

    pub fn for_pixel(seed: u64, x: u32, y: u32, sample: u32) -> Self {
        let mut h = seed ^ 0x9e3779b97f4a7c15;
        h = mix64(h ^ (x as u64 + 0x9e3779b97f4a7c15));
        h = mix64(h ^ (y as u64 + 0x9e3779b97f4a7c15));
        h = mix64(h ^ (sample as u64 + 0x9e3779b97f4a7c15));
        Self::from_seed(h)
    }

    pub fn next_u64(&mut self) -> u64 {
        let old = self.state;
        self.state = old.wrapping_add(0x9e3779b97f4a7c15);
        mix64(old)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub fn cosine_hemisphere(u1: f32, u2: f32, n: Vec3) -> Vec3 {
    let r = u1.sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    let local = Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt());
    Onb::from_normal(n).to_world(local)
}

pub fn uniform_sphere(u1: f32, u2: f32) -> Vec3 {
    let z = 1.0 - 2.0 * u1;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * std::f32::consts::PI * u2;
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    pub fn normalize(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if len > 1e-8 {
            Self {
                x: self.x / len,
                y: self.y / len,
                z: self.z / len,
                w: self.w / len,
            }
        } else {
            Self::IDENTITY
        }
    }

    pub fn from_axis_angle(axis: Vec3, rad: f32) -> Self {
        let a = axis.normalize();
        let (s, c) = (rad * 0.5).sin_cos();
        Self {
            x: a.x * s,
            y: a.y * s,
            z: a.z * s,
            w: c,
        }
        .normalize()
    }

    pub fn mul_quat(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    pub fn from_euler_xyz_deg(deg: Vec3) -> Self {
        let rad = deg * (std::f32::consts::PI / 180.0);
        let qx = Self::from_axis_angle(Vec3::X, rad.x);
        let qy = Self::from_axis_angle(Vec3::Y, rad.y);
        let qz = Self::from_axis_angle(Vec3::Z, rad.z);
        qz.mul_quat(qy).mul_quat(qx).normalize()
    }

    pub fn slerp(self, mut rhs: Self, t: f32) -> Self {
        let mut dot = self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w;
        if dot < 0.0 {
            rhs = Self {
                x: -rhs.x,
                y: -rhs.y,
                z: -rhs.z,
                w: -rhs.w,
            };
            dot = -dot;
        }
        let dot = dot.clamp(-1.0, 1.0);
        if dot > 0.9995 {
            return Self {
                x: self.x + (rhs.x - self.x) * t,
                y: self.y + (rhs.y - self.y) * t,
                z: self.z + (rhs.z - self.z) * t,
                w: self.w + (rhs.w - self.w) * t,
            }
            .normalize();
        }
        let theta = dot.acos();
        let sin_t = theta.sin();
        let w0 = ((1.0 - t) * theta).sin() / sin_t;
        let w1 = (t * theta).sin() / sin_t;
        Self {
            x: self.x * w0 + rhs.x * w1,
            y: self.y * w0 + rhs.y * w1,
            z: self.z * w0 + rhs.z * w1,
            w: self.w * w0 + rhs.w * w1,
        }
        .normalize()
    }

    pub fn to_mat4(self) -> Mat4 {
        let q = self.normalize();
        let (x, y, z, w) = (q.x, q.y, q.z, q.w);
        Mat4::from_cols(
            Vec3::new(
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + z * w),
                2.0 * (x * z - y * w),
            ),
            Vec3::new(
                2.0 * (x * y - z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z + x * w),
            ),
            Vec3::new(
                2.0 * (x * z + y * w),
                2.0 * (y * z - x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
            Vec3::ZERO,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec3_basics() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        assert_eq!(a.dot(b), 32.0);
        assert_eq!(a.cross(b), Vec3::new(-3.0, 6.0, -3.0));
        assert!((a.length() - 14.0_f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn mat4_inverse_roundtrip() {
        let m = Mat4::from_trs(
            Vec3::new(1.0, -2.0, 3.0),
            Vec3::new(15.0, 30.0, 45.0),
            Vec3::new(2.0, 1.5, 0.5),
        );
        let inv = m.inverse().unwrap();
        let prod = m * inv;
        for row in 0..4 {
            for col in 0..4 {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((prod.m[col * 4 + row] - expected).abs() < 1e-4);
            }
        }
        let p = Vec3::new(0.3, -0.7, 1.2);
        let back = inv.transform_point(m.transform_point(p));
        assert!((back - p).length() < 1e-4);
    }

    #[test]
    fn euler_zero_is_identity_and_axes_rotate_right_handed() {
        assert_eq!(Mat4::from_euler_xyz_deg(Vec3::ZERO), Mat4::IDENTITY);
        let ry = Mat4::from_euler_xyz_deg(Vec3::new(0.0, 90.0, 0.0));
        let pz = ry.transform_point(Vec3::Z);
        assert!((pz - Vec3::X).length() < 1e-5, "got {pz:?}");
        let rx = Mat4::from_euler_xyz_deg(Vec3::new(90.0, 0.0, 0.0));
        let py = rx.transform_point(Vec3::Y);
        assert!((py - Vec3::Z).length() < 1e-5, "got {py:?}");
        let rz = Mat4::from_euler_xyz_deg(Vec3::new(0.0, 0.0, 90.0));
        let px = rz.transform_point(Vec3::X);
        assert!((px - Vec3::Y).length() < 1e-5, "got {px:?}");
    }

    #[test]
    fn rng_deterministic_per_pixel() {
        let a = Rng::for_pixel(42, 10, 20, 3).next_u64();
        let b = Rng::for_pixel(42, 10, 20, 3).next_u64();
        let c = Rng::for_pixel(42, 10, 20, 4).next_u64();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn ray_aabb_intersection() {
        let box_ = Aabb {
            min: Vec3::splat(-1.0),
            max: Vec3::splat(1.0),
        };
        let hit = box_.intersect_ray(
            Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0)),
            100.0,
        );
        assert_eq!(hit, Some((4.0, 6.0)));
        let miss = box_.intersect_ray(
            Ray::new(Vec3::new(5.0, 0.0, 5.0), Vec3::new(0.0, 0.0, -1.0)),
            100.0,
        );
        assert_eq!(miss, None);
    }

    #[test]
    fn quat_euler_and_slerp_match_mat4() {
        let deg = Vec3::new(15.0, 42.0, -25.0);
        let qm = Quat::from_euler_xyz_deg(deg).to_mat4();
        let mm = Mat4::from_euler_xyz_deg(deg);
        for i in 0..16 {
            assert!(
                (qm.m[i] - mm.m[i]).abs() < 1e-5,
                "idx {i}: {} vs {}",
                qm.m[i],
                mm.m[i]
            );
        }
        let qa = Quat::from_euler_xyz_deg(Vec3::new(0.0, 350.0, 0.0));
        let qb = Quat::from_euler_xyz_deg(Vec3::new(0.0, 10.0, 0.0));
        let mid = qa.slerp(qb, 0.5).to_mat4();
        let expected = Mat4::from_euler_xyz_deg(Vec3::new(0.0, 0.0, 0.0));
        for i in 0..16 {
            assert!((mid.m[i] - expected.m[i]).abs() < 1e-4);
        }
    }
}

/// Oriented box for rotation-aware collision/audit queries.
#[derive(Clone, Copy, Debug)]
pub struct Obb {
    pub center: Vec3,
    /// Orthonormal axes (columns of the rotation).
    pub axes: [Vec3; 3],
    pub half: Vec3,
}

impl Obb {
    pub fn from_quat(center: Vec3, rot: Quat, half: Vec3) -> Self {
        let m = rot.to_mat4();
        Self {
            center,
            axes: [
                Vec3::new(m.m[0], m.m[1], m.m[2]),
                Vec3::new(m.m[4], m.m[5], m.m[6]),
                Vec3::new(m.m[8], m.m[9], m.m[10]),
            ],
            half,
        }
    }
    /// Support radius along a unit direction.
    pub fn radius_along(&self, dir: Vec3) -> f32 {
        self.half.x * dir.dot(self.axes[0]).abs()
            + self.half.y * dir.dot(self.axes[1]).abs()
            + self.half.z * dir.dot(self.axes[2]).abs()
    }
}

/// Separating-axis OBB overlap (15 axes). Returns `(normal, penetration)`
/// with `normal` pointing from `a` toward `b`, or `None` when separated.
/// Rotation-aware: unlike an AABB test, a long thin box rotated 45 degrees
/// no longer reports phantom overlap with everything near its corners.
pub fn obb_overlap(a: &Obb, b: &Obb) -> Option<(Vec3, f32)> {
    let d = b.center - a.center;
    let mut axes: Vec<Vec3> = Vec::with_capacity(15);
    axes.extend_from_slice(&a.axes);
    axes.extend_from_slice(&b.axes);
    for x in a.axes {
        for y in b.axes {
            let c = x.cross(y);
            if c.length_squared() > 1e-6 {
                axes.push(c.normalize());
            }
        }
    }
    let mut best: Option<(Vec3, f32)> = None;
    for axis in axes {
        let dist = d.dot(axis);
        let overlap = a.radius_along(axis) + b.radius_along(axis) - dist.abs();
        if overlap <= 0.0 {
            return None;
        }
        if best.is_none_or(|(_, p)| overlap < p) {
            let n = if dist >= 0.0 { axis } else { -axis };
            best = Some((n, overlap));
        }
    }
    best
}

#[cfg(test)]
mod obb_tests {
    use super::*;

    #[test]
    fn rotated_thin_box_has_no_phantom_overlap() {
        // Long thin box along X rotated 45deg about Y; a small box near the
        // AABB corner but clear of the actual OBB must not overlap.
        let a = Obb::from_quat(
            Vec3::ZERO,
            Quat::from_euler_xyz_deg(Vec3::new(0.0, 45.0, 0.0)),
            Vec3::new(2.0, 0.1, 0.1),
        );
        let corner = Obb::from_quat(Vec3::new(1.4, 0.0, 1.4), Quat::IDENTITY, Vec3::splat(0.1));
        assert!(obb_overlap(&a, &corner).is_none());
        // A box on the rotated long axis does overlap, normal along it.
        let on_axis = Obb::from_quat(Vec3::new(1.2, 0.0, -1.2), Quat::IDENTITY, Vec3::splat(0.2));
        let (n, pen) = obb_overlap(&a, &on_axis).expect("overlap");
        assert!(pen > 0.0, "{n:?} {pen}"); // min axis is the thin Y extent
                                           // Axis-aligned sanity: unit cubes 1.5 apart overlap by 0.5 on X.
        let c1 = Obb::from_quat(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(0.5));
        let c2 = Obb::from_quat(Vec3::new(0.5, 0.0, 0.0), Quat::IDENTITY, Vec3::splat(0.5));
        let (n, pen) = obb_overlap(&c1, &c2).unwrap();
        assert!((pen - 0.5).abs() < 1e-5 && (n.x - 1.0).abs() < 1e-5);
    }
}
