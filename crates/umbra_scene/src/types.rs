//! Scene data types: textures, materials, lights, cameras,
//! environment/render settings, nodes, audio/overlay specs, and the
//! compiled-scene form.

use crate::*;

#[derive(Clone, Debug)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

impl Texture {
    pub fn sample(&self, uv: Vec2) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [1.0, 1.0, 1.0, 1.0];
        }
        let u = uv.x.rem_euclid(1.0);
        let v = (1.0 - uv.y).rem_euclid(1.0);
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as isize;
        let h = self.height as isize;
        let at = |x: isize, y: isize| -> [f32; 4] {
            let ix = x.rem_euclid(w) as usize;
            let iy = y.rem_euclid(h) as usize;
            self.pixels[iy * (self.width as usize) + ix]
        };
        let c00 = at(x0, y0);
        let c10 = at(x0 + 1, y0);
        let c01 = at(x0, y0 + 1);
        let c11 = at(x0 + 1, y0 + 1);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub base: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: Vec3,
    pub emission_strength: f32,
    pub opacity: f32,
    pub ior: f32,
    pub transmission: f32,
    pub dispersion: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub base_texture: Option<usize>,
    pub roughness_texture: Option<usize>,
    pub metallic_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub emission_texture: Option<usize>,
    pub graph: Option<MaterialGraph>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            base: Vec3::splat(0.8),
            metallic: 0.0,
            roughness: 0.5,
            emission: Vec3::ZERO,
            emission_strength: 1.0,
            opacity: 1.0,
            ior: 1.5,
            transmission: 0.0,
            dispersion: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.03,
            base_texture: None,
            roughness_texture: None,
            metallic_texture: None,
            normal_texture: None,
            emission_texture: None,
            graph: None,
        }
    }
}

impl Material {
    pub fn radiance(&self) -> Vec3 {
        self.emission * self.emission_strength
    }
}

/// One emissive triangle inside a grouped mesh light.
#[derive(Clone, Copy, Debug)]
pub struct EmitterTriangle {
    pub v0: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub area: f32,
}

impl EmitterTriangle {
    pub fn normal(&self) -> Vec3 {
        self.e1.cross(self.e2).normalize_or(Vec3::Y)
    }
    pub fn centroid(&self) -> Vec3 {
        self.v0 + (self.e1 + self.e2) * (1.0 / 3.0)
    }
}

#[derive(Clone, Debug)]
pub enum AreaShape {
    Rect {
        u: Vec3,
        v: Vec3,
        area: f32,
    },
    Disk {
        u: Vec3,
        v: Vec3,
        area: f32,
    },
    Triangle {
        v0: Vec3,
        e1: Vec3,
        e2: Vec3,
        area: f32,
    },
    /// A whole emissive mesh as ONE light (Phase D): triangles are
    /// sampled area-proportionally via `cumulative_area`, so light
    /// count scales with emissive meshes, not triangles. The area pdf
    /// of a sampled point is `1 / area` (total mesh area).
    Mesh {
        triangles: Arc<[EmitterTriangle]>,
        cumulative_area: Arc<[f32]>,
        area: f32,
    },
}

impl AreaShape {
    pub fn area(&self) -> f32 {
        match self {
            AreaShape::Rect { area, .. }
            | AreaShape::Disk { area, .. }
            | AreaShape::Triangle { area, .. }
            | AreaShape::Mesh { area, .. } => *area,
        }
    }

    /// Build a grouped mesh light shape from world-space triangles.
    /// Returns `None` when every triangle is degenerate.
    pub fn mesh_from_triangles(tris: Vec<EmitterTriangle>) -> Option<Self> {
        let tris: Vec<EmitterTriangle> = tris.into_iter().filter(|t| t.area >= 1e-12).collect();
        if tris.is_empty() {
            return None;
        }
        let mut cumulative = Vec::with_capacity(tris.len());
        let mut acc = 0.0f32;
        for tri in &tris {
            acc += tri.area;
            cumulative.push(acc);
        }
        Some(AreaShape::Mesh {
            triangles: tris.into(),
            cumulative_area: cumulative.into(),
            area: acc,
        })
    }

    /// Area-weighted sample of a mesh light: `u` picks the triangle via
    /// the area CDF, `v`/`w` are barycentric coordinates. Returns
    /// (position, geometric normal). `None` for non-mesh shapes.
    pub fn sample_mesh(&self, u: f32, v: f32, w: f32) -> Option<(Vec3, Vec3)> {
        let AreaShape::Mesh {
            triangles,
            cumulative_area,
            area,
        } = self
        else {
            return None;
        };
        if triangles.is_empty() || *area <= 0.0 {
            return None;
        }
        let target = u.clamp(0.0, 1.0 - f32::EPSILON) * area;
        let idx = cumulative_area
            .partition_point(|&c| c <= target)
            .min(triangles.len() - 1);
        let tri = &triangles[idx];
        let (bu, bv) = if v + w > 1.0 {
            (1.0 - v, 1.0 - w)
        } else {
            (v, w)
        };
        Some((tri.v0 + tri.e1 * bu + tri.e2 * bv, tri.normal()))
    }
}

#[derive(Clone, Debug)]
pub enum LightKind {
    Area { shape: AreaShape, normal: Vec3 },
    Directional { direction: Vec3, angle: f32 },
    Point { radius: f32 },
}

#[derive(Clone, Debug)]
pub struct Light {
    pub name: String,
    pub position: Vec3,
    pub kind: LightKind,
    pub color: Vec3,
    pub power: f32,
    pub radiance: Vec3,
}

impl Light {
    pub fn source_area(&self) -> f32 {
        match &self.kind {
            LightKind::Area { shape, .. } => shape.area(),
            LightKind::Point { radius } => 4.0 * std::f32::consts::PI * radius * radius,
            LightKind::Directional { .. } => 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub target: Vec3,
    pub hint_up: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    pub orthographic_size: Option<f32>,
    pub aperture: f32,
    pub focus_distance: f32,
    pub auto_focus: bool,
    pub exposure: f32,
}

impl Camera {
    pub fn look_at(
        pos: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y: f32,
        orthographic_size: Option<f32>,
    ) -> Option<Self> {
        let forward = (target - pos).normalize();
        if forward.length_squared() < 1e-8 {
            return None;
        }
        let hint_up = up.normalize_or(Vec3::Y);
        let world_up = if forward.dot(hint_up).abs() > 0.999 {
            if forward.dot(Vec3::Y).abs() > 0.999 {
                Vec3::Z
            } else {
                Vec3::Y
            }
        } else {
            hint_up
        };
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        let focus_distance = (target - pos).length().max(0.01);
        Some(Self {
            pos,
            target,
            hint_up,
            forward,
            right,
            up,
            fov_y,
            orthographic_size,
            aperture: 0.0,
            focus_distance,
            auto_focus: true,
            exposure: 0.0,
        })
    }

    pub fn ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> umbra_math::Ray {
        match self.orthographic_size {
            Some(size) => {
                let half_h = size * 0.5;
                let half_w = half_h * aspect;
                let origin = self.pos + self.right * (ndc_x * half_w) + self.up * (ndc_y * half_h);
                umbra_math::Ray::new(origin, self.forward)
            }
            None => {
                let half_h = (self.fov_y.to_radians() * 0.5).tan();
                let dir = (self.forward
                    + self.right * (ndc_x * half_h * aspect)
                    + self.up * (ndc_y * half_h))
                    .normalize();
                umbra_math::Ray::new(self.pos, dir)
            }
        }
    }

    pub fn ray_with_lens(
        &self,
        ndc_x: f32,
        ndc_y: f32,
        aspect: f32,
        u1: f32,
        u2: f32,
    ) -> umbra_math::Ray {
        let base = self.ray(ndc_x, ndc_y, aspect);
        if self.aperture <= 1e-6 || self.orthographic_size.is_some() {
            return base;
        }
        let r = u1.sqrt() * self.aperture;
        let phi = 2.0 * std::f32::consts::PI * u2;
        let offset = self.right * (r * phi.cos()) + self.up * (r * phi.sin());
        let cos_plane = base.dir.dot(self.forward).max(1e-4);
        let focus_t = self.focus_distance / cos_plane;
        let focus_point = base.origin + base.dir * focus_t;
        let origin = base.origin + offset;
        umbra_math::Ray::new(origin, (focus_point - origin).normalize())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tonemap {
    Agx,
    Aces,
    None,
}

impl Tonemap {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "agx" => Some(Self::Agx),
            "aces" => Some(Self::Aces),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub seed: u64,
    pub tonemap: Tonemap,
    pub max_bounces: u32,
    pub output: Option<String>,
    pub backend: String,
    pub denoise: bool,
    /// Embedded neural denoiser (GPU); CPU/raster fall back to À-Trous.
    pub neural: bool,
    /// Neural super-resolution factor: 1 or 2 (2 implies neural).
    pub upscale: u32,
    pub restir: bool,
    pub exposure: f32,
    pub shutter: f32,
    pub fps: u32,
    pub bpm: f32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            samples: 32,
            seed: 42,
            tonemap: Tonemap::Agx,
            max_bounces: 8,
            output: None,
            backend: "cpu".into(),
            denoise: false,
            neural: false,
            upscale: 1,
            restir: false,
            exposure: 0.0,
            shutter: 0.0,
            fps: 24,
            bpm: 120.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Environment {
    pub color: Vec3,
    pub strength: f32,
    pub hdri: Option<usize>,
    pub sky: bool,
    pub sun_direction: Vec3,
    pub turbidity: f32,
    pub fog_density: f32,
    pub ground_fade: f32,
    pub gravity: Vec3,
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            color: Vec3::new(0.02, 0.02, 0.025),
            strength: 1.0,
            hdri: None,
            sky: false,
            sun_direction: Vec3::new(0.4, 0.6, 0.3).normalize(),
            turbidity: 2.5,
            fog_density: 0.0,
            ground_fade: 0.0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Trs {
    pub translation: Vec3,
    pub rotation_deg: Vec3,
    pub rotation_quat: Option<Quat>,
    pub scale: Vec3,
}

impl Default for Trs {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            rotation_quat: None,
            scale: Vec3::ONE,
        }
    }
}

impl Trs {
    pub fn to_mat4(self) -> Mat4 {
        let rot = self
            .rotation_quat
            .map(Quat::to_mat4)
            .unwrap_or_else(|| Mat4::from_euler_xyz_deg(self.rotation_deg));
        Mat4::from_translation(self.translation) * rot * Mat4::from_scale(self.scale)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Interpolation {
    #[default]
    Linear,
    Step,
    EaseIn,
    EaseOut,
    Smooth,
    Bounce,
}

impl Interpolation {
    pub fn apply(self, t: f32) -> f32 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::Step => 0.0,
            Self::EaseIn => u * u * u,
            Self::EaseOut => {
                let k = 1.0 - u;
                1.0 - k * k * k
            }
            Self::Smooth => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
                }
            }
            Self::Bounce => {
                let n1 = 7.5625f32;
                let d1 = 2.75f32;
                if u < 1.0 / d1 {
                    n1 * u * u
                } else if u < 2.0 / d1 {
                    let s = u - 1.5 / d1;
                    n1 * s * s + 0.75
                } else if u < 2.5 / d1 {
                    let s = u - 2.25 / d1;
                    n1 * s * s + 0.9375
                } else {
                    let s = u - 2.625 / d1;
                    n1 * s * s + 0.984375
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct NodeAnimation {
    pub target: String,
    pub interpolation: Interpolation,
    pub pos: Vec<(f32, Vec3)>,
    pub rot: Vec<(f32, Vec3)>,
    pub scale: Vec<(f32, Vec3)>,
    pub cam_target: Vec<(f32, Vec3)>,
    pub fov: Vec<(f32, f32)>,
    pub power: Vec<(f32, f32)>,
    pub color: Vec<(f32, Vec3)>,
    pub base: Vec<(f32, Vec3)>,
    pub emission: Vec<(f32, Vec3)>,
    pub emission_strength: Vec<(f32, f32)>,
    pub roughness: Vec<(f32, f32)>,
    pub metallic: Vec<(f32, f32)>,
    pub opacity: Vec<(f32, f32)>,
    pub morphs: HashMap<String, Vec<(f32, f32)>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    Mesh(usize, u32),
    Light(Light),
    Camera(Camera),
    Group,
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub parent: Option<usize>,
    pub base_trs: Trs,
    pub local_trs: Trs,
    pub transform: Mat4,
    pub base_camera: Option<Camera>,
    pub base_light: Option<Light>,
    pub base_mesh: Option<Mesh>,
    pub skin: Option<SkinWeights>,
    pub morphs: Vec<MorphTarget>,
    pub physics: PhysicsProps,
    pub kind: NodeKind,
    pub material_ref: Option<(String, Span)>,
    pub track: Option<String>,
    /// Rigid attachment to `"<skeleton>.<bone>"` (Phase B characters):
    /// the node pivots at that joint; `pos`/`rot` are offsets from it.
    pub attach: Option<String>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioTrackKind {
    Clip,
    Synth,
}

#[derive(Clone, Debug)]
pub struct AudioTrack {
    pub name: String,
    pub kind: AudioTrackKind,
    pub resolved_path: Option<PathBuf>,
    pub synth: String,
    pub freq: f32,
    pub start_frame: f32,
    pub start_beat: Option<f32>,
    pub frame_explicit: bool,
    pub duration_sec: f32,
    pub gain: f32,
    pub pan: f32,
    pub fade_in_sec: f32,
    pub fade_out_sec: f32,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayKind {
    Title,
    Subtitle,
    Fade,
    Bars,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayAlign {
    Center,
    Top,
    Bottom,
}

#[derive(Clone, Debug)]
pub struct OverlaySpec {
    pub name: String,
    pub kind: OverlayKind,
    pub text: String,
    pub color: [f32; 3],
    pub bg: [f32; 4],
    pub start_frame: f32,
    pub end_frame: f32,
    pub start_beat: Option<f32>,
    pub end_beat: Option<f32>,
    pub start_explicit: bool,
    pub end_explicit: bool,
    pub fade_frames: f32,
    pub size: f32,
    pub pos: Option<[f32; 2]>,
    pub align: OverlayAlign,
}

#[derive(Clone, Debug, Default)]
pub struct SceneGraph {
    pub title: Option<String>,
    pub meshes: Vec<Mesh>,
    pub nodes: Vec<Node>,
    pub materials: Vec<Material>,
    pub base_materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub skeletons: Vec<Skeleton>,
    pub animations: Vec<NodeAnimation>,
    pub audio_tracks: Vec<AudioTrack>,
    pub overlays: Vec<OverlaySpec>,
    pub emitters: Vec<EmitterSpec>,
    pub particle_instances: Vec<ParticleInstance>,
    pub cached_blases: Vec<Option<Blas>>,
    pub physics_cache: crate::physics::PhysicsCache,
    pub environment: Environment,
    pub render: RenderSettings,
    pub active_camera: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct CompiledNode {
    pub name: String,
    pub parent: Option<usize>,
    pub local_trs: Trs,
    pub mesh_id: Option<usize>,
    pub material_id: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct SceneStats {
    pub nodes: usize,
    pub triangles: usize,
    pub materials: usize,
    pub lights: usize,
    pub bvh_nodes: usize,
    pub blas_count: usize,
    pub tlas_instances: usize,
    pub tlas_nodes: usize,
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

#[derive(Clone, Debug)]
pub struct CompiledScene {
    pub triangles: Vec<Triangle>,
    pub tri_light_ids: Vec<i32>,
    pub bvh: Bvh,
    pub blases: Vec<Blas>,
    pub tlas: Tlas,
    pub use_tlas: bool,
    pub meshes: Vec<Mesh>,
    pub instances: Vec<CompiledNode>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub lights: Vec<Light>,
    pub environment: Environment,
    pub camera: Camera,
    pub render: RenderSettings,
    pub audio_tracks: Vec<AudioTrack>,
    pub overlays: Vec<OverlaySpec>,
    pub bounds: Aabb,
    pub stats: SceneStats,
}

#[derive(Clone, Debug)]
pub struct ImportedPart {
    pub name: String,
    pub mesh: Mesh,
    pub material: Material,
}

#[derive(Clone, Debug, Default)]
pub struct ImportedBundle {
    pub parts: Vec<ImportedPart>,
    pub lights: Vec<Light>,
}

pub trait AssetLoader {
    fn load(&self, path: &str, span: Span) -> Result<Vec<ImportedPart>, Diagnostic>;
    fn load_bundle(&self, path: &str, span: Span) -> Result<ImportedBundle, Diagnostic> {
        Ok(ImportedBundle {
            parts: self.load(path, span)?,
            lights: Vec::new(),
        })
    }
    fn load_texture(&self, path: &str, _srgb: bool, span: Span) -> Result<Texture, Diagnostic> {
        Err(Diagnostic::error(
            "IO001",
            format!("texture '{path}' requires an asset loader"),
            span,
        ))
    }
    fn resolve_audio_path(&self, path: &str, span: Span) -> Result<PathBuf, Diagnostic> {
        Err(Diagnostic::error(
            "IO001",
            format!("audio clip '{path}' requires an asset loader"),
            span,
        ))
    }
}
