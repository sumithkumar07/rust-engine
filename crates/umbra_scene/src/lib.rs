#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub mod audit;
pub mod character;
pub mod material_nodes;
pub mod physics;
pub mod rigging;

use material_nodes::{ColorStop, MaterialGraph, NodeSlot, NoiseKind, ShaderNodeOp};
use physics::{
    compute_physics_collider, evaluate_emitter_instances, simulate_physics_at_frame, EmitterSpec,
    ParticleInstance, PhysInputBody, PhysicsMode, PhysicsProps,
};
use rigging::{
    compute_auto_skin_weights, deform_skinned_morph_mesh, mat3_to_quat, solve_two_bone_ik, Bone,
    IkChain, MorphTarget, Skeleton, SkinWeights,
};
use umbra_dsl::{Diagnostic, Document, Entry, Severity, Span, Statement, StatementKind, Value};
pub use umbra_geom::Triangle;
use umbra_geom::{
    csg::{csg_op, CsgOp},
    make_primitive,
    modeling::{
        array_linear, array_radial, bend_mesh, bevel_mesh, extrude_polygon, mirror_mesh,
        revolve_profile, subdiv_mesh, sweep_spline_tube, taper_mesh,
    },
    repair::{repair_mesh, validate_mesh_extended, weld_vertices},
    sdf::{polygonize_sdf, SdfOp, SdfShape, SdfTerm},
    validate_mesh, Blas, Bvh, Mesh, Primitive, Tlas, TlasInstance,
};
use umbra_math::{Aabb, Mat4, Quat, Vec2, Vec3};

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

#[derive(Default)]
struct NodeAssets {
    templates: HashMap<String, (usize, Option<String>)>,
    part_transforms: HashMap<String, (usize, Mat4)>,
    part_bounds: HashMap<String, Aabb>,
    imported: HashMap<String, Vec<(usize, u32)>>,
    imported_lights: HashMap<String, Vec<Light>>,
}

pub fn build_from_document(doc: &Document) -> (SceneGraph, Vec<Diagnostic>) {
    build_from_document_with_loader(doc, None)
}

pub fn build_from_document_with_loader(
    doc: &Document,
    loader: Option<&dyn AssetLoader>,
) -> (SceneGraph, Vec<Diagnostic>) {
    let mut graph = SceneGraph {
        title: doc.title.clone(),
        ..Default::default()
    };
    let mut errors = Vec::new();
    let mut material_ids: HashMap<String, u32> = HashMap::new();
    let mut tex_cache: HashMap<(String, bool), usize> = HashMap::new();
    let mut assets = NodeAssets::default();
    let mut placements: Vec<character::ClipPlacement> = Vec::new();
    graph.materials.push(Material::default());
    material_ids.insert("default".into(), 0);

    for stmt in &doc.statements {
        match stmt.kind {
            StatementKind::Import => {
                let path = stmt
                    .entries
                    .first()
                    .and_then(|e| e.value.as_str())
                    .unwrap_or("");
                let Some(loader) = loader else {
                    errors.push(
                        Diagnostic::error(
                            "IO001",
                            format!("asset import '{path}' requires an asset loader"),
                            stmt.span,
                        )
                        .with_hint(
                            "use the umbra CLI or pass an AssetLoader to build_from_document_with_loader",
                        ),
                    );
                    continue;
                };
                let alias = stmt.name.clone().unwrap_or_else(|| {
                    std::path::Path::new(path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("asset")
                        .to_string()
                });
                match loader.load_bundle(path, stmt.span) {
                    Ok(bundle) => {
                        let mut loaded = Vec::with_capacity(bundle.parts.len());
                        for part in bundle.parts {
                            errors.extend(validate_mesh(&part.mesh, &part.name, stmt.span, false));
                            let mesh_id = graph.meshes.len();
                            graph.meshes.push(part.mesh);
                            let mat_id = graph.materials.len() as u32;
                            graph.materials.push(part.material);
                            loaded.push((mesh_id, mat_id));
                        }
                        assets.imported.insert(alias.clone(), loaded);
                        if !bundle.lights.is_empty() {
                            assets.imported_lights.insert(alias, bundle.lights);
                        }
                    }
                    Err(d) => errors.push(d),
                }
            }
            StatementKind::Render => {
                read_render(stmt, &mut graph.render, &mut errors);
            }
            StatementKind::Environment => {
                let has_explicit_color = stmt.entries.iter().any(|e| e.key == "color");
                for e in &stmt.entries {
                    match e.key.as_str() {
                        "color" => {
                            if let Some(v) = e.value.as_vec3() {
                                graph.environment.color = Vec3::new(v[0], v[1], v[2]);
                            } else {
                                bad_value(e, "vec3 [r, g, b]", &mut errors);
                            }
                        }
                        "strength" => {
                            if let Some(n) = e.value.as_number() {
                                graph.environment.strength = n.max(0.0);
                            } else {
                                bad_value(e, "number", &mut errors);
                            }
                        }
                        "hdri" => {
                            let Some(path) = e.value.as_str() else {
                                bad_value(e, "quoted HDRI path string", &mut errors);
                                continue;
                            };
                            let tex_id = load_material_texture(
                                path,
                                true,
                                e.span,
                                loader,
                                &mut graph.textures,
                                &mut tex_cache,
                                &mut errors,
                            );
                            graph.environment.hdri = tex_id;
                            if !has_explicit_color {
                                graph.environment.color = Vec3::ONE;
                            }
                        }
                        "sky" => {
                            if let Some(b) = e.value.as_bool() {
                                graph.environment.sky = b;
                                if b && !has_explicit_color {
                                    graph.environment.color = Vec3::ONE;
                                }
                            } else {
                                bad_value(e, "true or false", &mut errors);
                            }
                        }
                        "sun_direction" => {
                            if let Some(v) = e.value.as_vec3() {
                                graph.environment.sun_direction =
                                    Vec3::new(v[0], v[1], v[2]).normalize_or(Vec3::Y);
                            } else {
                                bad_value(e, "vec3 [x, y, z]", &mut errors);
                            }
                        }
                        "turbidity" => {
                            if let Some(n) = e.value.as_number() {
                                graph.environment.turbidity = n.clamp(1.0, 10.0);
                            } else {
                                bad_value(e, "number in 1..10", &mut errors);
                            }
                        }
                        "fog_density" => {
                            if let Some(n) = e.value.as_number() {
                                graph.environment.fog_density = n.max(0.0);
                            } else {
                                bad_value(e, "non-negative number", &mut errors);
                            }
                        }
                        "ground_fade" => {
                            if let Some(b) = e.value.as_bool() {
                                graph.environment.ground_fade = if b { 12.0 } else { 0.0 };
                            } else if let Some(n) = e.value.as_number() {
                                graph.environment.ground_fade = n.max(0.0);
                            } else {
                                bad_value(e, "true, false, or fade radius > 0", &mut errors);
                            }
                        }
                        "gravity" => {
                            if let Some(v) = e.value.as_vec3() {
                                graph.environment.gravity = Vec3::new(v[0], v[1], v[2]);
                            } else if let Some(n) = e.value.as_number() {
                                graph.environment.gravity = Vec3::new(0.0, n, 0.0);
                            } else {
                                bad_value(e, "vec3 [x, y, z] or scalar Y gravity", &mut errors);
                            }
                        }
                        _ => {}
                    }
                }
            }
            StatementKind::Material => {
                let name = stmt.name.clone().unwrap_or_default();
                let mat = read_material(
                    stmt,
                    name.clone(),
                    loader,
                    &mut graph.textures,
                    &mut tex_cache,
                    &mut errors,
                );
                let id = graph.materials.len() as u32;
                graph.materials.push(mat);
                material_ids.insert(name.clone(), id);
            }
            StatementKind::Camera => {
                let name = stmt.name.clone().unwrap_or_default();
                let track = key_opt_str(stmt, "track");
                if let Some(cam) = read_camera(stmt, track.is_some(), &mut errors) {
                    let id = graph.nodes.len();
                    graph.nodes.push(Node {
                        name: name.clone(),
                        parent: None,
                        base_trs: Trs::default(),
                        local_trs: Trs::default(),
                        transform: Mat4::IDENTITY,
                        base_camera: Some(cam),
                        base_light: None,
                        base_mesh: None,
                        skin: None,
                        morphs: Vec::new(),
                        physics: PhysicsProps::default(),
                        kind: NodeKind::Camera(cam),
                        material_ref: None,
                        track,
                        attach: None,
                        span: stmt.span,
                    });
                    if graph.active_camera.is_none() {
                        graph.active_camera = Some(id);
                    }
                }
            }
            StatementKind::Light => {
                let name = stmt.name.clone().unwrap_or_default();
                let local_trs = read_trs(stmt, &mut errors);
                let transform = local_trs.to_mat4();
                let track = key_opt_str(stmt, "track");
                if let Some(local_light) = read_light(stmt, Mat4::IDENTITY, &mut errors) {
                    let world_light = transform_light(&local_light, transform);
                    graph.nodes.push(Node {
                        name,
                        parent: None,
                        base_trs: local_trs,
                        local_trs,
                        transform: Mat4::IDENTITY,
                        base_camera: None,
                        base_light: Some(local_light),
                        base_mesh: None,
                        skin: None,
                        morphs: Vec::new(),
                        physics: PhysicsProps::default(),
                        kind: NodeKind::Light(world_light),
                        material_ref: None,
                        track,
                        attach: None,
                        span: stmt.span,
                    });
                }
            }
            StatementKind::Skeleton => {
                let skel = read_skeleton(stmt, &mut errors);
                graph.skeletons.push(skel);
            }
            StatementKind::Character => {
                let skel = character::read_character(stmt, &mut errors);
                graph.skeletons.push(skel);
            }
            StatementKind::Play => {
                if let Some(pl) = character::read_placement(stmt, &mut errors) {
                    placements.push(pl);
                }
            }
            StatementKind::Part | StatementKind::Group | StatementKind::Instance => {
                build_node(
                    stmt,
                    None,
                    Mat4::IDENTITY,
                    &mut assets,
                    &mut graph,
                    &mut errors,
                );
            }
            StatementKind::Animate => {
                if let Some(anim) = read_animation(stmt, &mut errors) {
                    graph.animations.push(anim);
                }
            }
            StatementKind::Audio => {
                if let Some(track) = read_audio(stmt, loader, &mut errors) {
                    graph.audio_tracks.push(track);
                }
            }
            StatementKind::Overlay => {
                if let Some(ov) = read_overlay(stmt, &mut errors) {
                    graph.overlays.push(ov);
                }
            }
            StatementKind::Emitter => {
                if let Some(em) = read_emitter(stmt, &mut graph.meshes, &mut errors) {
                    graph.emitters.push(em);
                }
            }
            StatementKind::Scene => {}
        }
    }

    graph.base_materials = graph.materials.clone();

    if !placements.is_empty() {
        let tracks = character::expand_placements(&placements, &graph.skeletons, &mut errors);
        graph.animations.extend(tracks);
    }
    for node in &graph.nodes {
        if let Some(att) = &node.attach {
            let ok = att.split_once('.').is_some_and(|(s, b)| {
                graph
                    .skeletons
                    .iter()
                    .any(|sk| sk.name == s && sk.bones.iter().any(|bn| bn.name == b))
            });
            if !ok {
                let mut joints: Vec<String> = graph
                    .skeletons
                    .iter()
                    .flat_map(|sk| {
                        sk.bones
                            .iter()
                            .map(move |b| format!("{}.{}", sk.name, b.name))
                    })
                    .collect();
                joints.sort_unstable();
                errors.push(
                    Diagnostic::error(
                        "CHR003",
                        format!("undefined attach joint '{att}' on '{}'", node.name),
                        node.span,
                    )
                    .with_hint(if joints.is_empty() {
                        "declare a character first: character \"robot\" { height 1.8; }".to_string()
                    } else {
                        format!("available joints: {}", joints.join(", "))
                    }),
                );
            }
        }
    }

    for anim in &graph.animations {
        let is_bone = anim.target.split_once('.').is_some_and(|(s, b)| {
            graph.skeletons.iter().any(|sk| {
                sk.name == s
                    && (sk.bones.iter().any(|bn| bn.name == b)
                        || sk.ik_chains.iter().any(|ic| ic.name == b))
            })
        });
        let is_node = graph.nodes.iter().any(|n| n.name == anim.target);
        let is_mat = graph.materials.iter().any(|m| m.name == anim.target);
        if !is_bone && !is_node && !is_mat {
            errors.push(
                Diagnostic::error(
                    "SCN001",
                    format!("undefined animation target '{}'", anim.target),
                    anim.span,
                )
                .with_hint(
                    "animate must name an existing part, group, instance, camera, light, material, skeleton.bone, or skeleton.ik_chain",
                ),
            );
        }
    }

    for node in &graph.nodes {
        if let Some(t) = &node.track {
            if !graph.nodes.iter().any(|n| &n.name == t) {
                errors.push(
                    Diagnostic::error("SCN001", format!("undefined track target '{t}'"), node.span)
                        .with_hint("track must name an existing part, group, or instance"),
                );
            }
        }
    }

    let mut available: Vec<String> = material_ids.keys().cloned().collect();
    available.sort_unstable();
    for node in &mut graph.nodes {
        if let Some((mat_name, span)) = &node.material_ref {
            if let Some(&id) = material_ids.get(mat_name) {
                if let NodeKind::Mesh(_, mat_id) = &mut node.kind {
                    *mat_id = id;
                }
            } else {
                errors.push(
                    Diagnostic::error("SCN001", format!("undefined material '{mat_name}'"), *span)
                        .with_hint(format!("available materials: {}", available.join(", "))),
                );
            }
        }
    }
    for em in &mut graph.emitters {
        if let Some((mat_name, span)) = &em.material_ref {
            if let Some(&id) = material_ids.get(mat_name) {
                em.material_id = id;
            } else {
                errors.push(
                    Diagnostic::error("SCN001", format!("undefined material '{mat_name}'"), *span)
                        .with_hint(format!("available materials: {}", available.join(", "))),
                );
            }
        }
    }
    if !graph.emitters.is_empty() {
        graph.particle_instances =
            evaluate_emitter_instances(&graph.emitters, graph.render.fps, 0.0);
    }
    ensure_static_blas_cache(&mut graph);

    (graph, errors)
}

fn build_node(
    stmt: &Statement,
    parent_idx: Option<usize>,
    parent_mat: Mat4,
    assets: &mut NodeAssets,
    graph: &mut SceneGraph,
    errors: &mut Vec<Diagnostic>,
) {
    let attach = key_opt_str(stmt, "attach");
    let mut local_trs = read_trs(stmt, errors);
    let mut transform = parent_mat * local_trs.to_mat4();
    let name = stmt.name.clone().unwrap_or_default();
    if let Some(scale) = scale_of(&transform) {
        if scale.x <= 0.0 || scale.y <= 0.0 || scale.z <= 0.0 {
            errors.push(
                Diagnostic::error(
                    "SCN004",
                    format!("non-positive scale on '{name}'"),
                    stmt.span,
                )
                .with_hint("all scale components must be > 0"),
            );
        }
    } else {
        errors.push(Diagnostic::error(
            "SCN004",
            format!("singular transform on '{name}'"),
            stmt.span,
        ));
    }

    match stmt.kind {
        StatementKind::Group => {
            let group_idx = graph.nodes.len();
            let track = key_opt_str(stmt, "track");
            graph.nodes.push(Node {
                name: name.clone(),
                parent: parent_idx,
                base_trs: local_trs,
                local_trs,
                transform,
                base_camera: None,
                base_light: None,
                base_mesh: None,
                skin: None,
                morphs: Vec::new(),
                physics: PhysicsProps::default(),
                kind: NodeKind::Group,
                material_ref: None,
                track,
                attach: attach.clone(),
                span: stmt.span,
            });
            for child in &stmt.children {
                build_node(child, Some(group_idx), transform, assets, graph, errors);
            }
            let mut grp_bounds = Aabb::empty();
            for node in graph.nodes.iter().skip(group_idx + 1) {
                if let NodeKind::Mesh(mid, _) = node.kind {
                    if let Some(m) = graph.meshes.get(mid) {
                        grp_bounds = grp_bounds.union(world_mesh_aabb(m, node.transform));
                    }
                }
            }
            if grp_bounds.min.x <= grp_bounds.max.x {
                let delta = compute_alignment_delta(stmt, grp_bounds, local_trs, assets, errors);
                if delta.length_squared() > 0.0 {
                    local_trs.translation += delta;
                    transform = parent_mat * local_trs.to_mat4();
                    graph.nodes[group_idx].base_trs = local_trs;
                    graph.nodes[group_idx].local_trs = local_trs;
                    graph.nodes[group_idx].transform = transform;
                    let shift = Mat4::from_translation(delta);
                    for node in graph.nodes.iter_mut().skip(group_idx + 1) {
                        node.transform = shift * node.transform;
                    }
                    grp_bounds = Aabb {
                        min: grp_bounds.min + delta,
                        max: grp_bounds.max + delta,
                    };
                }
                if !name.is_empty() {
                    assets.part_bounds.insert(name, grp_bounds);
                }
            }
        }
        StatementKind::Part | StatementKind::Instance => {
            let track = key_opt_str(stmt, "track");
            let mesh_entry = stmt.entries.iter().find(|e| e.key == "mesh");
            let explicit_mat = stmt
                .entries
                .iter()
                .find(|e| e.key == "material")
                .and_then(|e| e.value.as_str().map(|s| (s.to_string(), e.span)));

            if mesh_entry.is_none() && stmt.kind == StatementKind::Instance {
                if let Some(imported_parts) = assets.imported.get(&name).cloned() {
                    if imported_parts.len() == 1 {
                        let (mesh_id, default_mat_id) = imported_parts[0];
                        graph.nodes.push(Node {
                            name: name.clone(),
                            parent: parent_idx,
                            base_trs: local_trs,
                            local_trs,
                            transform,
                            base_camera: None,
                            base_light: None,
                            base_mesh: None,
                            skin: None,
                            morphs: Vec::new(),
                            physics: PhysicsProps::default(),
                            kind: NodeKind::Mesh(mesh_id, default_mat_id),
                            material_ref: explicit_mat,
                            track,
                            attach: None,
                            span: stmt.span,
                        });
                    } else {
                        let group_idx = graph.nodes.len();
                        graph.nodes.push(Node {
                            name: name.clone(),
                            parent: parent_idx,
                            base_trs: local_trs,
                            local_trs,
                            transform,
                            base_camera: None,
                            base_light: None,
                            base_mesh: None,
                            skin: None,
                            morphs: Vec::new(),
                            physics: PhysicsProps::default(),
                            kind: NodeKind::Group,
                            material_ref: None,
                            track,
                            attach: None,
                            span: stmt.span,
                        });
                        for (idx, (mesh_id, default_mat_id)) in
                            imported_parts.into_iter().enumerate()
                        {
                            graph.nodes.push(Node {
                                name: format!("{name}_{idx}"),
                                parent: Some(group_idx),
                                base_trs: Trs::default(),
                                local_trs: Trs::default(),
                                transform,
                                base_camera: None,
                                base_light: None,
                                base_mesh: None,
                                skin: None,
                                morphs: Vec::new(),
                                physics: PhysicsProps::default(),
                                kind: NodeKind::Mesh(mesh_id, default_mat_id),
                                material_ref: explicit_mat.clone(),
                                track: None,
                                attach: None,
                                span: stmt.span,
                            });
                        }
                    }
                    if let Some(imp_lights) = assets.imported_lights.get(&name) {
                        for lt in imp_lights {
                            // Emissive imported meshes regenerate `:emitter` lights at compile time.
                            if lt.name.contains("_emitter") {
                                continue;
                            }
                            let cloned = transform_light(lt, transform);
                            graph.nodes.push(Node {
                                name: cloned.name.clone(),
                                parent: parent_idx,
                                base_trs: local_trs,
                                local_trs,
                                transform,
                                base_camera: None,
                                base_light: Some(lt.clone()),
                                base_mesh: None,
                                skin: None,
                                morphs: Vec::new(),
                                physics: PhysicsProps::default(),
                                kind: NodeKind::Light(cloned),
                                material_ref: None,
                                track: None,
                                attach: None,
                                span: stmt.span,
                            });
                        }
                    }
                    return;
                }
            }

            let visible = stmt
                .entries
                .iter()
                .find(|e| e.key == "visible")
                .and_then(|e| e.value.as_bool())
                .unwrap_or(true);
            let mut inherited_mat: Option<(String, Span)> = None;
            let mesh_id = match mesh_entry {
                Some(e) => {
                    let mut m = build_mesh_entry(e, errors);
                    let prim_name = e
                        .value
                        .as_list()
                        .and_then(|l| l.first())
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if stmt.kind == StatementKind::Part {
                        apply_part_modifiers(stmt, transform, &mut m, assets, graph, errors);
                    }
                    let require_manifold = stmt
                        .entries
                        .iter()
                        .find(|en| en.key == "manifold")
                        .and_then(|en| en.value.as_bool())
                        .unwrap_or(!matches!(prim_name, "plane" | "disk"));
                    let check_self_intersection = stmt
                        .entries
                        .iter()
                        .find(|en| en.key == "check_self_intersection")
                        .and_then(|en| en.value.as_bool())
                        .unwrap_or(false);
                    let min_wall = stmt
                        .entries
                        .iter()
                        .find(|en| en.key == "min_wall_thickness")
                        .and_then(|en| en.value.as_number());
                    errors.extend(validate_mesh_extended(
                        &m,
                        &name,
                        stmt.span,
                        require_manifold,
                        check_self_intersection,
                        min_wall,
                    ));
                    let id = graph.meshes.len();
                    graph.meshes.push(m);
                    if stmt.kind == StatementKind::Part && !name.is_empty() {
                        assets.templates.insert(
                            name.clone(),
                            (id, explicit_mat.as_ref().map(|(s, _)| s.clone())),
                        );
                        assets.part_transforms.insert(name.clone(), (id, transform));
                    }
                    id
                }
                None if stmt.kind == StatementKind::Instance => {
                    if let Some((tmpl_id, tmpl_mat)) = assets.templates.get(&name) {
                        if explicit_mat.is_none() {
                            inherited_mat = tmpl_mat.as_ref().map(|s| (s.clone(), stmt.span));
                        }
                        *tmpl_id
                    } else {
                        let mut available: Vec<String> = assets.templates.keys().cloned().collect();
                        available.extend(assets.imported.keys().cloned());
                        available.sort_unstable();
                        available.dedup();
                        let hint = if available.is_empty() {
                            "define a 'part' or 'import' before instancing it, or add 'mesh ...;'"
                                .to_string()
                        } else {
                            format!("available parts/imports: {}", available.join(", "))
                        };
                        errors.push(
                            Diagnostic::error(
                                "SCN001",
                                format!("undefined part or asset '{name}' for instance"),
                                stmt.span,
                            )
                            .with_hint(hint),
                        );
                        let id = graph.meshes.len();
                        graph.meshes.push(Mesh::default());
                        id
                    }
                }
                None => {
                    errors.push(
                        Diagnostic::error(
                            "DSL003",
                            format!("part '{name}' is missing a mesh statement"),
                            stmt.span,
                        )
                        .with_hint("add e.g. 'mesh sphere 0.5;'"),
                    );
                    let id = graph.meshes.len();
                    graph.meshes.push(Mesh::default());
                    id
                }
            };
            if !visible {
                return;
            }
            let mut node_skin = None;
            let mut node_morphs = Vec::new();
            let mut node_base_mesh = None;
            let mut node_physics = PhysicsProps::default();
            if stmt.kind == StatementKind::Part {
                let (sk, ms) = build_part_rig_and_morphs(
                    stmt,
                    &graph.meshes[mesh_id],
                    &graph.skeletons,
                    errors,
                );
                if sk.is_some() || !ms.is_empty() {
                    node_base_mesh = Some(graph.meshes[mesh_id].clone());
                }
                node_skin = sk;
                node_morphs = ms;
                let prim_name = mesh_entry
                    .and_then(|e| e.value.as_list())
                    .and_then(|l| l.first())
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                node_physics = read_physics_props(
                    stmt,
                    &graph.meshes[mesh_id],
                    local_trs.scale,
                    prim_name,
                    errors,
                );
            }
            let material_ref = explicit_mat.or(inherited_mat);
            let wb = world_mesh_aabb(&graph.meshes[mesh_id], transform);
            if wb.min.x <= wb.max.x {
                let delta = compute_alignment_delta(stmt, wb, local_trs, assets, errors);
                if delta.length_squared() > 0.0 {
                    local_trs.translation += delta;
                    transform = parent_mat * local_trs.to_mat4();
                }
                if !name.is_empty() {
                    let final_wb = world_mesh_aabb(&graph.meshes[mesh_id], transform);
                    assets.part_bounds.insert(name.clone(), final_wb);
                    if stmt.kind == StatementKind::Part {
                        assets
                            .part_transforms
                            .insert(name.clone(), (mesh_id, transform));
                    }
                }
            }
            graph.nodes.push(Node {
                name,
                parent: parent_idx,
                base_trs: local_trs,
                local_trs,
                transform,
                base_camera: None,
                base_light: None,
                base_mesh: node_base_mesh,
                skin: node_skin,
                morphs: node_morphs,
                physics: node_physics,
                kind: NodeKind::Mesh(mesh_id, 0),
                material_ref,
                track,
                attach: attach.clone(),
                span: stmt.span,
            });
        }
        StatementKind::Light => {
            let track = key_opt_str(stmt, "track");
            if let Some(local_light) = read_light(stmt, Mat4::IDENTITY, errors) {
                let world_light = transform_light(&local_light, transform);
                graph.nodes.push(Node {
                    name,
                    parent: parent_idx,
                    base_trs: local_trs,
                    local_trs,
                    transform: Mat4::IDENTITY,
                    base_camera: None,
                    base_light: Some(local_light),
                    base_mesh: None,
                    skin: None,
                    morphs: Vec::new(),
                    physics: PhysicsProps::default(),
                    kind: NodeKind::Light(world_light),
                    material_ref: None,
                    track,
                    attach: None,
                    span: stmt.span,
                });
            }
        }
        StatementKind::Camera => {
            let track = key_opt_str(stmt, "track");
            if let Some(mut cam) = read_camera(stmt, track.is_some(), errors) {
                let base_cam = cam;
                cam.pos = transform.transform_point(cam.pos);
                cam.forward = transform.transform_vec(cam.forward).normalize();
                cam.right = transform.transform_vec(cam.right).normalize();
                cam.up = transform.transform_vec(cam.up).normalize();
                graph.nodes.push(Node {
                    name,
                    parent: parent_idx,
                    base_trs: local_trs,
                    local_trs,
                    transform: Mat4::IDENTITY,
                    base_camera: Some(base_cam),
                    base_light: None,
                    base_mesh: None,
                    skin: None,
                    morphs: Vec::new(),
                    physics: PhysicsProps::default(),
                    kind: NodeKind::Camera(cam),
                    material_ref: None,
                    track,
                    attach: None,
                    span: stmt.span,
                });
            }
        }
        _ => {}
    }
}

fn build_mesh_entry(e: &Entry, errors: &mut Vec<Diagnostic>) -> Mesh {
    let items = match &e.value {
        Value::List(items) => items.as_slice(),
        _ => {
            errors.push(Diagnostic::error(
                "DSL004",
                "mesh expects '<primitive> <args...>'",
                e.span,
            ));
            return Mesh::default();
        }
    };
    let name = items.first().and_then(|v| v.as_str()).unwrap_or("");
    if name == "extrude" {
        return build_extrude_mesh(items, e.span, errors);
    }
    if name == "lathe" || name == "revolve" {
        return build_lathe_mesh(items, e.span, errors);
    }
    if name == "tube" {
        return build_tube_mesh(items, e.span, errors);
    }
    if name == "sdf" {
        return build_sdf_mesh(items, e.span, errors);
    }
    let Some(prim) = Primitive::from_name(name) else {
        errors.push(
            Diagnostic::error("DSL004", format!("unknown primitive '{name}'"), e.span).with_hint(
                "valid primitives: plane, box, sphere, cylinder, cone, torus, disk, cyclorama, extrude, lathe, tube, sdf",
            ),
        );
        return Mesh::default();
    };
    let args: Vec<f32> = items.iter().skip(1).filter_map(|v| v.as_number()).collect();
    if args.len() != items.len() - 1 {
        errors.push(Diagnostic::error(
            "DSL004",
            "primitive arguments must be numbers",
            e.span,
        ));
    }
    match make_primitive(prim, &args, e.span) {
        Ok(m) => m,
        Err(d) => {
            errors.push(d);
            Mesh::default()
        }
    }
}

fn parse_points_2d(items: &[Value], start_idx: usize) -> Option<Vec<Vec2>> {
    let coords: Vec<f32> = if items.len() == start_idx + 1 {
        items[start_idx]
            .as_list()?
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    } else {
        items[start_idx..]
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    };
    if coords.len() < 4 || coords.len() % 2 != 0 {
        return None;
    }
    Some(
        coords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| Vec2::new(c[0], c[1]))
            .collect(),
    )
}

fn build_extrude_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let Some(depth) = items.get(1).and_then(|v| v.as_number()) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "extrude expects '<depth> [x0, y0, ...]'",
            span,
        ));
        return Mesh::default();
    };
    let Some(pts) = parse_points_2d(items, 2) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "extrude profile requires >= 3 2D points [x0, y0, x1, y1, ...]",
            span,
        ));
        return Mesh::default();
    };
    if pts.len() < 3 || depth.abs() <= 1e-6 {
        errors.push(Diagnostic::error(
            "DSL004",
            "extrude requires >= 3 points and non-zero depth",
            span,
        ));
        return Mesh::default();
    }
    extrude_polygon(&pts, depth)
}

fn build_lathe_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let Some(segs_f) = items.get(1).and_then(|v| v.as_number()) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "lathe expects '<segments> [r0, y0, r1, y1, ...]' (or optional angle)",
            span,
        ));
        return Mesh::default();
    };
    let (angle, pts_slice, prof_idx) =
        if items.len() >= 4 && items[2].as_number().is_some() && items[3].as_list().is_some() {
            (items[2].as_number().unwrap_or(360.0), items, 3usize)
        } else if items.len() >= 4 && items[2].as_list().is_some() && items[3].as_number().is_some()
        {
            (items[3].as_number().unwrap_or(360.0), &items[..3], 2usize)
        } else {
            (360.0, items, 2usize)
        };
    let Some(pts) = parse_points_2d(pts_slice, prof_idx) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "lathe profile requires >= 2 2D points [r0, y0, r1, y1, ...]",
            span,
        ));
        return Mesh::default();
    };
    revolve_profile(&pts, segs_f.round().clamp(3.0, 720.0) as u32, angle)
}

fn parse_points_3d(items: &[Value], start_idx: usize) -> Option<Vec<Vec3>> {
    if items.len() == start_idx + 1 {
        let list = items[start_idx].as_list()?;
        if list.first().is_some_and(|v| v.as_vec3().is_some()) {
            let mut pts = Vec::with_capacity(list.len());
            for item in list {
                let v = item.as_vec3()?;
                pts.push(Vec3::new(v[0], v[1], v[2]));
            }
            return (pts.len() >= 2).then_some(pts);
        }
    }
    let coords: Vec<f32> = if items.len() == start_idx + 1 {
        items[start_idx]
            .as_list()?
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    } else {
        items[start_idx..]
            .iter()
            .filter_map(|v| v.as_number())
            .collect()
    };
    if coords.len() < 6 || coords.len() % 3 != 0 {
        return None;
    }
    Some(
        coords
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect(),
    )
}

fn build_tube_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let Some(radius) = items.get(1).and_then(|v| v.as_number()) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "tube expects '<radius> [radial_segs] [x0, y0, z0, x1, y1, z1, ...]'",
            span,
        ));
        return Mesh::default();
    };
    if radius <= 1e-6 {
        errors.push(Diagnostic::error("DSL004", "tube radius must be > 0", span));
        return Mesh::default();
    }
    let (radial_segs, pts_slice, pts_idx) =
        if items.len() >= 4 && items[2].as_number().is_some() && items[3].as_list().is_some() {
            (
                items[2].as_number().unwrap_or(16.0).round().max(6.0) as u32,
                items,
                3usize,
            )
        } else if items.len() >= 4 && items[2].as_list().is_some() && items[3].as_number().is_some()
        {
            (
                items[3].as_number().unwrap_or(16.0).round().max(6.0) as u32,
                &items[..3],
                2usize,
            )
        } else {
            (16u32, items, 2usize)
        };
    let Some(pts) = parse_points_3d(pts_slice, pts_idx) else {
        errors.push(Diagnostic::error(
            "DSL004",
            "tube requires >= 2 3D control points [[x0,y0,z0], [x1,y1,z1], ...] or flat [x0,y0,z0,...]",
            span,
        ));
        return Mesh::default();
    };
    let path_steps = ((pts.len() - 1) * 8).clamp(8, 96) as u32;
    let m = sweep_spline_tube(radius, &pts, path_steps, radial_segs);
    if m.indices.is_empty() {
        errors.push(Diagnostic::error(
            "DSL004",
            "tube control points collapsed (need distinct endpoints)",
            span,
        ));
    }
    m
}

fn parse_sdf_shape(items: &[Value], idx: usize) -> Option<(SdfShape, usize)> {
    let kind = items.get(idx)?.as_str()?;
    match kind {
        "sphere" => {
            let c = items.get(idx + 1)?.as_vec3()?;
            let r = items.get(idx + 2)?.as_number()?;
            Some((
                SdfShape::Sphere {
                    center: Vec3::new(c[0], c[1], c[2]),
                    radius: r,
                },
                idx + 3,
            ))
        }
        "box" => {
            let c = items.get(idx + 1)?.as_vec3()?;
            let h = items.get(idx + 2)?.as_vec3()?;
            let (round, next) = if let Some(rn) = items.get(idx + 3).and_then(|v| v.as_number()) {
                (rn, idx + 4)
            } else {
                (0.0, idx + 3)
            };
            Some((
                SdfShape::Box {
                    center: Vec3::new(c[0], c[1], c[2]),
                    half: Vec3::new(h[0], h[1], h[2]),
                    round,
                },
                next,
            ))
        }
        "capsule" => {
            let a = items.get(idx + 1)?.as_vec3()?;
            let b = items.get(idx + 2)?.as_vec3()?;
            let r = items.get(idx + 3)?.as_number()?;
            Some((
                SdfShape::Capsule {
                    a: Vec3::new(a[0], a[1], a[2]),
                    b: Vec3::new(b[0], b[1], b[2]),
                    radius: r,
                },
                idx + 4,
            ))
        }
        "torus" => {
            let c = items.get(idx + 1)?.as_vec3()?;
            let major = items.get(idx + 2)?.as_number()?;
            let minor = items.get(idx + 3)?.as_number()?;
            Some((
                SdfShape::Torus {
                    center: Vec3::new(c[0], c[1], c[2]),
                    major,
                    minor,
                },
                idx + 4,
            ))
        }
        _ => None,
    }
}

fn build_sdf_mesh(items: &[Value], span: Span, errors: &mut Vec<Diagnostic>) -> Mesh {
    let (res, mut cur) = if let Some(r) = items.get(1).and_then(|v| v.as_number()) {
        (r.round().clamp(12.0, 72.0) as u32, 2usize)
    } else {
        (32u32, 1usize)
    };
    let Some((first_shape, next_idx)) = parse_sdf_shape(items, cur) else {
        errors.push(
            Diagnostic::error(
                "DSL004",
                "sdf expects '[res] sphere|box|capsule|torus ... [<op> <shape> ...]'",
                span,
            )
            .with_hint(
                "example: mesh sdf 32 sphere [0,0,0] 0.6 smooth_union 0.2 capsule [0,0,0] [0,0.8,0] 0.25",
            ),
        );
        return Mesh::default();
    };
    cur = next_idx;
    let mut terms = vec![SdfTerm {
        op: SdfOp::Union,
        shape: first_shape,
    }];
    while cur < items.len() {
        let Some(op_kw) = items[cur].as_str() else {
            errors.push(Diagnostic::error(
                "DSL004",
                "expected SDF blend operator: union, smooth_union, sub, smooth_sub, intersect",
                span,
            ));
            return Mesh::default();
        };
        cur += 1;
        let op = match op_kw {
            "union" => SdfOp::Union,
            "smooth_union" => {
                let Some(k) = items.get(cur).and_then(|v| v.as_number()) else {
                    errors.push(Diagnostic::error(
                        "DSL004",
                        "smooth_union expects blend radius k before next shape",
                        span,
                    ));
                    return Mesh::default();
                };
                cur += 1;
                SdfOp::SmoothUnion(k.max(0.0))
            }
            "sub" | "subtract" => SdfOp::Subtract,
            "smooth_sub" | "smooth_subtract" => {
                let Some(k) = items.get(cur).and_then(|v| v.as_number()) else {
                    errors.push(Diagnostic::error(
                        "DSL004",
                        "smooth_sub expects blend radius k before next shape",
                        span,
                    ));
                    return Mesh::default();
                };
                cur += 1;
                SdfOp::SmoothSubtract(k.max(0.0))
            }
            "intersect" => SdfOp::Intersect,
            other => {
                errors.push(Diagnostic::error(
                    "DSL004",
                    format!("unknown SDF operator '{other}'"),
                    span,
                ));
                return Mesh::default();
            }
        };
        let Some((shape, nx)) = parse_sdf_shape(items, cur) else {
            errors.push(Diagnostic::error(
                "DSL004",
                format!("expected SDF shape after '{op_kw}'"),
                span,
            ));
            return Mesh::default();
        };
        cur = nx;
        terms.push(SdfTerm { op, shape });
    }
    polygonize_sdf(&terms, res)
}

fn read_physics_props(
    stmt: &Statement,
    mesh: &Mesh,
    scale: Vec3,
    prim_name: &str,
    errors: &mut Vec<Diagnostic>,
) -> PhysicsProps {
    let explicit_mode = key_opt_str(stmt, "physics");
    let mode = match explicit_mode.as_deref() {
        Some("dynamic") => PhysicsMode::Dynamic,
        Some("static") => PhysicsMode::Static,
        Some("none") => PhysicsMode::None,
        Some(other) => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown physics mode '{other}'"),
                    stmt.span,
                )
                .with_hint("valid physics modes: dynamic, static, none"),
            );
            PhysicsMode::None
        }
        None => {
            if prim_name == "plane" {
                PhysicsMode::Static
            } else {
                PhysicsMode::None
            }
        }
    };
    let is_plane = prim_name == "plane";
    let is_sphere = prim_name == "sphere";
    let (half_extents, radius) = compute_physics_collider(mesh, scale, is_plane, is_sphere);
    PhysicsProps {
        mode,
        mass: key_number(stmt, "mass", 1.0, errors).clamp(0.01, 100_000.0),
        restitution: key_number(stmt, "restitution", 0.45, errors).clamp(0.0, 1.0),
        friction: key_number(stmt, "friction", 0.5, errors).clamp(0.0, 1.0),
        init_velocity: key_vec3(stmt, "velocity", Vec3::ZERO, errors),
        half_extents,
        radius,
        is_plane,
        is_sphere,
    }
}

fn read_emitter(
    stmt: &Statement,
    meshes: &mut Vec<Mesh>,
    errors: &mut Vec<Diagnostic>,
) -> Option<EmitterSpec> {
    let name = stmt.name.clone().unwrap_or_default();
    let shape = key_opt_str(stmt, "shape").unwrap_or_else(|| "sphere".to_string());
    let proto_mesh = match shape.as_str() {
        "box" => make_primitive(Primitive::Box, &[1.0, 1.0, 1.0], stmt.span).unwrap_or_default(),
        "tetra" | "cone" | "shard" => umbra_geom::cone(0.5, 1.0, 4),
        "sphere" => umbra_geom::sphere(0.5, 10, 6),
        other => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown emitter shape '{other}'"),
                    stmt.span,
                )
                .with_hint("valid emitter shapes: sphere, box, tetra"),
            );
            umbra_geom::sphere(0.5, 10, 6)
        }
    };
    let proto_mesh_id = meshes.len();
    meshes.push(proto_mesh);

    let material_ref = stmt
        .entries
        .iter()
        .find(|e| e.key == "material")
        .and_then(|e| e.value.as_str().map(|s| (s.to_string(), e.span)));

    Some(EmitterSpec {
        name,
        proto_mesh_id,
        material_id: 0,
        material_ref,
        pos: key_vec3(stmt, "pos", Vec3::ZERO, errors),
        dir: key_vec3(stmt, "dir", Vec3::Y, errors),
        spread_deg: key_number(stmt, "spread", 25.0, errors).clamp(0.0, 180.0),
        speed: key_number(stmt, "speed", 3.5, errors).max(0.0),
        gravity: key_number(stmt, "gravity", -9.81, errors),
        rate: key_number(stmt, "rate", 30.0, errors).clamp(0.0, 2000.0),
        max_count: key_number(stmt, "count", 64.0, errors)
            .round()
            .clamp(1.0, 512.0) as u32,
        lifetime_frames: key_number(stmt, "lifetime", 24.0, errors).clamp(1.0, 2000.0),
        start_frame: key_number(stmt, "start_frame", 0.0, errors).max(0.0),
        size: key_number(stmt, "size", 0.05, errors).clamp(0.002, 5.0),
        seed: key_number(stmt, "seed", 42.0, errors).max(0.0) as u64,
        span: stmt.span,
    })
}

fn array_count_ok(mesh: &Mesh, count: u32, e: &Entry, errors: &mut Vec<Diagnostic>) -> bool {
    let tris = mesh.indices.len() / 3;
    let ok = count <= 10_000
        && tris
            .checked_mul(count as usize)
            .is_some_and(|n| n <= 2_000_000)
        && mesh
            .positions
            .len()
            .checked_mul(count as usize)
            .is_some_and(|n| n <= 2_000_000);
    if !ok {
        errors.push(
            Diagnostic::error(
                "DSL004",
                format!(
                    "array count {count} would exceed the 2,000,000 vertex/triangle safety limit"
                ),
                e.span,
            )
            .with_hint("reduce array count or simplify the source mesh"),
        );
    }
    ok
}

fn apply_part_modifiers(
    stmt: &Statement,
    self_world: Mat4,
    mesh: &mut Mesh,
    assets: &NodeAssets,
    graph: &SceneGraph,
    errors: &mut Vec<Diagnostic>,
) {
    let inv_self = self_world.inverse().unwrap_or(Mat4::IDENTITY);
    for e in &stmt.entries {
        match e.key.as_str() {
            "subdiv" => {
                if let Some(n) = e.value.as_number() {
                    if n >= 1.0 {
                        *mesh = subdiv_mesh(mesh, (n.round() as u32).clamp(1, 3));
                    } else {
                        bad_value(e, "subdiv level in 1..=3", errors);
                    }
                } else {
                    bad_value(e, "subdiv level integer in 1..=3", errors);
                }
            }
            "bevel" => {
                if let Some(amt) = e.value.as_number() {
                    if amt > 0.0 {
                        *mesh = bevel_mesh(mesh, amt);
                    }
                } else {
                    bad_value(e, "bevel amount > 0", errors);
                }
            }
            "taper" => {
                if let Some(f) = e.value.as_number() {
                    if f > 0.0 {
                        *mesh = taper_mesh(mesh, f);
                    } else {
                        bad_value(e, "taper scale > 0", errors);
                    }
                } else {
                    bad_value(e, "taper factor > 0", errors);
                }
            }
            "bend" => {
                if let Some(deg) = e.value.as_number() {
                    *mesh = bend_mesh(mesh, deg);
                } else {
                    bad_value(e, "bend angle in degrees", errors);
                }
            }
            "array" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() >= 2 {
                        let count = items[0].as_number().unwrap_or(1.0).round().max(1.0) as u32;
                        if let Some(v) = items[1].as_vec3() {
                            if array_count_ok(mesh, count, e, errors) {
                                *mesh = array_linear(mesh, count, Vec3::new(v[0], v[1], v[2]));
                            }
                            continue;
                        }
                    }
                }
                bad_value(e, "<count> [dx, dy, dz]", errors);
            }
            "radial_array" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() >= 3 {
                        let count = items[0].as_number().unwrap_or(1.0).round().max(1.0) as u32;
                        let angle = items[1].as_number().unwrap_or(360.0);
                        if let Some(v) = items[2].as_vec3() {
                            let axis = Vec3::new(v[0], v[1], v[2]);
                            if let Some(off) = items.get(3).and_then(|x| x.as_vec3()) {
                                mesh.apply_transform(
                                    umbra_math::Mat4::from_translation(Vec3::new(
                                        off[0], off[1], off[2],
                                    )),
                                    umbra_math::Mat3::IDENTITY,
                                );
                            }
                            if array_count_ok(mesh, count, e, errors) {
                                *mesh = array_radial(mesh, count, axis, angle);
                            }
                            continue;
                        }
                    }
                }
                bad_value(
                    e,
                    "<count> <angle_deg> [ax, ay, az] (optional [ox, oy, oz])",
                    errors,
                );
            }
            "mirror" => {
                if let Some(v) = e.value.as_vec3() {
                    *mesh = mirror_mesh(mesh, Vec3::new(v[0], v[1], v[2]));
                } else if let Some(s) = e.value.as_str() {
                    let n = match s {
                        "x" | "X" => Some(Vec3::X),
                        "y" | "Y" => Some(Vec3::Y),
                        "z" | "Z" => Some(Vec3::Z),
                        _ => None,
                    };
                    if let Some(axis) = n {
                        *mesh = mirror_mesh(mesh, axis);
                    } else {
                        bad_value(e, "plane normal [nx, ny, nz] or \"x\"|\"y\"|\"z\"", errors);
                    }
                } else {
                    bad_value(e, "plane normal [nx, ny, nz] or \"x\"|\"y\"|\"z\"", errors);
                }
            }
            "weld" => {
                let tol = e.value.as_number().unwrap_or(1e-4).max(1e-7);
                *mesh = weld_vertices(mesh, tol);
            }
            "repair" => {
                if e.value.as_bool() == Some(true) {
                    *mesh = repair_mesh(mesh, 1e-4);
                }
            }
            "union" | "subtract" | "intersect" => {
                let Some(other_name) = e.value.as_str() else {
                    bad_value(e, "referenced part name", errors);
                    continue;
                };
                let Some(&(other_id, other_world)) = assets.part_transforms.get(other_name) else {
                    errors.push(
                        Diagnostic::error(
                            "SCN001",
                            format!(
                                "CSG target part '{other_name}' is not defined before '{}'",
                                stmt.name.as_deref().unwrap_or("")
                            ),
                            e.span,
                        )
                        .with_hint("define the referenced part earlier in the script"),
                    );
                    continue;
                };
                let Some(mut other) = graph.meshes.get(other_id).cloned() else {
                    continue;
                };
                let rel = inv_self * other_world;
                other.apply_transform(rel, rel.normal_matrix());
                let op = CsgOp::from_name(&e.key).unwrap_or(CsgOp::Union);
                *mesh = csg_op(mesh, &other, op);
            }
            _ => {}
        }
    }
}

fn read_trs(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Trs {
    Trs {
        translation: key_vec3(stmt, "pos", Vec3::ZERO, errors),
        rotation_deg: key_vec3(stmt, "rot", Vec3::ZERO, errors),
        rotation_quat: None,
        scale: key_vec3(stmt, "scale", Vec3::ONE, errors),
    }
}

fn read_skeleton(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Skeleton {
    let mut skel = Skeleton {
        name: stmt.name.clone().unwrap_or_default(),
        bones: Vec::new(),
        ik_chains: Vec::new(),
    };
    for e in &stmt.entries {
        if e.key != "bone" {
            continue;
        }
        let Some(items) = e.value.as_list() else {
            bad_value(e, "<name> <parent|none> [px,py,pz] [rx,ry,rz]", errors);
            continue;
        };
        if items.len() < 2 {
            bad_value(e, "<name> <parent|none> [px,py,pz] [rx,ry,rz]", errors);
            continue;
        }
        let bname = items[0].as_str().unwrap_or("bone").to_string();
        let pname = items[1].as_str().unwrap_or("none");
        let parent = if pname == "none" {
            None
        } else {
            skel.bones.iter().position(|b| b.name == pname)
        };
        let pos = items
            .get(2)
            .and_then(|v| v.as_vec3())
            .map(|v| Vec3::new(v[0], v[1], v[2]))
            .unwrap_or(Vec3::ZERO);
        let rot = items
            .get(3)
            .and_then(|v| v.as_vec3())
            .map(|v| Vec3::new(v[0], v[1], v[2]))
            .unwrap_or(Vec3::ZERO);
        skel.bones.push(Bone {
            name: bname,
            parent,
            rest_pos: pos,
            rest_rot_deg: rot,
            inv_bind: Mat4::IDENTITY,
            local_pos: pos,
            local_rot_deg: rot,
            local_rot_quat: None,
            global_pos: Vec3::ZERO,
        });
    }
    for e in &stmt.entries {
        if e.key != "ik" {
            continue;
        }
        let Some(items) = e.value.as_list() else {
            bad_value(
                e,
                "<chain_name> <upper_bone> <lower_bone> <end_bone> ([pole])",
                errors,
            );
            continue;
        };
        if items.len() < 4 {
            bad_value(
                e,
                "<chain_name> <upper_bone> <lower_bone> <end_bone> ([pole])",
                errors,
            );
            continue;
        }
        let cname = items[0].as_str().unwrap_or("ik").to_string();
        let uname = items[1].as_str().unwrap_or("");
        let lname = items[2].as_str().unwrap_or("");
        let ename = items[3].as_str().unwrap_or("");
        let upper_bone = skel.bones.iter().position(|b| b.name == uname);
        let lower_bone = skel.bones.iter().position(|b| b.name == lname);
        let end_bone = skel.bones.iter().position(|b| b.name == ename);
        match (upper_bone, lower_bone, end_bone) {
            (Some(u), Some(l), Some(end)) => {
                let pole = items
                    .get(4)
                    .and_then(|v| v.as_vec3())
                    .map(|p| Vec3::new(p[0], p[1], p[2]))
                    .unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                skel.ik_chains.push(IkChain {
                    name: cname,
                    upper_bone: u,
                    lower_bone: l,
                    end_bone: end,
                    pole,
                });
            }
            _ => {
                errors.push(
                    Diagnostic::error(
                        "SCN001",
                        format!("ik chain '{cname}' references unknown bone(s) ({uname}, {lname}, {ename})"),
                        e.span,
                    )
                    .with_hint("define bones before referencing them in ik"),
                );
            }
        }
    }
    skel.recompute_bind_poses();
    skel
}

fn build_part_rig_and_morphs(
    stmt: &Statement,
    mesh: &Mesh,
    skeletons: &[Skeleton],
    errors: &mut Vec<Diagnostic>,
) -> (Option<SkinWeights>, Vec<MorphTarget>) {
    let mut skel_ref = None;
    let mut want_auto_skin = false;
    let mut morphs = Vec::new();
    let bounds = mesh.bounds();
    let min_y = bounds.min.y;
    let span_y = (bounds.max.y - min_y).max(1e-4);

    for e in &stmt.entries {
        match e.key.as_str() {
            "skeleton" => {
                if let Some(sname) = e.value.as_str() {
                    if let Some(idx) = skeletons.iter().position(|s| s.name == sname) {
                        skel_ref = Some(idx);
                    } else {
                        errors.push(Diagnostic::error(
                            "SCN001",
                            format!("undefined skeleton '{sname}'"),
                            e.span,
                        ));
                    }
                }
            }
            "skin" => {
                want_auto_skin = true;
            }
            "morph" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() >= 2 {
                        let mname = items[0].as_str().unwrap_or("morph").to_string();
                        let (base_w, idx) = if items.len() >= 3 && items[1].as_number().is_some() {
                            (items[1].as_number().unwrap_or(0.0), 2usize)
                        } else {
                            (0.0, 1usize)
                        };
                        let cx = (bounds.min.x + bounds.max.x) * 0.5;
                        let cz = (bounds.min.z + bounds.max.z) * 0.5;
                        // Syntax A: `morph <name> ([w]) squash <factor>;`
                        if items.get(idx).and_then(|v| v.as_str()) == Some("squash") {
                            let factor = items
                                .get(idx + 1)
                                .and_then(|v| v.as_number())
                                .unwrap_or(-0.3);
                            let sy = (1.0 + factor).max(0.15);
                            let sxz = 1.0 / sy.sqrt();
                            let deltas = mesh
                                .positions
                                .iter()
                                .map(|p| {
                                    Vec3::new(
                                        (p.x - cx) * (sxz - 1.0),
                                        (p.y - min_y) * (sy - 1.0),
                                        (p.z - cz) * (sxz - 1.0),
                                    )
                                })
                                .collect();
                            morphs.push(MorphTarget {
                                name: mname,
                                deltas,
                                base_weight: base_w,
                                anim_weight: base_w,
                            });
                            continue;
                        }
                        if let Some(d) = items.get(idx).and_then(|v| v.as_vec3()) {
                            let delta = Vec3::new(d[0], d[1], d[2]);
                            // Syntax B: `morph <name> ([w]) [dx,dy,dz] squash;`
                            if items.get(idx + 1).and_then(|v| v.as_str()) == Some("squash") {
                                let sy = ((span_y + delta.y) / span_y).max(0.15);
                                let sxz = 1.0 / sy.sqrt();
                                let deltas = mesh
                                    .positions
                                    .iter()
                                    .map(|p| {
                                        let uy = ((p.y - min_y) / span_y).clamp(0.0, 1.0);
                                        Vec3::new(
                                            (p.x - cx) * (sxz - 1.0) + delta.x * uy,
                                            (p.y - min_y) * (sy - 1.0),
                                            (p.z - cz) * (sxz - 1.0) + delta.z * uy,
                                        )
                                    })
                                    .collect();
                                morphs.push(MorphTarget {
                                    name: mname,
                                    deltas,
                                    base_weight: base_w,
                                    anim_weight: base_w,
                                });
                                continue;
                            }
                            // Syntax C: `morph <name> ([w]) [dx,dy,dz] [cx,cy,cz] <radius>;`
                            if let (Some(c), Some(r)) = (
                                items.get(idx + 1).and_then(|v| v.as_vec3()),
                                items.get(idx + 2).and_then(|v| v.as_number()),
                            ) {
                                let center = Vec3::new(c[0], c[1], c[2]);
                                let inv_r = 1.0 / r.max(1e-4);
                                let deltas = mesh
                                    .positions
                                    .iter()
                                    .map(|p| {
                                        let t =
                                            (1.0 - (*p - center).length() * inv_r).clamp(0.0, 1.0);
                                        let w = t * t * (3.0 - 2.0 * t);
                                        delta * w
                                    })
                                    .collect();
                                morphs.push(MorphTarget {
                                    name: mname,
                                    deltas,
                                    base_weight: base_w,
                                    anim_weight: base_w,
                                });
                                continue;
                            }
                            // Syntax D: `morph <name> ([w]) [dx,dy,dz];` (Y-gradient)
                            let deltas = mesh
                                .positions
                                .iter()
                                .map(|p| delta * ((p.y - min_y) / span_y).clamp(0.0, 1.0))
                                .collect();
                            morphs.push(MorphTarget {
                                name: mname,
                                deltas,
                                base_weight: base_w,
                                anim_weight: base_w,
                            });
                            continue;
                        }
                    }
                }
                bad_value(e, "<name> [dx, dy, dz] ([cx,cy,cz] r | squash)", errors);
            }
            _ => {}
        }
    }

    let skin = if let Some(sidx) = skel_ref {
        let _ = want_auto_skin;
        Some(compute_auto_skin_weights(mesh, &skeletons[sidx], sidx))
    } else {
        None
    };
    (skin, morphs)
}

fn read_animation(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Option<NodeAnimation> {
    let target = stmt.name.clone().unwrap_or_default();
    let mut anim = NodeAnimation {
        target,
        interpolation: Interpolation::Linear,
        pos: Vec::new(),
        rot: Vec::new(),
        scale: Vec::new(),
        cam_target: Vec::new(),
        fov: Vec::new(),
        power: Vec::new(),
        color: Vec::new(),
        base: Vec::new(),
        emission: Vec::new(),
        emission_strength: Vec::new(),
        roughness: Vec::new(),
        metallic: Vec::new(),
        opacity: Vec::new(),
        morphs: HashMap::new(),
        span: stmt.span,
    };
    for e in &stmt.entries {
        match e.key.as_str() {
            "interpolation" => match e.value.as_str() {
                Some("linear") => anim.interpolation = Interpolation::Linear,
                Some("step") => anim.interpolation = Interpolation::Step,
                Some("ease_in") => anim.interpolation = Interpolation::EaseIn,
                Some("ease_out") => anim.interpolation = Interpolation::EaseOut,
                Some("smooth" | "ease_in_out" | "cubic") => {
                    anim.interpolation = Interpolation::Smooth;
                }
                Some("bounce") => anim.interpolation = Interpolation::Bounce,
                _ => bad_value(
                    e,
                    "linear, step, ease_in, ease_out, smooth, or bounce",
                    errors,
                ),
            },
            "pos" | "rot" | "scale" | "target" | "color" | "base" | "emission" => {
                let Some(items) = e.value.as_list() else {
                    bad_value(e, "<frame> [x, y, z]", errors);
                    continue;
                };
                if items.len() != 2 {
                    bad_value(e, "<frame> [x, y, z]", errors);
                    continue;
                }
                let (Some(frame), Some(v)) = (items[0].as_number(), items[1].as_vec3()) else {
                    bad_value(e, "<frame> [x, y, z]", errors);
                    continue;
                };
                let vec = Vec3::new(v[0], v[1], v[2]);
                match e.key.as_str() {
                    "pos" => anim.pos.push((frame, vec)),
                    "rot" => anim.rot.push((frame, vec)),
                    "scale" => anim.scale.push((frame, vec)),
                    "target" => anim.cam_target.push((frame, vec)),
                    "color" => anim.color.push((frame, vec)),
                    "base" => anim.base.push((frame, vec)),
                    _ => anim.emission.push((frame, vec)),
                }
            }
            "fov" | "power" | "emission_strength" | "roughness" | "metallic" | "opacity" => {
                let Some(items) = e.value.as_list() else {
                    bad_value(e, "<frame> <number>", errors);
                    continue;
                };
                if items.len() != 2 {
                    bad_value(e, "<frame> <number>", errors);
                    continue;
                }
                let (Some(frame), Some(val)) = (items[0].as_number(), items[1].as_number()) else {
                    bad_value(e, "<frame> <number>", errors);
                    continue;
                };
                match e.key.as_str() {
                    "fov" => anim.fov.push((frame, val.clamp(1.0, 170.0))),
                    "power" => anim.power.push((frame, val.max(0.0))),
                    "emission_strength" => anim.emission_strength.push((frame, val.max(0.0))),
                    "roughness" => anim.roughness.push((frame, val.clamp(0.04, 1.0))),
                    "metallic" => anim.metallic.push((frame, val.clamp(0.0, 1.0))),
                    _ => anim.opacity.push((frame, val.clamp(0.0, 1.0))),
                }
            }
            "morph" => {
                let Some(items) = e.value.as_list() else {
                    bad_value(e, "<morph_name> <frame> <weight>", errors);
                    continue;
                };
                if items.len() != 3 {
                    bad_value(e, "<morph_name> <frame> <weight>", errors);
                    continue;
                }
                if let (Some(mname), Some(frame), Some(weight)) = (
                    items[0].as_str(),
                    items[1].as_number(),
                    items[2].as_number(),
                ) {
                    anim.morphs
                        .entry(mname.to_string())
                        .or_default()
                        .push((frame, weight));
                } else {
                    bad_value(e, "<morph_name> <frame> <weight>", errors);
                }
            }
            _ => {}
        }
    }
    for track in [
        &mut anim.pos,
        &mut anim.rot,
        &mut anim.scale,
        &mut anim.cam_target,
        &mut anim.color,
        &mut anim.base,
        &mut anim.emission,
    ] {
        track.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    for track in [
        &mut anim.fov,
        &mut anim.power,
        &mut anim.emission_strength,
        &mut anim.roughness,
        &mut anim.metallic,
        &mut anim.opacity,
    ] {
        track.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    for keys in anim.morphs.values_mut() {
        keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    Some(anim)
}

pub fn evaluate_at_frame(graph: &mut SceneGraph, frame: f32) {
    if graph.base_materials.len() != graph.materials.len() {
        graph.base_materials = graph.materials.clone();
    } else {
        graph.materials = graph.base_materials.clone();
    }
    for skel in &mut graph.skeletons {
        skel.reset_to_rest();
    }
    for node in &mut graph.nodes {
        node.local_trs = node.base_trs;
        for m in &mut node.morphs {
            m.anim_weight = m.base_weight;
        }
        if let Some(base_cam) = node.base_camera {
            if let NodeKind::Camera(cam) = &mut node.kind {
                *cam = base_cam;
            }
        }
        if let Some(base_lt) = &node.base_light {
            if let NodeKind::Light(lt) = &mut node.kind {
                *lt = base_lt.clone();
            }
        }
    }
    let mut ik_solves: Vec<(usize, usize, Vec3)> = Vec::new();
    for anim in &graph.animations {
        if let Some((skel_name, bone_name)) = anim.target.split_once('.') {
            for (skel_idx, skel) in graph.skeletons.iter_mut().enumerate() {
                if skel.name != skel_name {
                    continue;
                }
                for bone in &mut skel.bones {
                    if bone.name != bone_name {
                        continue;
                    }
                    bone.local_pos =
                        sample_vec3_track(&anim.pos, frame, anim.interpolation, bone.local_pos);
                    if !anim.rot.is_empty() {
                        let (deg, q) = sample_rot_track(&anim.rot, frame, anim.interpolation);
                        bone.local_rot_deg = deg;
                        bone.local_rot_quat = Some(q);
                    }
                }
                if !anim.pos.is_empty() {
                    if let Some(ik_idx) = skel.ik_chains.iter().position(|ic| ic.name == bone_name)
                    {
                        let tgt =
                            sample_vec3_track(&anim.pos, frame, anim.interpolation, Vec3::ZERO);
                        ik_solves.push((skel_idx, ik_idx, tgt));
                    }
                }
            }
            continue;
        }
        for mat in &mut graph.materials {
            if mat.name != anim.target {
                continue;
            }
            mat.base = sample_vec3_track(&anim.base, frame, anim.interpolation, mat.base);
            if !anim.color.is_empty() {
                mat.base = sample_vec3_track(&anim.color, frame, anim.interpolation, mat.base);
            }
            mat.emission =
                sample_vec3_track(&anim.emission, frame, anim.interpolation, mat.emission);
            mat.emission_strength = sample_f32_track(
                &anim.emission_strength,
                frame,
                anim.interpolation,
                mat.emission_strength,
            )
            .max(0.0);
            mat.roughness =
                sample_f32_track(&anim.roughness, frame, anim.interpolation, mat.roughness)
                    .clamp(0.04, 1.0);
            mat.metallic =
                sample_f32_track(&anim.metallic, frame, anim.interpolation, mat.metallic)
                    .clamp(0.0, 1.0);
            mat.opacity = sample_f32_track(&anim.opacity, frame, anim.interpolation, mat.opacity)
                .clamp(0.0, 1.0);
        }
        for node in &mut graph.nodes {
            if node.name != anim.target {
                continue;
            }
            for (mname, keys) in &anim.morphs {
                if let Some(mt) = node.morphs.iter_mut().find(|m| &m.name == mname) {
                    mt.anim_weight =
                        sample_f32_track(keys, frame, anim.interpolation, mt.anim_weight);
                }
            }
            if let NodeKind::Camera(cam) = &mut node.kind {
                let new_pos = sample_vec3_track(&anim.pos, frame, anim.interpolation, cam.pos);
                let new_target =
                    sample_vec3_track(&anim.cam_target, frame, anim.interpolation, cam.target);
                let new_fov = sample_f32_track(&anim.fov, frame, anim.interpolation, cam.fov_y);
                if let Some(mut updated) = Camera::look_at(
                    new_pos,
                    new_target,
                    cam.hint_up,
                    new_fov,
                    cam.orthographic_size,
                ) {
                    updated.aperture = cam.aperture;
                    updated.auto_focus = cam.auto_focus;
                    if !cam.auto_focus {
                        updated.focus_distance = cam.focus_distance;
                    }
                    updated.exposure = cam.exposure;
                    *cam = updated;
                }
            } else {
                node.local_trs.translation = sample_vec3_track(
                    &anim.pos,
                    frame,
                    anim.interpolation,
                    node.local_trs.translation,
                );
                if !anim.rot.is_empty() {
                    let (deg, q) = sample_rot_track(&anim.rot, frame, anim.interpolation);
                    node.local_trs.rotation_deg = deg;
                    node.local_trs.rotation_quat = Some(q);
                }
                node.local_trs.scale =
                    sample_vec3_track(&anim.scale, frame, anim.interpolation, node.local_trs.scale);
                if let NodeKind::Light(lt) = &mut node.kind {
                    lt.power =
                        sample_f32_track(&anim.power, frame, anim.interpolation, lt.power).max(0.0);
                    lt.color = sample_vec3_track(&anim.color, frame, anim.interpolation, lt.color)
                        .max(Vec3::ZERO);
                    lt.radiance = compute_light_radiance(lt);
                }
            }
        }
    }
    for (skel_idx, ik_idx, tgt) in ik_solves {
        if let Some(skel) = graph.skeletons.get_mut(skel_idx) {
            solve_two_bone_ik(skel, ik_idx, tgt);
        }
    }
    if graph
        .nodes
        .iter()
        .any(|n| n.physics.mode == PhysicsMode::Dynamic)
    {
        let mut inputs = Vec::new();
        for (i, n) in graph.nodes.iter().enumerate() {
            if n.physics.mode != PhysicsMode::None && matches!(n.kind, NodeKind::Mesh(_, _)) {
                inputs.push(PhysInputBody {
                    node_idx: i,
                    pos: n.local_trs.translation,
                    rot_deg: n.local_trs.rotation_deg,
                    scale: n.local_trs.scale,
                    props: n.physics,
                });
            }
        }
        let poses =
            simulate_physics_at_frame(&inputs, graph.environment.gravity, graph.render.fps, frame);
        for (idx, pose) in poses {
            if let Some(n) = graph.nodes.get_mut(idx) {
                n.local_trs.translation = pose.translation;
                n.local_trs.rotation_quat = Some(pose.rotation);
            }
        }
    }
    if !graph.emitters.is_empty() {
        graph.particle_instances =
            evaluate_emitter_instances(&graph.emitters, graph.render.fps, frame);
    } else {
        graph.particle_instances.clear();
    }
    for node in &graph.nodes {
        if let (Some(base), NodeKind::Mesh(mesh_id, _)) = (&node.base_mesh, &node.kind) {
            if *mesh_id < graph.meshes.len() {
                graph.meshes[*mesh_id] = deform_skinned_morph_mesh(
                    base,
                    &node.morphs,
                    node.skin.as_ref(),
                    &graph.skeletons,
                );
            }
        }
    }
    ensure_static_blas_cache(graph);

    let has_mesh_group_tracks = graph
        .nodes
        .iter()
        .any(|n| n.track.is_some() && matches!(n.kind, NodeKind::Mesh(_, _) | NodeKind::Group));
    let saved_locals: Option<Vec<(Option<Camera>, Option<Light>)>> = if has_mesh_group_tracks {
        Some(
            graph
                .nodes
                .iter()
                .map(|n| match &n.kind {
                    NodeKind::Camera(c) => (Some(*c), None),
                    NodeKind::Light(l) => (None, Some(l.clone())),
                    _ => (None, None),
                })
                .collect(),
        )
    } else {
        None
    };

    recompute_world_transforms(graph, None);

    if has_mesh_group_tracks {
        let mut node_track_targets: Vec<(usize, Vec3)> = Vec::new();
        for (idx, node) in graph.nodes.iter().enumerate() {
            if !matches!(node.kind, NodeKind::Mesh(_, _) | NodeKind::Group) {
                continue;
            }
            let Some(target_name) = &node.track else {
                continue;
            };
            if let Some(target_pos) = find_node_world_center(graph, target_name) {
                node_track_targets.push((idx, target_pos));
            }
        }
        if !node_track_targets.is_empty() {
            for (idx, target_pos) in node_track_targets {
                let self_pos = graph.nodes[idx].transform.transform_point(Vec3::ZERO);
                let fwd = (target_pos - self_pos).normalize_or(Vec3::Z);
                let ref_up = if fwd.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
                let right = ref_up.cross(fwd).normalize_or(Vec3::X);
                let up = fwd.cross(right).normalize_or(Vec3::Y);
                let rot_mat = umbra_math::Mat3 {
                    m: [
                        right.x, right.y, right.z, up.x, up.y, up.z, fwd.x, fwd.y, fwd.z,
                    ],
                };
                let world_q = mat3_to_quat(rot_mat);
                let parent_q = match graph.nodes[idx].parent {
                    Some(p) if p < idx => mat3_to_quat(graph.nodes[p].transform.normal_matrix()),
                    _ => Quat {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                        w: 1.0,
                    },
                };
                let parent_inv = Quat {
                    x: -parent_q.x,
                    y: -parent_q.y,
                    z: -parent_q.z,
                    w: parent_q.w,
                };
                graph.nodes[idx].local_trs.rotation_quat =
                    Some(parent_inv.mul_quat(world_q).normalize());
            }
            recompute_world_transforms(graph, saved_locals.as_deref());
        }
    }

    // Orient any camera or light that uses `track "<node>"` toward the tracked target's world center.
    let mut track_targets: Vec<(usize, Vec3)> = Vec::new();
    for (idx, node) in graph.nodes.iter().enumerate() {
        let Some(target_name) = &node.track else {
            continue;
        };
        if let Some(target_pos) = find_node_world_center(graph, target_name) {
            track_targets.push((idx, target_pos));
        }
    }
    for (idx, target_pos) in track_targets {
        match &mut graph.nodes[idx].kind {
            NodeKind::Camera(cam) => {
                if let Some(mut aimed) = Camera::look_at(
                    cam.pos,
                    target_pos,
                    cam.hint_up,
                    cam.fov_y,
                    cam.orthographic_size,
                ) {
                    aimed.aperture = cam.aperture;
                    aimed.auto_focus = cam.auto_focus;
                    if !cam.auto_focus {
                        aimed.focus_distance = cam.focus_distance;
                    }
                    aimed.exposure = cam.exposure;
                    *cam = aimed;
                }
            }
            NodeKind::Light(lt) => {
                let aim = (target_pos - lt.position).normalize_or(-Vec3::Y);
                let onb = umbra_math::Onb::from_normal(-aim);
                match &mut lt.kind {
                    LightKind::Directional { direction, .. } => *direction = aim,
                    LightKind::Area { shape, normal } => {
                        *normal = aim;
                        match shape {
                            AreaShape::Rect { u, v, area } => {
                                let wu = u.length().max(1e-4);
                                let wv = v.length().max(1e-4);
                                *u = onb.tangent * wu;
                                *v = onb.bitangent * wv;
                                *area = wu * wv;
                            }
                            AreaShape::Disk { u, v, .. } => {
                                let ru = u.length().max(1e-4);
                                let rv = v.length().max(1e-4);
                                *u = onb.tangent * ru;
                                *v = onb.bitangent * rv;
                            }
                            AreaShape::Triangle { .. } | AreaShape::Mesh { .. } => {}
                        }
                    }
                    LightKind::Point { .. } => {}
                }
            }
            _ => {}
        }
    }
}

fn recompute_world_transforms(
    graph: &mut SceneGraph,
    saved_locals: Option<&[(Option<Camera>, Option<Light>)]>,
) {
    let bone_globals: Vec<Vec<Mat4>> = graph
        .skeletons
        .iter()
        .map(|s| s.global_bone_matrices())
        .collect();
    for i in 0..graph.nodes.len() {
        let local = graph.nodes[i].local_trs.to_mat4();
        let parent_world = match graph.nodes[i].parent {
            Some(p) if p < i => graph.nodes[p].transform,
            _ => Mat4::IDENTITY,
        };
        let attach_world = graph.nodes[i].attach.as_ref().and_then(|att| {
            let (sname, bname) = att.split_once('.')?;
            let si = graph.skeletons.iter().position(|s| s.name == sname)?;
            let bi = graph.skeletons[si]
                .bones
                .iter()
                .position(|b| b.name == bname)?;
            bone_globals.get(si).and_then(|g| g.get(bi)).copied()
        });
        let world = match attach_world {
            // Rigid attachment (Phase B): pivot at the joint; local TRS is
            // the offset. Parent transform still applies.
            Some(bone_world) => parent_world * bone_world * local,
            None => parent_world * local,
        };
        graph.nodes[i].transform = world;
        let has_parent = graph.nodes[i].parent.is_some();
        if has_parent {
            if let NodeKind::Camera(cam) = &mut graph.nodes[i].kind {
                let local_cam = saved_locals
                    .and_then(|s| s.get(i))
                    .and_then(|(c, _)| *c)
                    .unwrap_or(*cam);
                cam.pos = world.transform_point(local_cam.pos);
                cam.forward = world.transform_vec(local_cam.forward).normalize();
                cam.right = world.transform_vec(local_cam.right).normalize();
                cam.up = world.transform_vec(local_cam.up).normalize();
            }
        }
        let has_base_light = graph.nodes[i].base_light.is_some();
        if let NodeKind::Light(lt) = &mut graph.nodes[i].kind {
            if has_base_light {
                let local_lt = saved_locals
                    .and_then(|s| s.get(i))
                    .and_then(|(_, l)| l.as_ref())
                    .unwrap_or(lt);
                *lt = transform_light(local_lt, world);
            }
        }
    }
}

fn ensure_static_blas_cache(graph: &mut SceneGraph) {
    let n = graph.meshes.len();
    if graph.cached_blases.len() != n {
        graph.cached_blases.resize(n, None);
    }
    let mut deformed = vec![false; n];
    for node in &graph.nodes {
        if node.base_mesh.is_some() {
            if let NodeKind::Mesh(mid, _) = node.kind {
                if mid < n {
                    deformed[mid] = true;
                }
            }
        }
    }
    for (mid, mesh) in graph.meshes.iter().enumerate() {
        if deformed[mid] {
            graph.cached_blases[mid] = None;
        } else if graph.cached_blases[mid].is_none() {
            graph.cached_blases[mid] = Some(Blas::from_mesh(mesh));
        }
    }
}

fn find_node_world_center(graph: &SceneGraph, name: &str) -> Option<Vec3> {
    let node = graph.nodes.iter().find(|n| n.name == name)?;
    if let NodeKind::Mesh(mid, _) = node.kind {
        if let Some(m) = graph.meshes.get(mid) {
            let b = m.bounds();
            if b.min.x <= b.max.x {
                return Some(node.transform.transform_point(b.center()));
            }
        }
    }
    Some(node.transform.transform_point(Vec3::ZERO))
}

fn sample_vec3_track(
    keys: &[(f32, Vec3)],
    frame: f32,
    interp: Interpolation,
    default: Vec3,
) -> Vec3 {
    if keys.is_empty() {
        return default;
    }
    if frame <= keys[0].0 || keys.len() == 1 {
        return keys[0].1;
    }
    let last = keys.len() - 1;
    if frame >= keys[last].0 {
        return keys[last].1;
    }
    for w in keys.windows(2) {
        let (f0, v0) = w[0];
        let (f1, v1) = w[1];
        if frame >= f0 && frame <= f1 {
            if interp == Interpolation::Step || (f1 - f0).abs() < 1e-6 {
                return v0;
            }
            let raw_t = ((frame - f0) / (f1 - f0)).clamp(0.0, 1.0);
            let t = interp.apply(raw_t);
            return v0 + (v1 - v0) * t;
        }
    }
    keys[last].1
}

fn sample_f32_track(keys: &[(f32, f32)], frame: f32, interp: Interpolation, default: f32) -> f32 {
    if keys.is_empty() {
        return default;
    }
    if frame <= keys[0].0 || keys.len() == 1 {
        return keys[0].1;
    }
    let last = keys.len() - 1;
    if frame >= keys[last].0 {
        return keys[last].1;
    }
    for w in keys.windows(2) {
        let (f0, v0) = w[0];
        let (f1, v1) = w[1];
        if frame >= f0 && frame <= f1 {
            if interp == Interpolation::Step || (f1 - f0).abs() < 1e-6 {
                return v0;
            }
            let raw_t = ((frame - f0) / (f1 - f0)).clamp(0.0, 1.0);
            let t = interp.apply(raw_t);
            return v0 + (v1 - v0) * t;
        }
    }
    keys[last].1
}

fn sample_rot_track(keys: &[(f32, Vec3)], frame: f32, interp: Interpolation) -> (Vec3, Quat) {
    if frame <= keys[0].0 || keys.len() == 1 {
        return (keys[0].1, Quat::from_euler_xyz_deg(keys[0].1));
    }
    let last = keys.len() - 1;
    if frame >= keys[last].0 {
        return (keys[last].1, Quat::from_euler_xyz_deg(keys[last].1));
    }
    for w in keys.windows(2) {
        let (f0, v0) = w[0];
        let (f1, v1) = w[1];
        if frame >= f0 && frame <= f1 {
            if interp == Interpolation::Step || (f1 - f0).abs() < 1e-6 {
                return (v0, Quat::from_euler_xyz_deg(v0));
            }
            let raw_t = ((frame - f0) / (f1 - f0)).clamp(0.0, 1.0);
            let t = interp.apply(raw_t);
            let q = Quat::from_euler_xyz_deg(v0).slerp(Quat::from_euler_xyz_deg(v1), t);
            return (v0 + (v1 - v0) * t, q);
        }
    }
    (keys[last].1, Quat::from_euler_xyz_deg(keys[last].1))
}

fn scale_of(m: &Mat4) -> Option<Vec3> {
    let sx = Vec3::new(m.m[0], m.m[1], m.m[2]).length();
    let sy = Vec3::new(m.m[4], m.m[5], m.m[6]).length();
    let sz = Vec3::new(m.m[8], m.m[9], m.m[10]).length();
    if sx.is_finite() && sy.is_finite() && sz.is_finite() {
        Some(Vec3::new(sx, sy, sz))
    } else {
        None
    }
}

fn key_vec3(stmt: &Statement, key: &str, default: Vec3, errors: &mut Vec<Diagnostic>) -> Vec3 {
    match stmt.entries.iter().find(|e| e.key == key) {
        Some(e) => match e.value.as_vec3() {
            Some(v) => Vec3::new(v[0], v[1], v[2]),
            None => {
                bad_value(e, "vec3 [x, y, z]", errors);
                default
            }
        },
        None => default,
    }
}

fn key_number(stmt: &Statement, key: &str, default: f32, errors: &mut Vec<Diagnostic>) -> f32 {
    match stmt.entries.iter().find(|e| e.key == key) {
        Some(e) => match e.value.as_number() {
            Some(v) => v,
            None => {
                bad_value(e, "number", errors);
                default
            }
        },
        None => default,
    }
}

fn bad_value(e: &Entry, expected: &str, errors: &mut Vec<Diagnostic>) {
    errors.push(
        Diagnostic::error("DSL004", format!("invalid value for '{}'", e.key), e.span)
            .with_hint(format!("expected {expected}")),
    );
}

fn read_render(stmt: &Statement, settings: &mut RenderSettings, errors: &mut Vec<Diagnostic>) {
    for e in &stmt.entries {
        match e.key.as_str() {
            "width" | "height" | "samples" | "max_bounces" => {
                let Some(v) = e.value.as_number() else {
                    bad_value(e, "positive integer", errors);
                    continue;
                };
                let max = match e.key.as_str() {
                    "width" | "height" => 8192.0,
                    "samples" => 4096.0,
                    _ => 64.0,
                };
                if !v.is_finite() || v < 1.0 || v > max || v.fract() != 0.0 {
                    errors.push(Diagnostic::error(
                        "SCN005",
                        format!("'{}' must be an integer in 1..={max:.0}", e.key),
                        e.span,
                    ));
                    continue;
                }
                match e.key.as_str() {
                    "width" => settings.width = v as u32,
                    "height" => settings.height = v as u32,
                    "samples" => settings.samples = v as u32,
                    _ => settings.max_bounces = v as u32,
                }
            }
            "seed" => {
                if let Some(v) = e.value.as_number() {
                    if v < 0.0 {
                        errors.push(Diagnostic::error("SCN005", "'seed' must be >= 0", e.span));
                    } else {
                        settings.seed = v as u64;
                    }
                } else {
                    bad_value(e, "non-negative integer", errors);
                }
            }
            "tonemap" => {
                let name = e.value.as_str().unwrap_or("");
                if let Some(t) = Tonemap::from_name(name) {
                    settings.tonemap = t;
                } else {
                    errors.push(
                        Diagnostic::error("SCN005", format!("unknown tonemap '{name}'"), e.span)
                            .with_hint("valid: agx, aces, none"),
                    );
                }
            }
            "output" => settings.output = e.value.as_str().map(|s| s.to_string()),
            "backend" => settings.backend = e.value.as_str().unwrap_or("cpu").to_string(),
            "denoise" => {
                if let Some(b) = e.value.as_bool() {
                    settings.denoise = b;
                } else {
                    bad_value(e, "true or false", errors);
                }
            }
            "restir" => {
                if let Some(b) = e.value.as_bool() {
                    settings.restir = b;
                } else {
                    bad_value(e, "true or false", errors);
                }
            }
            "exposure" => {
                if let Some(v) = e.value.as_number() {
                    if v.is_finite() {
                        settings.exposure = v.clamp(-20.0, 20.0);
                    } else {
                        bad_value(e, "finite EV number", errors);
                    }
                } else {
                    bad_value(e, "EV number", errors);
                }
            }
            "shutter" => {
                if let Some(v) = e.value.as_number() {
                    if v.is_finite() && (0.0..=1.0).contains(&v) {
                        settings.shutter = v;
                    } else {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'shutter' must be in 0.0..=1.0",
                            e.span,
                        ));
                    }
                } else {
                    bad_value(e, "shutter duration in 0.0..=1.0", errors);
                }
            }
            "fps" => {
                if let Some(v) = e.value.as_number() {
                    if v.fract() != 0.0 || !(1.0..=120.0).contains(&v) {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'fps' must be an integer in 1..=120",
                            e.span,
                        ));
                    } else {
                        settings.fps = v as u32;
                    }
                } else {
                    bad_value(e, "integer fps in 1..=120", errors);
                }
            }
            "bpm" => {
                if let Some(v) = e.value.as_number() {
                    if v.is_finite() && (1.0..=300.0).contains(&v) {
                        settings.bpm = v;
                    } else {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'bpm' must be in 1..=300",
                            e.span,
                        ));
                    }
                } else {
                    bad_value(e, "number in 1..=300", errors);
                }
            }
            _ => {}
        }
    }
}

fn read_audio(
    stmt: &Statement,
    loader: Option<&dyn AssetLoader>,
    errors: &mut Vec<Diagnostic>,
) -> Option<AudioTrack> {
    let name = stmt.name.clone().unwrap_or_default();
    let has_path = stmt.entries.iter().any(|e| e.key == "path");
    let kind_str = key_opt_str(stmt, "type").unwrap_or_else(|| {
        if has_path {
            "clip".to_string()
        } else {
            "synth".to_string()
        }
    });
    let kind = match kind_str.as_str() {
        "clip" => AudioTrackKind::Clip,
        "synth" => AudioTrackKind::Synth,
        _ => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown audio type '{kind_str}'"),
                    stmt.span,
                )
                .with_hint("valid audio types: clip, synth"),
            );
            return None;
        }
    };

    let mut resolved_path = None;
    let mut synth = String::from("chime");
    let mut freq = 0.0f32;
    let mut start_frame = 0.0f32;
    let mut start_beat = None;
    let mut frame_explicit = false;
    let mut duration_sec = if kind == AudioTrackKind::Synth {
        1.0
    } else {
        0.0
    };
    let mut gain = 1.0f32;
    let mut pan = 0.0f32;
    let mut fade_in_sec = 0.01f32;
    let mut fade_out_sec = 0.05f32;

    for e in &stmt.entries {
        match e.key.as_str() {
            "type" => {}
            "path" => {
                let Some(path) = e.value.as_str() else {
                    bad_value(e, "quoted relative WAV path", errors);
                    continue;
                };
                if !path.to_ascii_lowercase().ends_with(".wav") {
                    errors.push(
                        Diagnostic::error(
                            "IO004",
                            format!("audio clip '{path}' must be a .wav file"),
                            e.span,
                        )
                        .with_hint("provide a .wav audio clip or use synth boom|whoosh|chime|pad|kick|click"),
                    );
                    continue;
                }
                match loader {
                    Some(l) => match l.resolve_audio_path(path, e.span) {
                        Ok(p) => resolved_path = Some(p),
                        Err(d) => errors.push(d),
                    },
                    None => errors.push(Diagnostic::error(
                        "IO001",
                        format!("audio clip '{path}' requires an asset loader"),
                        e.span,
                    )),
                }
            }
            "synth" => {
                let Some(s) = e.value.as_str() else {
                    bad_value(e, "boom|whoosh|chime|pad|kick|click", errors);
                    continue;
                };
                if matches!(s, "boom" | "whoosh" | "chime" | "pad" | "kick" | "click") {
                    synth = s.to_string();
                } else {
                    errors.push(
                        Diagnostic::error("DSL004", format!("unknown audio synth '{s}'"), e.span)
                            .with_hint("valid synths: boom, whoosh, chime, pad, kick, click"),
                    );
                }
            }
            "freq" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n > 10.0 {
                        freq = n.clamp(15.0, 16_000.0);
                    } else {
                        bad_value(e, "frequency > 10 Hz", errors);
                    }
                } else {
                    bad_value(e, "frequency in Hz", errors);
                }
            }
            "frame" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_frame = n;
                        frame_explicit = true;
                    } else {
                        bad_value(e, "non-negative frame number", errors);
                    }
                } else {
                    bad_value(e, "frame number", errors);
                }
            }
            "beat" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_beat = Some(n);
                    } else {
                        bad_value(e, "non-negative beat number", errors);
                    }
                } else {
                    bad_value(e, "beat number", errors);
                }
            }
            "duration" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        duration_sec = n.min(3600.0);
                    } else {
                        bad_value(e, "non-negative seconds", errors);
                    }
                } else {
                    bad_value(e, "duration in seconds", errors);
                }
            }
            "gain" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        gain = n.clamp(0.0, 16.0);
                    } else {
                        bad_value(e, "non-negative gain", errors);
                    }
                } else {
                    bad_value(e, "gain multiplier", errors);
                }
            }
            "pan" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() {
                        pan = n.clamp(-1.0, 1.0);
                    } else {
                        bad_value(e, "pan in -1..1", errors);
                    }
                } else {
                    bad_value(e, "pan in -1..1", errors);
                }
            }
            "fade_in" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        fade_in_sec = n.min(60.0);
                    } else {
                        bad_value(e, "non-negative seconds", errors);
                    }
                } else {
                    bad_value(e, "fade_in seconds", errors);
                }
            }
            "fade_out" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        fade_out_sec = n.min(60.0);
                    } else {
                        bad_value(e, "non-negative seconds", errors);
                    }
                } else {
                    bad_value(e, "fade_out seconds", errors);
                }
            }
            _ => {}
        }
    }

    if kind == AudioTrackKind::Clip && resolved_path.is_none() && !has_path {
        errors.push(Diagnostic::error(
            "IO001",
            format!("audio clip '{name}' requires path \"...wav\""),
            stmt.span,
        ));
    }

    Some(AudioTrack {
        name,
        kind,
        resolved_path,
        synth,
        freq,
        start_frame,
        start_beat,
        frame_explicit,
        duration_sec,
        gain,
        pan,
        fade_in_sec,
        fade_out_sec,
        span: stmt.span,
    })
}

fn read_overlay(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Option<OverlaySpec> {
    let name = stmt.name.clone().unwrap_or_default();
    let kind_str = key_opt_str(stmt, "type").unwrap_or_else(|| "title".to_string());
    let kind = match kind_str.as_str() {
        "title" => OverlayKind::Title,
        "subtitle" => OverlayKind::Subtitle,
        "fade" => OverlayKind::Fade,
        "bars" => OverlayKind::Bars,
        _ => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown overlay type '{kind_str}'"),
                    stmt.span,
                )
                .with_hint("valid overlay types: title, subtitle, fade, bars"),
            );
            return None;
        }
    };

    let mut text = String::new();
    let mut color = [1.0, 1.0, 1.0];
    let mut bg = match kind {
        OverlayKind::Title | OverlayKind::Subtitle => [0.04, 0.04, 0.06, 0.72],
        OverlayKind::Fade | OverlayKind::Bars => [0.0, 0.0, 0.0, 1.0],
    };
    let mut start_frame = 0.0f32;
    let mut end_frame = 1_000_000.0f32;
    let mut start_beat = None;
    let mut end_beat = None;
    let mut start_explicit = false;
    let mut end_explicit = false;
    let mut fade_frames = match kind {
        OverlayKind::Title | OverlayKind::Fade => 6.0,
        OverlayKind::Subtitle => 3.0,
        OverlayKind::Bars => 0.0,
    };
    let mut size = match kind {
        OverlayKind::Title => 2.0,
        OverlayKind::Subtitle => 1.5,
        OverlayKind::Bars => 2.39,
        OverlayKind::Fade => 1.0,
    };
    let mut pos = None;
    let mut align = match kind {
        OverlayKind::Subtitle => OverlayAlign::Bottom,
        _ => OverlayAlign::Center,
    };

    for e in &stmt.entries {
        match e.key.as_str() {
            "type" => {}
            "text" => {
                if let Some(s) = e.value.as_str() {
                    text = s.to_string();
                } else {
                    bad_value(e, "quoted overlay string", errors);
                }
            }
            "color" => {
                if let Some(v) = e.value.as_vec3() {
                    color = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                    ];
                } else {
                    bad_value(e, "vec3 [r, g, b]", errors);
                }
            }
            "bg" => {
                if let Some(v) = e.value.as_vec4() {
                    bg = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                        v[3].clamp(0.0, 1.0),
                    ];
                } else if let Some(v) = e.value.as_vec3() {
                    bg = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                        bg[3],
                    ];
                } else {
                    bad_value(e, "vec4 [r, g, b, a] or vec3 [r, g, b]", errors);
                }
            }
            "start_frame" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_frame = n;
                        start_explicit = true;
                    } else {
                        bad_value(e, "non-negative frame", errors);
                    }
                } else {
                    bad_value(e, "frame number", errors);
                }
            }
            "end_frame" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        end_frame = n;
                        end_explicit = true;
                    } else {
                        bad_value(e, "non-negative frame", errors);
                    }
                } else {
                    bad_value(e, "frame number", errors);
                }
            }
            "start_beat" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_beat = Some(n);
                    } else {
                        bad_value(e, "non-negative beat", errors);
                    }
                } else {
                    bad_value(e, "beat number", errors);
                }
            }
            "end_beat" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        end_beat = Some(n);
                    } else {
                        bad_value(e, "non-negative beat", errors);
                    }
                } else {
                    bad_value(e, "beat number", errors);
                }
            }
            "fade" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        fade_frames = n.clamp(0.0, 600.0);
                    } else {
                        bad_value(e, "non-negative frame fade", errors);
                    }
                } else {
                    bad_value(e, "fade frames", errors);
                }
            }
            "size" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n > 0.0 {
                        size = n.clamp(0.02, 10.0);
                    } else {
                        bad_value(e, "positive size/scale", errors);
                    }
                } else {
                    bad_value(e, "positive number", errors);
                }
            }
            "pos" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() == 2 {
                        if let (Some(x), Some(y)) = (items[0].as_number(), items[1].as_number()) {
                            pos = Some([x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)]);
                            continue;
                        }
                    }
                }
                bad_value(e, "normalized [x, y] in 0..1", errors);
            }
            "align" => {
                let s = e.value.as_str().unwrap_or("");
                match s {
                    "center" => align = OverlayAlign::Center,
                    "top" => align = OverlayAlign::Top,
                    "bottom" => align = OverlayAlign::Bottom,
                    _ => {
                        errors.push(
                            Diagnostic::error("DSL004", format!("unknown align '{s}'"), e.span)
                                .with_hint("valid align: center, top, bottom"),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    if matches!(kind, OverlayKind::Title | OverlayKind::Subtitle) && text.trim().is_empty() {
        errors.push(Diagnostic::error(
            "DSL004",
            format!("overlay '{name}' requires non-empty text \"...\""),
            stmt.span,
        ));
    }

    Some(OverlaySpec {
        name,
        kind,
        text,
        color,
        bg,
        start_frame,
        end_frame,
        start_beat,
        end_beat,
        start_explicit,
        end_explicit,
        fade_frames,
        size,
        pos,
        align,
    })
}

fn read_material(
    stmt: &Statement,
    name: String,
    loader: Option<&dyn AssetLoader>,
    textures: &mut Vec<Texture>,
    tex_cache: &mut HashMap<(String, bool), usize>,
    errors: &mut Vec<Diagnostic>,
) -> Material {
    let mut m = Material {
        name,
        ..Default::default()
    };
    let has_explicit_opacity = stmt.entries.iter().any(|e| e.key == "opacity");
    let has_explicit_base = stmt.entries.iter().any(|e| e.key == "base");
    let has_explicit_roughness = stmt.entries.iter().any(|e| e.key == "roughness");
    let has_explicit_metallic = stmt.entries.iter().any(|e| e.key == "metallic");
    let has_explicit_emission = stmt.entries.iter().any(|e| e.key == "emission");

    for e in &stmt.entries {
        match e.key.as_str() {
            "base" => {
                if let Some(v) = e.value.as_vec3() {
                    m.base = Vec3::new(v[0], v[1], v[2]);
                } else if let Some(v) = e.value.as_vec4() {
                    m.base = Vec3::new(v[0], v[1], v[2]);
                    if !has_explicit_opacity {
                        m.opacity = v[3].clamp(0.0, 1.0);
                    }
                } else {
                    bad_value(e, "vec3 [r, g, b] or vec4 [r, g, b, a]", errors);
                }
            }
            "emission" => {
                if let Some(v) = e.value.as_vec3() {
                    m.emission = Vec3::new(v[0], v[1], v[2]);
                } else {
                    bad_value(e, "vec3 [r, g, b]", errors);
                }
            }
            "metallic"
            | "roughness"
            | "emission_strength"
            | "opacity"
            | "ior"
            | "transmission"
            | "dispersion"
            | "clearcoat"
            | "clearcoat_roughness" => {
                let Some(v) = e.value.as_number() else {
                    bad_value(e, "number", errors);
                    continue;
                };
                if !(0.0..=1.0).contains(&v) && e.key != "ior" && e.key != "emission_strength" {
                    errors.push(Diagnostic::error(
                        "MAT001",
                        format!("'{}' must be in 0..1", e.key),
                        e.span,
                    ));
                    continue;
                }
                match e.key.as_str() {
                    "metallic" => m.metallic = v,
                    "roughness" => m.roughness = v,
                    "emission_strength" => m.emission_strength = v.max(0.0),
                    "opacity" => m.opacity = v,
                    "transmission" => m.transmission = v,
                    "dispersion" => m.dispersion = v,
                    "clearcoat" => m.clearcoat = v,
                    "clearcoat_roughness" => m.clearcoat_roughness = v,
                    _ => m.ior = v.max(1.0),
                }
            }
            "base_texture" | "roughness_texture" | "metallic_texture" | "normal_texture"
            | "emission_texture" => {
                let Some(path) = e.value.as_str() else {
                    bad_value(e, "quoted texture path string", errors);
                    continue;
                };
                let srgb = matches!(e.key.as_str(), "base_texture" | "emission_texture");
                let tex_id =
                    load_material_texture(path, srgb, e.span, loader, textures, tex_cache, errors);
                match e.key.as_str() {
                    "base_texture" => {
                        m.base_texture = tex_id;
                        if !has_explicit_base {
                            m.base = Vec3::ONE;
                        }
                    }
                    "roughness_texture" => {
                        m.roughness_texture = tex_id;
                        if !has_explicit_roughness {
                            m.roughness = 1.0;
                        }
                    }
                    "metallic_texture" => {
                        m.metallic_texture = tex_id;
                        if !has_explicit_metallic {
                            m.metallic = 1.0;
                        }
                    }
                    "normal_texture" => m.normal_texture = tex_id,
                    _ => {
                        m.emission_texture = tex_id;
                        if !has_explicit_emission {
                            m.emission = Vec3::ONE;
                        }
                    }
                }
            }
            "node" => parse_material_node(e, &mut m, errors),
            _ => {}
        }
    }
    if (m.base.min_elem() < 0.0) || (m.emission.min_elem() < 0.0) {
        errors.push(Diagnostic::error(
            "MAT001",
            "color components must be >= 0",
            stmt.span,
        ));
    }
    m
}

fn parse_material_node(e: &Entry, m: &mut Material, errors: &mut Vec<Diagnostic>) {
    let Some(items) = e.value.as_list() else {
        bad_value(e, "<slot> <kind> <args...>", errors);
        return;
    };
    if items.len() < 3 {
        bad_value(e, "<slot> <kind> <args...>", errors);
        return;
    }
    let Some(slot) = items[0].as_str().and_then(NodeSlot::from_name) else {
        errors.push(
            Diagnostic::error("MAT001", "unknown material node slot", e.span)
                .with_hint("valid slots: base, roughness, metallic, emission, bump"),
        );
        return;
    };
    let kind_str = items[1].as_str().unwrap_or("");
    if items
        .iter()
        .any(|v| matches!(v, Value::Number(n) if !n.is_finite()))
        || items[2].as_number().is_none()
    {
        bad_value(e, "finite numeric material node scale/ior", errors);
        return;
    }
    let op = match kind_str {
        "checker" | "noise" | "fbm" | "marble" | "wave" | "voronoi" | "cell" => {
            let nk = NoiseKind::from_name(kind_str).unwrap();
            let scale = items[2].as_number().unwrap_or(4.0);
            if slot == NodeSlot::Bump {
                let strength = items.get(3).and_then(|v| v.as_number()).unwrap_or(0.05);
                let octaves = items
                    .get(4)
                    .and_then(|v| v.as_number())
                    .map(|n| n as u32)
                    .unwrap_or(4);
                ShaderNodeOp::BumpNoise {
                    kind: nk,
                    scale,
                    octaves,
                    strength,
                }
            } else if items.len() >= 5
                && items[3].as_vec3().is_some()
                && items[4].as_vec3().is_some()
            {
                let a = items[3].as_vec3().unwrap();
                let b = items[4].as_vec3().unwrap();
                let octaves = items
                    .get(5)
                    .and_then(|v| v.as_number())
                    .map(|n| n as u32)
                    .unwrap_or(4);
                let distortion = items.get(6).and_then(|v| v.as_number()).unwrap_or(2.0);
                ShaderNodeOp::Pattern {
                    kind: nk,
                    scale,
                    octaves,
                    distortion,
                    color_a: Vec3::new(a[0], a[1], a[2]),
                    color_b: Vec3::new(b[0], b[1], b[2]),
                }
            } else if items.len() >= 5
                && items[3].as_number().is_some()
                && items[4].as_number().is_some()
            {
                let min_v = items[3].as_number().unwrap();
                let max_v = items[4].as_number().unwrap();
                let octaves = items
                    .get(5)
                    .and_then(|v| v.as_number())
                    .map(|n| n as u32)
                    .unwrap_or(4);
                ShaderNodeOp::ScalarPattern {
                    kind: nk,
                    scale,
                    octaves,
                    min_v,
                    max_v,
                }
            } else {
                bad_value(e, "<slot> <kind> <scale> <val_a> <val_b>", errors);
                return;
            }
        }
        "fresnel" => {
            if items.len() >= 5 {
                let ior = items[2].as_number().unwrap_or(1.5).max(1.0);
                if let (Some(a), Some(b)) = (items[3].as_vec3(), items[4].as_vec3()) {
                    ShaderNodeOp::FresnelMix {
                        ior,
                        a: Vec3::new(a[0], a[1], a[2]),
                        b: Vec3::new(b[0], b[1], b[2]),
                    }
                } else {
                    bad_value(e, "fresnel <ior> [r,g,b] [r,g,b]", errors);
                    return;
                }
            } else {
                bad_value(e, "fresnel <ior> [r,g,b] [r,g,b]", errors);
                return;
            }
        }
        "ramp" => {
            let scale = items[2].as_number().unwrap_or(4.0);
            let mut stops = Vec::new();
            let mut idx = 3usize;
            while idx + 1 < items.len() {
                if let (Some(t), Some(c)) = (items[idx].as_number(), items[idx + 1].as_vec3()) {
                    stops.push(ColorStop {
                        t,
                        color: Vec3::new(c[0], c[1], c[2]),
                    });
                }
                idx += 2;
            }
            if stops.is_empty() {
                bad_value(e, "ramp <scale> <t0> [r,g,b] <t1> [r,g,b] ...", errors);
                return;
            }
            stops.sort_by(|a, b| a.t.total_cmp(&b.t));
            ShaderNodeOp::ColorRamp {
                scale,
                octaves: 4,
                stops,
            }
        }
        _ => {
            errors.push(
                Diagnostic::error(
                    "MAT001",
                    format!("unknown material node kind '{kind_str}'"),
                    e.span,
                )
                .with_hint("valid kinds: checker, noise, marble, voronoi, fresnel, ramp"),
            );
            return;
        }
    };
    m.graph
        .get_or_insert_with(MaterialGraph::default)
        .nodes
        .push((slot, op));
}

fn load_material_texture(
    path: &str,
    srgb: bool,
    span: Span,
    loader: Option<&dyn AssetLoader>,
    textures: &mut Vec<Texture>,
    tex_cache: &mut HashMap<(String, bool), usize>,
    errors: &mut Vec<Diagnostic>,
) -> Option<usize> {
    let key = (path.to_string(), srgb);
    if let Some(&id) = tex_cache.get(&key) {
        return Some(id);
    }
    let Some(loader) = loader else {
        errors.push(
            Diagnostic::error(
                "IO001",
                format!("texture '{path}' requires an asset loader"),
                span,
            )
            .with_hint("use the umbra CLI or pass an AssetLoader"),
        );
        return None;
    };
    match loader.load_texture(path, srgb, span) {
        Ok(tex) => {
            let id = textures.len();
            textures.push(tex);
            tex_cache.insert(key, id);
            Some(id)
        }
        Err(d) => {
            errors.push(d);
            None
        }
    }
}

fn key_opt_str(stmt: &Statement, key: &str) -> Option<String> {
    stmt.entries
        .iter()
        .find(|e| e.key == key)
        .and_then(|e| e.value.as_str().map(|s| s.to_string()))
}

fn compute_light_radiance(lt: &Light) -> Vec3 {
    match &lt.kind {
        LightKind::Directional { .. } => lt.color * lt.power,
        _ => lt.color * lt.power / (lt.source_area() * std::f32::consts::PI).max(1e-5),
    }
}

fn transform_light(lt: &Light, world: Mat4) -> Light {
    let norm_m = world.normal_matrix();
    let mut out = lt.clone();
    out.position = world.transform_point(lt.position);
    out.kind = match &lt.kind {
        LightKind::Directional { direction, angle } => LightKind::Directional {
            direction: norm_m.transform_vec(*direction).normalize_or(-Vec3::Y),
            angle: *angle,
        },
        LightKind::Point { radius } => LightKind::Point { radius: *radius },
        LightKind::Area { shape, normal } => {
            let n = norm_m.transform_vec(*normal).normalize_or(-Vec3::Z);
            let sh = match shape {
                AreaShape::Rect { u, v, .. } => {
                    let nu = world.transform_vec(*u);
                    let nv = world.transform_vec(*v);
                    AreaShape::Rect {
                        area: nu.cross(nv).length().max(1e-6),
                        u: nu,
                        v: nv,
                    }
                }
                AreaShape::Disk { u, v, .. } => {
                    let nu = world.transform_vec(*u);
                    let nv = world.transform_vec(*v);
                    AreaShape::Disk {
                        area: std::f32::consts::PI * nu.length() * nv.length(),
                        u: nu,
                        v: nv,
                    }
                }
                AreaShape::Triangle { v0, e1, e2, .. } => {
                    let nv0 = world.transform_point(*v0);
                    let ne1 = world.transform_vec(*e1);
                    let ne2 = world.transform_vec(*e2);
                    AreaShape::Triangle {
                        v0: nv0,
                        e1: ne1,
                        e2: ne2,
                        area: ne1.cross(ne2).length() * 0.5,
                    }
                }
                AreaShape::Mesh { triangles, .. } => {
                    let moved: Vec<EmitterTriangle> = triangles
                        .iter()
                        .map(|tri| {
                            let e1 = world.transform_vec(tri.e1);
                            let e2 = world.transform_vec(tri.e2);
                            EmitterTriangle {
                                v0: world.transform_point(tri.v0),
                                e1,
                                e2,
                                area: 0.5 * e1.cross(e2).length(),
                            }
                        })
                        .collect();
                    AreaShape::mesh_from_triangles(moved).unwrap_or(AreaShape::Rect {
                        u: Vec3::X,
                        v: Vec3::Y,
                        area: 1.0,
                    })
                }
            };
            LightKind::Area {
                shape: sh,
                normal: n,
            }
        }
    };
    out
}

fn read_camera(stmt: &Statement, has_track: bool, errors: &mut Vec<Diagnostic>) -> Option<Camera> {
    let pos = key_vec3(stmt, "pos", Vec3::ZERO, errors);
    let default_target = if has_track { pos - Vec3::Z } else { Vec3::ZERO };
    let target = key_vec3(stmt, "target", default_target, errors);
    let up = key_vec3(stmt, "up", Vec3::Y, errors);
    let fov = key_number(stmt, "fov", 45.0, errors).clamp(1.0, 170.0);
    let size = stmt
        .entries
        .iter()
        .find(|e| e.key == "size")
        .and_then(|e| e.value.as_number());
    let kind = stmt
        .entries
        .iter()
        .find(|e| e.key == "type")
        .and_then(|e| e.value.as_str())
        .unwrap_or("perspective");
    let orthographic_size = if kind == "orthographic" {
        Some(size.unwrap_or(2.0).max(0.01))
    } else {
        None
    };
    let aperture = key_number(stmt, "aperture", 0.0, errors).max(0.0);
    let exposure = key_number(stmt, "exposure", 0.0, errors).clamp(-20.0, 20.0);
    let default_focus = (target - pos).length().max(0.01);
    let has_explicit_focus = stmt.entries.iter().any(|e| e.key == "focus_distance");
    let focus_distance = key_number(stmt, "focus_distance", default_focus, errors).max(0.01);
    match Camera::look_at(pos, target, up, fov, orthographic_size) {
        Some(mut c) => {
            c.aperture = aperture;
            c.focus_distance = focus_distance;
            c.auto_focus = !has_explicit_focus;
            c.exposure = exposure;
            Some(c)
        }
        None => {
            errors.push(
                Diagnostic::error(
                    "SCN002",
                    "camera position and target cannot be equal",
                    stmt.span,
                )
                .with_hint("set 'target' to a different point"),
            );
            None
        }
    }
}

fn read_light(stmt: &Statement, transform: Mat4, errors: &mut Vec<Diagnostic>) -> Option<Light> {
    let kind_name = stmt
        .entries
        .iter()
        .find(|e| e.key == "type")
        .and_then(|e| e.value.as_str())
        .unwrap_or("area");
    let color = key_vec3(stmt, "color", Vec3::ONE, errors);
    let power = key_number(stmt, "power", 60.0, errors).max(0.0);
    let position = transform.transform_point(Vec3::ZERO);
    let rot = transform.normal_matrix();

    let kind = match kind_name {
        "area" => {
            let shape_entry = stmt.entries.iter().find(|e| e.key == "shape");
            let shape = match shape_entry {
                Some(e) => match e.value.as_list() {
                    Some(items) if items.len() >= 2 => {
                        let name = items[0].as_str().unwrap_or("rect");
                        match name {
                            "rect" => {
                                let dims = match items[1].as_list() {
                                    Some(l) if l.len() >= 2 => [
                                        l[0].as_number().unwrap_or(1.0).max(0.001),
                                        l[1].as_number().unwrap_or(1.0).max(0.001),
                                    ],
                                    _ => [1.0, 1.0],
                                };
                                let u = rot.transform_vec(Vec3::X) * dims[0];
                                let v = rot.transform_vec(Vec3::Y) * dims[1];
                                AreaShape::Rect {
                                    u,
                                    v,
                                    area: (u.cross(v)).length(),
                                }
                            }
                            "disk" => {
                                let r = items[1].as_number().unwrap_or(0.5).max(0.001);
                                let u = rot.transform_vec(Vec3::X) * r;
                                let v = rot.transform_vec(Vec3::Y) * r;
                                AreaShape::Disk {
                                    u,
                                    v,
                                    area: std::f32::consts::PI * r * r,
                                }
                            }
                            "sphere" => {
                                let r = items[1].as_number().unwrap_or(0.25).max(0.001);
                                let kind = LightKind::Point { radius: r };
                                let source_area = 4.0 * std::f32::consts::PI * r * r;
                                let radiance =
                                    color * power / (source_area * std::f32::consts::PI).max(1e-5);
                                return Some(Light {
                                    name: stmt.name.clone().unwrap_or_default(),
                                    position,
                                    kind,
                                    color,
                                    power,
                                    radiance,
                                });
                            }
                            _ => {
                                errors.push(
                                    Diagnostic::error(
                                        "DSL004",
                                        format!("unknown light shape '{name}'"),
                                        e.span,
                                    )
                                    .with_hint("valid shapes: rect, disk, sphere"),
                                );
                                return None;
                            }
                        }
                    }
                    _ => {
                        let u = rot.transform_vec(Vec3::X);
                        let v = rot.transform_vec(Vec3::Y);
                        AreaShape::Rect { u, v, area: 1.0 }
                    }
                },
                None => {
                    let u = rot.transform_vec(Vec3::X);
                    let v = rot.transform_vec(Vec3::Y);
                    AreaShape::Rect { u, v, area: 1.0 }
                }
            };
            let normal = rot.transform_vec(-Vec3::Z).normalize_or(-Vec3::Z);
            LightKind::Area { shape, normal }
        }
        "directional" => {
            let direction = key_vec3(stmt, "direction", Vec3::new(0.0, -1.0, 0.0), errors)
                .normalize_or(-Vec3::Y);
            let angle = key_number(stmt, "angle", 0.0, errors).max(0.0);
            LightKind::Directional { direction, angle }
        }
        "point" => {
            let radius = key_number(stmt, "radius", 0.1, errors).max(0.001);
            LightKind::Point { radius }
        }
        _ => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown light type '{kind_name}'"),
                    stmt.span,
                )
                .with_hint("valid types: area, directional, point"),
            );
            return None;
        }
    };

    let source_area = match &kind {
        LightKind::Area { shape, .. } => shape.area(),
        LightKind::Point { radius } => 4.0 * std::f32::consts::PI * radius * radius,
        LightKind::Directional { .. } => 1.0,
    };
    let radiance = match kind_name {
        "directional" => color * power,
        _ => color * power / (source_area * std::f32::consts::PI).max(1e-5),
    };

    Some(Light {
        name: stmt.name.clone().unwrap_or_default(),
        position,
        kind,
        color,
        power,
        radiance,
    })
}

pub fn validate(graph: &SceneGraph) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    if graph.active_camera.is_none()
        || !graph
            .nodes
            .iter()
            .any(|n| matches!(n.kind, NodeKind::Camera(_)))
    {
        out.push(
            Diagnostic::error("SCN002", "scene has no camera", Span::default())
                .with_hint("add: camera main { pos [0, 1, 4]; target [0, 1, 0]; fov 40; }"),
        );
    }
    if graph.render.width == 0
        || graph.render.height == 0
        || graph.render.width > 8192
        || graph.render.height > 8192
    {
        out.push(Diagnostic::error(
            "SCN005",
            "render dimensions must be in 1..=8192",
            Span::default(),
        ));
    }
    if !graph.render.bpm.is_finite() || !(1.0..=300.0).contains(&graph.render.bpm) {
        out.push(Diagnostic::error(
            "SCN005",
            "render bpm must be in 1..=300",
            Span::default(),
        ));
    }
    if u64::from(graph.render.width) * u64::from(graph.render.height) > 33_177_600 {
        out.push(Diagnostic::error(
            "SCN005",
            "render resolution exceeds 33,177,600 pixel safety limit",
            Span::default(),
        ));
    }
    if graph.render.max_bounces > 64 {
        out.push(Diagnostic::error(
            "SCN005",
            "render max_bounces must be in 0..=64",
            Span::default(),
        ));
    }
    if graph.render.samples == 0 || graph.render.samples > 4096 {
        out.push(Diagnostic::error(
            "SCN005",
            "render samples must be in 1..=4096",
            Span::default(),
        ));
    }
    let has_lights = graph.environment.hdri.is_some()
        || graph.environment.sky
        || graph.nodes.iter().any(|n| match n.kind {
            NodeKind::Light(_) => true,
            NodeKind::Mesh(_, mat_id) => graph
                .materials
                .get(mat_id as usize)
                .is_some_and(|m| m.radiance().max_elem() > 1e-4),
            _ => false,
        });
    if !has_lights && graph.environment.color.max_elem() * graph.environment.strength < 1e-4 {
        out.push(
            Diagnostic::error(
                "SCN003",
                "scene has no lights and a black environment",
                Span::default(),
            )
            .with_hint("add a light block or set environment color"),
        );
    }
    let total_tris: usize = graph
        .nodes
        .iter()
        .filter_map(|n| match n.kind {
            NodeKind::Mesh(mesh_id, _) => graph.meshes.get(mesh_id).map(|m| m.triangle_count()),
            _ => None,
        })
        .sum();
    if total_tris > 10_000_000 {
        out.push(Diagnostic::error(
            "GEO007",
            format!("scene triangle count {total_tris} exceeds limit of 10000000"),
            Span::default(),
        ));
    }
    if !graph
        .nodes
        .iter()
        .any(|n| matches!(n.kind, NodeKind::Mesh(_, _)))
        && graph.emitters.is_empty()
    {
        out.push(Diagnostic {
            code: "SCN006",
            severity: Severity::Warning,
            message: "scene has no geometry".into(),
            span: Span::default(),
            hint: None,
        });
    }
    out
}

pub fn compile(graph: &SceneGraph) -> Result<CompiledScene, Vec<Diagnostic>> {
    // Hard gate (also under --force): malformed imported meshes must be
    // typed diagnostics, never index panics deep in compile/render.
    for (i, m) in graph.meshes.iter().enumerate() {
        if m.positions.len() != m.normals.len()
            || m.positions.len() != m.uvs.len()
            || m.indices.len() % 3 != 0
            || m.indices
                .iter()
                .any(|&idx| idx as usize >= m.positions.len())
            || !m.positions.iter().all(|p| p.is_finite())
        {
            return Err(vec![Diagnostic::error(
                "GEO001",
                format!(
                    "mesh {i} is malformed (attribute lengths, indices, or non-finite positions)"
                ),
                Span::default(),
            )]);
        }
    }
    let mut mesh_uses = vec![0usize; graph.meshes.len()];
    let mut total_logical_tris = 0usize;
    for node in &graph.nodes {
        if let NodeKind::Mesh(mesh_id, _) = node.kind {
            if let Some(m) = graph.meshes.get(mesh_id) {
                mesh_uses[mesh_id] += 1;
                total_logical_tris += m.triangle_count();
            }
        }
    }
    let has_instancing = mesh_uses.iter().any(|&c| c > 1);
    let use_tlas =
        has_instancing || total_logical_tris > 100_000 || !graph.particle_instances.is_empty();
    let blases: Vec<Blas> = graph
        .meshes
        .iter()
        .enumerate()
        .map(|(i, m)| {
            graph
                .cached_blases
                .get(i)
                .and_then(|c| c.clone())
                .unwrap_or_else(|| Blas::from_mesh(m))
        })
        .collect();

    let mut triangles = Vec::new();
    let mut tri_light_ids = Vec::new();
    let mut tlas_instances = Vec::new();
    let mut lights = Vec::new();
    let mut bounds = Aabb::empty();
    let mut instances = Vec::new();
    let mut node_map: Vec<Option<usize>> = vec![None; graph.nodes.len()];

    // Emit explicit scene lights first so importance sampling can stratify them cleanly
    // ahead of high-count emissive mesh triangles.
    for node in &graph.nodes {
        if let NodeKind::Light(light) = &node.kind {
            lights.push(light.clone());
        }
    }

    for (node_idx, node) in graph.nodes.iter().enumerate() {
        match &node.kind {
            NodeKind::Group => {
                let parent = node.parent.and_then(|p| node_map[p]);
                let out_idx = instances.len();
                node_map[node_idx] = Some(out_idx);
                instances.push(CompiledNode {
                    name: node.name.clone(),
                    parent,
                    local_trs: node.local_trs,
                    mesh_id: None,
                    material_id: None,
                });
            }
            NodeKind::Mesh(mesh_id, mat_id) => {
                let parent = node.parent.and_then(|p| node_map[p]);
                let out_idx = instances.len();
                node_map[node_idx] = Some(out_idx);
                instances.push(CompiledNode {
                    name: node.name.clone(),
                    parent,
                    local_trs: node.local_trs,
                    mesh_id: Some(*mesh_id),
                    material_id: Some(*mat_id),
                });
                let Some(mesh) = graph.meshes.get(*mesh_id) else {
                    continue;
                };
                let blas = &blases[*mesh_id];
                let mat = &graph.materials[*mat_id as usize];
                let radiance = mat.radiance();
                let emissive = radiance.max_elem() > 1e-4;
                let mut tlas_inst = TlasInstance::new(
                    *mesh_id as u32,
                    *mat_id,
                    node.transform,
                    blas.bounds,
                    emissive,
                );

                if use_tlas {
                    if !tlas_inst.singular {
                        bounds = bounds.union(tlas_inst.world_bounds);
                        if emissive {
                            // Phase D: one grouped mesh light per emissive
                            // mesh instance, not one light per triangle.
                            let mut emitter_tris = Vec::with_capacity(blas.tris.len());
                            let mut tri_slots: Vec<Option<usize>> =
                                Vec::with_capacity(blas.tris.len());
                            for local_tri in &blas.tris {
                                let p0 = node.transform.transform_point(local_tri.v0);
                                let e1 = node.transform.transform_vec(local_tri.e1);
                                let e2 = node.transform.transform_vec(local_tri.e2);
                                let area = 0.5 * e1.cross(e2).length();
                                if area < 1e-12 {
                                    tri_slots.push(None);
                                    continue;
                                }
                                tri_slots.push(Some(emitter_tris.len()));
                                emitter_tris.push(EmitterTriangle {
                                    v0: p0,
                                    e1,
                                    e2,
                                    area,
                                });
                            }
                            if let Some(shape) = AreaShape::mesh_from_triangles(emitter_tris) {
                                let idx = lights.len() as i32;
                                let centroid = match &shape {
                                    AreaShape::Mesh {
                                        triangles, area, ..
                                    } => {
                                        let mut c = Vec3::ZERO;
                                        for tri in triangles.iter() {
                                            c += tri.centroid() * tri.area;
                                        }
                                        c * (1.0 / area.max(1e-12))
                                    }
                                    _ => Vec3::ZERO,
                                };
                                lights.push(Light {
                                    name: format!("{}:emitter", node.name),
                                    position: centroid,
                                    kind: LightKind::Area {
                                        shape,
                                        normal: Vec3::Y,
                                    },
                                    color: Vec3::ONE,
                                    power: 1.0,
                                    radiance,
                                });
                                for slot in tri_slots {
                                    tlas_inst.emissive_tri_light_ids.push(if slot.is_some() {
                                        idx
                                    } else {
                                        -1
                                    });
                                }
                            } else {
                                for _ in tri_slots {
                                    tlas_inst.emissive_tri_light_ids.push(-1);
                                }
                            }
                        }
                    }
                } else {
                    // Phase D grouped mesh light for the flat path too.
                    let flat_group_light_id: i32 = if emissive {
                        let emitter_tris: Vec<EmitterTriangle> = mesh
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .filter_map(|tri| {
                                let p0 = node
                                    .transform
                                    .transform_point(mesh.positions[tri[0] as usize]);
                                let p1 = node
                                    .transform
                                    .transform_point(mesh.positions[tri[1] as usize]);
                                let p2 = node
                                    .transform
                                    .transform_point(mesh.positions[tri[2] as usize]);
                                let e1 = p1 - p0;
                                let e2 = p2 - p0;
                                let area = 0.5 * e1.cross(e2).length();
                                (area >= 1e-12).then_some(EmitterTriangle {
                                    v0: p0,
                                    e1,
                                    e2,
                                    area,
                                })
                            })
                            .collect();
                        match AreaShape::mesh_from_triangles(emitter_tris) {
                            Some(shape) => {
                                let centroid = match &shape {
                                    AreaShape::Mesh {
                                        triangles, area, ..
                                    } => {
                                        let mut c = Vec3::ZERO;
                                        for tri in triangles.iter() {
                                            c += tri.centroid() * tri.area;
                                        }
                                        c * (1.0 / area.max(1e-12))
                                    }
                                    _ => Vec3::ZERO,
                                };
                                let idx = lights.len() as i32;
                                lights.push(Light {
                                    name: format!("{}:emitter", node.name),
                                    position: centroid,
                                    kind: LightKind::Area {
                                        shape,
                                        normal: Vec3::Y,
                                    },
                                    color: Vec3::ONE,
                                    power: 1.0,
                                    radiance,
                                });
                                idx
                            }
                            None => -1,
                        }
                    } else {
                        -1
                    };
                    let normal_m = node.transform.normal_matrix();
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        let p0 = node.transform.transform_point(mesh.positions[ia]);
                        let p1 = node.transform.transform_point(mesh.positions[ib]);
                        let p2 = node.transform.transform_point(mesh.positions[ic]);
                        let n0 = normal_m
                            .transform_vec(mesh.normals[ia])
                            .normalize_or(Vec3::Y);
                        let n1 = normal_m
                            .transform_vec(mesh.normals[ib])
                            .normalize_or(Vec3::Y);
                        let n2 = normal_m
                            .transform_vec(mesh.normals[ic])
                            .normalize_or(Vec3::Y);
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
                        let light_id = if emissive {
                            tlas_inst.emissive_tri_light_ids.push(flat_group_light_id);
                            flat_group_light_id
                        } else {
                            -1
                        };
                        tri_light_ids.push(light_id);
                        triangles.push(Triangle {
                            v0: p0,
                            e1,
                            e2,
                            n0,
                            n1,
                            n2,
                            uv0,
                            uv1,
                            uv2,
                            material_id: *mat_id,
                            area,
                            emissive,
                        });
                    }
                }
                tlas_instances.push(tlas_inst);
            }
            NodeKind::Light(_) | NodeKind::Camera(_) => {}
        }
    }
    for pt in &graph.particle_instances {
        if let Some(blas) = blases.get(pt.mesh_id) {
            total_logical_tris += blas.triangle_count();
            let inst = TlasInstance::new(
                pt.mesh_id as u32,
                pt.material_id,
                pt.transform,
                blas.bounds,
                false,
            );
            if !inst.singular {
                bounds = bounds.union(inst.world_bounds);
            }
            tlas_instances.push(inst);
        }
    }

    let camera = graph
        .active_camera
        .and_then(|i| graph.nodes.get(i))
        .and_then(|n| match &n.kind {
            NodeKind::Camera(c) => Some(*c),
            _ => None,
        })
        .or_else(|| {
            graph.nodes.iter().find_map(|n| match &n.kind {
                NodeKind::Camera(c) => Some(*c),
                _ => None,
            })
        });

    let Some(camera) = camera else {
        return Err(vec![Diagnostic::error(
            "SCN002",
            "scene has no camera",
            Span::default(),
        )]);
    };

    let bvh = if use_tlas {
        Bvh::build(&[])
    } else {
        Bvh::build(&triangles)
    };
    let tlas = Tlas::build(tlas_instances);
    let logical_tris = if use_tlas {
        total_logical_tris
    } else {
        triangles.len()
    };
    let bvh_nodes = if use_tlas {
        tlas.node_count() + blases.iter().map(|b| b.node_count()).sum::<usize>()
    } else {
        bvh.node_count()
    };
    let stats = SceneStats {
        nodes: graph.nodes.len(),
        triangles: logical_tris,
        materials: graph.materials.len(),
        lights: lights.len(),
        bvh_nodes,
        blas_count: blases.iter().filter(|b| b.triangle_count() > 0).count(),
        tlas_instances: tlas.instances.len(),
        tlas_nodes: tlas.node_count(),
        bounds: Some((bounds.min.to_array(), bounds.max.to_array())),
    };

    let mut eff_render = graph.render.clone();
    eff_render.exposure = (eff_render.exposure + camera.exposure).clamp(-20.0, 20.0);

    let frames_per_beat =
        (eff_render.fps.clamp(1, 120) as f32) * 60.0 / eff_render.bpm.clamp(1.0, 300.0);
    let audio_tracks: Vec<AudioTrack> = graph
        .audio_tracks
        .iter()
        .cloned()
        .map(|mut t| {
            if !t.frame_explicit {
                if let Some(b) = t.start_beat {
                    t.start_frame = b * frames_per_beat;
                }
            }
            t
        })
        .collect();
    let overlays: Vec<OverlaySpec> = graph
        .overlays
        .iter()
        .cloned()
        .map(|mut o| {
            if !o.start_explicit {
                if let Some(b) = o.start_beat {
                    o.start_frame = b * frames_per_beat;
                }
            }
            if !o.end_explicit {
                if let Some(b) = o.end_beat {
                    o.end_frame = b * frames_per_beat;
                }
            }
            o
        })
        .collect();

    Ok(CompiledScene {
        triangles,
        tri_light_ids,
        bvh,
        blases,
        tlas,
        use_tlas,
        meshes: graph.meshes.clone(),
        instances,
        materials: graph.materials.clone(),
        textures: graph.textures.clone(),
        lights,
        environment: graph.environment.clone(),
        camera,
        render: eff_render,
        audio_tracks,
        overlays,
        bounds,
        stats,
    })
}

fn world_mesh_aabb(mesh: &Mesh, transform: Mat4) -> Aabb {
    let mut b = Aabb::empty();
    for &p in &mesh.positions {
        b = b.expand_point(transform.transform_point(p));
    }
    b
}

fn compute_alignment_delta(
    stmt: &Statement,
    mut current_bounds: Aabb,
    local_trs: Trs,
    assets: &NodeAssets,
    errors: &mut Vec<Diagnostic>,
) -> Vec3 {
    let mut total_delta = Vec3::ZERO;
    for entry in &stmt.entries {
        match entry.key.as_str() {
            "on" => {
                let (spec, gap) = match &entry.value {
                    Value::String(s) | Value::Ident(s) => (s.as_str(), 0.0f32),
                    Value::List(items) if !items.is_empty() => (
                        items[0].as_str().unwrap_or(""),
                        items.get(1).and_then(|v| v.as_number()).unwrap_or(0.0),
                    ),
                    _ => {
                        bad_value(
                            entry,
                            "\"part.top|bottom|left|right|front|back|center\" [gap]",
                            errors,
                        );
                        continue;
                    }
                };
                let (target_name, face) = match spec.rsplit_once('.') {
                    Some((p, f)) => (p, f),
                    None => (spec, "top"),
                };
                let Some(tb) = assets.part_bounds.get(target_name) else {
                    let mut avail: Vec<&str> =
                        assets.part_bounds.keys().map(|s| s.as_str()).collect();
                    avail.sort_unstable();
                    errors.push(
                        Diagnostic::error(
                            "SCN001",
                            format!("undefined alignment target '{target_name}' in 'on'"),
                            entry.span,
                        )
                        .with_hint(format!("available parts: {}", avail.join(", "))),
                    );
                    continue;
                };
                let tc = (tb.min + tb.max) * 0.5;
                let sc = (current_bounds.min + current_bounds.max) * 0.5;
                // Preserve user `pos` as an explicit offset relative to the aligned target face.
                let off = local_trs.translation;
                let d = match face {
                    "top" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tb.max.y + gap - current_bounds.min.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "bottom" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tb.min.y - gap - current_bounds.max.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "right" => Vec3::new(
                        tb.max.x + gap - current_bounds.min.x + off.x,
                        tc.y - sc.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "left" => Vec3::new(
                        tb.min.x - gap - current_bounds.max.x + off.x,
                        tc.y - sc.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    "front" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tc.y - sc.y + off.y,
                        tb.max.z + gap - current_bounds.min.z + off.z,
                    ),
                    "back" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tc.y - sc.y + off.y,
                        tb.min.z - gap - current_bounds.max.z + off.z,
                    ),
                    "center" => Vec3::new(
                        tc.x - sc.x + off.x,
                        tc.y - sc.y + off.y,
                        tc.z - sc.z + off.z,
                    ),
                    other => {
                        errors.push(
                            Diagnostic::error(
                                "DSL004",
                                format!("unknown alignment face '{other}'"),
                                entry.span,
                            )
                            .with_hint(
                                "valid faces: top, bottom, left, right, front, back, center",
                            ),
                        );
                        Vec3::ZERO
                    }
                };
                total_delta += d;
                current_bounds.min += d;
                current_bounds.max += d;
            }
            "ground" => {
                let target_y = if let Some(b) = entry.value.as_bool() {
                    if !b {
                        continue;
                    }
                    0.0
                } else if let Some(y) = entry.value.as_number() {
                    y
                } else {
                    bad_value(entry, "true or y-elevation number", errors);
                    continue;
                };
                let dy = target_y - current_bounds.min.y;
                let d = Vec3::new(0.0, dy, 0.0);
                total_delta += d;
                current_bounds.min += d;
                current_bounds.max += d;
            }
            _ => {}
        }
    }
    total_delta
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = r#"
        scene "Test" {
            render { width 320; height 240; samples 8; seed 42; tonemap "agx"; }
            camera main { pos [0, 1, 3]; target [0, 1, 0]; fov 42; }
            material white { base [0.8, 0.8, 0.8]; roughness 0.9; }
            material lamp { emission [10.0, 9.0, 8.0]; }
            part "floor" { mesh plane 6; material white; }
            part "bulb" { mesh box 1.0 0.05 1.0; material lamp; pos [0, 2.9, 0]; }
            environment { color [0.02, 0.02, 0.025]; strength 1.0; }
        }
    "#;

    #[test]
    fn builds_validates_and_compiles() {
        let doc = umbra_dsl::parse(SRC).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        assert!(
            diags.iter().all(|d| d.severity != Severity::Error),
            "{diags:?}"
        );
        let scene = compile(&graph).unwrap();
        assert_eq!(scene.stats.nodes, 3);
        assert!(scene.stats.materials >= 2);
        assert!(scene.stats.triangles > 0);
        // Phase D: the emissive box's 12 triangles group into ONE
        // mesh light (was 12 per-triangle lights).
        assert_eq!(scene.stats.lights, 1);
        assert!(scene.lights.iter().all(|l| l.radiance.max_elem() > 0.0));
        assert_eq!(scene.render.width, 320);
        assert_eq!(scene.render.samples, 8);
    }

    #[test]
    fn missing_material_is_reported() {
        let src = r#"
            camera main { pos [0, 1, 3]; target [0, 1, 0]; }
            material white { base [0.8, 0.8, 0.8]; }
            part "floor" { mesh plane 6; material missing; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        assert!(diags.iter().any(|d| d.code == "SCN001"));
    }

    #[test]
    fn cornell_bounds_and_visibility_are_valid() {
        let src = include_str!("../../../examples/cornell.umbra");
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        assert!(
            scene.bounds.min.y >= -1e-5,
            "unexpected negative y bound: {:?}",
            scene.bounds
        );
        let cam = &scene.camera;
        for (nx, ny, expected_mat) in [
            (-0.18f32, -0.2f32, 1u32), // tallbox (white)
            (0.0, 0.0, 1),             // back wall (white)
            (0.17, -0.25, 4),          // sphere (gold)
            (-0.65, 0.0, 2),           // left wall (red)
            (0.65, 0.0, 3),            // right wall (green)
        ] {
            let ray = cam.ray(nx, ny, 480.0 / 270.0);
            let hit = scene
                .bvh
                .intersect(&scene.triangles, ray, f32::MAX)
                .unwrap_or_else(|| panic!("expected hit at ({nx}, {ny})"));
            assert_eq!(
                scene.triangles[hit.tri_id as usize].material_id, expected_mat,
                "wrong material hit at ({nx}, {ny})"
            );
        }
        let up_hit = scene
            .bvh
            .intersect(
                &scene.triangles,
                umbra_math::Ray::new(Vec3::new(0.0, 1.0, 0.0), Vec3::Y),
                f32::MAX,
            )
            .expect("expected upward ray to hit ceiling bulb");
        assert_eq!(scene.triangles[up_hit.tri_id as usize].material_id, 5);
    }

    #[test]
    fn instance_camera_up_and_rgba_base_work() {
        let src = r#"
            camera main { pos [0, 1, 4]; target [0, 1, 0]; up [1, 0, 0]; fov 40; }
            material glass { base [0.2, 0.6, 0.9, 0.4]; roughness 0.1; }
            part "bolt" { mesh cylinder 0.1 0.4; material glass; pos [-1, 0.2, 0]; }
            instance "bolt" { pos [1, 0.2, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        assert!((scene.camera.up - Vec3::X).length() < 1e-5);
        assert!((scene.materials[1].opacity - 0.4).abs() < 1e-5);
        assert_eq!(scene.stats.nodes, 4);
        assert!(scene.stats.triangles > 100);
    }

    #[test]
    fn animation_evaluates_pos_slerp_step_camera_and_is_idempotent() {
        let src = r#"
            camera main { pos [0, 1, 5]; target [0, 0, 0]; fov 40; }
            part "spinner" { mesh box 1; pos [0, 0, 0]; rot [0, 0, 0]; }
            part "stepper" { mesh box 1; pos [0, 0, 0]; scale [1, 1, 1]; }
            animate "spinner" {
                interpolation linear;
                pos 0 [0, 0, 0];
                pos 10 [10, 0, 0];
                rot 0 [0, -170, 0];
                rot 10 [0, 170, 0];
            }
            animate "stepper" {
                interpolation step;
                scale 0 [1, 1, 1];
                scale 10 [3, 3, 3];
            }
            animate main {
                interpolation linear;
                pos 0 [0, 1, 5];
                pos 10 [2, 3, 5];
                target 0 [0, 0, 0];
                target 10 [1, 1, 0];
                fov 0 40;
                fov 10 60;
            }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        assert!(validate(&graph).is_empty());

        // Out-of-order evaluation checks idempotence from base TRS/camera.
        evaluate_at_frame(&mut graph, 10.0);
        evaluate_at_frame(&mut graph, 5.0);
        let spinner = graph.nodes.iter().find(|n| n.name == "spinner").unwrap();
        assert!((spinner.local_trs.translation - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-4);
        // SLERP between -170 and +170 deg around Y goes through +/-180 deg at midpoint.
        let forward = spinner.transform.transform_vec(Vec3::Z).normalize();
        assert!(
            (forward - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-3,
            "SLERP should take shortest path across +/-180 deg, got {forward:?}"
        );

        let stepper = graph.nodes.iter().find(|n| n.name == "stepper").unwrap();
        assert!((stepper.local_trs.scale - Vec3::ONE).length() < 1e-5);
        evaluate_at_frame(&mut graph, 10.0);
        let stepper = graph.nodes.iter().find(|n| n.name == "stepper").unwrap();
        assert!((stepper.local_trs.scale - Vec3::splat(3.0)).length() < 1e-5);

        evaluate_at_frame(&mut graph, 5.0);
        let cam = match graph.nodes[graph.active_camera.unwrap()].kind {
            NodeKind::Camera(c) => c,
            _ => unreachable!(),
        };
        assert!((cam.pos - Vec3::new(1.0, 2.0, 5.0)).length() < 1e-4);
        assert!((cam.fov_y - 50.0).abs() < 1e-4);

        // Returning to frame 0 restores exact base values.
        evaluate_at_frame(&mut graph, 0.0);
        let spinner = graph.nodes.iter().find(|n| n.name == "spinner").unwrap();
        assert!(spinner.local_trs.translation.length() < 1e-5);
    }

    #[test]
    fn animation_undefined_target_emits_scn001() {
        let src = r#"
            camera main { pos [0, 1, 5]; target [0, 0, 0]; }
            part "floor" { mesh plane 4; }
            animate "ghost" { pos 0 [0, 0, 0]; pos 10 [1, 0, 0]; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        assert!(diags.iter().any(|d| d.code == "SCN001"));
    }

    #[test]
    fn phase2_modeling_csg_and_material_nodes_compile_cleanly() {
        let src = r#"
            camera main { pos [0, 2.2, 4.5]; target [0, 0.5, 0]; }
            material marble {
                roughness 0.35;
                node base marble 4.0 [0.9, 0.88, 0.85] [0.2, 0.25, 0.3];
                node roughness noise 6.0 0.15 0.65;
                node bump noise 8.0 0.04;
            }
            part "cutter" {
                mesh box 0.8 2.0 0.8;
                pos [0.25, 0.5, 0.25];
                visible false;
            }
            part "bracket" {
                mesh extrude 0.8 [0, 0, 1.5, 0, 1.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0, 1.5];
                subtract "cutter";
                weld 0.0002;
                manifold true;
                material marble;
                pos [-0.5, 0.0, 0.0];
            }
            part "knob" {
                mesh lathe 16 [0.2, 0.0, 0.4, 0.15, 0.3, 0.5, 0.15, 0.7];
                material marble;
                pos [1.8, 0.0, 0.0];
            }
            part "chamfer" {
                mesh box 0.8 0.8 0.8;
                bevel 0.08;
                material marble;
                pos [-1.8, 0.4, 0.0];
            }
            light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, mut diags) = build_from_document(&doc);
        diags.extend(validate(&graph));
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errors.is_empty(), "{errors:?}");
        let compiled = compile(&graph).unwrap();
        assert!(compiled.stats.triangles > 60);
        assert!(compiled.materials[1].graph.is_some());
    }

    #[test]
    fn skeletal_rigging_and_morph_targets_animate_cleanly() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 1.0, 0]; }
            skeleton arm {
                bone root none [0, 0, 0] [0, 0, 0];
                bone upper root [0, 1.0, 0] [0, 0, 0];
            }
            part "limb" {
                mesh box 0.4 2.0 0.4;
                pos [0, 1.0, 0];
                skeleton arm;
                skin auto;
                morph swell [0.5, 0.0, 0.0];
            }
            animate "arm.upper" {
                interpolation linear;
                rot 0 [0, 0, 0];
                rot 10 [0, 0, 90];
            }
            animate "limb" {
                morph swell 0 0.0;
                morph swell 10 1.0;
            }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        assert!(validate(&graph).is_empty());

        evaluate_at_frame(&mut graph, 0.0);
        let b0 = compile(&graph).unwrap().bounds;
        evaluate_at_frame(&mut graph, 10.0);
        let b10 = compile(&graph).unwrap().bounds;
        assert!(
            (b0.max - b10.max).length() > 0.25,
            "skeletal bend + morph should deform mesh bounds between frame 0 and 10"
        );
    }

    #[test]
    fn top_level_light_respects_pos_and_rot() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 0.5, 0]; }
            material white { base [0.8, 0.8, 0.8]; roughness 0.9; }
            part "floor" { mesh plane 4; material white; }
            light key  { type area; shape rect [2.0, 2.0]; pos [2.6, 4.4, 2.8]; rot [-55, 35, 0]; power 120; }
            light bulb { type point; pos [-1.2, 2.5, 0.75]; power 40; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        assert_eq!(compiled.lights.len(), 2);

        let key = &compiled.lights[0];
        assert!((key.position - Vec3::new(2.6, 4.4, 2.8)).length() < 1e-4);
        match &key.kind {
            LightKind::Area { normal, .. } => {
                assert!(
                    (*normal - Vec3::new(0.0, 0.0, -1.0)).length() > 0.1,
                    "key light normal should reflect rot [-55, 35, 0], got {normal:?}"
                );
            }
            other => panic!("expected area light, got {other:?}"),
        }

        let bulb = &compiled.lights[1];
        assert!((bulb.position - Vec3::new(-1.2, 2.5, 0.75)).length() < 1e-4);
    }

    #[test]
    fn undefined_reference_hints_are_sorted() {
        let src = r#"
            camera main { pos [0, 1.5, 4]; target [0, 0.5, 0]; }
            material zeta  { base [0.1, 0.1, 0.1]; }
            material alpha { base [0.9, 0.9, 0.9]; }
            material mango { base [0.8, 0.5, 0.1]; }
            material brass { base [0.9, 0.7, 0.2]; }
            material glass { base [0.9, 0.9, 1.0]; }
            part "zeta_part"  { mesh box 1 1 1; material missing_mat; }
            part "alpha_part" { mesh box 1 1 1; material alpha; pos [2, 0, 0]; }
            part "floor"      { mesh plane 4; material alpha; }
            instance "missing_part" { pos [0, 1, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (_, diags) = build_from_document(&doc);
        let mat_hint = diags
            .iter()
            .find(|d| d.message.contains("undefined material"))
            .and_then(|d| d.hint.as_deref())
            .expect("expected missing material hint");
        assert_eq!(
            mat_hint,
            "available materials: alpha, brass, default, glass, mango, zeta"
        );

        let inst_hint = diags
            .iter()
            .find(|d| d.message.contains("undefined part or asset"))
            .and_then(|d| d.hint.as_deref())
            .expect("expected missing part hint");
        assert_eq!(
            inst_hint,
            "available parts/imports: alpha_part, floor, zeta_part"
        );
    }

    #[test]
    fn ground_and_on_alignment_stack_cleanly_with_exposure() {
        let src = r#"
            render { exposure 0.5; }
            camera main { pos [0, 2, 6]; target [0, 1, 0]; exposure 1.0; }
            material m { base [0.8, 0.8, 0.8]; }
            part "base" { mesh box 2 0.4 2; rot [0, 15, 0]; ground true; material m; }
            part "top"  { mesh box 0.6 1.0 0.6; on "base.top"; material m; }
            part "side" { mesh box 0.5 0.5 0.5; on "base.right" 0.2; material m; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        assert!((compiled.render.exposure - 1.5).abs() < 1e-4);

        let audit = crate::audit::audit_scene(&compiled, 1.33);
        let b_base = &audit.parts[0];
        let b_top = &audit.parts[1];
        let b_side = &audit.parts[2];
        assert!(
            b_base.bbox_min[1].abs() < 1e-4,
            "base={:?}",
            b_base.bbox_min
        );
        assert!(
            (b_top.bbox_min[1] - b_base.bbox_max[1]).abs() < 1e-4,
            "top should sit flush on base: top={:?} base={:?}",
            b_top.bbox_min,
            b_base.bbox_max
        );
        assert!(
            (b_side.bbox_min[0] - (b_base.bbox_max[0] + 0.2)).abs() < 1e-4,
            "side gap should match 0.2m: side={:?} base={:?}",
            b_side.bbox_min,
            b_base.bbox_max
        );
    }

    #[test]
    fn easing_light_material_animation_and_tracking_work() {
        let src = r#"
            camera main { pos [0, 2, 6]; track "hero"; }
            material glow { base [0.2, 0.4, 0.8]; emission [1.0, 0.5, 0.1]; emission_strength 1.0; roughness 0.8; }
            part hero { mesh box 1 1 1; material glow; pos [0, 0.5, 0]; }
            light spot_key { type area; shape rect [1, 1]; pos [0, 4, 2]; track "hero"; power 20; color [1, 1, 1]; }
            animate hero {
                interpolation ease_in;
                pos 0 [0, 0.5, 0];
                pos 10 [4, 0.5, 0];
            }
            animate glow {
                interpolation smooth;
                emission_strength 0 1.0;
                emission_strength 10 5.0;
                roughness 0 0.8;
                roughness 10 0.2;
            }
            animate spot_key {
                interpolation ease_out;
                power 0 20.0;
                power 10 100.0;
                color 0 [1, 1, 1];
                color 10 [1, 0.4, 0.2];
            }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");

        evaluate_at_frame(&mut graph, 5.0);
        let c5 = compile(&graph).unwrap();
        // EaseIn at t=0.5 gives u^3 = 0.125 -> hero.x = 0.5; tracked camera forward points right (+x).
        assert!(
            c5.camera.forward.x > 0.05,
            "camera should track moving hero: {:?}",
            c5.camera.forward
        );
        // Material animated at t=0.5 (smooth => 0.5): emission_strength = 3.0, roughness = 0.5.
        let g5 = c5.materials.iter().find(|m| m.name == "glow").unwrap();
        assert!((g5.emission_strength - 3.0).abs() < 1e-4);
        assert!((g5.roughness - 0.5).abs() < 1e-4);
        // Area light tracked & EaseOut power (1 - 0.5^3 = 0.875) -> power = 90.0.
        let lt = c5.lights.iter().find(|l| l.name == "spot_key").unwrap();
        assert!((lt.power - 90.0).abs() < 1e-3, "power={}", lt.power);

        evaluate_at_frame(&mut graph, 10.0);
        let c10 = compile(&graph).unwrap();
        let g10 = c10.materials.iter().find(|m| m.name == "glow").unwrap();
        assert!(c10.camera.forward.x > c5.camera.forward.x);
        assert!((g10.emission_strength - 5.0).abs() < 1e-4);
    }

    #[test]
    fn bpm_audio_and_overlay_compile_cleanly() {
        let src = r#"
            render { fps 24; bpm 120; }
            camera main { pos [0, 1, 4]; target [0, 0.5, 0]; }
            part box1 { mesh box 1 1 1; ground true; }
            light sun { type directional; direction [0, -1, 0]; power 2; }
            audio intro_hit { type synth; synth boom; beat 2; duration 1.5; gain 0.9; pan -0.25; }
            overlay opening { type title; text "UMBRA FILM"; start_beat 0; end_beat 4; fade 6; size 3; }
            overlay scope { type bars; size 2.39; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let compiled = compile(&graph).unwrap();
        assert_eq!(compiled.audio_tracks.len(), 1);
        // 120 BPM = 2 beats/sec = 12 frames/beat at 24 fps -> beat 2 = frame 24.
        assert!((compiled.audio_tracks[0].start_frame - 24.0).abs() < 1e-3);
        assert_eq!(compiled.overlays.len(), 2);
        assert!((compiled.overlays[0].end_frame - 48.0).abs() < 1e-3);
    }

    #[test]
    fn step2_sdf_physics_and_particles_work() {
        let src = r#"
            render { width 64; height 48; samples 2; fps 24; }
            camera main { pos [0, 2.0, 6.0]; target [0, 0.8, 0]; }
            material matte { base [0.6, 0.6, 0.65]; roughness 0.8; }
            material ball_m { base [0.9, 0.35, 0.2]; roughness 0.25; }
            material spark_m { base [1.0, 0.7, 0.2]; emission [1.0, 0.6, 0.1]; emission_strength 4.0; }
            part floor { mesh plane 12 12; material matte; }
            part blob {
                mesh sdf 24 sphere [0,0,0] 0.55 smooth_union 0.2 capsule [0,0,0] [0.7,0.4,0] 0.25;
                material matte;
                pos [-2.0, 0.6, 0];
            }
            part ball {
                mesh sphere 0.4;
                material ball_m;
                pos [0, 3.0, 0];
                physics dynamic;
                mass 2.0;
                restitution 0.7;
            }
            emitter sparks {
                shape tetra;
                size 0.04;
                material spark_m;
                pos [1.8, 0.2, 0];
                dir [0, 1, 0];
                spread 30;
                speed 4.0;
                rate 40;
                count 48;
                lifetime 20;
            }
            light sun { type directional; direction [-0.4, -1.0, -0.4]; power 3.0; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        let errs: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errs.is_empty(), "{errs:?}");

        evaluate_at_frame(&mut graph, 0.0);
        let y0 = graph
            .nodes
            .iter()
            .find(|n| n.name == "ball")
            .unwrap()
            .local_trs
            .translation
            .y;
        evaluate_at_frame(&mut graph, 16.0);
        let c16 = compile(&graph).unwrap();
        let y16 = graph
            .nodes
            .iter()
            .find(|n| n.name == "ball")
            .unwrap()
            .local_trs
            .translation
            .y;
        assert!(
            y16 < y0,
            "dynamic ball should fall under gravity: y0={y0}, y16={y16}"
        );
        assert!(
            y16 >= 0.4 - 1e-3,
            "dynamic ball must collide with floor plane: y16={y16}"
        );
        assert!(!graph.particle_instances.is_empty());
        assert!(c16.use_tlas);
        assert!(c16.tlas.instances.len() > 5);
    }

    #[test]
    fn step3a_ik_track_region_morph_squash_and_blas_cache_work() {
        let src = r#"
            camera main { pos [0, 1.5, 6]; target [0, 1.0, 0]; }
            material m { base [0.7, 0.7, 0.75]; roughness 0.4; }
            skeleton arm_skel {
                bone upper none [0, 0, 0] [0, 0, 0];
                bone lower upper [0, 1.0, 0] [0, 0, 0];
                bone hand lower [0, 1.0, 0] [0, 0, 0];
                ik reach upper lower hand [0, 0, 1];
            }
            part arm {
                mesh cylinder 0.15 2.0;
                material m;
                skeleton arm_skel;
                skin auto;
                morph squash_m squash -0.35;
                morph pinch_m [0.25, 0.0, 0.0] [0, 0.5, 0] 0.6;
            }
            part target_ball { mesh sphere 0.2; material m; pos [1.4, 1.2, 0.8]; }
            part head { mesh box 0.4 0.4 0.5; material m; pos [0, 2.2, 0]; track "target_ball"; }
            part static_floor { mesh box 4 0.2 4; material m; pos [0, -0.1, 0]; }
            animate arm_skel.reach { pos 0 [0, 2.0, 0]; pos 10 [1.2, 1.0, 0.5]; }
            animate arm {
                morph squash_m 0 0.0;
                morph squash_m 10 1.0;
                morph pinch_m 0 0.0;
                morph pinch_m 10 1.0;
            }
            light sun { type directional; direction [-0.4, -1, -0.4]; power 3; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        let errs: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errs.is_empty(), "{errs:?}");

        // Static mesh has cached BLAS; rigged/morphed arm mesh stays uncached.
        assert!(graph.cached_blases.iter().any(|c| c.is_some()));

        evaluate_at_frame(&mut graph, 0.0);
        let b0 = graph
            .meshes
            .iter()
            .zip(graph.cached_blases.iter())
            .find_map(|(m, c)| if c.is_none() { Some(m.bounds()) } else { None })
            .unwrap();
        evaluate_at_frame(&mut graph, 10.0);
        let b10 = graph
            .meshes
            .iter()
            .zip(graph.cached_blases.iter())
            .find_map(|(m, c)| if c.is_none() { Some(m.bounds()) } else { None })
            .unwrap();
        assert!((b10.max.x - b0.max.x).abs() > 0.1 || (b10.max.y - b0.max.y).abs() > 0.1);

        // Tracked head node aims local +Z toward target_ball (+X, +Z).
        let head = graph.nodes.iter().find(|n| n.name == "head").unwrap();
        let head_fwd = head.transform.transform_vec(Vec3::Z).normalize();
        assert!(
            head_fwd.x > 0.4,
            "tracked head +Z should face +X target: {head_fwd:?}"
        );

        let _ = compile(&graph).unwrap();
    }
}
