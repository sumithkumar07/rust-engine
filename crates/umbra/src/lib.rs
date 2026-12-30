//! Umbra: a pure-headless, deterministic 3D engine designed for AI agents.
//!
//! The agent loop is `write -> check -> render/export -> inspect`. An agent
//! writes a `.umbra` scene script, calls [`check`] to get structured
//! diagnostics (stable codes, spans, and fix hints), then [`render`] or
//! [`export`], and inspects the returned report. With a fixed seed, identical
//! scripts produce byte-identical output.
//!
//! This crate is the single library entry point. The internal crates
//! (`umbra_dsl`, `umbra_scene`, `umbra_render`, `umbra_gpu`, `umbra_io`, …)
//! are implementation details; agents should depend only on `umbra`.
//!
//! # Example
//!
//! ```
//! let scene = r#"
//! scene "Demo" {
//!     camera main { pos [0, 1.0, 3.6]; target [0, 1.0, 0]; fov 42; }
//!     material gold { base [1.00, 0.77, 0.34]; metallic 1.0; roughness 0.15; }
//!     part "sphere" { mesh sphere 0.45; material gold; pos [0, 0.45, 0]; }
//!     part "floor" { mesh plane 8; }
//! }
//! "#;
//! let report = umbra::check(scene);
//! assert!(report.ok(), "diagnostics: {:?}", report.diagnostics);
//! let info = report.info.expect("compiled scene stats");
//! assert!(info.triangles > 0);
//! ```
//!
//! Broken scenes report diagnostics instead of panicking, so an agent can
//! read the code/span/hint, fix the script, and retry:
//!
//! ```
//! let report = umbra::check("scene \"x\" { part \"a\" { mesh box 1 1 1; material nope; } }");
//! assert!(!report.ok());
//! assert!(report.diagnostics.iter().any(|d| d.code == "SCN001"));
//! ```

#![forbid(unsafe_code)]

use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use umbra_dsl::{parse, Span};
use umbra_geom::Mesh;
use umbra_gpu::{GpuPathTracer, GpuRasterPreview};
use umbra_math::Vec2;
use umbra_render::{CpuPathTracer, RenderBackend, SoftRasterBackend};
use umbra_scene::{
    build_from_document_with_loader, compile, evaluate_at_frame, validate, AssetLoader,
    CompiledScene, ImportedPart, Material, SceneGraph, Texture,
};

pub use umbra_dsl::{Diagnostic, Severity};
pub use umbra_render::Framebuffer;
pub use umbra_scene::Tonemap;

/// JSON report schema version emitted by the CLI; library reports carry the
/// same diagnostic codes and exit-code meanings.
pub const REPORT_SCHEMA: &str = "umbra/report/v1";

/// Render backend selection, mirroring the CLI `--backend` values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// Deterministic CPU path tracer (default, zero-GPU).
    #[default]
    Cpu,
    /// Headless wgpu compute path tracer.
    Gpu,
    /// CPU shadow-mapped PBR rasterizer (fast preview).
    Raster,
    /// Headless wgpu hardware rasterizer.
    GpuRaster,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Gpu => "gpu",
            Backend::Raster => "raster",
            Backend::GpuRaster => "gpu-raster",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cpu" => Some(Backend::Cpu),
            "gpu" => Some(Backend::Gpu),
            "raster" => Some(Backend::Raster),
            "gpu-raster" => Some(Backend::GpuRaster),
            _ => None,
        }
    }
}

/// Export format selection, mirroring the CLI `--format` values.
///
/// `glb`, `obj`, `stl`, `3mf`, `usda`, `ply`, and `fbx` target standard open
/// interchange formats (fbx is the 7.4 ASCII mesh subset). `usdc` and `abc`
/// are Umbra-specific container subsets, not external OpenUSD Crate /
/// Alembic Ogawa binary parsers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExportFormat {
    #[default]
    Glb,
    Obj,
    Stl,
    ThreeMf,
    Usda,
    Usdc,
    Ply,
    Fbx,
    Abc,
}

impl ExportFormat {
    pub fn name(self) -> &'static str {
        match self {
            ExportFormat::Glb => "glb",
            ExportFormat::Obj => "obj",
            ExportFormat::Stl => "stl",
            ExportFormat::ThreeMf => "3mf",
            ExportFormat::Usda => "usda",
            ExportFormat::Usdc => "usdc",
            ExportFormat::Ply => "ply",
            ExportFormat::Fbx => "fbx",
            ExportFormat::Abc => "abc",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "glb" => Some(ExportFormat::Glb),
            "obj" => Some(ExportFormat::Obj),
            "stl" => Some(ExportFormat::Stl),
            "3mf" => Some(ExportFormat::ThreeMf),
            "usda" | "usd" => Some(ExportFormat::Usda),
            "usdc" => Some(ExportFormat::Usdc),
            "ply" => Some(ExportFormat::Ply),
            "fbx" => Some(ExportFormat::Fbx),
            "abc" => Some(ExportFormat::Abc),
            _ => None,
        }
    }
}

/// Options shared by [`render`]/[`export`] and their `_file` variants.
/// `None` fields keep the values from the scene script's `render` block.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// 480x270, 16 samples: fast feedback for agent iteration.
    pub preview: bool,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub samples: Option<u32>,
    /// Deterministic RNG seed; overrides the script.
    pub seed: Option<u64>,
    pub backend: Option<Backend>,
    pub tonemap: Option<Tonemap>,
    /// Deterministic edge-preserving À-Trous denoising before tonemapping.
    pub denoise: bool,
    /// RIS / reservoir candidate resampling across multiple scene lights.
    pub restir: bool,
    /// Evaluate keyframe animation at this frame before compiling.
    pub frame: Option<f32>,
    /// Render/export even if validation reports errors (errors still listed).
    pub force: bool,
    /// Directory that relative asset paths (`import`, textures) resolve
    /// against, sandboxed so paths cannot escape it. Defaults to the scene
    /// file's directory for `_file` calls, and to the current directory for
    /// source-string calls.
    pub base_dir: Option<PathBuf>,
}

impl Options {
    /// Preview settings for the agent iteration loop (480x270, 16 samples,
    /// denoised — preview renders are very noisy without it).
    pub fn preview() -> Self {
        Self {
            preview: true,
            denoise: true,
            ..Self::default()
        }
    }
}

/// Compiled-scene summary, mirroring the CLI report's `scene` object.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneInfo {
    pub nodes: usize,
    pub triangles: usize,
    pub materials: usize,
    pub lights: usize,
    pub blas_count: usize,
    pub tlas_instances: usize,
    pub camera: String,
    /// World-space bounds as `(min, max)`, when the scene has geometry.
    pub bounds: Option<([f32; 3], [f32; 3])>,
}

/// Result of [`check`]/[`info`], and the common part of render/export
/// reports. `exit_code` uses the CLI meanings: 0 ok, 1 validation,
/// 2 parse, 3 I/O, 4 render, 5 invalid usage.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub diagnostics: Vec<Diagnostic>,
    pub info: Option<SceneInfo>,
    pub exit_code: i32,
}

impl Report {
    /// True when there are no error diagnostics (warnings allowed).
    pub fn ok(&self) -> bool {
        self.exit_code == 0
            && !self
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error)
    }

    /// `"ok"`, `"warning"`, or `"error"`, as in the CLI JSON report.
    pub fn status(&self) -> &'static str {
        if self
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error)
        {
            "error"
        } else if self
            .diagnostics
            .iter()
            .any(|d| d.severity == Severity::Warning)
        {
            "warning"
        } else {
            "ok"
        }
    }
}

/// Result of [`render`]/[`render_file`].
#[derive(Clone, Debug, Default)]
pub struct RenderReport {
    pub report: Report,
    pub backend: String,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub seed: u64,
    pub rays: u64,
    pub duration_ms: u64,
    pub output: Option<PathBuf>,
    pub output_sha256: Option<String>,
}

/// Result of [`export`]/[`export_file`].
#[derive(Clone, Debug, Default)]
pub struct ExportReport {
    pub report: Report,
    pub format: ExportFormat,
    pub output: Option<PathBuf>,
    pub bytes: usize,
    pub output_sha256: Option<String>,
}

/// Parse, evaluate, validate, and compile a scene script without rendering.
/// Never writes files.
pub fn check(source: &str) -> Report {
    check_with_options(source, &Options::default())
}

/// Like [`check`], with options (e.g. `frame`, `base_dir`).
pub fn check_with_options(source: &str, options: &Options) -> Report {
    match compile_scene(source, options) {
        Ok((compiled, diagnostics, camera)) => Report {
            info: Some(scene_info(&compiled, camera)),
            diagnostics,
            exit_code: 0,
        },
        Err((diagnostics, exit_code)) => Report {
            diagnostics,
            info: None,
            exit_code,
        },
    }
}

/// Summarize scene stats without rendering. Same compilation as [`check`];
/// the stats are in [`Report::info`].
pub fn info(source: &str) -> Report {
    check(source)
}

/// [`check`] a scene file. Relative asset paths resolve against the file's
/// directory, sandboxed to it.
pub fn check_file(path: &Path) -> Report {
    match read_scene_file(path) {
        Ok((source, base_dir)) => {
            let options = Options {
                base_dir: Some(base_dir),
                ..Options::default()
            };
            check_with_options(&source, &options)
        }
        Err(report) => *report,
    }
}

/// Render a scene script to a PNG at `output`, creating parent directories.
pub fn render(source: &str, output: &Path, options: &Options) -> RenderReport {
    let (compiled, diagnostics, camera) = match compile_scene(source, options) {
        Ok(v) => v,
        Err((diagnostics, exit_code)) => {
            return RenderReport {
                report: Report {
                    diagnostics,
                    info: None,
                    exit_code,
                },
                ..RenderReport::default()
            };
        }
    };
    let info = scene_info(&compiled, camera);
    let backend = select_backend(&compiled.render.backend);
    let start = Instant::now();
    let frame = match backend.render(&compiled, &compiled.render) {
        Ok(f) => f,
        Err(e) => {
            let code = if matches!(backend.name(), "cpu" | "raster") {
                "RND002"
            } else {
                "RND003"
            };
            let mut diagnostics = diagnostics;
            diagnostics.push(Diagnostic::error(code, e.to_string(), Span::default()));
            return RenderReport {
                report: Report {
                    diagnostics,
                    info: Some(info),
                    exit_code: 4,
                },
                backend: backend.name().to_string(),
                ..RenderReport::default()
            };
        }
    };
    let duration_ms = start.elapsed().as_millis() as u64;
    let mut report = Report {
        diagnostics,
        info: Some(info),
        exit_code: 0,
    };
    if let Err(d) = write_output(output, |out| {
        umbra_io::write_png_rgb(out, frame.width, frame.height, &frame.rgb)
    }) {
        report.diagnostics.push(d);
        report.exit_code = 3;
        return RenderReport {
            report,
            backend: backend.name().to_string(),
            width: frame.width,
            height: frame.height,
            samples: compiled.render.samples,
            seed: compiled.render.seed,
            rays: frame.rays,
            duration_ms,
            output: None,
            output_sha256: None,
        };
    }
    let sha = std::fs::read(output)
        .map(|bytes| umbra_io::sha256_hex(&bytes))
        .ok();
    RenderReport {
        report,
        backend: backend.name().to_string(),
        width: frame.width,
        height: frame.height,
        samples: compiled.render.samples,
        seed: compiled.render.seed,
        rays: frame.rays,
        duration_ms,
        output: Some(output.to_path_buf()),
        output_sha256: sha,
    }
}

/// Render a scene file to a PNG at `output`.
pub fn render_file(path: &Path, output: &Path, options: &Options) -> RenderReport {
    match read_scene_file(path) {
        Ok((source, base_dir)) => {
            let mut options = options.clone();
            if options.base_dir.is_none() {
                options.base_dir = Some(base_dir);
            }
            render(&source, output, &options)
        }
        Err(report) => RenderReport {
            report: *report,
            ..RenderReport::default()
        },
    }
}

/// Compile a scene script and write an interchange file at `output`,
/// creating parent directories.
pub fn export(
    source: &str,
    format: ExportFormat,
    output: &Path,
    options: &Options,
) -> ExportReport {
    let (compiled, diagnostics, camera) = match compile_scene(source, options) {
        Ok(v) => v,
        Err((diagnostics, exit_code)) => {
            return ExportReport {
                report: Report {
                    diagnostics,
                    info: None,
                    exit_code,
                },
                format,
                ..ExportReport::default()
            };
        }
    };
    let info = scene_info(&compiled, camera);
    let mut report = Report {
        diagnostics,
        info: Some(info),
        exit_code: 0,
    };
    let write = |out: &str| match format {
        ExportFormat::Glb => umbra_io::export_glb(&compiled, out),
        ExportFormat::Obj => umbra_io::export_obj(&compiled, out),
        ExportFormat::Stl => umbra_io::export_stl(&compiled, out),
        ExportFormat::ThreeMf => umbra_io::export_3mf(&compiled, out),
        ExportFormat::Usda => umbra_io::export_usda(&compiled, out),
        ExportFormat::Usdc => umbra_io::export_usdc(&compiled, out),
        ExportFormat::Ply => umbra_io::export_ply(&compiled, out),
        ExportFormat::Fbx => umbra_io::export_fbx(&compiled, out),
        ExportFormat::Abc => umbra_io::export_alembic_cache(&compiled, out),
    };
    if let Err(d) = write_output(output, write) {
        report.diagnostics.push(d);
        report.exit_code = 3;
        return ExportReport {
            report,
            format,
            ..ExportReport::default()
        };
    }
    let bytes = std::fs::read(output).unwrap_or_default();
    ExportReport {
        report,
        format,
        output: Some(output.to_path_buf()),
        bytes: bytes.len(),
        output_sha256: Some(umbra_io::sha256_hex(&bytes)),
    }
}

/// Export a scene file to an interchange file at `output`.
pub fn export_file(
    path: &Path,
    format: ExportFormat,
    output: &Path,
    options: &Options,
) -> ExportReport {
    match read_scene_file(path) {
        Ok((source, base_dir)) => {
            let mut options = options.clone();
            if options.base_dir.is_none() {
                options.base_dir = Some(base_dir);
            }
            export(&source, format, output, &options)
        }
        Err(report) => ExportReport {
            report: *report,
            format,
            ..ExportReport::default()
        },
    }
}

fn read_scene_file(path: &Path) -> Result<(String, PathBuf), Box<Report>> {
    let source = std::fs::read_to_string(path).map_err(|e| {
        Box::new(Report {
            diagnostics: vec![Diagnostic::error(
                "IO001",
                format!("cannot read '{}': {e}", path.display()),
                Span::default(),
            )],
            info: None,
            exit_code: 3,
        })
    })?;
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    Ok((source, base_dir))
}

fn write_output(
    output: &Path,
    write: impl FnOnce(&str) -> Result<(), umbra_io::IoError>,
) -> Result<(), Diagnostic> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                Diagnostic::error(
                    "IO002",
                    format!("cannot create output directory: {e}"),
                    Span::default(),
                )
            })?;
        }
    }
    write(&output.to_string_lossy())
        .map_err(|e| Diagnostic::error("IO003", e.to_string(), Span::default()))
}

type Compiled = (CompiledScene, Vec<Diagnostic>, String);

/// Parse -> build -> validate -> compile, mirroring the CLI pipeline.
/// On failure returns the diagnostics and the CLI exit code for the stage.
fn compile_scene(source: &str, options: &Options) -> Result<Compiled, (Vec<Diagnostic>, i32)> {
    if let Some(frame) = options.frame {
        if !frame.is_finite() {
            return Err((
                vec![Diagnostic::error(
                    "SCN005",
                    "frame value must be finite",
                    Span::default(),
                )],
                5,
            ));
        }
    }
    let doc = parse(source).map_err(|diags| (diags, 2))?;
    let base_dir = options
        .base_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("."));
    let loader = SandboxedAssetLoader { base_dir };
    let (mut graph, mut diagnostics) = build_from_document_with_loader(&doc, Some(&loader));
    apply_options(options, &mut graph);
    diagnostics.extend(validate(&graph));
    let has_errors = diagnostics.iter().any(|d| d.severity == Severity::Error);
    if has_errors && !options.force {
        return Err((diagnostics, 1));
    }
    if options.frame.is_some() || !graph.animations.is_empty() {
        evaluate_at_frame(&mut graph, options.frame.unwrap_or(0.0));
    }
    let camera = graph
        .active_camera
        .and_then(|i| graph.nodes.get(i))
        .map(|n| n.name.clone())
        .unwrap_or_else(|| "default".into());
    let compiled = match compile(&graph) {
        Ok(c) => c,
        Err(errs) => {
            diagnostics.extend(errs);
            return Err((diagnostics, 1));
        }
    };
    Ok((compiled, diagnostics, camera))
}

fn apply_options(options: &Options, graph: &mut SceneGraph) {
    if options.preview {
        graph.render.width = 480;
        graph.render.height = 270;
        graph.render.samples = 16;
    }
    if let Some(v) = options.width {
        graph.render.width = v;
    }
    if let Some(v) = options.height {
        graph.render.height = v;
    }
    if let Some(v) = options.samples {
        graph.render.samples = v;
    }
    if let Some(v) = options.seed {
        graph.render.seed = v;
    }
    if let Some(backend) = options.backend {
        graph.render.backend = backend.name().to_string();
    }
    if let Some(tonemap) = options.tonemap {
        graph.render.tonemap = tonemap;
    }
    if options.denoise {
        graph.render.denoise = true;
    }
    if options.restir {
        graph.render.restir = true;
    }
}

fn scene_info(scene: &CompiledScene, camera: String) -> SceneInfo {
    SceneInfo {
        nodes: scene.stats.nodes,
        triangles: scene.stats.triangles,
        materials: scene.stats.materials,
        lights: scene.stats.lights,
        blas_count: scene.stats.blas_count,
        tlas_instances: scene.stats.tlas_instances,
        camera,
        bounds: scene.stats.bounds,
    }
}

fn select_backend(name: &str) -> &'static dyn RenderBackend {
    match name {
        "gpu" => &GpuPathTracer,
        "raster" => &SoftRasterBackend,
        "gpu-raster" => &GpuRasterPreview,
        _ => &CpuPathTracer,
    }
}

/// Asset loader that resolves relative paths inside `base_dir` and refuses
/// anything that escapes it (same sandbox as the CLI).
struct SandboxedAssetLoader {
    base_dir: PathBuf,
}

impl SandboxedAssetLoader {
    fn resolve_sandboxed(&self, path: &str, span: Span) -> Result<PathBuf, Diagnostic> {
        if path.is_empty() {
            return Err(Diagnostic::error("IO001", "empty asset path", span));
        }
        let rel = Path::new(path);
        if rel.is_absolute()
            || rel.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(Diagnostic::error(
                "IO005",
                format!("asset path '{path}' must stay inside the scene directory"),
                span,
            )
            .with_hint("use a relative path without '..' or leading '/'"));
        }
        let canon_base = std::fs::canonicalize(&self.base_dir).map_err(|e| {
            Diagnostic::error("IO001", format!("cannot access scene directory: {e}"), span)
        })?;
        let canon_target = std::fs::canonicalize(canon_base.join(rel)).map_err(|e| {
            Diagnostic::error("IO001", format!("cannot load asset '{path}': {e}"), span)
        })?;
        if !canon_target.starts_with(&canon_base) {
            return Err(Diagnostic::error(
                "IO005",
                format!("asset path '{path}' escapes allowed scene directory"),
                span,
            ));
        }
        Ok(canon_target)
    }
}

impl AssetLoader for SandboxedAssetLoader {
    fn load(&self, path: &str, span: Span) -> Result<Vec<ImportedPart>, Diagnostic> {
        let canon_target = self.resolve_sandboxed(path, span)?;
        let ext = canon_target
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let target_str = canon_target.to_string_lossy();
        let asset = match ext.as_str() {
            "glb" | "gltf" => umbra_io::import_gltf(&target_str),
            "obj" => umbra_io::import_obj(&target_str),
            "stl" => umbra_io::import_stl(&target_str),
            "usda" | "usdc" | "usd" => umbra_io::import_usd(&target_str),
            "ply" => umbra_io::import_ply(&target_str),
            "fbx" => umbra_io::import_fbx(&target_str),
            "abc" => umbra_io::import_alembic_cache(&target_str),
            _ => {
                return Err(Diagnostic::error(
                    "IO004",
                    format!("unsupported import format '.{ext}'"),
                    span,
                )
                .with_hint("supported formats: glb, gltf, obj, stl, usda, usdc, ply, fbx, abc"));
            }
        }
        .map_err(|e| Diagnostic::error("IO001", format!("failed to import '{path}': {e}"), span))?;

        let mut parts = Vec::with_capacity(asset.meshes.len());
        for m in asset.meshes {
            let mat = asset.materials.get(m.material).cloned().unwrap_or_else(|| {
                umbra_io::ImportedMaterial {
                    name: "default".into(),
                    base: umbra_math::Vec3::ONE,
                    opacity: 1.0,
                    metallic: 0.0,
                    roughness: 0.5,
                    emission: umbra_math::Vec3::ZERO,
                }
            });
            let uvs = if m.uvs.len() == m.positions.len() {
                m.uvs
            } else {
                vec![Vec2::new(0.0, 0.0); m.positions.len()]
            };
            parts.push(ImportedPart {
                name: m.name,
                mesh: Mesh {
                    positions: m.positions,
                    normals: m.normals,
                    uvs,
                    indices: m.indices,
                },
                material: Material {
                    name: mat.name,
                    base: mat.base,
                    metallic: mat.metallic,
                    roughness: mat.roughness,
                    emission: mat.emission,
                    emission_strength: 1.0,
                    opacity: mat.opacity,
                    ior: 1.5,
                    ..Material::default()
                },
            });
        }
        Ok(parts)
    }

    fn load_texture(&self, path: &str, srgb: bool, span: Span) -> Result<Texture, Diagnostic> {
        let canon_target = self.resolve_sandboxed(path, span)?;
        let (width, height, pixels) =
            umbra_io::read_texture_rgba32f(&canon_target.to_string_lossy(), srgb).map_err(|e| {
                Diagnostic::error(
                    "IO001",
                    format!("failed to load texture '{path}': {e}"),
                    span,
                )
            })?;
        Ok(Texture {
            width,
            height,
            pixels,
        })
    }
}
