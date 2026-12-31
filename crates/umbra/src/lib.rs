#![forbid(unsafe_code)]

//! Composition root and public Rust facade for the headless **Umbra** engine.

use std::ops::RangeInclusive;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

pub use umbra_dsl::{dsl_spec_text, Diagnostic, Severity, Span};
pub use umbra_geom::Mesh;
pub use umbra_io::{sha256_hex, verify_and_unpack, write_png_rgb, IoError, PackageReport};
pub use umbra_plugin::PluginRegistry;
pub use umbra_render::{CpuPathTracer, Framebuffer, RenderBackend, RenderError, SoftRasterBackend};
pub use umbra_scene::{
    audit::{analyze_framebuffer_quality, audit_scene, RenderQualityAudit, SpatialAudit},
    compile, evaluate_at_frame, validate, CompiledScene, Light, LightKind, Material,
    RenderSettings, SceneGraph, SceneStats, Texture, Tonemap,
};

#[cfg(feature = "gpu")]
pub use umbra_gpu::{GpuPathTracer, GpuRasterPreview};

pub mod movie;
pub use movie::{render_movie, Movie, MovieOutput, Shot, ShotOutput, MOVIE_MANIFEST_SCHEMA};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
    Raster,
    GpuRaster,
}

impl Backend {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cpu" => Some(Self::Cpu),
            "gpu" => Some(Self::Gpu),
            "raster" => Some(Self::Raster),
            "gpu-raster" => Some(Self::GpuRaster),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Raster => "raster",
            Self::GpuRaster => "gpu-raster",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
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
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "glb" => Some(Self::Glb),
            "obj" => Some(Self::Obj),
            "stl" => Some(Self::Stl),
            "3mf" => Some(Self::ThreeMf),
            "usda" | "usd" => Some(Self::Usda),
            "usdc" => Some(Self::Usdc),
            "ply" => Some(Self::Ply),
            "fbx" => Some(Self::Fbx),
            "abc" => Some(Self::Abc),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::ThreeMf => "3mf",
            Self::Usda => "usda",
            Self::Usdc => "usdc",
            Self::Ply => "ply",
            Self::Fbx => "fbx",
            Self::Abc => "abc",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SceneOptions {
    pub base_dir: Option<PathBuf>,
    pub frame: Option<f32>,
    pub force: bool,
    pub strict: bool,
}

#[derive(Clone, Debug, Default)]
pub struct RenderOptions {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub samples: Option<u32>,
    pub seed: Option<u64>,
    pub backend: Option<Backend>,
    pub tonemap: Option<Tonemap>,
    pub exposure: Option<f32>,
    pub preview: bool,
    pub denoise: bool,
    pub restir: bool,
    pub post_passes: Vec<String>,
}

impl RenderOptions {
    pub fn preview() -> Self {
        Self {
            preview: true,
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct CheckReport {
    pub compiled: CompiledScene,
    pub camera_name: String,
    pub diagnostics: Vec<Diagnostic>,
    pub audit: SpatialAudit,
}

#[derive(Clone, Debug)]
pub struct RenderOutput {
    pub framebuffer: Framebuffer,
    pub diagnostics: Vec<Diagnostic>,
    pub compiled: CompiledScene,
    pub camera_name: String,
    pub audit: SpatialAudit,
    pub quality: RenderQualityAudit,
    pub duration_ms: u64,
    pub backend: &'static str,
}

#[derive(Clone, Debug)]
pub struct FrameEntry {
    pub frame: u32,
    pub output: PathBuf,
    pub sha256: String,
    pub rays: u64,
    pub duration_ms: u64,
}

#[derive(Clone, Debug)]
pub struct FrameSequenceOutput {
    pub first_scene: CheckReport,
    pub frames: Vec<FrameEntry>,
    pub diagnostics: Vec<Diagnostic>,
    pub total_rays: u64,
    pub total_duration_ms: u64,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub seed: u64,
    pub tonemap: Tonemap,
    pub exposure: f32,
    pub denoise: bool,
    pub backend: &'static str,
}

#[derive(Clone, Debug)]
pub struct ExportResult {
    pub format: &'static str,
    pub output: PathBuf,
    pub sha256: String,
    pub bytes: usize,
    pub diagnostics: Vec<Diagnostic>,
    pub compiled: CompiledScene,
    pub camera_name: String,
    pub audit: SpatialAudit,
}

#[derive(Debug)]
pub enum UmbraError {
    Validation {
        diagnostics: Vec<Diagnostic>,
        scene: Option<Box<CheckReport>>,
        render: Option<Box<RenderOutput>>,
    },
    Parse {
        diagnostics: Vec<Diagnostic>,
    },
    Io {
        diagnostics: Vec<Diagnostic>,
        scene: Option<Box<CheckReport>>,
    },
    Render {
        diagnostics: Vec<Diagnostic>,
        scene: Option<Box<CheckReport>>,
    },
    Usage {
        diagnostics: Vec<Diagnostic>,
        scene: Option<Box<CheckReport>>,
    },
}

impl UmbraError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Validation { .. } => 1,
            Self::Parse { .. } => 2,
            Self::Io { .. } => 3,
            Self::Render { .. } => 4,
            Self::Usage { .. } => 5,
        }
    }

    pub fn diagnostics(&self) -> &[Diagnostic] {
        match self {
            Self::Validation { diagnostics, .. }
            | Self::Parse { diagnostics }
            | Self::Io { diagnostics, .. }
            | Self::Render { diagnostics, .. }
            | Self::Usage { diagnostics, .. } => diagnostics,
        }
    }

    pub fn message(&self) -> String {
        self.diagnostics()
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .map(|d| format!("[{}] {}", d.code, d.message))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// Live compact DSL and CLI specification (<900 tokens) generated directly from parser tables.
pub fn spec() -> String {
    dsl_spec_text()
}

pub fn check(source: &str, opts: &SceneOptions) -> Result<CheckReport, UmbraError> {
    let mut loaded = load_and_compile(source, opts, None)?;
    if opts.strict {
        let mut strict_errs = strict_spatial_diagnostics(&loaded.audit);
        if !strict_errs.is_empty() {
            loaded.diagnostics.append(&mut strict_errs);
            return Err(UmbraError::Validation {
                diagnostics: loaded.diagnostics.clone(),
                scene: Some(Box::new(loaded)),
                render: None,
            });
        }
    }
    Ok(loaded)
}

pub fn check_file(path: &Path, opts: &SceneOptions) -> Result<CheckReport, UmbraError> {
    let source = read_script_file(path)?;
    let mut effective = opts.clone();
    if effective.base_dir.is_none() {
        effective.base_dir = Some(script_base_dir(path));
    }
    check(&source, &effective)
}

pub fn render(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
) -> Result<RenderOutput, UmbraError> {
    let mut loaded = load_and_compile(source, opts, Some(render_opts))?;
    let backend_choice = match Backend::from_name(&loaded.compiled.render.backend) {
        Some(b) => b,
        None => {
            loaded.diagnostics.push(Diagnostic::error(
                "RND001",
                format!("unsupported backend '{}'", loaded.compiled.render.backend),
                Span::default(),
            ));
            return Err(UmbraError::Usage {
                diagnostics: loaded.diagnostics.clone(),
                scene: Some(Box::new(loaded)),
            });
        }
    };
    let backend_impl = resolve_backend(backend_choice).map_err(|msg| {
        loaded
            .diagnostics
            .push(Diagnostic::error("RND003", msg, Span::default()));
        UmbraError::Render {
            diagnostics: loaded.diagnostics.clone(),
            scene: Some(Box::new(loaded.clone())),
        }
    })?;

    let t0 = Instant::now();
    let mut fb = backend_impl
        .render(&loaded.compiled, &loaded.compiled.render)
        .map_err(|e| {
            let code = if backend_impl.name() == "cpu" || backend_impl.name() == "raster" {
                "RND002"
            } else {
                "RND003"
            };
            loaded
                .diagnostics
                .push(Diagnostic::error(code, e.to_string(), Span::default()));
            UmbraError::Render {
                diagnostics: loaded.diagnostics.clone(),
                scene: Some(Box::new(loaded.clone())),
            }
        })?;

    if !render_opts.post_passes.is_empty() {
        let reg = PluginRegistry::default();
        for pass in &render_opts.post_passes {
            if let Err(msg) = reg.apply_post_pass(pass, &mut fb.rgb, fb.width, fb.height) {
                loaded
                    .diagnostics
                    .push(Diagnostic::error("RND004", msg, Span::default()));
                return Err(UmbraError::Usage {
                    diagnostics: loaded.diagnostics.clone(),
                    scene: Some(Box::new(loaded)),
                });
            }
        }
    }
    let duration_ms = t0.elapsed().as_millis() as u64;
    let quality = analyze_framebuffer_quality(
        &fb.rgb,
        fb.width,
        fb.height,
        fb.non_finite_pixels,
        &loaded.audit,
    );

    if opts.strict && !quality.strict_passed {
        for msg in &quality.strict_failures {
            loaded.diagnostics.push(
                Diagnostic::error("RND005", msg.clone(), Span::default())
                    .with_hint("inspect render.quality and scene.audit fields in JSON report"),
            );
        }
        let out = RenderOutput {
            framebuffer: fb,
            diagnostics: loaded.diagnostics.clone(),
            compiled: loaded.compiled.clone(),
            camera_name: loaded.camera_name.clone(),
            audit: loaded.audit.clone(),
            quality,
            duration_ms,
            backend: backend_impl.name(),
        };
        return Err(UmbraError::Validation {
            diagnostics: loaded.diagnostics.clone(),
            scene: Some(Box::new(loaded)),
            render: Some(Box::new(out)),
        });
    }

    Ok(RenderOutput {
        framebuffer: fb,
        diagnostics: loaded.diagnostics,
        compiled: loaded.compiled,
        camera_name: loaded.camera_name,
        audit: loaded.audit,
        quality,
        duration_ms,
        backend: backend_impl.name(),
    })
}

pub fn render_file(
    path: &Path,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
) -> Result<RenderOutput, UmbraError> {
    let source = read_script_file(path)?;
    let mut effective = opts.clone();
    if effective.base_dir.is_none() {
        effective.base_dir = Some(script_base_dir(path));
    }
    render(&source, &effective, render_opts)
}

pub fn render_to_png(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    out_path: &Path,
) -> Result<(RenderOutput, String), UmbraError> {
    let out = render(source, opts, render_opts)?;
    let sha = write_png_checked(
        out_path,
        out.framebuffer.width,
        out.framebuffer.height,
        &out.framebuffer.rgb,
        &out.compiled,
        &out.camera_name,
        &out.audit,
        &out.diagnostics,
    )?;
    Ok((out, sha))
}

pub fn render_frames(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    frames: RangeInclusive<u32>,
    base_out: &Path,
) -> Result<FrameSequenceOutput, UmbraError> {
    let doc = parse_source(source)?;
    let base_dir = opts.base_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    let loader = SandboxedAssetLoader { base_dir };
    let (mut graph, mut diags) = umbra_scene::build_from_document_with_loader(&doc, Some(&loader));
    apply_render_options(render_opts, &mut graph);
    diags.extend(validate(&graph));
    if !opts.force && diags.iter().any(|d| d.severity == Severity::Error) {
        return Err(UmbraError::Validation {
            diagnostics: diags,
            scene: None,
            render: None,
        });
    }

    let cam_name = active_camera_name(&graph);
    let reg = PluginRegistry::default();
    let total_t0 = Instant::now();
    let mut entries = Vec::new();
    let mut first_scene: Option<CheckReport> = None;
    let mut total_rays = 0u64;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut samples = 0u32;
    let mut seed = 0u64;
    let mut tonemap = Tonemap::Agx;
    let mut exposure = 0.0f32;
    let mut denoise = false;
    let mut backend_name = "cpu";

    for f in frames {
        evaluate_at_frame(&mut graph, f as f32);
        let compiled = compile(&graph).map_err(|errs| {
            diags.extend(errs);
            UmbraError::Validation {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
                render: None,
            }
        })?;
        let aspect = compiled.render.width as f32 / compiled.render.height.max(1) as f32;
        let audit = audit_scene(&compiled, aspect);
        if first_scene.is_none() {
            width = compiled.render.width;
            height = compiled.render.height;
            samples = compiled.render.samples;
            seed = compiled.render.seed;
            tonemap = compiled.render.tonemap;
            exposure = compiled.render.exposure;
            denoise = compiled.render.denoise;
            first_scene = Some(CheckReport {
                compiled: compiled.clone(),
                camera_name: cam_name.clone(),
                diagnostics: diags.clone(),
                audit: audit.clone(),
            });
        }
        let backend_choice = Backend::from_name(&compiled.render.backend).unwrap_or(Backend::Cpu);
        let backend_impl = resolve_backend(backend_choice).map_err(|msg| {
            diags.push(Diagnostic::error("RND003", msg, Span::default()));
            UmbraError::Render {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
            }
        })?;
        backend_name = backend_impl.name();
        let ft0 = Instant::now();
        let mut fb = backend_impl
            .render(&compiled, &compiled.render)
            .map_err(|e| {
                let code = if backend_name == "cpu" || backend_name == "raster" {
                    "RND002"
                } else {
                    "RND003"
                };
                diags.push(Diagnostic::error(code, e.to_string(), Span::default()));
                UmbraError::Render {
                    diagnostics: diags.clone(),
                    scene: first_scene.clone().map(Box::new),
                }
            })?;
        for pass in &render_opts.post_passes {
            if let Err(msg) = reg.apply_post_pass(pass, &mut fb.rgb, fb.width, fb.height) {
                diags.push(Diagnostic::error("RND004", msg, Span::default()));
                return Err(UmbraError::Usage {
                    diagnostics: diags,
                    scene: first_scene.map(Box::new),
                });
            }
        }
        let frame_ms = ft0.elapsed().as_millis() as u64;
        total_rays = total_rays.saturating_add(fb.rays);

        let out_path = frame_output_path(base_out, f);
        let sha = write_png_checked(
            &out_path, fb.width, fb.height, &fb.rgb, &compiled, &cam_name, &audit, &diags,
        )?;
        entries.push(FrameEntry {
            frame: f,
            output: out_path,
            sha256: sha,
            rays: fb.rays,
            duration_ms: frame_ms,
        });
    }

    Ok(FrameSequenceOutput {
        first_scene: first_scene.expect("non-empty frame range"),
        frames: entries,
        diagnostics: diags,
        total_rays,
        total_duration_ms: total_t0.elapsed().as_millis() as u64,
        width,
        height,
        samples,
        seed,
        tonemap,
        exposure,
        denoise,
        backend: backend_name,
    })
}

pub fn export(
    source: &str,
    opts: &SceneOptions,
    format: ExportFormat,
    out_path: &Path,
) -> Result<ExportResult, UmbraError> {
    let loaded = load_and_compile(source, opts, None)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                let mut d = loaded.diagnostics.clone();
                d.push(Diagnostic::error(
                    "IO002",
                    format!("cannot create output directory: {e}"),
                    Span::default(),
                ));
                return Err(UmbraError::Io {
                    diagnostics: d,
                    scene: Some(Box::new(loaded)),
                });
            }
        }
    }
    let out_str = out_path.to_string_lossy().to_string();
    let res = match format {
        ExportFormat::Glb => umbra_io::export_glb(&loaded.compiled, &out_str),
        ExportFormat::Obj => umbra_io::export_obj(&loaded.compiled, &out_str),
        ExportFormat::Stl => umbra_io::export_stl(&loaded.compiled, &out_str),
        ExportFormat::ThreeMf => umbra_io::export_3mf(&loaded.compiled, &out_str),
        ExportFormat::Usda => umbra_io::export_usda(&loaded.compiled, &out_str),
        ExportFormat::Usdc => umbra_io::export_usdc(&loaded.compiled, &out_str),
        ExportFormat::Ply => umbra_io::export_ply(&loaded.compiled, &out_str),
        ExportFormat::Fbx => umbra_io::export_fbx(&loaded.compiled, &out_str),
        ExportFormat::Abc => umbra_io::export_alembic_cache(&loaded.compiled, &out_str),
    };
    if let Err(e) = res {
        let mut d = loaded.diagnostics.clone();
        d.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
        return Err(UmbraError::Io {
            diagnostics: d,
            scene: Some(Box::new(loaded)),
        });
    }
    let bytes = std::fs::read(out_path).unwrap_or_default();
    let sha = sha256_hex(&bytes);
    Ok(ExportResult {
        format: format.as_str(),
        output: out_path.to_path_buf(),
        sha256: sha,
        bytes: bytes.len(),
        diagnostics: loaded.diagnostics,
        compiled: loaded.compiled,
        camera_name: loaded.camera_name,
        audit: loaded.audit,
    })
}

pub fn export_file(
    path: &Path,
    opts: &SceneOptions,
    format: ExportFormat,
    out_path: &Path,
) -> Result<ExportResult, UmbraError> {
    let source = read_script_file(path)?;
    let mut effective = opts.clone();
    if effective.base_dir.is_none() {
        effective.base_dir = Some(script_base_dir(path));
    }
    export(&source, &effective, format, out_path)
}

pub fn pack(script: &Path, out: &Path) -> Result<PackageReport, UmbraError> {
    umbra_io::pack_scene(&script.to_string_lossy(), &out.to_string_lossy()).map_err(|e| {
        UmbraError::Io {
            diagnostics: vec![Diagnostic::error("IO003", e.to_string(), Span::default())],
            scene: None,
        }
    })
}

pub fn load_and_compile(
    source: &str,
    opts: &SceneOptions,
    render_opts: Option<&RenderOptions>,
) -> Result<CheckReport, UmbraError> {
    if let Some(f) = opts.frame {
        if !f.is_finite() {
            return Err(UmbraError::Usage {
                diagnostics: vec![Diagnostic::error(
                    "SCN005",
                    "frame value must be finite",
                    Span::default(),
                )],
                scene: None,
            });
        }
    }
    if let Some(ev) = render_opts.and_then(|r| r.exposure) {
        if !ev.is_finite() {
            return Err(UmbraError::Usage {
                diagnostics: vec![Diagnostic::error(
                    "SCN005",
                    "exposure value must be finite",
                    Span::default(),
                )],
                scene: None,
            });
        }
    }
    let doc = parse_source(source)?;
    let base_dir = opts.base_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    let loader = SandboxedAssetLoader { base_dir };
    let (mut graph, mut diags) = umbra_scene::build_from_document_with_loader(&doc, Some(&loader));
    if let Some(ro) = render_opts {
        apply_render_options(ro, &mut graph);
    }
    diags.extend(validate(&graph));

    if !opts.force && diags.iter().any(|d| d.severity == Severity::Error) {
        return Err(UmbraError::Validation {
            diagnostics: diags,
            scene: None,
            render: None,
        });
    }

    if opts.frame.is_some() || !graph.animations.is_empty() {
        evaluate_at_frame(&mut graph, opts.frame.unwrap_or(0.0));
    }

    let cam_name = active_camera_name(&graph);
    let compiled = compile(&graph).map_err(|errs| {
        diags.extend(errs);
        UmbraError::Validation {
            diagnostics: diags.clone(),
            scene: None,
            render: None,
        }
    })?;
    let aspect = compiled.render.width as f32 / compiled.render.height.max(1) as f32;
    let audit = audit_scene(&compiled, aspect);
    Ok(CheckReport {
        compiled,
        camera_name: cam_name,
        diagnostics: diags,
        audit,
    })
}

pub fn resolve_backend(backend: Backend) -> Result<&'static dyn RenderBackend, String> {
    match backend {
        Backend::Cpu => Ok(&CpuPathTracer),
        Backend::Raster => Ok(&SoftRasterBackend),
        Backend::Gpu => {
            #[cfg(feature = "gpu")]
            {
                Ok(&GpuPathTracer)
            }
            #[cfg(not(feature = "gpu"))]
            {
                Err("GPU backend requested, but `umbra` was built without the `gpu` feature".into())
            }
        }
        Backend::GpuRaster => {
            #[cfg(feature = "gpu")]
            {
                Ok(&GpuRasterPreview)
            }
            #[cfg(not(feature = "gpu"))]
            {
                Err(
                    "gpu-raster backend requested, but `umbra` was built without the `gpu` feature"
                        .into(),
                )
            }
        }
    }
}

pub struct SandboxedAssetLoader {
    pub base_dir: PathBuf,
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
        let joined = canon_base.join(rel);
        let canon_target = std::fs::canonicalize(&joined).map_err(|e| {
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

impl umbra_scene::AssetLoader for SandboxedAssetLoader {
    fn load(&self, path: &str, span: Span) -> Result<Vec<umbra_scene::ImportedPart>, Diagnostic> {
        Ok(self.load_bundle(path, span)?.parts)
    }

    fn load_bundle(
        &self,
        path: &str,
        span: Span,
    ) -> Result<umbra_scene::ImportedBundle, Diagnostic> {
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
                vec![umbra_math::Vec2::new(0.0, 0.0); m.positions.len()]
            };
            parts.push(umbra_scene::ImportedPart {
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
        let lights = asset
            .lights
            .into_iter()
            .map(|il| {
                let (kind, radiance) = match il.kind {
                    umbra_io::ImportedLightKind::Directional { direction, angle } => (
                        LightKind::Directional {
                            direction: direction.normalize_or(-umbra_math::Vec3::Y),
                            angle,
                        },
                        il.color * il.power,
                    ),
                    umbra_io::ImportedLightKind::Point { radius } => {
                        let source_area = 4.0 * std::f32::consts::PI * radius * radius;
                        (
                            LightKind::Point { radius },
                            il.color * il.power / (source_area * std::f32::consts::PI).max(1e-5),
                        )
                    }
                    umbra_io::ImportedLightKind::Area {
                        width,
                        height,
                        direction,
                    } => {
                        let n = direction.normalize_or(-umbra_math::Vec3::Z);
                        let onb = umbra_math::Onb::from_normal(-n);
                        let u = onb.tangent * width;
                        let v = onb.bitangent * height;
                        let area = (width * height).max(1e-6);
                        (
                            LightKind::Area {
                                shape: umbra_scene::AreaShape::Rect { u, v, area },
                                normal: n,
                            },
                            il.color * il.power / (area * std::f32::consts::PI),
                        )
                    }
                };
                Light {
                    name: il.name,
                    position: il.position,
                    kind,
                    color: il.color,
                    power: il.power,
                    radiance,
                }
            })
            .collect();
        Ok(umbra_scene::ImportedBundle { parts, lights })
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

pub fn script_base_dir(path: &Path) -> PathBuf {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

pub fn read_script_file(path: &Path) -> Result<String, UmbraError> {
    std::fs::read_to_string(path).map_err(|e| UmbraError::Io {
        diagnostics: vec![Diagnostic::error(
            "IO001",
            format!("cannot read '{}': {e}", path.display()),
            Span::default(),
        )],
        scene: None,
    })
}

fn parse_source(source: &str) -> Result<umbra_dsl::Document, UmbraError> {
    umbra_dsl::parse(source).map_err(|diagnostics| UmbraError::Parse { diagnostics })
}

fn apply_render_options(opts: &RenderOptions, graph: &mut SceneGraph) {
    if opts.preview {
        graph.render.width = 480;
        graph.render.height = 270;
        graph.render.samples = 16;
    }
    if let Some(v) = opts.width {
        graph.render.width = v;
    }
    if let Some(v) = opts.height {
        graph.render.height = v;
    }
    if let Some(v) = opts.samples {
        graph.render.samples = v;
    }
    if let Some(v) = opts.seed {
        graph.render.seed = v;
    }
    if let Some(b) = opts.backend {
        graph.render.backend = b.as_str().to_string();
    }
    if let Some(t) = opts.tonemap {
        graph.render.tonemap = t;
    }
    if opts.denoise {
        graph.render.denoise = true;
    }
    if opts.restir {
        graph.render.restir = true;
    }
    if let Some(ev) = opts.exposure {
        graph.render.exposure = ev.clamp(-20.0, 20.0);
    }
}

fn active_camera_name(graph: &SceneGraph) -> String {
    graph
        .active_camera
        .and_then(|i| graph.nodes.get(i))
        .map(|n| n.name.clone())
        .unwrap_or_else(|| "default".into())
}

fn strict_spatial_diagnostics(audit: &SpatialAudit) -> Vec<Diagnostic> {
    let mut errs = Vec::new();
    if audit.camera_inside_solid {
        errs.push(Diagnostic::error(
            "SCN007",
            "strict check failed: camera sits inside solid geometry",
            Span::default(),
        ));
    }
    let has_hero = audit.parts.iter().any(|p| !p.is_ground && !p.is_emissive);
    if has_hero && audit.visible_hero_parts == 0 {
        errs.push(Diagnostic::error(
            "SCN007",
            "strict check failed: no non-ground geometry visible from active camera",
            Span::default(),
        ));
    }
    for iss in &audit.issues {
        if iss.kind == "penetration" {
            errs.push(
                Diagnostic::error("SCN007", iss.message.clone(), Span::default())
                    .with_hint(iss.hint.clone()),
            );
        }
    }
    errs
}

fn frame_output_path(base: &Path, frame: u32) -> PathBuf {
    let s = base.to_string_lossy();
    if s.contains("{frame}") {
        PathBuf::from(s.replace("{frame}", &format!("{frame:04}")))
    } else {
        let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
        let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("png");
        let mut p = base.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
        p.push(format!("{stem}_{frame:04}.{ext}"));
        p
    }
}

#[allow(clippy::too_many_arguments)]
fn write_png_checked(
    output: &Path,
    width: u32,
    height: u32,
    rgb: &[u8],
    compiled: &CompiledScene,
    cam_name: &str,
    audit: &SpatialAudit,
    diags: &[Diagnostic],
) -> Result<String, UmbraError> {
    let make_report = || {
        Some(Box::new(CheckReport {
            compiled: compiled.clone(),
            camera_name: cam_name.to_string(),
            diagnostics: diags.to_vec(),
            audit: audit.clone(),
        }))
    };
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                let mut d = diags.to_vec();
                d.push(Diagnostic::error(
                    "IO002",
                    format!("cannot create output directory: {e}"),
                    Span::default(),
                ));
                return Err(UmbraError::Io {
                    diagnostics: d,
                    scene: make_report(),
                });
            }
        }
    }
    write_png_rgb(&output.to_string_lossy(), width, height, rgb).map_err(|e| {
        let mut d = diags.to_vec();
        d.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
        UmbraError::Io {
            diagnostics: d,
            scene: make_report(),
        }
    })?;
    let sha = std::fs::read(output)
        .map(|b| sha256_hex(&b))
        .unwrap_or_default();
    Ok(sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SCENE: &str = r#"
        scene "facade_test" {
            render { width 64; height 48; samples 4; }
            camera main { pos [0, 1.5, 4.0]; target [0, 0.5, 0]; fov 45; }
            material floor_mat { base [0.6, 0.6, 0.6]; roughness 0.8; }
            material cube_mat { base [0.2, 0.6, 0.85]; roughness 0.3; }
            part floor {
                mesh plane 8 8;
                material floor_mat;
            }
            part hero {
                mesh box 1 1 1;
                material cube_mat;
                ground true;
            }
            light sun { type directional; direction [-0.4, -1.0, -0.5]; power 3.0; }
            animate hero { pos 0 [0, 0.5, 0]; pos 2 [0.5, 0.5, 0]; }
        }
    "#;

    #[test]
    fn facade_spec_check_render_export_and_frames_work() {
        assert!(spec().contains("Umbra DSL Spec"));

        let dir = std::env::temp_dir().join(format!(
            "umbra_facade_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let chk = check(TEST_SCENE, &SceneOptions::default()).unwrap();
        assert_eq!(chk.audit.visible_hero_parts, 1);

        let ropts = RenderOptions {
            width: Some(64),
            height: Some(48),
            samples: Some(4),
            ..Default::default()
        };
        let out = render(TEST_SCENE, &SceneOptions::default(), &ropts).unwrap();
        assert_eq!(out.framebuffer.width, 64);
        assert_eq!(out.framebuffer.height, 48);
        assert_eq!(out.quality.non_finite_pixels, 0);

        let glb = dir.join("out.glb");
        let ex = export(
            TEST_SCENE,
            &SceneOptions::default(),
            ExportFormat::Glb,
            &glb,
        )
        .unwrap();
        assert!(ex.bytes > 100);
        assert!(glb.exists());

        let seq_base = dir.join("seq.png");
        let fopts = RenderOptions {
            width: Some(48),
            height: Some(36),
            samples: Some(2),
            post_passes: vec!["vignette".to_string()],
            ..Default::default()
        };
        let seq = render_frames(
            TEST_SCENE,
            &SceneOptions::default(),
            &fopts,
            0..=1,
            &seq_base,
        )
        .unwrap();
        assert_eq!(seq.frames.len(), 2);
        assert!(seq.frames[0].output.exists());
        assert!(seq.frames[1].output.exists());

        let broken = r#"
            camera main { pos [0, 1.5, 4.0]; target [0, 0.5, 0]; }
            material m { base [0.8, 0.2, 0.2]; }
            part offscreen { mesh box 1 1 1; material m; pos [50, 0, 0]; }
            light sun { type directional; direction [0, -1, 0]; power 2.0; }
        "#;
        let strict_opts = SceneOptions {
            strict: true,
            ..Default::default()
        };
        let err = check(broken, &strict_opts).unwrap_err();
        assert_eq!(err.exit_code(), 1);
        assert!(err.message().contains("SCN007"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
