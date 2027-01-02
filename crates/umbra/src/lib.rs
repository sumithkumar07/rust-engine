#![forbid(unsafe_code)]

//! Composition root and public Rust facade for the headless **Umbra** engine.

pub mod assets;
pub use assets::{asset_dsl, expand_scene_assets, AssetParams, ASSET_PRESETS};
pub mod movie;
pub use movie::{
    parse_movie, render_movie, render_movie_dsl, render_movie_dsl_with_options,
    render_movie_with_options, DialogueLine, Movie, MovieCancelCheck, MovieDsl, MovieOutput,
    MovieProgress, MovieProgressCallback, MovieRenderOptions, Shot, ShotOutput,
    MOVIE_MANIFEST_SCHEMA,
};
pub mod overlay;

use std::ops::RangeInclusive;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

pub use umbra_dsl::{dsl_spec_text, Diagnostic, Severity, Span};
pub use umbra_geom::Mesh;
pub use umbra_io::{
    sha256_hex, verify_and_unpack, write_png_rgb, write_wav_pcm16, IoError, PackageReport,
};
pub use umbra_plugin::PluginRegistry;
pub use umbra_render::{
    finalize_framebuffer, run_neural_cpu, CpuPathTracer, Framebuffer, PixelAccum, RenderBackend,
    RenderError, SoftRasterBackend,
};
pub use umbra_scene::{
    audit::{
        analyze_framebuffer_quality, audit_scene, describe_frame, ImageDescription,
        RenderQualityAudit, SpatialAudit, SpatialIssue,
    },
    compile, evaluate_at_frame, validate, CompiledScene, Light, LightKind, Material,
    RenderSettings, SceneGraph, SceneStats, Texture, Tonemap,
};

#[cfg(feature = "gpu")]
pub use umbra_gpu::{GpuPathTracer, GpuRasterPreview, GpuTemporalSession, NeuralCaptureFrame};

#[cfg(feature = "gpu")]
type GpuSessionArg<'a> = Option<&'a mut GpuTemporalSession>;
#[cfg(not(feature = "gpu"))]
type GpuSessionArg<'a> = Option<&'a mut ()>;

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

/// Named render-quality preset (hardening step 1). A preset sets
/// resolution, samples, and denoising as one documented bundle so an
/// agent does not have to guess numbers; any explicit width/height/
/// samples/`preview` override still wins over the preset.
///
/// - `Preview`: 480x270, 16 spp, denoise — fast iteration. Pair with
///   `--backend raster` for ~20-60x faster look-dev on CPU machines.
/// - `Draft` (alias `review`): 960x540, 32 spp, denoise — review cuts.
/// - `Final`: 1280x720, 128 spp, denoise — delivery quality. Slow on
///   CPU; prefer GPU backend where available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityPreset {
    Preview,
    Draft,
    Final,
}

impl QualityPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "preview" => Some(Self::Preview),
            "draft" | "review" => Some(Self::Draft),
            "final" => Some(Self::Final),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Preview => "preview",
            Self::Draft => "draft",
            Self::Final => "final",
        }
    }

    /// (width, height, samples, denoise) for this preset.
    pub fn settings(self) -> (u32, u32, u32, bool) {
        match self {
            Self::Preview => (480, 270, 16, true),
            Self::Draft => (960, 540, 32, true),
            Self::Final => (1280, 720, 128, true),
        }
    }
}

/// Per-frame RNG seed strategy for sequences.
///
/// - `Temporal` (default, historical): seed is hashed with the frame
///   number, so noise is uncorrelated between frames. Correct for
///   convergence, but at low spp the spatial denoiser output can
///   visibly boil in animation.
/// - `Stable`: the same base seed every frame. Noise pattern stays
///   fixed in screen space, which reads as film grain instead of
///   boiling and is far less distracting at preview/draft spp.
///   Both modes are fully deterministic for a given scene+options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeedMode {
    #[default]
    Temporal,
    Stable,
}

impl SeedMode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "temporal" => Some(Self::Temporal),
            "stable" => Some(Self::Stable),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Temporal => "temporal",
            Self::Stable => "stable",
        }
    }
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
    pub shutter: Option<f32>,
    pub fps: Option<u32>,
    pub preview: bool,
    pub denoise: bool,
    /// Embedded neural denoiser (GPU when available, else CPU inference).
    pub neural: bool,
    /// Neural upscale factor 1 or 2 (2 implies neural); other values are a usage error.
    pub upscale: Option<u32>,
    pub restir: bool,
    pub post_passes: Vec<String>,
    /// Quality preset bundle; explicit fields above override it.
    pub quality: Option<QualityPreset>,
    /// Sequence seed strategy (see [`SeedMode`]).
    pub seed_mode: SeedMode,
}

impl RenderOptions {
    pub fn preview() -> Self {
        Self {
            preview: true,
            ..Default::default()
        }
    }

    pub fn quality(preset: QualityPreset) -> Self {
        Self {
            quality: Some(preset),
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
    /// Structured image description for text-only agents.
    pub description: ImageDescription,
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
    pub shutter: f32,
    pub fps: u32,
    pub denoise: bool,
    pub neural: bool,
    pub upscale: u32,
    pub backend: &'static str,
    pub video_output: Option<PathBuf>,
    pub video_sha256: Option<String>,
    pub audio_output: Option<PathBuf>,
    pub audio_sha256: Option<String>,
    pub audio_lufs: Option<f32>,
    pub audio_peak_db: Option<f32>,
    /// True when cooperative cancellation stopped the sequence between frames.
    pub cancelled: bool,
    /// Temporary PNG directory retained when an MP4 sequence was cancelled.
    pub partial_frames_dir: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct StoryboardTile {
    pub frame: u32,
    pub rays: u64,
    pub duration_ms: u64,
}

#[derive(Clone, Debug)]
pub struct StoryboardOutput {
    pub first_scene: CheckReport,
    pub tiles: Vec<StoryboardTile>,
    pub columns: u32,
    pub rows: u32,
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub samples: u32,
    pub seed: u64,
    pub tonemap: Tonemap,
    pub exposure: f32,
    pub denoise: bool,
    pub neural: bool,
    pub upscale: u32,
    pub backend: &'static str,
    pub total_rays: u64,
    pub total_duration_ms: u64,
    pub diagnostics: Vec<Diagnostic>,
    pub output: PathBuf,
    pub sha256: String,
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
        let strict_errs = strict_spatial_diagnostics(&loaded.audit);
        if !strict_errs.is_empty() {
            // One strict contract: the same spatial findings that are
            // SCN008 warnings non-strict become SCN007 errors here, in
            // render, render_frames, storyboard, and movie alike.
            loaded.diagnostics.retain(|d| d.code != "SCN008");
            loaded.diagnostics.extend(strict_errs);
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
    let (mut graph, mut diags) = build_sequence_graph(source, opts, render_opts)?;
    let frame = opts.frame.unwrap_or(0.0);
    let cam_name = active_camera_name(&graph);
    let reg = PluginRegistry::default();
    let mut first_scene: Option<CheckReport> = None;
    let mut cache = SequenceCache::default();
    let (compiled, audit, fb, backend_name, duration_ms) = compile_and_render_step(
        &mut graph,
        frame,
        &mut diags,
        &mut first_scene,
        &cam_name,
        render_opts,
        &reg,
        None,
        &mut cache,
        opts.strict,
    )?;

    let quality =
        analyze_framebuffer_quality(&fb.rgb, fb.width, fb.height, fb.non_finite_pixels, &audit);
    let description = describe_frame(&compiled, &fb.rgb, fb.width, fb.height, &audit);

    let strict_errs = if opts.strict {
        let mut errs = strict_spatial_diagnostics(&audit);
        for msg in &quality.strict_failures {
            // Camera/visibility failures are already covered spatially.
            if msg.contains("camera lies inside") || msg.contains("no non-ground") {
                continue;
            }
            errs.push(
                Diagnostic::error("RND005", msg.clone(), Span::default())
                    .with_hint("inspect render.quality and scene.audit fields in JSON report"),
            );
        }
        errs
    } else {
        Vec::new()
    };
    if !strict_errs.is_empty() {
        diags.retain(|d| d.code != "SCN008");
        diags.extend(strict_errs);
        let scene_box = CheckReport {
            compiled: compiled.clone(),
            camera_name: cam_name.clone(),
            diagnostics: diags.clone(),
            audit: audit.clone(),
        };
        let out = RenderOutput {
            framebuffer: fb,
            diagnostics: diags.clone(),
            compiled,
            camera_name: cam_name,
            audit,
            quality,
            description: description.clone(),
            duration_ms,
            backend: backend_name,
        };
        return Err(UmbraError::Validation {
            diagnostics: diags,
            scene: Some(Box::new(scene_box)),
            render: Some(Box::new(out)),
        });
    }

    Ok(RenderOutput {
        framebuffer: fb,
        diagnostics: diags,
        compiled,
        camera_name: cam_name,
        audit,
        quality,
        description,
        duration_ms,
        backend: backend_name,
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

/// Render only a scene's audio timeline to a WAV file (single-render
/// `-o mix.wav`): mixes the full scene duration — from `opts.frame`
/// (default 0) through the last audio track / animation keyframe /
/// overlay — loudness-normalized like sequence audio. No image is
/// rendered. A scene with no audio tracks still writes a valid
/// (silent) WAV of the scene duration.
pub fn render_audio(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    out_path: &Path,
) -> Result<FrameSequenceOutput, UmbraError> {
    let (mut graph, mut diags) = build_sequence_graph(source, opts, render_opts)?;
    let start_frame = opts.frame.unwrap_or(0.0).max(0.0);
    evaluate_at_frame(&mut graph, start_frame);
    let compiled = compile(&graph).map_err(|errs| {
        diags.extend(errs);
        UmbraError::Validation {
            diagnostics: diags.clone(),
            scene: None,
            render: None,
        }
    })?;
    let fps = compiled.render.fps.clamp(1, 120);
    // Full scene duration: last audio end, animation keyframe, or
    // overlay end, whichever is latest (at least one second).
    let mut end_frame = start_frame + fps as f32;
    for tr in &compiled.audio_tracks {
        let dur = if tr.duration_sec > 0.0 {
            tr.duration_sec
        } else {
            1.0
        };
        end_frame = end_frame.max(tr.start_frame + dur * fps as f32);
    }
    for anim in &graph.animations {
        let mut last = |frames: &[(f32, umbra_math::Vec3)]| {
            for (f, _) in frames {
                end_frame = end_frame.max(*f);
            }
        };
        last(&anim.pos);
        last(&anim.rot);
        last(&anim.scale);
        last(&anim.cam_target);
        last(&anim.color);
        last(&anim.base);
        last(&anim.emission);
        for frames in [
            &anim.fov,
            &anim.power,
            &anim.emission_strength,
            &anim.roughness,
            &anim.metallic,
            &anim.opacity,
        ] {
            for (f, _) in frames {
                end_frame = end_frame.max(*f);
            }
        }
        for frames in anim.morphs.values() {
            for (f, _) in frames {
                end_frame = end_frame.max(*f);
            }
        }
    }
    for ov in &compiled.overlays {
        if ov.end_frame < 500_000.0 {
            end_frame = end_frame.max(ov.end_frame);
        }
    }
    let start_u = start_frame.floor().max(0.0) as u32;
    let end_u = (end_frame.ceil() as u32).max(start_u);
    let aspect = compiled.render.width as f32 / compiled.render.height.max(1) as f32;
    let audit = audit_scene(&compiled, aspect);
    diags.extend(audit_warning_diagnostics(&audit));
    let cam_name = active_camera_name(&graph);
    let first = CheckReport {
        compiled: compiled.clone(),
        camera_name: cam_name,
        diagnostics: diags.clone(),
        audit,
    };
    let total_t0 = Instant::now();
    let mixed = mix_scene_audio(
        &compiled.audio_tracks,
        start_u,
        end_u,
        fps,
        compiled.render.bpm,
        compiled.render.seed,
        &mut diags,
        Some(&first),
    )?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                diags.push(Diagnostic::error(
                    "IO002",
                    format!("cannot create output directory: {e}"),
                    Span::default(),
                ));
                UmbraError::Io {
                    diagnostics: diags.clone(),
                    scene: Some(Box::new(first.clone())),
                }
            })?;
        }
    }
    umbra_io::write_wav_pcm16(
        &out_path.to_string_lossy(),
        mixed.sample_rate,
        &mixed.samples,
    )
    .map_err(|e| {
        diags.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
        UmbraError::Io {
            diagnostics: diags.clone(),
            scene: Some(Box::new(first.clone())),
        }
    })?;
    let sha = std::fs::read(out_path)
        .map(|b| sha256_hex(&b))
        .unwrap_or_default();
    Ok(FrameSequenceOutput {
        first_scene: first,
        frames: Vec::new(),
        diagnostics: diags,
        total_rays: 0,
        total_duration_ms: total_t0.elapsed().as_millis() as u64,
        width: compiled.render.width,
        height: compiled.render.height,
        samples: compiled.render.samples,
        seed: compiled.render.seed,
        tonemap: compiled.render.tonemap,
        exposure: compiled.render.exposure,
        shutter: compiled.render.shutter,
        fps,
        denoise: compiled.render.denoise,
        neural: compiled.render.neural,
        upscale: compiled.render.upscale,
        backend: "cpu",
        video_output: None,
        video_sha256: None,
        audio_output: Some(out_path.to_path_buf()),
        audio_sha256: Some(sha),
        audio_lufs: Some(mixed.integrated_lufs),
        audio_peak_db: Some(mixed.peak_dbfs),
        cancelled: false,
        partial_frames_dir: None,
    })
}

pub fn sample_storyboard_frames(start: u32, end: u32, count: u32) -> Vec<u32> {
    if start > end || count == 0 {
        return Vec::new();
    }
    let span = end.saturating_sub(start).saturating_add(1);
    let target = count.max(1).min(span);
    if target == 1 {
        return vec![start];
    }
    (0..target)
        .map(|i| {
            let num = (i as u64) * ((end - start) as u64) + ((target - 1) as u64 / 2);
            start + (num / (target - 1) as u64) as u32
        })
        .collect()
}

pub fn find_ffmpeg() -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let side = dir.join(bin_name);
            if side.is_file() && check_ffmpeg_bin(&side) {
                return Some(side);
            }
            if dir.file_name().is_some_and(|n| n == "deps") {
                if let Some(parent) = dir.parent() {
                    let parent_side = parent.join(bin_name);
                    if parent_side.is_file() && check_ffmpeg_bin(&parent_side) {
                        return Some(parent_side);
                    }
                }
            }
        }
    }
    let path_bin = Path::new(bin_name);
    if check_ffmpeg_bin(path_bin) {
        return Some(path_bin.to_path_buf());
    }
    None
}

fn check_ffmpeg_bin(bin: &Path) -> bool {
    std::process::Command::new(bin)
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub fn ffmpeg_available() -> bool {
    find_ffmpeg().is_some()
}

pub fn render_frames(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    frames: RangeInclusive<u32>,
    base_out: &Path,
) -> Result<FrameSequenceOutput, UmbraError> {
    render_frames_with_progress_and_cancel(source, opts, render_opts, frames, base_out, None, None)
}

/// `render_frames` with optional per-frame progress and cancellation.
/// Cancellation is checked between frames; completed PNGs are kept.
pub fn render_frames_with_progress_and_cancel(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    frames: RangeInclusive<u32>,
    base_out: &Path,
    mut progress: Option<&mut dyn FnMut(u32, usize, usize)>,
    cancelled: Option<&(dyn Fn() -> bool + Send + Sync)>,
) -> Result<FrameSequenceOutput, UmbraError> {
    if frames.is_empty() {
        return Err(UmbraError::Usage {
            diagnostics: vec![Diagnostic::error(
                "SCN005",
                format!("frame range {}..={} is empty", frames.start(), frames.end()),
                Span::default(),
            )
            .with_hint("frame ranges are inclusive, e.g. 0..=59")],
            scene: None,
        });
    }
    let ext = base_out
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_mp4 = ext == "mp4";
    let is_wav = ext == "wav";
    let ffmpeg_bin = if is_mp4 {
        match find_ffmpeg() {
            Some(p) => Some(p),
            None => {
                return Err(UmbraError::Io {
                    diagnostics: vec![Diagnostic::error(
                        "IO003",
                        "ffmpeg not found on PATH or side-by-side next to umbra executable for .mp4 video encoding",
                        Span::default(),
                    )
                    .with_hint(
                        "place ffmpeg.exe next to umbra.exe or on PATH to export .mp4, or use .png / .wav output",
                    )],
                    scene: None,
                });
            }
        }
    } else {
        None
    };

    let (mut graph, mut diags) = build_sequence_graph(source, opts, render_opts)?;
    let fps = graph.render.fps.clamp(1, 120);
    let bpm = graph.render.bpm.clamp(1.0, 300.0);
    let shutter = graph.render.shutter;
    let cam_name = active_camera_name(&graph);
    let reg = PluginRegistry::default();
    let total_t0 = Instant::now();
    let mut entries = Vec::new();
    let mut first_scene: Option<CheckReport> = None;
    let mut cache = SequenceCache::default();
    let mut total_rays = 0u64;
    let mut width = graph.render.width;
    let mut height = graph.render.height;
    let mut samples = graph.render.samples;
    let mut seed = graph.render.seed;
    let mut tonemap = graph.render.tonemap;
    let mut exposure = graph.render.exposure;
    let mut denoise = graph.render.denoise;
    let mut neural = graph.render.neural;
    let mut upscale = graph.render.upscale;
    let mut backend_name = "cpu";

    let start_frame = *frames.start();
    let end_frame = *frames.end();

    if is_wav {
        evaluate_at_frame(&mut graph, start_frame as f32);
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
        let first = CheckReport {
            compiled: compiled.clone(),
            camera_name: cam_name,
            diagnostics: diags.clone(),
            audit,
        };
        let mixed = mix_scene_audio(
            &compiled.audio_tracks,
            start_frame,
            end_frame,
            fps,
            bpm,
            compiled.render.seed,
            &mut diags,
            Some(&first),
        )?;
        let out_str = base_out.to_string_lossy().to_string();
        if let Err(e) = umbra_io::write_wav_pcm16(&out_str, mixed.sample_rate, &mixed.samples) {
            diags.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
            return Err(UmbraError::Io {
                diagnostics: diags,
                scene: Some(Box::new(first)),
            });
        }
        let sha = std::fs::read(base_out)
            .map(|b| sha256_hex(&b))
            .unwrap_or_default();
        return Ok(FrameSequenceOutput {
            first_scene: first,
            frames: entries,
            diagnostics: diags,
            total_rays: 0,
            total_duration_ms: total_t0.elapsed().as_millis() as u64,
            width,
            height,
            samples,
            seed,
            tonemap,
            exposure,
            shutter,
            fps,
            denoise,
            neural,
            upscale,
            backend: backend_name,
            video_output: None,
            video_sha256: None,
            audio_output: Some(base_out.to_path_buf()),
            audio_sha256: Some(sha),
            audio_lufs: Some(mixed.integrated_lufs),
            audio_peak_db: Some(mixed.peak_dbfs),
            cancelled: false,
            partial_frames_dir: None,
        });
    }

    let mp4_tmp_dir = if is_mp4 {
        let d = std::env::temp_dir().join(format!(
            "umbra_mp4_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|x| x.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&d).map_err(|e| {
            let mut errs = diags.clone();
            errs.push(Diagnostic::error(
                "IO002",
                format!("cannot create temporary frame directory: {e}"),
                Span::default(),
            ));
            UmbraError::Io {
                diagnostics: errs,
                scene: None,
            }
        })?;
        Some(d)
    } else {
        None
    };

    #[cfg(feature = "gpu")]
    let mut gpu_session = GpuTemporalSession::new();
    #[cfg(not(feature = "gpu"))]
    let mut gpu_session = ();

    let range_total = (end_frame.saturating_sub(start_frame) + 1) as usize;
    let mut was_cancelled = false;
    for (range_idx, f) in frames.enumerate() {
        if cancelled.is_some_and(|check| check()) {
            was_cancelled = true;
            break;
        }
        let (compiled, audit, fb, bname, frame_ms) = compile_and_render_step(
            &mut graph,
            f as f32,
            &mut diags,
            &mut first_scene,
            &cam_name,
            render_opts,
            &reg,
            Some(&mut gpu_session),
            &mut cache,
            opts.strict,
        )?;
        if entries.is_empty() {
            width = compiled.render.width;
            height = compiled.render.height;
            samples = compiled.render.samples;
            seed = compiled.render.seed;
            tonemap = compiled.render.tonemap;
            exposure = compiled.render.exposure;
            denoise = compiled.render.denoise;
            neural = compiled.render.neural;
            upscale = compiled.render.upscale;
        }
        backend_name = bname;
        total_rays = total_rays.saturating_add(fb.rays);
        if opts.strict {
            let quality = analyze_framebuffer_quality(
                &fb.rgb,
                fb.width,
                fb.height,
                fb.non_finite_pixels,
                &audit,
            );
            let mut errs = strict_spatial_diagnostics(&audit);
            for msg in &quality.strict_failures {
                if msg.contains("camera lies inside") || msg.contains("no non-ground") {
                    continue;
                }
                errs.push(Diagnostic::error("RND005", msg.clone(), Span::default()));
            }
            if !errs.is_empty() {
                if let Some(tmp_dir) = &mp4_tmp_dir {
                    let _ = std::fs::remove_dir_all(tmp_dir);
                }
                diags.retain(|d| d.code != "SCN008");
                for mut e in errs {
                    e.message = format!("frame {f}: {}", e.message);
                    diags.push(e);
                }
                return Err(UmbraError::Validation {
                    diagnostics: diags,
                    scene: first_scene.map(Box::new),
                    render: None,
                });
            }
        }

        let out_path = if let Some(tmp_dir) = &mp4_tmp_dir {
            tmp_dir.join(format!("frame_{f:04}.png"))
        } else {
            frame_output_path(base_out, f)
        };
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
        if let Some(cb) = progress.as_deref_mut() {
            cb(f, range_idx + 1, range_total);
        }
        if range_idx + 1 < range_total && cancelled.is_some_and(|check| check()) {
            was_cancelled = true;
            break;
        }
    }

    if was_cancelled {
        let Some(first_scene) = first_scene else {
            if let Some(tmp_dir) = &mp4_tmp_dir {
                if let Err(error) = std::fs::remove_dir_all(tmp_dir) {
                    return Err(UmbraError::Io {
                        diagnostics: vec![Diagnostic::error(
                            "IO002",
                            format!(
                                "render was cancelled before the first frame and temporary output {} could not be removed: {error}",
                                tmp_dir.display()
                            ),
                            Span::default(),
                        )],
                        scene: None,
                    });
                }
            }
            return Err(UmbraError::Usage {
                diagnostics: vec![Diagnostic::error(
                    "RND007",
                    "render cancelled before the first frame",
                    Span::default(),
                )],
                scene: None,
            });
        };
        let partial_frames_dir = mp4_tmp_dir;
        return Ok(FrameSequenceOutput {
            first_scene,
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
            shutter,
            fps,
            denoise,
            neural,
            upscale,
            backend: backend_name,
            video_output: None,
            video_sha256: None,
            audio_output: None,
            audio_sha256: None,
            audio_lufs: None,
            audio_peak_db: None,
            cancelled: true,
            partial_frames_dir,
        });
    }

    let (video_output, video_sha256, audio_lufs, audio_peak_db) = if let Some(tmp_dir) = mp4_tmp_dir
    {
        if let Some(parent) = base_out.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    let _ = std::fs::remove_dir_all(&tmp_dir);
                    diags.push(Diagnostic::error(
                        "IO002",
                        format!("cannot create video output directory: {e}"),
                        Span::default(),
                    ));
                    return Err(UmbraError::Io {
                        diagnostics: diags,
                        scene: first_scene.map(Box::new),
                    });
                }
            }
        }

        let audio_info = if let Some(first) = first_scene.as_ref() {
            if !first.compiled.audio_tracks.is_empty() {
                let mixed = mix_scene_audio(
                    &first.compiled.audio_tracks,
                    start_frame,
                    end_frame,
                    fps,
                    bpm,
                    first.compiled.render.seed,
                    &mut diags,
                    Some(first),
                )?;
                let wav_path = tmp_dir.join("audio.wav");
                if let Err(e) = umbra_io::write_wav_pcm16(
                    &wav_path.to_string_lossy(),
                    mixed.sample_rate,
                    &mixed.samples,
                ) {
                    let _ = std::fs::remove_dir_all(&tmp_dir);
                    diags.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
                    return Err(UmbraError::Io {
                        diagnostics: diags,
                        scene: first_scene.map(Box::new),
                    });
                }
                Some((wav_path, mixed.integrated_lufs, mixed.peak_dbfs))
            } else {
                None
            }
        } else {
            None
        };

        let pattern = tmp_dir.join("frame_%04d.png");
        let Some(ffmpeg_exe) = ffmpeg_bin.as_ref() else {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            diags.push(Diagnostic::error(
                "IO003",
                "ffmpeg not found for .mp4 video encoding",
                Span::default(),
            ));
            return Err(UmbraError::Io {
                diagnostics: diags,
                scene: first_scene.map(Box::new),
            });
        };
        let mut cmd = std::process::Command::new(ffmpeg_exe);
        cmd.args([
            "-y",
            "-framerate",
            &fps.to_string(),
            "-start_number",
            &start_frame.to_string(),
            "-i",
            &pattern.to_string_lossy(),
        ]);
        if let Some((wav_path, _, _)) = &audio_info {
            cmd.args(["-i", &wav_path.to_string_lossy()]);
        }
        cmd.args([
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ]);
        if audio_info.is_some() {
            cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
        }
        cmd.args(["-movflags", "+faststart", &base_out.to_string_lossy()]);

        let ffmpeg_res = cmd.output();
        let _ = std::fs::remove_dir_all(&tmp_dir);
        match ffmpeg_res {
            Ok(out) if out.status.success() => {
                let vsha = std::fs::read(base_out)
                    .map(|b| sha256_hex(&b))
                    .unwrap_or_default();
                let (lufs, peak) = audio_info
                    .map(|(_, l, p)| (Some(l), Some(p)))
                    .unwrap_or((None, None));
                (Some(base_out.to_path_buf()), Some(vsha), lufs, peak)
            }
            Ok(out) => {
                let err_txt = String::from_utf8_lossy(&out.stderr);
                diags.push(Diagnostic::error(
                    "IO003",
                    format!(
                        "ffmpeg failed encoding {}: {}",
                        base_out.display(),
                        err_txt.trim()
                    ),
                    Span::default(),
                ));
                return Err(UmbraError::Io {
                    diagnostics: diags,
                    scene: first_scene.map(Box::new),
                });
            }
            Err(e) => {
                diags.push(Diagnostic::error(
                    "IO003",
                    format!("failed to invoke ffmpeg: {e}"),
                    Span::default(),
                ));
                return Err(UmbraError::Io {
                    diagnostics: diags,
                    scene: first_scene.map(Box::new),
                });
            }
        }
    } else {
        (None, None, None, None)
    };

    let Some(first_scene) = first_scene else {
        return Err(UmbraError::Usage {
            diagnostics: vec![Diagnostic::error(
                "SCN005",
                "frame range produced no frames",
                Span::default(),
            )],
            scene: None,
        });
    };

    Ok(FrameSequenceOutput {
        first_scene,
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
        shutter,
        fps,
        denoise,
        neural,
        upscale,
        backend: backend_name,
        video_output,
        video_sha256,
        audio_output: None,
        audio_sha256: None,
        audio_lufs,
        audio_peak_db,
        cancelled: false,
        partial_frames_dir: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn mix_scene_audio(
    tracks: &[umbra_scene::AudioTrack],
    start_frame: u32,
    end_frame: u32,
    fps: u32,
    bpm: f32,
    seed: u64,
    diags: &mut Vec<Diagnostic>,
    first: Option<&CheckReport>,
) -> Result<umbra_io::MixedAudio, UmbraError> {
    let frame_count = end_frame
        .saturating_sub(start_frame)
        .saturating_add(1)
        .max(1);
    let duration_sec = (frame_count as f32) / (fps.max(1) as f32);
    let clips = scene_audio_clips(tracks, start_frame, fps, bpm, seed, 0.0, None, diags, first)?;
    umbra_io::mix_audio_timeline(duration_sec, -16.0, &clips).map_err(|e| {
        diags.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
        UmbraError::Io {
            diagnostics: diags.clone(),
            scene: first.cloned().map(Box::new),
        }
    })
}

/// Build mixer clips for a scene's `audio` tracks, offset by
/// `offset_sec` on the destination timeline (movie shot placement).
/// `max_end_sec` caps clip ends (a shot's audio must not bleed into
/// the next shot). Shared by sequence WAV/MP4 audio and the movie
/// pipeline so scene audio is never silently dropped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scene_audio_clips(
    tracks: &[umbra_scene::AudioTrack],
    start_frame: u32,
    fps: u32,
    bpm: f32,
    seed: u64,
    offset_sec: f32,
    max_end_sec: Option<f32>,
    diags: &mut Vec<Diagnostic>,
    first: Option<&CheckReport>,
) -> Result<Vec<umbra_io::AudioClipSpec>, UmbraError> {
    let mut clips = Vec::with_capacity(tracks.len());
    let _ = bpm;

    for (idx, tr) in tracks.iter().enumerate() {
        let rel_sec = (tr.start_frame - start_frame as f32) / (fps.max(1) as f32);
        let clip_start_sec = rel_sec.max(0.0);
        let trim_front_sec = (-rel_sec).max(0.0);

        let (source, eff_duration) = match tr.kind {
            umbra_scene::AudioTrackKind::Clip => {
                let Some(path) = &tr.resolved_path else {
                    continue;
                };
                let report = umbra_io::read_wav_stereo_48k_report(&path.to_string_lossy())
                    .map_err(|e| {
                        diags.push(Diagnostic::error("IO001", e.to_string(), tr.span));
                        UmbraError::Io {
                            diagnostics: diags.clone(),
                            scene: first.cloned().map(Box::new),
                        }
                    })?;
                for w in &report.warnings {
                    diags.push(
                        Diagnostic::warning("AUD001", w.clone(), tr.span)
                            .with_hint("split long clips into <=10 minute segments"),
                    );
                }
                let mut decoded = report.samples;
                if trim_front_sec > 0.0 {
                    let skip = (trim_front_sec * umbra_io::MIX_SAMPLE_RATE as f32).round() as usize;
                    if skip >= decoded.len() {
                        continue;
                    }
                    decoded.drain(..skip);
                }
                let dur = if tr.duration_sec > 0.0 {
                    (tr.duration_sec - trim_front_sec).max(0.0)
                } else {
                    0.0
                };
                if tr.duration_sec > 0.0 && dur <= 1e-4 {
                    continue;
                }
                (umbra_io::AudioSource::WavSamples(decoded), dur)
            }
            umbra_scene::AudioTrackKind::Synth => {
                let kind = umbra_io::AudioSynthKind::from_name(&tr.synth)
                    .unwrap_or(umbra_io::AudioSynthKind::Chime);
                let full_dur = if tr.duration_sec > 0.0 {
                    tr.duration_sec
                } else {
                    1.0
                };
                let mut synth = umbra_io::synthesize_sfx(
                    kind,
                    tr.freq,
                    full_dur,
                    seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                );
                if trim_front_sec > 0.0 {
                    let skip = (trim_front_sec * umbra_io::MIX_SAMPLE_RATE as f32).round() as usize;
                    if skip >= synth.len() {
                        continue;
                    }
                    synth.drain(..skip);
                }
                let rem_dur = (full_dur - trim_front_sec).max(0.0);
                if rem_dur <= 1e-4 {
                    continue;
                }
                (umbra_io::AudioSource::WavSamples(synth), rem_dur)
            }
        };

        let start_sec = offset_sec + clip_start_sec;
        let duration_sec = match max_end_sec {
            // eff_duration 0 means "play the whole clip"; cap it too.
            Some(cap) if eff_duration > 0.0 => eff_duration.min((cap - start_sec).max(0.0)),
            Some(cap) => (cap - start_sec).max(0.0),
            None => eff_duration,
        };
        if max_end_sec.is_some() && duration_sec <= 1e-4 {
            continue;
        }
        clips.push(umbra_io::AudioClipSpec {
            name: tr.name.clone(),
            start_sec,
            duration_sec,
            gain: tr.gain,
            pan: tr.pan,
            fade_in_sec: tr.fade_in_sec,
            fade_out_sec: tr.fade_out_sec,
            source,
        });
    }

    Ok(clips)
}

pub fn render_storyboard(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    frames: RangeInclusive<u32>,
    tile_count: u32,
    out_path: &Path,
) -> Result<StoryboardOutput, UmbraError> {
    if !(1..=64).contains(&tile_count) {
        return Err(UmbraError::Usage {
            diagnostics: vec![Diagnostic::error(
                "SCN005",
                format!("storyboard count {tile_count} must be in 1..=64"),
                Span::default(),
            )],
            scene: None,
        });
    }
    let sampled = sample_storyboard_frames(*frames.start(), *frames.end(), tile_count);
    if sampled.is_empty() {
        return Err(UmbraError::Usage {
            diagnostics: vec![Diagnostic::error(
                "SCN005",
                "storyboard requires a valid non-empty frame range",
                Span::default(),
            )],
            scene: None,
        });
    }

    let (mut graph, mut diags) = build_sequence_graph(source, opts, render_opts)?;
    let cam_name = active_camera_name(&graph);
    let reg = PluginRegistry::default();
    let total_t0 = Instant::now();

    let count = sampled.len() as u32;
    let columns = match count {
        1 => 1,
        2 => 2,
        3 | 4 => 2,
        5..=9 => 3,
        10..=16 => 4,
        n => (n as f32).sqrt().ceil() as u32,
    };
    let rows = count.div_ceil(columns);

    let mut first_scene: Option<CheckReport> = None;
    let mut cache = SequenceCache::default();
    let mut tiles = Vec::with_capacity(sampled.len());
    let mut sheet_rgb: Vec<u8> = Vec::new();
    let mut tile_w = 0u32;
    let mut tile_h = 0u32;
    let mut sheet_w = 0u32;
    let mut sheet_h = 0u32;
    let mut total_rays = 0u64;
    let mut samples = 0u32;
    let mut seed = 0u64;
    let mut tonemap = Tonemap::Agx;
    let mut exposure = 0.0f32;
    let mut denoise = false;
    let mut neural = false;
    let mut upscale = 1u32;
    let mut backend_name = "cpu";

    for (idx, f) in sampled.iter().copied().enumerate() {
        let (compiled, tile_audit, fb, bname, frame_ms) = compile_and_render_step(
            &mut graph,
            f as f32,
            &mut diags,
            &mut first_scene,
            &cam_name,
            render_opts,
            &reg,
            None,
            &mut cache,
            opts.strict,
        )?;
        if opts.strict {
            let errs = strict_spatial_diagnostics(&tile_audit);
            if !errs.is_empty() {
                diags.retain(|d| d.code != "SCN008");
                for mut e in errs {
                    e.message = format!("frame {f}: {}", e.message);
                    diags.push(e);
                }
                return Err(UmbraError::Validation {
                    diagnostics: diags,
                    scene: first_scene.map(Box::new),
                    render: None,
                });
            }
        }
        if sheet_rgb.is_empty() {
            tile_w = fb.width.max(1);
            tile_h = fb.height.max(1);
            sheet_w = tile_w * columns;
            sheet_h = tile_h * rows;
            samples = compiled.render.samples;
            seed = compiled.render.seed;
            tonemap = compiled.render.tonemap;
            exposure = compiled.render.exposure;
            denoise = compiled.render.denoise;
            neural = compiled.render.neural;
            upscale = compiled.render.upscale;
            sheet_rgb = vec![16u8; (sheet_w as usize) * (sheet_h as usize) * 3];
        }
        backend_name = bname;
        total_rays = total_rays.saturating_add(fb.rays);

        let col = (idx as u32) % columns;
        let row = (idx as u32) / columns;
        let ox = col * tile_w;
        let oy = row * tile_h;
        let copy_w = fb.width.min(tile_w);
        let copy_h = fb.height.min(tile_h);
        for y in 0..copy_h {
            let src_off = (y * fb.width * 3) as usize;
            let dst_off = (((oy + y) * sheet_w + ox) * 3) as usize;
            let len = (copy_w * 3) as usize;
            sheet_rgb[dst_off..dst_off + len].copy_from_slice(&fb.rgb[src_off..src_off + len]);
        }
        draw_tile_separator_and_badge(&mut sheet_rgb, sheet_w, sheet_h, ox, oy, tile_w, tile_h, f);
        tiles.push(StoryboardTile {
            frame: f,
            rays: fb.rays,
            duration_ms: frame_ms,
        });
    }

    let Some(first) = first_scene else {
        return Err(UmbraError::Usage {
            diagnostics: vec![Diagnostic::error(
                "SCN005",
                "storyboard produced no tiles",
                Span::default(),
            )],
            scene: None,
        });
    };
    let sha = write_png_checked(
        out_path,
        sheet_w,
        sheet_h,
        &sheet_rgb,
        &first.compiled,
        &cam_name,
        &first.audit,
        &diags,
    )?;

    Ok(StoryboardOutput {
        first_scene: first,
        tiles,
        columns,
        rows,
        width: sheet_w,
        height: sheet_h,
        tile_width: tile_w,
        tile_height: tile_h,
        samples,
        seed,
        tonemap,
        exposure,
        denoise,
        neural,
        upscale,
        backend: backend_name,
        total_rays,
        total_duration_ms: total_t0.elapsed().as_millis() as u64,
        diagnostics: diags,
        output: out_path.to_path_buf(),
        sha256: sha,
    })
}

fn build_sequence_graph(
    source: &str,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
) -> Result<(SceneGraph, Vec<Diagnostic>), UmbraError> {
    let doc = parse_source(source)?;
    let base_dir = opts.base_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    let loader = SandboxedAssetLoader { base_dir };
    let (mut graph, mut diags) = umbra_scene::build_from_document_with_loader(&doc, Some(&loader));
    apply_render_options(render_opts, &mut graph);
    diags.extend(validate(&graph));
    // Neural spp guidance (limit test): below ~16 spp the embedded
    // net keeps detail but leaves grain / lifted blacks on dense,
    // dark, unseen scenes. Warn once per render call; not an error.
    if graph.render.neural && graph.render.samples < 16 {
        diags.push(
            Diagnostic::warning(
                "RND006",
                format!(
                    "neural denoising at {} spp is below the recommended 16 spp for dense scenes; expect residual grain and lifted blacks",
                    graph.render.samples
                ),
                Span::default(),
            )
            .with_hint("raise --samples to 16+ for dense/dark scenes, or accept grain at preview spp"),
        );
    }
    if !opts.force && diags.iter().any(|d| d.severity == Severity::Error) {
        return Err(UmbraError::Validation {
            diagnostics: diags,
            scene: None,
            render: None,
        });
    }
    Ok((graph, diags))
}

fn frame_seed(base_seed: u64, frame: f32, mode: SeedMode) -> u64 {
    // Stable: identical seed every frame (screen-space-fixed noise,
    // no temporal boiling). Temporal: hash seed with frame (below).
    if mode == SeedMode::Stable || frame == 0.0 {
        return base_seed;
    }
    let mut x = base_seed ^ (frame.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

/// Per-sequence cache (hardening step 1). The audit found sequences
/// paying full compile+audit on every frame. Two safe reuses:
/// - Static scene (no animations/emitters/track/dynamic physics):
///   the compiled scene and audit are frame-invariant, so compile
///   and audit once and reuse for every frame. Only the seed (and
///   overlay timing) varies per frame.
/// - Animated scene, non-strict: compile per frame (transforms move)
///   but audit only the first frame; later frames reuse that audit
///   for reporting. Strict mode always audits every frame, keeping
///   the Phase D one-strict-contract guarantee exact.
#[derive(Default)]
struct SequenceCache {
    static_compiled: Option<(CompiledScene, SpatialAudit)>,
}

fn scene_is_static(graph: &SceneGraph) -> bool {
    graph.animations.is_empty()
        && graph.emitters.is_empty()
        && graph.nodes.iter().all(|n| {
            n.track.is_none() && n.physics.mode != umbra_scene::physics::PhysicsMode::Dynamic
        })
}

#[allow(clippy::too_many_arguments)]
fn compile_and_render_step(
    graph: &mut SceneGraph,
    frame: f32,
    diags: &mut Vec<Diagnostic>,
    first_scene: &mut Option<CheckReport>,
    cam_name: &str,
    render_opts: &RenderOptions,
    reg: &PluginRegistry,
    gpu_session: GpuSessionArg<'_>,
    cache: &mut SequenceCache,
    strict: bool,
) -> Result<(CompiledScene, SpatialAudit, Framebuffer, &'static str, u64), UmbraError> {
    if let Some((compiled, audit)) = &cache.static_compiled {
        let (compiled, audit) = (compiled.clone(), audit.clone());
        return render_compiled_step(
            graph,
            frame,
            diags,
            first_scene,
            cam_name,
            render_opts,
            reg,
            gpu_session,
            compiled,
            audit,
        );
    }
    evaluate_at_frame(graph, frame);
    let compiled = compile(graph).map_err(|errs| {
        diags.extend(errs);
        UmbraError::Validation {
            diagnostics: diags.clone(),
            scene: first_scene.clone().map(Box::new),
            render: None,
        }
    })?;
    let audit = if !strict {
        match first_scene.as_ref() {
            // Animated + non-strict: reuse first-frame audit (see cache doc).
            Some(first) => first.audit.clone(),
            None => audit_scene(
                &compiled,
                compiled.render.width as f32 / compiled.render.height.max(1) as f32,
            ),
        }
    } else {
        audit_scene(
            &compiled,
            compiled.render.width as f32 / compiled.render.height.max(1) as f32,
        )
    };
    if scene_is_static(graph) {
        cache.static_compiled = Some((compiled.clone(), audit.clone()));
    }
    render_compiled_step(
        graph,
        frame,
        diags,
        first_scene,
        cam_name,
        render_opts,
        reg,
        gpu_session,
        compiled,
        audit,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_compiled_step(
    graph: &mut SceneGraph,
    frame: f32,
    diags: &mut Vec<Diagnostic>,
    first_scene: &mut Option<CheckReport>,
    cam_name: &str,
    render_opts: &RenderOptions,
    reg: &PluginRegistry,
    gpu_session: GpuSessionArg<'_>,
    compiled: CompiledScene,
    audit: SpatialAudit,
) -> Result<(CompiledScene, SpatialAudit, Framebuffer, &'static str, u64), UmbraError> {
    if first_scene.is_none() {
        diags.extend(audit_warning_diagnostics(&audit));
        *first_scene = Some(CheckReport {
            compiled: compiled.clone(),
            camera_name: cam_name.to_string(),
            diagnostics: diags.clone(),
            audit: audit.clone(),
        });
    }
    // Hard safety gate: --force may bypass scene validation, never the
    // allocation limits that keep a malformed scene from OOMing the host.
    if compiled.render.width == 0
        || compiled.render.height == 0
        || compiled.render.width > 8192
        || compiled.render.height > 8192
        || u64::from(compiled.render.width) * u64::from(compiled.render.height) > 33_177_600
        || compiled.render.samples == 0
        || compiled.render.samples > 4096
        || compiled.render.max_bounces > 64
    {
        diags.push(Diagnostic::error(
            "SCN005",
            "render settings exceed safety limits (dimensions 1..=8192, <=33,177,600 pixels, samples 1..=4096, max_bounces <=64)",
            Span::default(),
        ));
        return Err(UmbraError::Usage {
            diagnostics: diags.clone(),
            scene: first_scene.clone().map(Box::new),
        });
    }
    // Neural upscale cap: only 1|2. Output dimensions are already
    // bounded by the pixel cap above (2x traces at quarter pixels, so
    // the cap applies to the delivered image, not the trace).
    if compiled.render.upscale != 1 && compiled.render.upscale != 2 {
        diags.push(Diagnostic::error(
            "SCN005",
            format!("upscale must be 1 or 2 (got {})", compiled.render.upscale),
            Span::default(),
        ));
        return Err(UmbraError::Usage {
            diagnostics: diags.clone(),
            scene: first_scene.clone().map(Box::new),
        });
    }
    let backend_choice = match Backend::from_name(&compiled.render.backend) {
        Some(b) => b,
        None => {
            diags.push(Diagnostic::error(
                "RND001",
                format!("unsupported backend '{}'", compiled.render.backend),
                Span::default(),
            ));
            return Err(UmbraError::Usage {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
            });
        }
    };
    // Neural routing (Step 4): GPU inference when the gpu backend is
    // requested and an adapter exists; otherwise CPU inference with the
    // same embedded weights (documented slower) for the cpu backend or
    // a gpu request with no adapter / no `gpu` feature. Raster
    // backends keep the À-Trous fallback in finalize_framebuffer.
    // Tiny frames (<8px) also fall back to À-Trous, mirroring the GPU
    // path's minimum size. 2x needs even output dims >=16, else 1x.
    let (out_w, out_h) = (compiled.render.width, compiled.render.height);
    let do_neural = compiled.render.neural && out_w >= 8 && out_h >= 8;
    let use_2x = do_neural
        && compiled.render.upscale == 2
        && out_w >= 16
        && out_h >= 16
        && out_w % 2 == 0
        && out_h % 2 == 0;
    let (in_w, in_h) = if use_2x {
        (out_w / 2, out_h / 2)
    } else {
        (out_w, out_h)
    };
    let gpu_available = if do_neural && backend_choice == Backend::Gpu {
        #[cfg(feature = "gpu")]
        {
            GpuPathTracer::is_available()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    } else {
        false
    };
    let cpu_neural = do_neural
        && (backend_choice == Backend::Cpu || (backend_choice == Backend::Gpu && !gpu_available));
    let backend_impl: &dyn RenderBackend = if cpu_neural {
        &CpuPathTracer
    } else {
        resolve_backend(backend_choice).map_err(|msg| {
            diags.push(Diagnostic::error("RND003", msg, Span::default()));
            UmbraError::Render {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
            }
        })?
    };
    let backend_name = backend_impl.name();
    let ft0 = Instant::now();
    let map_render_err = |e: RenderError, d: &mut Vec<Diagnostic>| {
        let code = if backend_name == "cpu" || backend_name == "raster" {
            "RND002"
        } else {
            "RND003"
        };
        d.push(Diagnostic::error(code, e.to_string(), Span::default()));
    };

    let shutter = compiled.render.shutter.clamp(0.0, 1.0);
    let has_motion = !graph.animations.is_empty()
        || graph.nodes.iter().any(|n| {
            n.track.is_some() || n.physics.mode == umbra_scene::physics::PhysicsMode::Dynamic
        })
        || !graph.emitters.is_empty();

    #[cfg(not(feature = "gpu"))]
    let _ = gpu_session;

    let mut fb = if cpu_neural {
        // CPU neural inference: trace guides at input resolution
        // (half-res for 2x), run the embedded net, finalize at output
        // resolution. Stateless per frame (no temporal history).
        let trace_settings = |base: &RenderSettings, samples: u32, seed: u64| {
            let mut st = base.clone();
            st.width = in_w;
            st.height = in_h;
            st.samples = samples;
            st.denoise = false;
            st.neural = false;
            st.seed = seed;
            st
        };
        let (accum, total_rays) = if shutter > 1e-5 && has_motion {
            let steps = compiled.render.samples.clamp(2, 6);
            let spp_per_step = (compiled.render.samples / steps).max(1);
            let mut blended: Vec<PixelAccum> = Vec::new();
            let mut rays = 0u64;
            for step in 0..steps {
                let sub_f = frame + shutter * ((step as f32 + 0.5) / steps as f32);
                evaluate_at_frame(graph, sub_f);
                let sub_compiled = compile(graph).map_err(|errs| {
                    diags.extend(errs);
                    UmbraError::Validation {
                        diagnostics: diags.clone(),
                        scene: first_scene.clone().map(Box::new),
                        render: None,
                    }
                })?;
                let seed = frame_seed(sub_compiled.render.seed, frame, render_opts.seed_mode)
                    .wrapping_add((step as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
                let st = trace_settings(&sub_compiled.render, spp_per_step, seed);
                let (sub_accum, sub_rays) = CpuPathTracer
                    .render_linear(&sub_compiled, &st)
                    .map_err(|e| {
                        map_render_err(e, diags);
                        UmbraError::Render {
                            diagnostics: diags.clone(),
                            scene: first_scene.clone().map(Box::new),
                        }
                    })?;
                rays = rays.saturating_add(sub_rays);
                if blended.is_empty() {
                    blended = sub_accum;
                } else {
                    for (dst, src) in blended.iter_mut().zip(&sub_accum) {
                        dst.color += src.color;
                        dst.albedo += src.albedo;
                        dst.normal += src.normal;
                        dst.roughness += src.roughness;
                        dst.metallic += src.metallic;
                        dst.world_pos += src.world_pos;
                        dst.hit += src.hit;
                    }
                }
            }
            evaluate_at_frame(graph, frame);
            let inv = 1.0 / (steps as f32);
            for px in &mut blended {
                px.color *= inv;
                px.albedo *= inv;
                px.normal = px.normal.normalize_or(umbra_math::Vec3::Y);
                px.roughness *= inv;
                px.metallic *= inv;
                px.world_pos *= inv;
                px.hit *= inv;
            }
            (blended, rays)
        } else {
            let seed = frame_seed(compiled.render.seed, frame, render_opts.seed_mode);
            let st = trace_settings(&compiled.render, compiled.render.samples, seed);
            CpuPathTracer.render_linear(&compiled, &st).map_err(|e| {
                map_render_err(e, diags);
                UmbraError::Render {
                    diagnostics: diags.clone(),
                    scene: first_scene.clone().map(Box::new),
                }
            })?
        };
        let colors = run_neural_cpu(&accum, in_w, in_h, out_w, out_h, use_2x, &compiled.camera)
            .map_err(|e| {
                map_render_err(e, diags);
                UmbraError::Render {
                    diagnostics: diags.clone(),
                    scene: first_scene.clone().map(Box::new),
                }
            })?;
        let out_accum: Vec<PixelAccum> = colors
            .into_iter()
            .map(|color| PixelAccum {
                color,
                ..Default::default()
            })
            .collect();
        let mut post = compiled.render.clone();
        post.denoise = false;
        post.neural = false;
        finalize_framebuffer(&out_accum, out_w, out_h, &post, total_rays, 0)
    } else if backend_choice == Backend::Gpu {
        #[cfg(feature = "gpu")]
        {
            let mut sub_pairs: Vec<(CompiledScene, RenderSettings)> = Vec::new();
            if shutter > 1e-5 && has_motion {
                let steps = compiled.render.samples.clamp(2, 6);
                let spp_per_step = (compiled.render.samples / steps).max(1);
                for step in 0..steps {
                    let sub_f = frame + shutter * ((step as f32 + 0.5) / steps as f32);
                    evaluate_at_frame(graph, sub_f);
                    let sub_compiled = compile(graph).map_err(|errs| {
                        diags.extend(errs);
                        UmbraError::Validation {
                            diagnostics: diags.clone(),
                            scene: first_scene.clone().map(Box::new),
                            render: None,
                        }
                    })?;
                    let mut sub_settings = sub_compiled.render.clone();
                    sub_settings.samples = spp_per_step;
                    sub_settings.denoise = false;
                    sub_settings.seed =
                        frame_seed(sub_compiled.render.seed, frame, render_opts.seed_mode)
                            .wrapping_add((step as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
                    sub_pairs.push((sub_compiled, sub_settings));
                }
                evaluate_at_frame(graph, frame);
            } else {
                let mut single = compiled.render.clone();
                single.seed = frame_seed(single.seed, frame, render_opts.seed_mode);
                sub_pairs.push((compiled.clone(), single));
            }
            let refs: Vec<(&CompiledScene, RenderSettings)> =
                sub_pairs.iter().map(|(c, s)| (c, s.clone())).collect();
            let mut final_settings = compiled.render.clone();
            final_settings.seed = frame_seed(final_settings.seed, frame, render_opts.seed_mode);
            let res = match gpu_session {
                Some(session) => session.render_frame(&refs, &final_settings),
                None => GpuTemporalSession::render_stateless(&refs, &final_settings),
            };
            res.map_err(|e| {
                map_render_err(e, diags);
                UmbraError::Render {
                    diagnostics: diags.clone(),
                    scene: first_scene.clone().map(Box::new),
                }
            })?
        }
        #[cfg(not(feature = "gpu"))]
        {
            diags.push(Diagnostic::error(
                "RND003",
                "GPU backend requested, but `umbra` was built without the `gpu` feature",
                Span::default(),
            ));
            return Err(UmbraError::Render {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
            });
        }
    } else if shutter > 1e-5 && has_motion {
        let steps = compiled.render.samples.clamp(2, 6);
        let spp_per_step = (compiled.render.samples / steps).max(1);
        let mut blended: Vec<PixelAccum> = Vec::new();
        let mut total_rays = 0u64;
        for step in 0..steps {
            let sub_f = frame + shutter * ((step as f32 + 0.5) / steps as f32);
            evaluate_at_frame(graph, sub_f);
            let sub_compiled = compile(graph).map_err(|errs| {
                diags.extend(errs);
                UmbraError::Validation {
                    diagnostics: diags.clone(),
                    scene: first_scene.clone().map(Box::new),
                    render: None,
                }
            })?;
            let mut sub_settings = sub_compiled.render.clone();
            sub_settings.samples = spp_per_step;
            sub_settings.denoise = false;
            sub_settings.seed = frame_seed(sub_compiled.render.seed, frame, render_opts.seed_mode)
                .wrapping_add((step as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
            let (sub_accum, rays) = backend_impl
                .render_linear(&sub_compiled, &sub_settings)
                .map_err(|e| {
                    map_render_err(e, diags);
                    UmbraError::Render {
                        diagnostics: diags.clone(),
                        scene: first_scene.clone().map(Box::new),
                    }
                })?;
            total_rays = total_rays.saturating_add(rays);
            if blended.is_empty() {
                blended = sub_accum;
            } else {
                for (dst, src) in blended.iter_mut().zip(&sub_accum) {
                    dst.color += src.color;
                    dst.albedo += src.albedo;
                    dst.normal += src.normal;
                }
            }
        }
        // Restore graph to main evaluated frame.
        evaluate_at_frame(graph, frame);
        let inv = 1.0 / (steps as f32);
        for px in &mut blended {
            px.color *= inv;
            px.albedo *= inv;
            px.normal = px.normal.normalize_or(umbra_math::Vec3::Y);
        }
        finalize_framebuffer(
            &blended,
            compiled.render.width,
            compiled.render.height,
            &compiled.render,
            total_rays,
            0,
        )
    } else {
        let mut settings = compiled.render.clone();
        settings.seed = frame_seed(settings.seed, frame, render_opts.seed_mode);
        backend_impl.render(&compiled, &settings).map_err(|e| {
            map_render_err(e, diags);
            UmbraError::Render {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
            }
        })?
    };

    for pass in &render_opts.post_passes {
        if let Err(msg) = reg.apply_post_pass(pass, &mut fb.rgb, fb.width, fb.height) {
            diags.push(Diagnostic::error("RND004", msg, Span::default()));
            return Err(UmbraError::Usage {
                diagnostics: diags.clone(),
                scene: first_scene.clone().map(Box::new),
            });
        }
    }
    // Overlay text is sized relative to the traced frame: under
    // neural 2x upscale the output is twice the trace resolution, so
    // scale glyphs by the upscale factor or text reads half-size
    // compared with the same scene rendered at trace resolution.
    let overlay_scale = if use_2x
        || (backend_choice == Backend::Gpu
            && compiled.render.neural
            && compiled.render.upscale == 2
            && gpu_available
            && out_w >= 16
            && out_h >= 16
            && out_w % 2 == 0
            && out_h % 2 == 0)
    {
        2
    } else {
        1
    };
    overlay::apply_overlays_scaled(
        &compiled.overlays,
        frame,
        &mut fb.rgb,
        fb.width,
        fb.height,
        overlay_scale,
    );
    let frame_ms = ft0.elapsed().as_millis() as u64;
    Ok((compiled, audit, fb, backend_name, frame_ms))
}

#[allow(clippy::too_many_arguments)]
fn draw_tile_separator_and_badge(
    sheet: &mut [u8],
    sheet_w: u32,
    sheet_h: u32,
    ox: u32,
    oy: u32,
    tile_w: u32,
    tile_h: u32,
    frame: u32,
) {
    // 1px border on bottom and right edge of each tile so adjacent tiles read cleanly.
    if tile_w >= 2 && tile_h >= 2 {
        let bx = (ox + tile_w - 1).min(sheet_w - 1);
        for y in oy..(oy + tile_h).min(sheet_h) {
            let idx = ((y * sheet_w + bx) * 3) as usize;
            sheet[idx] = 44;
            sheet[idx + 1] = 44;
            sheet[idx + 2] = 48;
        }
        let by = (oy + tile_h - 1).min(sheet_h - 1);
        for x in ox..(ox + tile_w).min(sheet_w) {
            let idx = ((by * sheet_w + x) * 3) as usize;
            sheet[idx] = 44;
            sheet[idx + 1] = 44;
            sheet[idx + 2] = 48;
        }
    }

    let label = format!("F:{frame}");
    let chars: Vec<char> = label.chars().collect();
    let pad = 3u32;
    let glyph_w = 5u32;
    let glyph_h = 7u32;
    let step = 6u32;
    let badge_w = chars.len() as u32 * step - 1 + pad * 2;
    let badge_h = glyph_h + pad * 2;
    if tile_w < badge_w + 4 || tile_h < badge_h + 4 {
        return;
    }

    let bx0 = ox + 3;
    let by0 = oy + 3;
    for y in by0..by0 + badge_h {
        for x in bx0..bx0 + badge_w {
            let idx = ((y * sheet_w + x) * 3) as usize;
            sheet[idx] = (sheet[idx] as u16 / 4) as u8;
            sheet[idx + 1] = (sheet[idx + 1] as u16 / 4) as u8;
            sheet[idx + 2] = (sheet[idx + 2] as u16 / 4) as u8;
        }
    }
    for (ci, ch) in chars.iter().enumerate() {
        let rows = overlay::glyph_5x7(*ch);
        let gx0 = bx0 + pad + ci as u32 * step;
        let gy0 = by0 + pad;
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..glyph_w {
                if (bits >> (glyph_w - 1 - rx)) & 1 != 0 {
                    let x = gx0 + rx;
                    let y = gy0 + ry as u32;
                    let idx = ((y * sheet_w + x) * 3) as usize;
                    sheet[idx] = 245;
                    sheet[idx + 1] = 245;
                    sheet[idx + 2] = 248;
                }
            }
        }
    }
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

    if opts.frame.is_some()
        || !graph.animations.is_empty()
        || graph.nodes.iter().any(|n| {
            n.track.is_some() || n.physics.mode == umbra_scene::physics::PhysicsMode::Dynamic
        })
        || !graph.emitters.is_empty()
    {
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
    diags.extend(audit_warning_diagnostics(&audit));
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
                    ..Default::default()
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
                    ior: mat.ior,
                    transmission: mat.transmission,
                    clearcoat: mat.clearcoat,
                    clearcoat_roughness: mat.clearcoat_roughness,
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

    fn resolve_audio_path(&self, path: &str, span: Span) -> Result<PathBuf, Diagnostic> {
        self.resolve_sandboxed(path, span)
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
    // Phase C asset library: expand `use <preset> as <name> { ... }` lines.
    let expanded = expand_scene_assets(source)?;
    umbra_dsl::parse(&expanded).map_err(|diagnostics| UmbraError::Parse { diagnostics })
}

fn apply_render_options(opts: &RenderOptions, graph: &mut SceneGraph) {
    // Preset first: explicit width/height/samples/preview below override it.
    if let Some(preset) = opts.quality {
        let (w, h, spp, denoise) = preset.settings();
        graph.render.width = w;
        graph.render.height = h;
        graph.render.samples = spp;
        graph.render.denoise = denoise;
    }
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
    if opts.neural || opts.upscale == Some(2) {
        graph.render.neural = true;
    }
    if let Some(up) = opts.upscale {
        // Stored raw; the render safety gate rejects values other than 1|2.
        graph.render.upscale = up;
    }
    if opts.restir {
        graph.render.restir = true;
    }
    if let Some(ev) = opts.exposure {
        graph.render.exposure = ev.clamp(-20.0, 20.0);
    }
    if let Some(sh) = opts.shutter {
        graph.render.shutter = sh.clamp(0.0, 1.0);
    }
    if let Some(fps) = opts.fps {
        graph.render.fps = fps.clamp(1, 120);
    }
}

fn active_camera_name(graph: &SceneGraph) -> String {
    graph
        .active_camera
        .and_then(|i| graph.nodes.get(i))
        .map(|n| n.name.clone())
        .unwrap_or_else(|| "default".into())
}

/// Non-strict surface for spatial-audit findings: warnings in the
/// top-level diagnostics (status becomes "warning"), so an agent never
/// sees a clean "ok" while the audit reports penetrations. The same
/// findings are SCN007 errors under `strict` (see
/// [`strict_spatial_diagnostics`]) in check/render/frames/movie alike.
/// Penetration is a warning, not an error, non-strict because assembled
/// mechanical parts legitimately interpenetrate; strict mode is the
/// opt-in hard gate.
fn audit_warning_diagnostics(audit: &SpatialAudit) -> Vec<Diagnostic> {
    let mut warns = Vec::new();
    if audit.camera_inside_solid {
        warns.push(
            Diagnostic::warning(
                "SCN008",
                "active camera position lies inside solid geometry",
                Span::default(),
            )
            .with_hint("move camera.pos outside enclosing mesh bounds"),
        );
    }
    let has_hero = audit.parts.iter().any(|p| !p.is_ground && !p.is_emissive);
    if has_hero && audit.visible_hero_parts == 0 {
        warns.push(Diagnostic::warning(
            "SCN008",
            "no non-ground geometry visible from active camera",
            Span::default(),
        ));
    }
    // Penetration warnings: deduplicate, drop intentional intra-asset
    // contact (asset parts are named `<instance>__<part>`; a cottage
    // door seated in its own wall is not a finding), then cap the
    // list at the deepest few plus one summary. Assembled scenes
    // otherwise emit hundreds of SCN008s that bury real warnings.
    // The audit itself (and the strict gate, which reads it
    // directly) is unchanged — this only shapes non-strict reports.
    const MAX_PENETRATION_WARNINGS: usize = 20;
    let mut penetrations: Vec<&umbra_scene::audit::SpatialIssue> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut intra_asset = 0usize;
    for iss in &audit.issues {
        if iss.kind == "audit_truncated" {
            warns.push(
                Diagnostic::warning("SCN008", iss.message.clone(), Span::default())
                    .with_hint(iss.hint.clone()),
            );
        } else if iss.kind == "penetration" {
            if iss.parts.len() == 2 {
                let a = iss.parts[0].split_once("__").map(|(p, _)| p);
                let b = iss.parts[1].split_once("__").map(|(p, _)| p);
                if a.is_some() && a == b {
                    intra_asset += 1;
                    continue;
                }
            }
            if seen.insert(iss.message.clone()) {
                penetrations.push(iss);
            }
        }
    }
    penetrations.sort_by(|a, b| {
        b.value
            .partial_cmp(&a.value)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.message.cmp(&b.message))
    });
    let total = penetrations.len();
    for iss in penetrations.iter().take(MAX_PENETRATION_WARNINGS) {
        warns.push(
            Diagnostic::warning("SCN008", iss.message.clone(), Span::default())
                .with_hint(iss.hint.clone()),
        );
    }
    if total > MAX_PENETRATION_WARNINGS {
        let deepest = penetrations.first().map(|i| i.value).unwrap_or(0.0);
        warns.push(
            Diagnostic::warning(
                "SCN008",
                format!(
                    "penetration summary: {total} interpenetrating part pairs (deepest {deepest:.3}m), showing {}; {intra_asset} intentional intra-asset contacts omitted",
                    total.min(MAX_PENETRATION_WARNINGS)
                ),
                Span::default(),
            )
            .with_hint("full pair list is in scene.audit.issues (capped in JSON reports); strict mode rejects penetration deeper than 0.1m"),
        );
    }
    warns
}

/// Intentional-contact tolerance for the strict penetration gate, in
/// metres. Assembled parts legitimately seat into each other (Cornell
/// wall corners overlap 0.05 m, bolted plates seat ~0.06 m); strict
/// mode only rejects penetration deeper than this. Every penetration,
/// shallow or deep, still surfaces non-strict as an SCN008 warning.
const STRICT_PENETRATION_TOLERANCE_M: f32 = 0.1;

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
        let deep_penetration =
            iss.kind == "penetration" && iss.value > STRICT_PENETRATION_TOLERANCE_M;
        if deep_penetration || iss.kind == "audit_truncated" {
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

        assert_eq!(sample_storyboard_frames(0, 20, 5), vec![0, 5, 10, 15, 20]);
        assert_eq!(sample_storyboard_frames(0, 2, 8), vec![0, 1, 2]);
        assert_eq!(sample_storyboard_frames(4, 4, 4), vec![4]);

        let story_png = dir.join("storyboard.png");
        let story = render_storyboard(
            r#"
            scene "m1_story" {
                render { width 48; height 32; samples 2; }
                camera main { pos [0, 1.5, 4.0]; track "hero"; }
                material floor_mat { base [0.5, 0.5, 0.5]; roughness 0.8; }
                material cube_mat { base [0.2, 0.6, 0.85]; emission [0.1, 0.1, 0.2]; emission_strength 1.0; }
                part floor { mesh plane 8 8; material floor_mat; }
                part hero { mesh box 1 1 1; material cube_mat; ground true; }
                light key { type point; pos [0, 3, 2]; power 40; }
                animate hero { interpolation smooth; pos 0 [-1, 0.5, 0]; pos 12 [1, 0.5, 0]; }
                animate cube_mat { interpolation bounce; emission_strength 0 0.2; emission_strength 12 3.0; }
                animate key { power 0 20; power 12 80; }
            }
            "#,
            &SceneOptions::default(),
            &RenderOptions {
                width: Some(48),
                height: Some(32),
                samples: Some(2),
                ..Default::default()
            },
            0..=12,
            4,
            &story_png,
        )
        .unwrap();
        assert_eq!(story.tiles.len(), 4);
        assert_eq!(story.columns, 2);
        assert_eq!(story.rows, 2);
        assert_eq!(story.width, 96);
        assert_eq!(story.height, 64);
        assert!(story_png.exists());

        // M3 shutter motion blur blurs a rapidly moving cube across [frame, frame + shutter].
        let m3_script = r#"
            scene "shutter" {
                render { width 48; height 32; samples 8; }
                camera main { pos [0, 1.0, 4.0]; target [0, 0.5, 0]; fov 45; }
                material m { base [0.95, 0.3, 0.2]; roughness 0.4; }
                part runner { mesh box 0.6 0.6 0.6; material m; pos [-1.5, 0.5, 0]; }
                light sun { type directional; direction [-0.2, -1.0, -0.3]; power 3.0; }
                animate runner { pos 0 [-1.5, 0.5, 0]; pos 1 [1.5, 0.5, 0]; }
            }
        "#;
        let still = render(
            m3_script,
            &SceneOptions {
                frame: Some(0.0),
                ..Default::default()
            },
            &RenderOptions {
                shutter: Some(0.0),
                ..Default::default()
            },
        )
        .unwrap();
        let blurred = render(
            m3_script,
            &SceneOptions {
                frame: Some(0.0),
                ..Default::default()
            },
            &RenderOptions {
                shutter: Some(0.8),
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(still.framebuffer.rgb, blurred.framebuffer.rgb);

        let mp4_path = dir.join("movie.mp4");
        let mp4_res = render_frames(
            m3_script,
            &SceneOptions::default(),
            &RenderOptions {
                fps: Some(24),
                shutter: Some(0.5),
                ..Default::default()
            },
            0..=2,
            &mp4_path,
        );
        if ffmpeg_available() {
            let seq = mp4_res.unwrap();
            assert!(mp4_path.exists());
            assert_eq!(seq.fps, 24);
        } else {
            let err = mp4_res.unwrap_err();
            assert_eq!(err.exit_code(), 3);
            assert!(err.message().contains("IO003"));
        }

        // Step 1: 2D overlays (title + letterbox bars) & deterministic WAV audio mixing.
        let film_script = r#"
            scene "Step1" {
                render { width 128; height 72; samples 2; fps 24; bpm 120; }
                camera main { pos [0, 1.0, 4.0]; target [0, 0.5, 0]; fov 45; }
                material m { base [0.3, 0.5, 0.8]; roughness 0.4; }
                part box1 { mesh box 1 1 1; material m; ground true; }
                light sun { type directional; direction [-0.3, -1.0, -0.4]; power 3; }
                audio bed { type synth; synth pad; beat 0; duration 1.0; gain 0.6; }
                audio hit { type synth; synth chime; beat 1; duration 0.6; gain 0.9; pan 0.25; }
                overlay title { type title; text "HELLO FILM"; color [1, 1, 1]; start_frame 0; end_frame 12; size 2; }
                overlay scope { type bars; size 2.39; }
            }
        "#;
        let wav_path = dir.join("mix.wav");
        let wav_seq = render_frames(
            film_script,
            &SceneOptions::default(),
            &RenderOptions::default(),
            0..=23,
            &wav_path,
        )
        .unwrap();
        assert!(wav_path.exists());
        assert!(wav_seq.audio_output.is_some());
        let lufs = wav_seq.audio_lufs.unwrap();
        assert!(lufs > -24.0 && lufs < -8.0, "lufs={lufs}");

        let still_title = render(
            film_script,
            &SceneOptions {
                frame: Some(0.0),
                ..Default::default()
            },
            &RenderOptions::default(),
        )
        .unwrap();
        // Top/bottom rows should be dark letterbox bars.
        assert_eq!(still_title.framebuffer.rgb[0], 0);
        assert_eq!(still_title.framebuffer.rgb[1], 0);
        assert_eq!(still_title.framebuffer.rgb[2], 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
