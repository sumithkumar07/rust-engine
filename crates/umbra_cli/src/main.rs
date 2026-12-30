#![forbid(unsafe_code)]

use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use umbra_dsl::{parse, Diagnostic, Severity, Span};
use umbra_geom::Mesh;
use umbra_gpu::{GpuPathTracer, GpuRasterPreview};
use umbra_math::Vec2;
use umbra_plugin::PluginRegistry;
use umbra_render::{CpuPathTracer, RenderBackend, SoftRasterBackend};
use umbra_scene::{
    build_from_document_with_loader, compile, evaluate_at_frame, validate, AssetLoader,
    CompiledScene, ImportedPart, Material, SceneGraph, Texture, Tonemap,
};

const SCHEMA: &str = "umbra/report/v1";

#[derive(Parser)]
#[command(
    name = "umbra",
    version,
    about = "Headless-first CPU path tracer for AI agents",
    long_about = "Headless-first deterministic 3D engine for AI agents: write a .umbra scene, check it, render or export it, and read the JSON report (schema umbra/report/v1). See docs/CLI.md for the full contract.",
    subcommand_required = false,
    arg_required_else_help = false
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
    /// Emit one machine-readable JSON report object on stdout (human diagnostics go to stderr)
    #[arg(long, global = true)]
    json: bool,
    /// Print extra progress/debug logging to stderr
    #[arg(long, global = true)]
    verbose: bool,
    /// Print the JSON report schema version (umbra/report/v1) and exit
    #[arg(long, global = true)]
    schema: bool,
    /// Render/export even if validation reports errors (errors still listed in the report)
    #[arg(long, global = true)]
    force: bool,
    /// Deterministic RNG seed; overrides the script's render seed
    #[arg(long, global = true)]
    seed: Option<u64>,
    /// Samples per pixel; overrides the script's render setting
    #[arg(long, global = true)]
    samples: Option<u32>,
    /// Output width in pixels; overrides the script's render setting
    #[arg(long, global = true)]
    width: Option<u32>,
    /// Output height in pixels; overrides the script's render setting
    #[arg(long, global = true)]
    height: Option<u32>,
    /// Fast preview render: 480x270, 16 samples; output defaults to preview.png
    #[arg(long, global = true)]
    preview: bool,
    /// Render backend: cpu (path tracer), gpu (wgpu compute path tracer), raster (CPU shadow-mapped PBR rasterizer), or gpu-raster (wgpu hardware raster preview)
    #[arg(long, global = true)]
    backend: Option<String>,
    /// Tonemapping operator: agx, aces, or none
    #[arg(long, global = true)]
    tonemap: Option<String>,
    /// Apply deterministic edge-preserving a-trous denoising before tonemapping
    #[arg(long, global = true)]
    denoise: bool,
    /// Enable RIS / reservoir candidate resampling across multiple scene lights (ReSTIR)
    #[arg(long, global = true)]
    restir: bool,
    /// Evaluate keyframe animation at this frame before check, info, export, or single-frame render
    #[arg(long, global = true)]
    frame: Option<f32>,
    /// Render a frame sequence START:END (render only, up to 1000 frames; writes <stem>_0000.png, or substitutes {frame} in -o)
    #[arg(long, global = true)]
    frames: Option<String>,
    /// Apply a deterministic post-process plugin pass (bloom or vignette); may be repeated
    #[arg(long = "post-pass", global = true)]
    post_pass: Vec<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Parse, evaluate, and validate a scene; print diagnostics, never render
    Check {
        /// Scene script (.umbra) to check
        file: PathBuf,
    },
    /// Validate, then render a still image (PNG)
    Render {
        /// Scene script (.umbra) to render
        file: PathBuf,
        /// Output image path (default: preview.png with --preview, else the script's output, else render.png)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Summarize scene stats (nodes, triangles, lights, materials, camera) without rendering
    Info {
        /// Scene script (.umbra) to summarize
        file: PathBuf,
    },
    /// Compile the scene and write an interchange file (usdc/abc are Umbra-specific container subsets)
    Export {
        /// Scene script (.umbra) to export
        file: PathBuf,
        /// Export format: glb, obj, stl, 3mf, usda, usdc, ply, fbx, or abc
        #[arg(long, default_value = "glb")]
        format: String,
        /// Output file path (default: input path with the format as extension)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Export the full scene (recorded as export.scene in the report)
        #[arg(long)]
        scene: bool,
    },
    /// Bundle the script and its referenced assets into a .upkg with a SHA-256 manifest
    Pack {
        /// Scene script (.umbra) to pack
        file: PathBuf,
        /// Output package path (default: input path with .upkg extension)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Deterministically render multiple scenes into an output directory
    Batch {
        /// Scene scripts (.umbra) to render, one PNG each
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Output directory for the rendered PNGs
        #[arg(short = 'o', long, default_value = "batch_out")]
        out_dir: PathBuf,
    },
}

impl Cli {
    fn command_name(&self) -> &'static str {
        match &self.command {
            Some(Commands::Check { .. }) => "check",
            Some(Commands::Render { .. }) => "render",
            Some(Commands::Info { .. }) => "info",
            Some(Commands::Export { .. }) => "export",
            Some(Commands::Pack { .. }) => "pack",
            Some(Commands::Batch { .. }) => "batch",
            None => "-",
        }
    }
}

fn main() {
    let cli = Cli::parse();
    if cli.schema {
        if cli.json {
            println!("{}", json!({ "schema": SCHEMA }));
        } else {
            println!("{SCHEMA}");
        }
        std::process::exit(0);
    }
    if cli.command.is_none() {
        use clap::CommandFactory;
        Cli::command().print_help().ok();
        eprintln!();
        std::process::exit(5);
    }
    let (exit_code, report) = run(&cli);
    if cli.json {
        println!(
            "{}",
            serde_json::to_string(&report).unwrap_or_else(|_| "{}".into())
        );
    } else if let Some(diags) = report.get("diagnostics").and_then(Value::as_array) {
        for d in diags {
            eprintln!(
                "{}[{}] at {}:{}: {}",
                d["severity"], d["code"], d["span"]["line"], d["span"]["column"], d["message"]
            );
            if let Some(hint) = d.get("hint").and_then(Value::as_str) {
                eprintln!("  hint: {hint}");
            }
        }
        if exit_code == 0 {
            if let Some(out) = report
                .get("render")
                .and_then(|r| r.get("output"))
                .and_then(Value::as_str)
                .or_else(|| {
                    report
                        .get("export")
                        .and_then(|e| e.get("output"))
                        .and_then(Value::as_str)
                })
            {
                eprintln!("wrote {out}");
            } else {
                eprintln!("ok");
            }
        }
    }
    std::process::exit(exit_code);
}

fn run(cli: &Cli) -> (i32, Value) {
    match cli.command.as_ref().unwrap() {
        Commands::Pack { file, output } => return run_pack(file, output.as_ref()),
        Commands::Batch { files, out_dir } => return run_batch(cli, files, out_dir),
        _ => {}
    }
    let (file, explicit_output) = match cli.command.as_ref().unwrap() {
        Commands::Check { file } => (file, None),
        Commands::Render { file, output } => (file, output.as_ref()),
        Commands::Info { file } => (file, None),
        Commands::Export { file, output, .. } => (file, output.as_ref()),
        Commands::Pack { .. } | Commands::Batch { .. } => unreachable!(),
    };
    let input = file.to_string_lossy().to_string();
    let cmd = cli.command_name();

    if cli.frame.is_some() && cli.frames.is_some() {
        let diags = vec![Diagnostic::error(
            "SCN005",
            "cannot combine --frame and --frames in the same invocation",
            Default::default(),
        )];
        return (5, report(cmd, &input, "error", 5, &diags, None, None));
    }
    if let Some(f) = cli.frame {
        if !f.is_finite() {
            let diags = vec![Diagnostic::error(
                "SCN005",
                "frame value must be finite",
                Default::default(),
            )];
            return (5, report(cmd, &input, "error", 5, &diags, None, None));
        }
    }
    let frame_range = match &cli.frames {
        Some(spec) => {
            if !matches!(cli.command, Some(Commands::Render { .. })) {
                let diags = vec![Diagnostic::error(
                    "SCN005",
                    "--frames is only supported with the 'render' subcommand",
                    Default::default(),
                )];
                return (5, report(cmd, &input, "error", 5, &diags, None, None));
            }
            match parse_frame_range(spec) {
                Ok(r) => Some(r),
                Err(d) => return (5, report(cmd, &input, "error", 5, &[d], None, None)),
            }
        }
        None => None,
    };

    if let Some(Commands::Export { format, .. }) = &cli.command {
        let fmt_lower = format.to_ascii_lowercase();
        if !matches!(
            fmt_lower.as_str(),
            "glb" | "obj" | "stl" | "3mf" | "usda" | "usdc" | "usd" | "ply" | "fbx" | "abc"
        ) {
            let diags = vec![Diagnostic::error(
                "IO004",
                format!("unsupported export format '{format}'"),
                Default::default(),
            )
            .with_hint("supported formats: glb, obj, stl, 3mf, usda, usdc, ply, fbx, abc")];
            return (5, report(cmd, &input, "error", 5, &diags, None, None));
        }
    }

    let source = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            let diags = vec![Diagnostic::error(
                "IO001",
                format!("cannot read '{input}': {e}"),
                Default::default(),
            )];
            return (3, report(cmd, &input, "error", 3, &diags, None, None));
        }
    };

    let doc = match parse(&source) {
        Ok(d) => d,
        Err(diags) => {
            print_human(&source, &diags);
            return (2, report(cmd, &input, "error", 2, &diags, None, None));
        }
    };
    let base_dir = file
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let loader = WorkspaceAssetLoader { base_dir };
    let (mut graph, mut diags) = build_from_document_with_loader(&doc, Some(&loader));

    if let Some(backend) = &cli.backend {
        if !matches!(backend.as_str(), "cpu" | "gpu" | "raster" | "gpu-raster") {
            let d = Diagnostic::error(
                "RND001",
                format!("unsupported backend '{backend}' (expected cpu, gpu, raster, gpu-raster)"),
                Default::default(),
            );
            diags.push(d);
            print_human(&source, &diags);
            return (5, report(cmd, &input, "error", 5, &diags, None, None));
        }
    }
    if let Some(name) = &cli.tonemap {
        if Tonemap::from_name(name).is_none() {
            let d = Diagnostic::error(
                "SCN099",
                format!("unknown tonemap '{name}' (expected agx, aces, none)"),
                Default::default(),
            );
            diags.push(d);
            print_human(&source, &diags);
            return (5, report(cmd, &input, "error", 5, &diags, None, None));
        }
    }

    apply_overrides(cli, &mut graph);
    diags.extend(validate(&graph));
    print_human(&source, &diags);

    let has_errors = diags.iter().any(|d| d.severity == Severity::Error);
    if has_errors && !cli.force {
        return (1, report(cmd, &input, "error", 1, &diags, None, None));
    }

    if let Some((start_frame, end_frame)) = frame_range {
        return render_frame_sequence(
            cli,
            cmd,
            &input,
            &mut graph,
            &mut diags,
            explicit_output,
            start_frame,
            end_frame,
        );
    }

    if cli.frame.is_some() || !graph.animations.is_empty() {
        evaluate_at_frame(&mut graph, cli.frame.unwrap_or(0.0));
    }

    if cli.verbose {
        eprintln!(
            "umbra: {} nodes, {} materials",
            graph.nodes.len(),
            graph.materials.len()
        );
    }

    let camera_name = camera_name(&graph);

    let compiled = match compile(&graph) {
        Ok(c) => c,
        Err(errs) => {
            diags.extend(errs);
            return (1, report(cmd, &input, "error", 1, &diags, None, None));
        }
    };
    let scene_json = scene_json(&compiled, &camera_name);
    let status = status_of(&diags);

    if matches!(
        cli.command,
        Some(Commands::Check { .. } | Commands::Info { .. })
    ) {
        return (
            0,
            report(cmd, &input, status, 0, &diags, Some(scene_json), None),
        );
    }

    if let Some(Commands::Export { format, scene, .. }) = &cli.command {
        let fmt_lower = format.to_ascii_lowercase();
        let output = explicit_output
            .cloned()
            .unwrap_or_else(|| file.with_extension(&fmt_lower));
        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    let d = Diagnostic::error(
                        "IO002",
                        format!("cannot create output directory: {e}"),
                        Default::default(),
                    );
                    diags.push(d);
                    return (
                        3,
                        report(cmd, &input, "error", 3, &diags, Some(scene_json), None),
                    );
                }
            }
        }
        let out_str = output.to_string_lossy().to_string();
        let export_res = match fmt_lower.as_str() {
            "glb" => umbra_io::export_glb(&compiled, &out_str),
            "obj" => umbra_io::export_obj(&compiled, &out_str),
            "stl" => umbra_io::export_stl(&compiled, &out_str),
            "3mf" => umbra_io::export_3mf(&compiled, &out_str),
            "usda" | "usd" => umbra_io::export_usda(&compiled, &out_str),
            "usdc" => umbra_io::export_usdc(&compiled, &out_str),
            "ply" => umbra_io::export_ply(&compiled, &out_str),
            "fbx" => umbra_io::export_fbx(&compiled, &out_str),
            "abc" => umbra_io::export_alembic_cache(&compiled, &out_str),
            _ => Err(umbra_io::IoError(format!("unsupported format '{format}'"))),
        };
        if let Err(e) = export_res {
            let d = Diagnostic::error("IO003", e.to_string(), Default::default());
            diags.push(d);
            return (
                3,
                report(cmd, &input, "error", 3, &diags, Some(scene_json), None),
            );
        }
        let bytes = std::fs::read(&output).unwrap_or_default();
        let sha = umbra_io::sha256_hex(&bytes);
        let mut r = report(cmd, &input, status, 0, &diags, Some(scene_json), None);
        r["export"] = json!({
            "format": fmt_lower,
            "scene": *scene,
            "output": out_str,
            "output_sha256": sha,
            "bytes": bytes.len(),
        });
        return (0, r);
    }

    let backend_impl = select_backend(&compiled.render.backend);
    let start = Instant::now();
    let mut frame = match backend_impl.render(&compiled, &compiled.render) {
        Ok(f) => f,
        Err(e) => {
            let code = if backend_impl.name() == "cpu" || backend_impl.name() == "raster" {
                "RND002"
            } else {
                "RND003"
            };
            let d = Diagnostic::error(code, e.to_string(), Default::default());
            diags.push(d);
            return (
                4,
                report(cmd, &input, "error", 4, &diags, Some(scene_json), None),
            );
        }
    };
    if !cli.post_pass.is_empty() {
        let reg = PluginRegistry::default();
        for pass_name in &cli.post_pass {
            if let Err(msg) =
                reg.apply_post_pass(pass_name, &mut frame.rgb, frame.width, frame.height)
            {
                let d = Diagnostic::error("RND004", msg, Default::default());
                diags.push(d);
                return (
                    5,
                    report(cmd, &input, "error", 5, &diags, Some(scene_json), None),
                );
            }
        }
    }
    let duration_ms = start.elapsed().as_millis() as u64;

    let output = match explicit_output {
        Some(p) => p.clone(),
        None if cli.preview => PathBuf::from("preview.png"),
        None => match &compiled.render.output {
            Some(script_out) => {
                let p = Path::new(script_out);
                if p.is_absolute()
                    || p.components().any(|c| {
                        matches!(
                            c,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    })
                {
                    let d = Diagnostic::error(
                        "IO005",
                        format!("script output path '{script_out}' must be a relative path inside the working directory"),
                        Default::default(),
                    );
                    diags.push(d);
                    return (
                        1,
                        report(cmd, &input, "error", 1, &diags, Some(scene_json), None),
                    );
                }
                p.to_path_buf()
            }
            None => PathBuf::from("render.png"),
        },
    };
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                let d = Diagnostic::error(
                    "IO002",
                    format!("cannot create output directory: {e}"),
                    Default::default(),
                );
                diags.push(d);
                return (
                    3,
                    report(cmd, &input, "error", 3, &diags, Some(scene_json), None),
                );
            }
        }
    }
    let out_str = output.to_string_lossy().to_string();
    if let Err(e) = umbra_io::write_png_rgb(&out_str, frame.width, frame.height, &frame.rgb) {
        let d = Diagnostic::error("IO003", e.to_string(), Default::default());
        diags.push(d);
        return (
            3,
            report(cmd, &input, "error", 3, &diags, Some(scene_json), None),
        );
    }
    let sha = std::fs::read(&output)
        .map(|bytes| umbra_io::sha256_hex(&bytes))
        .unwrap_or_default();
    let render_json = json!({
        "backend": backend_impl.name(),
        "width": frame.width,
        "height": frame.height,
        "samples": compiled.render.samples,
        "seed": compiled.render.seed,
        "tonemap": tonemap_name(compiled.render.tonemap),
        "denoise": compiled.render.denoise,
        "frame": cli.frame.unwrap_or(0.0),
        "rays": frame.rays,
        "duration_ms": duration_ms,
        "output": out_str,
        "output_sha256": sha,
    });
    (
        0,
        report(
            cmd,
            &input,
            status,
            0,
            &diags,
            Some(scene_json),
            Some(render_json),
        ),
    )
}

const MAX_RENDER_FRAMES: u32 = 1000;

fn parse_frame_range(spec: &str) -> Result<(u32, u32), Diagnostic> {
    let Some((lhs, rhs)) = spec.split_once(':') else {
        return Err(Diagnostic::error(
            "SCN005",
            format!("invalid frame range '{spec}' (expected START:END, e.g. 0:120)"),
            Default::default(),
        ));
    };
    let start: u32 = lhs.trim().parse().map_err(|_| {
        Diagnostic::error(
            "SCN005",
            format!("invalid start frame in '{spec}'"),
            Default::default(),
        )
    })?;
    let end: u32 = rhs.trim().parse().map_err(|_| {
        Diagnostic::error(
            "SCN005",
            format!("invalid end frame in '{spec}'"),
            Default::default(),
        )
    })?;
    if start > end {
        return Err(Diagnostic::error(
            "SCN005",
            format!("invalid frame range {start}:{end} (start must be <= end)"),
            Default::default(),
        ));
    }
    let count = end.saturating_sub(start).saturating_add(1);
    if count > MAX_RENDER_FRAMES {
        return Err(Diagnostic::error(
            "SCN005",
            format!("frame range {start}:{end} ({count} frames) exceeds limit {MAX_RENDER_FRAMES}"),
            Default::default(),
        ));
    }
    Ok((start, end))
}

fn resolve_base_output(
    cli: &Cli,
    explicit_output: Option<&PathBuf>,
    script_output: Option<&str>,
) -> Result<PathBuf, Diagnostic> {
    if let Some(p) = explicit_output {
        return Ok(p.clone());
    }
    if cli.preview {
        return Ok(PathBuf::from("preview.png"));
    }
    match script_output {
        Some(script_out) => {
            let p = Path::new(script_out);
            if p.is_absolute()
                || p.components().any(|c| {
                    matches!(
                        c,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    )
                })
            {
                return Err(Diagnostic::error(
                    "IO005",
                    format!("script output path '{script_out}' must be a relative path inside the working directory"),
                    Default::default(),
                ));
            }
            Ok(p.to_path_buf())
        }
        None => Ok(PathBuf::from("render.png")),
    }
}

fn frame_output_path(base: &Path, frame_num: u32) -> PathBuf {
    let base_str = base.to_string_lossy();
    if base_str.contains("{frame}") {
        return PathBuf::from(base_str.replace("{frame}", &format!("{frame_num:04}")));
    }
    let stem = base
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "render".into());
    let ext = base
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "png".into());
    let file_name = format!("{stem}_{frame_num:04}.{ext}");
    match base.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_frame_sequence(
    cli: &Cli,
    cmd: &str,
    input: &str,
    graph: &mut SceneGraph,
    diags: &mut Vec<Diagnostic>,
    explicit_output: Option<&PathBuf>,
    start_frame: u32,
    end_frame: u32,
) -> (i32, Value) {
    let cam_name = camera_name(graph);
    let base_out = match resolve_base_output(cli, explicit_output, graph.render.output.as_deref()) {
        Ok(p) => p,
        Err(d) => {
            diags.push(d);
            return (1, report(cmd, input, "error", 1, diags, None, None));
        }
    };
    let mut frames_json = Vec::new();
    let mut first_scene_json = None;
    let mut first_out_str = String::new();
    let mut first_sha = String::new();
    let mut total_rays: u64 = 0;
    let total_start = Instant::now();
    let (mut width, mut height, mut samples, mut seed, mut tonemap, mut denoise) = (
        graph.render.width,
        graph.render.height,
        graph.render.samples,
        graph.render.seed,
        tonemap_name(graph.render.tonemap),
        graph.render.denoise,
    );

    for f in start_frame..=end_frame {
        evaluate_at_frame(graph, f as f32);
        let compiled = match compile(graph) {
            Ok(c) => c,
            Err(errs) => {
                diags.extend(errs);
                return (
                    1,
                    report(cmd, input, "error", 1, diags, first_scene_json, None),
                );
            }
        };
        if first_scene_json.is_none() {
            first_scene_json = Some(scene_json(&compiled, &cam_name));
            width = compiled.render.width;
            height = compiled.render.height;
            samples = compiled.render.samples;
            seed = compiled.render.seed;
            tonemap = tonemap_name(compiled.render.tonemap);
            denoise = compiled.render.denoise;
        }
        let backend_impl = select_backend(&compiled.render.backend);
        let frame_start = Instant::now();
        let frame = match backend_impl.render(&compiled, &compiled.render) {
            Ok(fb) => fb,
            Err(e) => {
                let code = if backend_impl.name() == "cpu" {
                    "RND002"
                } else {
                    "RND003"
                };
                diags.push(Diagnostic::error(code, e.to_string(), Default::default()));
                return (
                    4,
                    report(cmd, input, "error", 4, diags, first_scene_json, None),
                );
            }
        };
        let frame_ms = frame_start.elapsed().as_millis() as u64;
        total_rays = total_rays.saturating_add(frame.rays);

        let out_path = frame_output_path(&base_out, f);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    diags.push(Diagnostic::error(
                        "IO002",
                        format!("cannot create output directory: {e}"),
                        Default::default(),
                    ));
                    return (
                        3,
                        report(cmd, input, "error", 3, diags, first_scene_json, None),
                    );
                }
            }
        }
        let out_str = out_path.to_string_lossy().to_string();
        if let Err(e) = umbra_io::write_png_rgb(&out_str, frame.width, frame.height, &frame.rgb) {
            diags.push(Diagnostic::error(
                "IO003",
                e.to_string(),
                Default::default(),
            ));
            return (
                3,
                report(cmd, input, "error", 3, diags, first_scene_json, None),
            );
        }
        let sha = std::fs::read(&out_path)
            .map(|bytes| umbra_io::sha256_hex(&bytes))
            .unwrap_or_default();
        if f == start_frame {
            first_out_str = out_str.clone();
            first_sha = sha.clone();
        }
        frames_json.push(json!({
            "frame": f,
            "output": out_str,
            "output_sha256": sha,
            "rays": frame.rays,
            "duration_ms": frame_ms,
        }));
    }

    let status = status_of(diags);
    let seq_backend = select_backend(&graph.render.backend).name();
    let render_json = json!({
        "backend": seq_backend,
        "width": width,
        "height": height,
        "samples": samples,
        "seed": seed,
        "tonemap": tonemap,
        "denoise": denoise,
        "frame_range": [start_frame, end_frame],
        "frames": frames_json,
        "rays": total_rays,
        "duration_ms": total_start.elapsed().as_millis() as u64,
        "output": first_out_str,
        "output_sha256": first_sha,
    });
    (
        0,
        report(
            cmd,
            input,
            status,
            0,
            diags,
            first_scene_json,
            Some(render_json),
        ),
    )
}

fn select_backend(name: &str) -> &'static dyn RenderBackend {
    match name {
        "gpu" => &GpuPathTracer,
        "raster" => &SoftRasterBackend,
        "gpu-raster" => &GpuRasterPreview,
        _ => &CpuPathTracer,
    }
}

fn run_pack(file: &Path, explicit_output: Option<&PathBuf>) -> (i32, Value) {
    let input = file.to_string_lossy().to_string();
    let out = explicit_output
        .cloned()
        .unwrap_or_else(|| file.with_extension("upkg"));
    let out_str = out.to_string_lossy().to_string();
    match umbra_io::pack_scene(&input, &out_str) {
        Ok(pkg) => {
            let mut r = report("pack", &input, "ok", 0, &[], None, None);
            r["package"] = json!({
                "output": out_str,
                "bundle_sha256": pkg.bundle_sha256,
                "file_count": pkg.file_count,
                "bytes": pkg.bytes,
            });
            (0, r)
        }
        Err(e) => {
            let d = Diagnostic::error("IO003", e.to_string(), Default::default());
            (3, report("pack", &input, "error", 3, &[d], None, None))
        }
    }
}

fn run_batch(cli: &Cli, files: &[PathBuf], out_dir: &Path) -> (i32, Value) {
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        let d = Diagnostic::error(
            "IO002",
            format!("cannot create batch out_dir: {e}"),
            Default::default(),
        );
        return (3, report("batch", "-", "error", 3, &[d], None, None));
    }
    let mut results = Vec::new();
    let mut worst_code = 0i32;
    for f in files {
        let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("scene");
        let out_png = out_dir.join(format!("{stem}.png"));
        let sub_cli = Cli {
            command: Some(Commands::Render {
                file: f.clone(),
                output: Some(out_png.clone()),
            }),
            json: cli.json,
            verbose: cli.verbose,
            schema: false,
            force: cli.force,
            seed: cli.seed,
            samples: cli.samples,
            width: cli.width,
            height: cli.height,
            preview: cli.preview,
            backend: cli.backend.clone(),
            tonemap: cli.tonemap.clone(),
            denoise: cli.denoise,
            restir: cli.restir,
            frame: cli.frame,
            frames: None,
            post_pass: cli.post_pass.clone(),
        };
        let (code, rep) = run(&sub_cli);
        if code != 0 && worst_code == 0 {
            worst_code = code;
        }
        results.push(rep);
    }
    let status = if worst_code == 0 { "ok" } else { "error" };
    let mut agg = report(
        "batch",
        &out_dir.to_string_lossy(),
        status,
        worst_code,
        &[],
        None,
        None,
    );
    agg["batch"] = json!({
        "count": results.len(),
        "out_dir": out_dir.to_string_lossy(),
        "results": results,
    });
    (worst_code, agg)
}

fn apply_overrides(cli: &Cli, graph: &mut SceneGraph) {
    if cli.preview {
        graph.render.width = 480;
        graph.render.height = 270;
        graph.render.samples = 16;
    }
    if let Some(v) = cli.width {
        graph.render.width = v;
    }
    if let Some(v) = cli.height {
        graph.render.height = v;
    }
    if let Some(v) = cli.samples {
        graph.render.samples = v;
    }
    if let Some(v) = cli.seed {
        graph.render.seed = v;
    }
    if let Some(v) = &cli.backend {
        graph.render.backend = v.clone();
    }
    if let Some(v) = &cli.tonemap {
        if let Some(t) = Tonemap::from_name(v) {
            graph.render.tonemap = t;
        }
    }
    if cli.denoise {
        graph.render.denoise = true;
    }
    if cli.restir {
        graph.render.restir = true;
    }
}

fn print_human(source: &str, diags: &[Diagnostic]) {
    for d in diags {
        eprintln!("{}", d.render_human(source));
    }
}

fn diagnostics_json(diags: &[Diagnostic], input: &str) -> Vec<Value> {
    diags
        .iter()
        .map(|d| {
            let mut v = json!({
                "code": d.code,
                "severity": d.severity.to_string(),
                "message": d.message,
                "span": { "file": input, "line": d.span.line, "column": d.span.column },
            });
            if let Some(hint) = &d.hint {
                v["hint"] = json!(hint);
            }
            v
        })
        .collect()
}

fn status_of(diags: &[Diagnostic]) -> &'static str {
    if diags.iter().any(|d| d.severity == Severity::Error) {
        "error"
    } else if diags.iter().any(|d| d.severity == Severity::Warning) {
        "warning"
    } else {
        "ok"
    }
}

fn camera_name(graph: &SceneGraph) -> String {
    graph
        .active_camera
        .and_then(|i| graph.nodes.get(i))
        .map(|n| n.name.clone())
        .unwrap_or_else(|| "default".into())
}

fn arr(v: umbra_math::Vec3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn scene_json(scene: &CompiledScene, camera: &str) -> Value {
    let mut v = json!({
        "nodes": scene.stats.nodes,
        "triangles": scene.stats.triangles,
        "materials": scene.stats.materials,
        "lights": scene.stats.lights,
        "blas_count": scene.stats.blas_count,
        "tlas_instances": scene.stats.tlas_instances,
        "camera": camera,
    });
    if let Some((min, max)) = scene.stats.bounds {
        v["bounds"] = json!({ "min": min, "max": max });
    } else {
        v["bounds"] = json!({ "min": arr(scene.bounds.min), "max": arr(scene.bounds.max) });
    }
    v
}

fn tonemap_name(t: Tonemap) -> &'static str {
    match t {
        Tonemap::Agx => "agx",
        Tonemap::Aces => "aces",
        Tonemap::None => "none",
    }
}

fn report(
    command: &str,
    input: &str,
    status: &str,
    exit_code: i32,
    diags: &[Diagnostic],
    scene: Option<Value>,
    render: Option<Value>,
) -> Value {
    let mut v = json!({
        "schema": SCHEMA,
        "command": command,
        "engine_version": env!("CARGO_PKG_VERSION"),
        "status": status,
        "exit_code": exit_code,
        "input": input,
        "diagnostics": diagnostics_json(diags, input),
    });
    if let Some(s) = scene {
        v["scene"] = s;
    }
    if let Some(r) = render {
        v["render"] = r;
    }
    v
}

struct WorkspaceAssetLoader {
    base_dir: PathBuf,
}

impl WorkspaceAssetLoader {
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

impl AssetLoader for WorkspaceAssetLoader {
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
