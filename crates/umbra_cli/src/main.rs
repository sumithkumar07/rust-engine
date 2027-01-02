#![forbid(unsafe_code)]

mod mcp;
mod report;
mod worker;

use std::path::{Component, Path, PathBuf};

use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use umbra::{
    dsl_spec_text, Backend, Diagnostic, ExportFormat, QualityPreset, RenderOptions, SceneOptions,
    SeedMode, Span, Tonemap,
};

use report::{
    check_report_scene_json, description_json, err_to_report, quality_json, report, scene_json,
    status_of, tonemap_name, SCHEMA,
};

#[derive(Parser)]
#[command(
    name = "umbra",
    version,
    about = "Headless-first 3D engine and CPU path tracer for AI agents",
    long_about = "Headless-first deterministic 3D engine and path tracer for AI agents.\n\nDocs: docs/CLI.md",
    subcommand_required = false,
    arg_required_else_help = false
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
    /// Emit structured JSON report (`umbra/report/v1`) on stdout
    #[arg(long, global = true)]
    json: bool,
    /// Print additional diagnostic and timing details
    #[arg(long, global = true)]
    verbose: bool,
    /// Print the CLI report schema version (`umbra/report/v1`) and exit 0
    #[arg(long, global = true)]
    schema: bool,
    /// Continue past validation errors (still exits non-zero on parse/I/O/compile failures)
    #[arg(long, global = true)]
    force: bool,
    /// Deterministic RNG seed override
    #[arg(long, global = true)]
    seed: Option<u64>,
    /// Path-traced samples per pixel override
    #[arg(long, global = true)]
    samples: Option<u32>,
    /// Render width in pixels override
    #[arg(long, global = true)]
    width: Option<u32>,
    /// Render height in pixels override
    #[arg(long, global = true)]
    height: Option<u32>,
    /// Fast preview preset (480x270 at 16 samples/pixel, outputs preview.png by default)
    #[arg(long, global = true)]
    preview: bool,
    /// Render quality preset: preview (480x270/16spp), draft (960x540/32spp), final (1280x720/128spp); all denoised, explicit --width/--height/--samples override
    #[arg(long, global = true)]
    quality: Option<String>,
    /// Sequence seed strategy: temporal (default, uncorrelated noise) or stable (same seed every frame, no boiling)
    #[arg(long = "seed-mode", global = true)]
    seed_mode: Option<String>,
    /// Render backend: cpu, gpu, raster, or gpu-raster
    #[arg(long, global = true)]
    backend: Option<String>,
    /// Tone mapper: agx, aces, or none
    #[arg(long, global = true)]
    tonemap: Option<String>,
    /// Enable À-Trous edge-preserving denoiser on CPU renders
    #[arg(long, global = true)]
    denoise: bool,
    /// Enable embedded neural denoiser (UmbraMicroNet 1x, <1.5 MB weights; GPU when available, CPU inference otherwise — slower)
    #[arg(long, global = true)]
    neural: bool,
    /// Neural super-resolution factor: 1 = native, 2 = half-res trace + 2x upscale (implies --neural)
    #[arg(long, global = true, value_name = "1|2")]
    upscale: Option<u32>,
    /// Enable weighted reservoir importance sampling (RIS) on CPU path tracer
    #[arg(long, global = true)]
    restir: bool,
    /// Evaluate scene animations at a single frame number
    #[arg(long, global = true)]
    frame: Option<f32>,
    /// Render an inclusive animation range `START:END` to sequential PNG frames
    #[arg(long, global = true)]
    frames: Option<String>,
    /// Render a single contact-sheet storyboard PNG with `COUNT` evenly sampled frames (requires `--frames`)
    #[arg(long, global = true, value_name = "COUNT")]
    storyboard: Option<u32>,
    /// Apply a built-in post-render plugin pass (repeatable: bloom, vignette)
    #[arg(long = "post-pass", global = true)]
    post_pass: Vec<String>,
    /// Enforce strict spatial, camera visibility, and render telemetry oracle checks (exits 1 on violation)
    #[arg(long, global = true)]
    strict: bool,
    /// Exposure offset in stops (EV) applied before tone mapping
    #[arg(long, allow_hyphen_values = true, global = true)]
    exposure: Option<f32>,
    /// Motion-blur shutter duration in frames (0.0..=1.0; e.g. 0.5 = 180-degree shutter)
    #[arg(long, global = true)]
    shutter: Option<f32>,
    /// Frame rate for `.mp4` sequence video encoding (`render --frames A:B -o out.mp4`)
    #[arg(long, global = true)]
    fps: Option<u32>,
    /// Movie: reuse existing valid frame PNGs instead of re-rendering them (resume an interrupted render)
    #[arg(long, global = true)]
    resume: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Print a compact (<900-token) live DSL and CLI specification for AI agents
    Spec,
    /// Parse, evaluate, and validate a scene; print diagnostics and spatial/visibility audit, never render
    Check {
        /// Path to the `.umbra` scene script
        file: PathBuf,
    },
    /// Validate, then render a still image or frame sequence (PNG)
    Render {
        /// Path to the `.umbra` scene script
        file: PathBuf,
        /// Output PNG path (or template with `{frame}` when using `--frames`)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Summarize scene stats (nodes, triangles, lights, materials, camera) without rendering
    Info {
        /// Path to the `.umbra` scene script
        file: PathBuf,
    },
    /// Compile the scene and write an interchange file (`usdc`/`abc` are Umbra-specific container subsets)
    Export {
        /// Path to the `.umbra` scene script
        file: PathBuf,
        /// Target format: glb, obj, stl, 3mf, usda, usdc, ply, fbx, or abc
        #[arg(long, default_value = "glb")]
        format: String,
        /// Output file path
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Record whole-scene mode in the JSON report metadata
        #[arg(long)]
        scene: bool,
    },
    /// Bundle the script and its referenced assets into a `.upkg` with a SHA-256 manifest
    Pack {
        /// Path to the `.umbra` scene script
        file: PathBuf,
        /// Output `.upkg` archive path
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Deterministically render multiple scenes into an output directory
    Batch {
        /// Scene files to render sequentially
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Output directory for batch PNG files
        #[arg(short = 'o', long, default_value = "batch_out")]
        out_dir: PathBuf,
    },
    /// Render a `.movie` file (shots + dialogue) to MP4 with burned-in subtitles and audio (needs ffmpeg)
    Movie {
        /// Path to the `.movie` file
        file: PathBuf,
        /// Output `.mp4` path (sidecar `.srt` written beside it)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Start stdio JSON-RPC 2.0 MCP server with seven tools and frame-job progress/cancellation
    Mcp,
    /// Start persistent JSON-lines worker keeping GPU device and pipelines resident across requests
    Worker,
}

impl Cli {
    fn command_name(&self) -> &'static str {
        match &self.command {
            Some(Commands::Spec) => "spec",
            Some(Commands::Check { .. }) => "check",
            Some(Commands::Render { .. }) => "render",
            Some(Commands::Info { .. }) => "info",
            Some(Commands::Export { .. }) => "export",
            Some(Commands::Pack { .. }) => "pack",
            Some(Commands::Batch { .. }) => "batch",
            Some(Commands::Mcp) => "mcp",
            Some(Commands::Worker) => "worker",
            Some(Commands::Movie { .. }) => "movie",
            None => "-",
        }
    }
}

fn print_json_misuse(message: &str, exit_code: i32) -> ! {
    let d = Diagnostic::error("SCN005", message.to_string(), Span::default())
        .with_hint("run `umbra --help` for usage, or `umbra spec --json` for the agent spec");
    println!("{}", report("-", "-", "error", exit_code, &[d], None, None));
    std::process::exit(exit_code);
}

fn main() {
    // `--json` contract: stdout is exactly one JSON report object, even
    // for CLI misuse (bad flags, missing command, --help/--version).
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let json_requested = argv.iter().any(|a| a == "--json");
    let cli = match Cli::try_parse_from(&argv) {
        Ok(cli) => cli,
        Err(err) => {
            use clap::error::ErrorKind;
            let exit_code = match err.kind() {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => 0,
                _ => 2,
            };
            if json_requested {
                // Strip ANSI / keep first line summary for the diagnostic.
                let rendered = err.render().to_string();
                let summary = rendered
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("invalid command line")
                    .trim()
                    .to_string();
                print_json_misuse(&summary, exit_code);
            }
            err.exit();
        }
    };
    if cli.schema {
        if cli.json {
            println!("{}", json!({ "schema": SCHEMA }));
        } else {
            println!("{SCHEMA}");
        }
        std::process::exit(0);
    }
    if cli.command.is_none() {
        if cli.json {
            print_json_misuse("no command given", 5);
        }
        use clap::CommandFactory;
        Cli::command().print_help().ok();
        eprintln!();
        std::process::exit(5);
    }
    if matches!(cli.command, Some(Commands::Spec)) {
        let spec = dsl_spec_text();
        if cli.json {
            let words = spec.split_whitespace().count();
            println!(
                "{}",
                json!({
                    "schema": "umbra/spec/v1",
                    "tokens_est": (words * 4) / 3,
                    "spec": spec,
                })
            );
        } else {
            print!("{spec}");
        }
        std::process::exit(0);
    }
    if matches!(cli.command, Some(Commands::Mcp)) {
        std::process::exit(mcp::run_mcp_stdio());
    }
    if matches!(cli.command, Some(Commands::Worker)) {
        std::process::exit(worker::run_worker_stdio());
    }
    let (exit_code, report_val) = run(&cli);
    if cli.json {
        println!(
            "{}",
            serde_json::to_string(&report_val).unwrap_or_else(|_| "{}".into())
        );
    } else if let Some(diags) = report_val.get("diagnostics").and_then(Value::as_array) {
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
            if let Some(out) = report_val
                .get("render")
                .and_then(|r| r.get("output"))
                .and_then(Value::as_str)
                .or_else(|| {
                    report_val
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
    // main() handles None/Spec/Mcp/Worker; stay panic-free if called otherwise.
    let Some(command) = cli.command.as_ref() else {
        let d = Diagnostic::error("SCN005", "no subcommand given", Span::default());
        return (5, report("-", "-", "error", 5, &[d], None, None));
    };
    match command {
        Commands::Pack { file, output } => return run_pack(file, output.as_ref()),
        Commands::Batch { files, out_dir } => return run_batch(cli, files, out_dir),
        Commands::Movie { file, output } => return run_movie(cli, file, output.as_ref()),
        _ => {}
    }
    let (file, explicit_output) = match command {
        Commands::Check { file } => (file, None),
        Commands::Render { file, output } => (file, output.as_ref()),
        Commands::Info { file } => (file, None),
        Commands::Export { file, output, .. } => (file, output.as_ref()),
        Commands::Spec
        | Commands::Mcp
        | Commands::Worker
        | Commands::Pack { .. }
        | Commands::Batch { .. }
        | Commands::Movie { .. } => {
            let d = Diagnostic::error(
                "SCN005",
                "subcommand does not take a scene file here",
                Span::default(),
            );
            return (
                5,
                report(cli.command_name(), "-", "error", 5, &[d], None, None),
            );
        }
    };
    let input = file.to_string_lossy().to_string();
    let cmd = cli.command_name();

    if cli.frame.is_some() && cli.frames.is_some() {
        let d = Diagnostic::error(
            "SCN005",
            "cannot combine --frame and --frames in the same invocation",
            Span::default(),
        );
        return (5, report(cmd, &input, "error", 5, &[d], None, None));
    }
    if let Some(f) = cli.frame {
        if !f.is_finite() {
            let d = Diagnostic::error("SCN005", "frame value must be finite", Span::default());
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
    }
    if let Some(ev) = cli.exposure {
        if !ev.is_finite() {
            let d = Diagnostic::error("SCN005", "exposure value must be finite", Span::default());
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
    }
    if let Some(sh) = cli.shutter {
        if !sh.is_finite() || !(0.0..=1.0).contains(&sh) {
            let d = Diagnostic::error("SCN005", "shutter must be in 0.0..=1.0", Span::default());
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
    }
    if let Some(fps) = cli.fps {
        if !(1..=120).contains(&fps) {
            let d = Diagnostic::error("SCN005", "fps must be in 1..=120", Span::default());
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
    }
    if let Some(u) = cli.upscale {
        if u != 1 && u != 2 {
            let d = Diagnostic::error("SCN005", "upscale must be 1 or 2", Span::default());
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
    }
    if let Some(count) = cli.storyboard {
        if cli.frames.is_none() {
            let d = Diagnostic::error(
                "SCN005",
                "--storyboard requires --frames START:END",
                Span::default(),
            );
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
        if !(1..=64).contains(&count) {
            let d = Diagnostic::error(
                "SCN005",
                format!("--storyboard count {count} must be in 1..=64"),
                Span::default(),
            );
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        }
    }
    let frame_range = match &cli.frames {
        Some(spec) => {
            if !matches!(cli.command, Some(Commands::Render { .. })) {
                let d = Diagnostic::error(
                    "SCN005",
                    "--frames is only supported with the 'render' subcommand",
                    Span::default(),
                );
                return (5, report(cmd, &input, "error", 5, &[d], None, None));
            }
            match parse_frame_range(spec) {
                Ok(r) => Some(r),
                Err(d) => return (5, report(cmd, &input, "error", 5, &[d], None, None)),
            }
        }
        None => None,
    };

    let export_fmt = if let Some(Commands::Export { format, .. }) = &cli.command {
        match ExportFormat::from_name(format) {
            Some(fmt) => Some(fmt),
            None => {
                let d = Diagnostic::error(
                    "IO004",
                    format!("unsupported export format '{format}'"),
                    Span::default(),
                )
                .with_hint("supported formats: glb, obj, stl, 3mf, usda, usdc, ply, fbx, abc");
                return (5, report(cmd, &input, "error", 5, &[d], None, None));
            }
        }
    } else {
        None
    };

    let backend_opt = if let Some(b) = &cli.backend {
        match Backend::from_name(b) {
            Some(bk) => Some(bk),
            None => {
                let d = Diagnostic::error(
                    "RND001",
                    format!("unsupported backend '{b}' (expected cpu, gpu, raster, gpu-raster)"),
                    Span::default(),
                );
                return (5, report(cmd, &input, "error", 5, &[d], None, None));
            }
        }
    } else {
        None
    };

    let quality_opt = if let Some(q) = &cli.quality {
        match QualityPreset::from_name(q) {
            Some(p) => Some(p),
            None => {
                let d = Diagnostic::error(
                    "RND001",
                    format!("unknown quality preset '{q}' (expected preview, draft, final)"),
                    Span::default(),
                );
                return (5, report(cmd, &input, "error", 5, &[d], None, None));
            }
        }
    } else {
        None
    };
    let seed_mode_opt = if let Some(m) = &cli.seed_mode {
        match SeedMode::from_name(m) {
            Some(v) => v,
            None => {
                let d = Diagnostic::error(
                    "RND001",
                    format!("unknown seed mode '{m}' (expected temporal, stable)"),
                    Span::default(),
                );
                return (5, report(cmd, &input, "error", 5, &[d], None, None));
            }
        }
    } else {
        SeedMode::default()
    };
    let tonemap_opt = if let Some(t) = &cli.tonemap {
        match Tonemap::from_name(t) {
            Some(tm) => Some(tm),
            None => {
                let d = Diagnostic::error(
                    "SCN099",
                    format!("unknown tonemap '{t}' (expected agx, aces, none)"),
                    Span::default(),
                );
                return (5, report(cmd, &input, "error", 5, &[d], None, None));
            }
        }
    } else {
        None
    };

    let source = match umbra::read_script_file(file) {
        Ok(s) => s,
        Err(e) => return err_to_report(cmd, &input, &e),
    };
    let opts = SceneOptions {
        base_dir: Some(umbra::script_base_dir(file)),
        frame: cli.frame,
        force: cli.force,
        strict: cli.strict,
    };
    let render_opts = RenderOptions {
        width: cli.width,
        height: cli.height,
        samples: cli.samples,
        seed: cli.seed,
        backend: backend_opt,
        tonemap: tonemap_opt,
        exposure: cli.exposure,
        shutter: cli.shutter,
        fps: cli.fps,
        preview: cli.preview,
        denoise: cli.denoise,
        neural: cli.neural || cli.upscale == Some(2),
        upscale: cli.upscale,
        restir: cli.restir,
        post_passes: cli.post_pass.clone(),
        quality: quality_opt,
        seed_mode: seed_mode_opt,
    };

    if let Some((start_frame, end_frame)) = frame_range {
        if let Some(tile_count) = cli.storyboard {
            let out_path = if explicit_output.is_none() && !cli.preview {
                PathBuf::from("storyboard.png")
            } else {
                match resolve_base_output(cli, explicit_output, None) {
                    Ok(p) => p,
                    Err(d) => return (1, report(cmd, &input, "error", 1, &[d], None, None)),
                }
            };
            return match umbra::render_storyboard(
                &source,
                &opts,
                &render_opts,
                start_frame..=end_frame,
                tile_count,
                &out_path,
            ) {
                Ok(sb) => {
                    let st = status_of(&sb.diagnostics);
                    let sc = check_report_scene_json(&sb.first_scene);
                    let tiles_v: Vec<Value> = sb
                        .tiles
                        .iter()
                        .map(|t| {
                            json!({
                                "frame": t.frame,
                                "rays": t.rays,
                                "duration_ms": t.duration_ms,
                            })
                        })
                        .collect();
                    let rj = json!({
                        "backend": sb.backend,
                        "width": sb.width,
                        "height": sb.height,
                        "tile_width": sb.tile_width,
                        "tile_height": sb.tile_height,
                        "columns": sb.columns,
                        "rows": sb.rows,
                        "samples": sb.samples,
                        "seed": sb.seed,
                        "tonemap": tonemap_name(sb.tonemap),
                        "exposure": sb.exposure,
                        "denoise": sb.denoise,
                        "neural": sb.neural,
                        "upscale": sb.upscale,
                        "frame_range": [start_frame, end_frame],
                        "tiles": tiles_v,
                        "rays": sb.total_rays,
                        "duration_ms": sb.total_duration_ms,
                        "output": sb.output.to_string_lossy(),
                        "output_sha256": sb.sha256,
                    });
                    (
                        0,
                        report(cmd, &input, st, 0, &sb.diagnostics, Some(sc), Some(rj)),
                    )
                }
                Err(e) => err_to_report(cmd, &input, &e),
            };
        }
        let base_out = match resolve_base_output(cli, explicit_output, None) {
            Ok(p) => p,
            Err(d) => return (1, report(cmd, &input, "error", 1, &[d], None, None)),
        };
        return match umbra::render_frames(
            &source,
            &opts,
            &render_opts,
            start_frame..=end_frame,
            &base_out,
        ) {
            Ok(seq) => {
                let st = status_of(&seq.diagnostics);
                let sc = check_report_scene_json(&seq.first_scene);
                let frames_v: Vec<Value> = seq
                    .frames
                    .iter()
                    .map(|f| {
                        json!({
                            "frame": f.frame,
                            "output": f.output.to_string_lossy(),
                            "output_sha256": f.sha256,
                            "rays": f.rays,
                            "duration_ms": f.duration_ms,
                        })
                    })
                    .collect();
                let first_out = seq
                    .frames
                    .first()
                    .map(|f| f.output.to_string_lossy().to_string())
                    .unwrap_or_default();
                let first_sha = seq
                    .frames
                    .first()
                    .map(|f| f.sha256.clone())
                    .unwrap_or_default();
                let mut rj = json!({
                    "backend": seq.backend,
                    "width": seq.width,
                    "height": seq.height,
                    "samples": seq.samples,
                    "seed": seq.seed,
                    "tonemap": tonemap_name(seq.tonemap),
                    "exposure": seq.exposure,
                    "shutter": seq.shutter,
                    "fps": seq.fps,
                    "denoise": seq.denoise,
                    "neural": seq.neural,
                    "upscale": seq.upscale,
                    "frame_range": [start_frame, end_frame],
                    "frames": frames_v,
                    "rays": seq.total_rays,
                    "duration_ms": seq.total_duration_ms,
                    "output": seq
                        .video_output
                        .as_ref()
                        .or(seq.audio_output.as_ref())
                        .map(|p| p.to_string_lossy().to_string())
                        .unwrap_or(first_out),
                    "output_sha256": seq
                        .video_sha256
                        .clone()
                        .or_else(|| seq.audio_sha256.clone())
                        .unwrap_or(first_sha),
                });
                if let Some(vp) = &seq.video_output {
                    rj["video_output"] = json!(vp.to_string_lossy());
                }
                if let Some(vs) = &seq.video_sha256 {
                    rj["video_sha256"] = json!(vs);
                }
                if let Some(ap) = &seq.audio_output {
                    rj["audio_output"] = json!(ap.to_string_lossy());
                }
                if let Some(asha) = &seq.audio_sha256 {
                    rj["audio_sha256"] = json!(asha);
                }
                if let Some(lufs) = seq.audio_lufs {
                    rj["audio_lufs"] = json!((lufs * 100.0).round() / 100.0);
                }
                if let Some(pk) = seq.audio_peak_db {
                    rj["audio_peak_db"] = json!((pk * 100.0).round() / 100.0);
                }
                (
                    0,
                    report(cmd, &input, st, 0, &seq.diagnostics, Some(sc), Some(rj)),
                )
            }
            Err(e) => err_to_report(cmd, &input, &e),
        };
    }

    if matches!(
        cli.command,
        Some(Commands::Check { .. } | Commands::Info { .. })
    ) {
        return match umbra::check(&source, &opts) {
            Ok(rep) => {
                if cli.verbose {
                    eprintln!(
                        "umbra: {} nodes, {} materials",
                        rep.compiled.stats.nodes, rep.compiled.stats.materials
                    );
                }
                let st = status_of(&rep.diagnostics);
                let sc = check_report_scene_json(&rep);
                (
                    0,
                    report(cmd, &input, st, 0, &rep.diagnostics, Some(sc), None),
                )
            }
            Err(e) => err_to_report(cmd, &input, &e),
        };
    }

    if let Some(Commands::Export { scene, .. }) = &cli.command {
        let Some(fmt) = export_fmt else {
            let d = Diagnostic::error("IO004", "missing export format", Span::default());
            return (5, report(cmd, &input, "error", 5, &[d], None, None));
        };
        let output = explicit_output
            .cloned()
            .unwrap_or_else(|| file.with_extension(fmt.as_str()));
        return match umbra::export(&source, &opts, fmt, &output) {
            Ok(res) => {
                let st = status_of(&res.diagnostics);
                let sc = scene_json(&res.compiled, &res.camera_name, &res.audit);
                let mut rep = report(cmd, &input, st, 0, &res.diagnostics, Some(sc), None);
                rep["export"] = json!({
                    "format": res.format,
                    "scene": *scene,
                    "output": res.output.to_string_lossy(),
                    "output_sha256": res.sha256,
                    "bytes": res.bytes,
                });
                (0, rep)
            }
            Err(e) => err_to_report(cmd, &input, &e),
        };
    }

    // Single-render WAV: `render scene.umbra -o mix.wav` mixes the
    // full scene audio timeline (no image rendered).
    if let Some(out) = explicit_output {
        if out
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            return match umbra::render_audio(&source, &opts, &render_opts, out) {
                Ok(seq) => {
                    let st = status_of(&seq.diagnostics);
                    let sc = check_report_scene_json(&seq.first_scene);
                    let mut rj = json!({
                        "backend": seq.backend,
                        "width": seq.width,
                        "height": seq.height,
                        "samples": seq.samples,
                        "fps": seq.fps,
                        "duration_ms": seq.total_duration_ms,
                        "output": out.to_string_lossy(),
                        "output_sha256": seq.audio_sha256.clone().unwrap_or_default(),
                        "audio_output": out.to_string_lossy(),
                    });
                    if let Some(lufs) = seq.audio_lufs {
                        rj["audio_lufs"] = json!((lufs * 100.0).round() / 100.0);
                    }
                    if let Some(pk) = seq.audio_peak_db {
                        rj["audio_peak_db"] = json!((pk * 100.0).round() / 100.0);
                    }
                    (
                        0,
                        report(cmd, &input, st, 0, &seq.diagnostics, Some(sc), Some(rj)),
                    )
                }
                Err(e) => err_to_report(cmd, &input, &e),
            };
        }
    }

    let rendered = match umbra::render(&source, &opts, &render_opts) {
        Ok(r) => r,
        Err(e) => return err_to_report(cmd, &input, &e),
    };
    let output = match resolve_base_output(
        cli,
        explicit_output,
        rendered.compiled.render.output.as_deref(),
    ) {
        Ok(p) => p,
        Err(d) => {
            let mut diags = rendered.diagnostics.clone();
            diags.push(d);
            let sc = scene_json(&rendered.compiled, &rendered.camera_name, &rendered.audit);
            return (1, report(cmd, &input, "error", 1, &diags, Some(sc), None));
        }
    };
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                let mut diags = rendered.diagnostics.clone();
                diags.push(Diagnostic::error(
                    "IO002",
                    format!("cannot create output directory: {e}"),
                    Span::default(),
                ));
                let sc = scene_json(&rendered.compiled, &rendered.camera_name, &rendered.audit);
                return (3, report(cmd, &input, "error", 3, &diags, Some(sc), None));
            }
        }
    }
    let out_str = output.to_string_lossy().to_string();
    if let Err(e) = umbra::write_png_rgb(
        &out_str,
        rendered.framebuffer.width,
        rendered.framebuffer.height,
        &rendered.framebuffer.rgb,
    ) {
        let mut diags = rendered.diagnostics.clone();
        diags.push(Diagnostic::error("IO003", e.to_string(), Span::default()));
        let sc = scene_json(&rendered.compiled, &rendered.camera_name, &rendered.audit);
        return (3, report(cmd, &input, "error", 3, &diags, Some(sc), None));
    }
    let sha = std::fs::read(&output)
        .map(|bytes| umbra::sha256_hex(&bytes))
        .unwrap_or_default();
    let sc = scene_json(&rendered.compiled, &rendered.camera_name, &rendered.audit);
    let rj = json!({
        "backend": rendered.backend,
        "width": rendered.framebuffer.width,
        "height": rendered.framebuffer.height,
        "samples": rendered.compiled.render.samples,
        "seed": rendered.compiled.render.seed,
        "tonemap": tonemap_name(rendered.compiled.render.tonemap),
        "exposure": rendered.compiled.render.exposure,
        "denoise": rendered.compiled.render.denoise,
        "neural": rendered.compiled.render.neural,
        "upscale": rendered.compiled.render.upscale,
        "frame": cli.frame.unwrap_or(0.0),
        "rays": rendered.framebuffer.rays,
        "duration_ms": rendered.duration_ms,
        "output": out_str,
        "output_sha256": sha,
        "quality": quality_json(&rendered.quality),
        "description": description_json(&rendered.description),
    });
    let st = status_of(&rendered.diagnostics);
    (
        0,
        report(
            cmd,
            &input,
            st,
            0,
            &rendered.diagnostics,
            Some(sc),
            Some(rj),
        ),
    )
}

const MAX_RENDER_FRAMES: u32 = 1000;

fn parse_frame_range(spec: &str) -> Result<(u32, u32), Diagnostic> {
    let Some((lhs, rhs)) = spec.split_once(':') else {
        return Err(Diagnostic::error(
            "SCN005",
            format!("invalid frame range '{spec}' (expected START:END, e.g. 0:120)"),
            Span::default(),
        ));
    };
    let start: u32 = lhs.trim().parse().map_err(|_| {
        Diagnostic::error(
            "SCN005",
            format!("invalid start frame in '{spec}'"),
            Span::default(),
        )
    })?;
    let end: u32 = rhs.trim().parse().map_err(|_| {
        Diagnostic::error(
            "SCN005",
            format!("invalid end frame in '{spec}'"),
            Span::default(),
        )
    })?;
    if start > end {
        return Err(Diagnostic::error(
            "SCN005",
            format!("invalid frame range {start}:{end} (start must be <= end)"),
            Span::default(),
        ));
    }
    let count = end.saturating_sub(start).saturating_add(1);
    if count > MAX_RENDER_FRAMES {
        return Err(Diagnostic::error(
            "SCN005",
            format!("frame range {start}:{end} ({count} frames) exceeds limit {MAX_RENDER_FRAMES}"),
            Span::default(),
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
                    Span::default(),
                ));
            }
            Ok(p.to_path_buf())
        }
        None => Ok(PathBuf::from("render.png")),
    }
}

fn run_pack(file: &Path, explicit_output: Option<&PathBuf>) -> (i32, Value) {
    let input = file.to_string_lossy().to_string();
    let out = explicit_output
        .cloned()
        .unwrap_or_else(|| file.with_extension("upkg"));
    match umbra::pack(file, &out) {
        Ok(pkg) => {
            let mut r = report("pack", &input, "ok", 0, &[], None, None);
            r["package"] = json!({
                "output": out.to_string_lossy(),
                "bundle_sha256": pkg.bundle_sha256,
                "file_count": pkg.file_count,
                "bytes": pkg.bytes,
            });
            (0, r)
        }
        Err(e) => err_to_report("pack", &input, &e),
    }
}

fn run_batch(cli: &Cli, files: &[PathBuf], out_dir: &Path) -> (i32, Value) {
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        let d = Diagnostic::error(
            "IO002",
            format!("cannot create batch out_dir: {e}"),
            Span::default(),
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
                output: Some(out_png),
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
            quality: cli.quality.clone(),
            seed_mode: cli.seed_mode.clone(),
            backend: cli.backend.clone(),
            tonemap: cli.tonemap.clone(),
            denoise: cli.denoise,
            neural: cli.neural,
            upscale: cli.upscale,
            restir: cli.restir,
            frame: cli.frame,
            frames: None,
            storyboard: None,
            post_pass: cli.post_pass.clone(),
            strict: cli.strict,
            exposure: cli.exposure,
            shutter: cli.shutter,
            fps: cli.fps,
            resume: false,
        };
        let (code, rep) = run(&sub_cli);
        if code != 0 && worst_code == 0 {
            worst_code = code;
        }
        results.push(rep);
    }
    let mut agg = report(
        "batch",
        &out_dir.to_string_lossy(),
        if worst_code == 0 { "ok" } else { "error" },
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

fn run_movie(cli: &Cli, file: &Path, explicit_output: Option<&PathBuf>) -> (i32, Value) {
    let input = file.to_string_lossy().to_string();
    let out = explicit_output
        .cloned()
        .unwrap_or_else(|| file.with_extension("mp4"));
    let opts = SceneOptions {
        force: cli.force,
        strict: cli.strict,
        ..Default::default()
    };
    let render_opts = RenderOptions {
        width: cli.width,
        height: cli.height,
        samples: cli.samples,
        seed: cli.seed,
        backend: cli.backend.as_deref().and_then(Backend::from_name),
        denoise: true,
        neural: cli.neural || cli.upscale == Some(2),
        upscale: cli.upscale,
        quality: cli.quality.as_deref().and_then(QualityPreset::from_name),
        seed_mode: cli
            .seed_mode
            .as_deref()
            .and_then(SeedMode::from_name)
            .unwrap_or_default(),
        ..Default::default()
    };
    let json_mode = cli.json;
    let movie_opts = umbra::MovieRenderOptions {
        resume: cli.resume,
        progress: Some(std::sync::Arc::new(move |p: &umbra::MovieProgress| {
            // Progress goes to stderr so stdout stays exactly one
            // JSON report in --json mode (structured progress lines).
            if json_mode {
                eprintln!(
                    "{}",
                    json!({
                        "schema": "umbra/progress/v1",
                        "shot_index": p.shot_index,
                        "shot": p.shot_name,
                        "scene_frame": p.scene_frame,
                        "frames_done": p.frames_done,
                        "total_frames": p.total_frames,
                        "elapsed_ms": p.elapsed_ms,
                        "resumed": p.resumed,
                    })
                );
            } else {
                eprintln!(
                    "movie: shot '{}' frame {} ({}/{} frames, {:.1}s{})",
                    p.shot_name,
                    p.scene_frame,
                    p.frames_done,
                    p.total_frames,
                    p.elapsed_ms as f64 / 1000.0,
                    if p.resumed { ", resumed" } else { "" }
                );
            }
        })),
        ..Default::default()
    };
    match umbra::render_movie_dsl_with_options(file, &out, &opts, &render_opts, &movie_opts) {
        Ok(m) => {
            let mut r = report("movie", &input, "ok", 0, &[], None, None);
            r["movie"] = json!({
                "title": m.title,
                "output": out.to_string_lossy(),
                "subtitles": out.with_extension("srt").to_string_lossy(),
                "manifest": m.manifest_path.to_string_lossy(),
                "fps": m.fps,
                "total_frames": m.total_frames,
                "duration_seconds": m.duration_seconds,
                "dialogue_lines": m.dialogue.len(),
                "resumed_frames": m.resumed_frames,
                "audio_lufs": m.audio_lufs.map(|v| (v * 100.0).round() / 100.0),
                "audio_peak_db": m.audio_peak_db.map(|v| (v * 100.0).round() / 100.0),
                "shots": m.shots.iter().map(|s| json!({
                    "name": s.name, "first_frame": s.first_frame,
                    "frame_count": s.frames.len(), "duration_ms": s.duration_ms,
                })).collect::<Vec<_>>(),
            });
            (0, r)
        }
        Err(e) => err_to_report("movie", &input, &e),
    }
}
