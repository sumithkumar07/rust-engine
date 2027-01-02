use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use umbra::{Backend, Diagnostic, ExportFormat, RenderOptions, SceneOptions, Span, Tonemap};

use crate::report::{
    check_report_scene_json, description_json, err_to_report, quality_json, report, status_of,
    tonemap_name,
};

pub fn run_worker_stdio() -> i32 {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let d = Diagnostic::error(
                    "DSL002",
                    format!("invalid worker JSON request: {e}"),
                    Span::default(),
                );
                let _ = writeln!(
                    stdout,
                    "{}",
                    report("worker", "-", "error", 5, &[d], None, None)
                );
                let _ = stdout.flush();
                continue;
            }
        };
        let cmd = req.get("cmd").and_then(Value::as_str).unwrap_or("");
        if cmd == "quit" || cmd == "exit" {
            let _ = writeln!(stdout, "{}", json!({ "status": "ok", "cmd": "quit" }));
            let _ = stdout.flush();
            break;
        }
        let (_code, resp) = handle_worker_req(cmd, &req);
        if writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err() {
            break;
        }
    }
    0
}

fn handle_worker_req(cmd: &str, req: &Value) -> (i32, Value) {
    if cmd == "spec" {
        return (
            0,
            json!({ "schema": "umbra/spec/v1", "status": "ok", "spec": umbra::spec() }),
        );
    }
    let base_dir = req
        .get("base_dir")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let (source, label, base_dir) = if let Some(s) = req.get("script").and_then(Value::as_str) {
        (s.to_string(), "<inline>".to_string(), base_dir)
    } else if let Some(f) = req.get("file").and_then(Value::as_str) {
        let p = Path::new(f);
        match umbra::read_script_file(p) {
            Ok(src) => (
                src,
                f.to_string(),
                base_dir.or_else(|| Some(umbra::script_base_dir(p))),
            ),
            Err(e) => return err_to_report(cmd, f, &e),
        }
    } else {
        let d = Diagnostic::error(
            "IO001",
            "worker request requires 'script' or 'file'",
            Span::default(),
        );
        return (5, report(cmd, "-", "error", 5, &[d], None, None));
    };

    let opts = SceneOptions {
        base_dir,
        frame: req.get("frame").and_then(Value::as_f64).map(|v| v as f32),
        force: req.get("force").and_then(Value::as_bool).unwrap_or(false),
        strict: req.get("strict").and_then(Value::as_bool).unwrap_or(false),
    };

    match cmd {
        "check" | "info" => match umbra::check(&source, &opts) {
            Ok(rep) => {
                let st = status_of(&rep.diagnostics);
                let sc = check_report_scene_json(&rep);
                (
                    0,
                    report(cmd, &label, st, 0, &rep.diagnostics, Some(sc), None),
                )
            }
            Err(e) => err_to_report(cmd, &label, &e),
        },
        "render" => {
            let ropts = match parse_worker_render_opts(cmd, &label, req) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let out_path = req
                .get("out")
                .or_else(|| req.get("output"))
                .and_then(Value::as_str)
                .unwrap_or("render.png");
            match umbra::render_to_png(&source, &opts, &ropts, Path::new(out_path)) {
                Ok((out, sha)) => {
                    let st = status_of(&out.diagnostics);
                    let sc = crate::report::scene_json(&out.compiled, &out.camera_name, &out.audit);
                    let rj = json!({
                        "backend": out.backend,
                        "width": out.framebuffer.width,
                        "height": out.framebuffer.height,
                        "samples": out.compiled.render.samples,
                        "seed": out.compiled.render.seed,
                        "tonemap": tonemap_name(out.compiled.render.tonemap),
                        "exposure": out.compiled.render.exposure,
                        "denoise": out.compiled.render.denoise,
                        "neural": out.compiled.render.neural,
                        "upscale": out.compiled.render.upscale,
                        "rays": out.framebuffer.rays,
                        "duration_ms": out.duration_ms,
                        "output": out_path,
                        "output_sha256": sha,
                        "quality": quality_json(&out.quality),
                        "description": description_json(&out.description),
                            "description": description_json(&out.description),
                    });
                    (
                        0,
                        report(cmd, &label, st, 0, &out.diagnostics, Some(sc), Some(rj)),
                    )
                }
                Err(e) => err_to_report(cmd, &label, &e),
            }
        }
        "export" => {
            let fmt_str = req.get("format").and_then(Value::as_str).unwrap_or("glb");
            let Some(fmt) = ExportFormat::from_name(fmt_str) else {
                let d = Diagnostic::error(
                    "IO004",
                    format!("unsupported format '{fmt_str}'"),
                    Span::default(),
                );
                return (5, report(cmd, &label, "error", 5, &[d], None, None));
            };
            let out_path = req
                .get("out")
                .or_else(|| req.get("output"))
                .and_then(Value::as_str)
                .unwrap_or("export.glb");
            match umbra::export(&source, &opts, fmt, Path::new(out_path)) {
                Ok(res) => {
                    let st = status_of(&res.diagnostics);
                    let sc = crate::report::scene_json(&res.compiled, &res.camera_name, &res.audit);
                    let mut rep = report(cmd, &label, st, 0, &res.diagnostics, Some(sc), None);
                    rep["export"] = json!({
                        "format": res.format,
                        "output": res.output.to_string_lossy(),
                        "output_sha256": res.sha256,
                        "bytes": res.bytes,
                    });
                    (0, rep)
                }
                Err(e) => err_to_report(cmd, &label, &e),
            }
        }
        "render_sequence" => {
            let ropts = match parse_worker_render_opts(cmd, &label, req) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let (start_frame, end_frame) = match parse_worker_frame_range(cmd, &label, req) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let out_path = req
                .get("out")
                .or_else(|| req.get("output"))
                .and_then(Value::as_str)
                .unwrap_or("frame.png");
            match umbra::render_frames(
                &source,
                &opts,
                &ropts,
                start_frame..=end_frame,
                Path::new(out_path),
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
                    let rj = json!({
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
                        "video_output": seq.video_output.as_ref().map(|p| p.to_string_lossy().to_string()),
                        "video_sha256": seq.video_sha256,
                        "rays": seq.total_rays,
                        "duration_ms": seq.total_duration_ms,
                    });
                    (
                        0,
                        report(
                            "render",
                            &label,
                            st,
                            0,
                            &seq.diagnostics,
                            Some(sc),
                            Some(rj),
                        ),
                    )
                }
                Err(e) => err_to_report("render", &label, &e),
            }
        }
        "storyboard" => {
            let ropts = match parse_worker_render_opts(cmd, &label, req) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let (start_frame, end_frame) = match parse_worker_frame_range(cmd, &label, req) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let count = match worker_opt_u32(cmd, &label, req, "count") {
                Ok(c) => c.unwrap_or(6),
                Err(e) => return e,
            };
            let out_path = req
                .get("out")
                .or_else(|| req.get("output"))
                .and_then(Value::as_str)
                .unwrap_or("storyboard.png");
            match umbra::render_storyboard(
                &source,
                &opts,
                &ropts,
                start_frame..=end_frame,
                count,
                Path::new(out_path),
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
                        "frame_range": [start_frame, end_frame],
                        "tiles": tiles_v,
                        "rays": sb.total_rays,
                        "duration_ms": sb.total_duration_ms,
                        "output": sb.output.to_string_lossy(),
                        "output_sha256": sb.sha256,
                    });
                    (
                        0,
                        report("render", &label, st, 0, &sb.diagnostics, Some(sc), Some(rj)),
                    )
                }
                Err(e) => err_to_report("render", &label, &e),
            }
        }
        other => {
            let d = Diagnostic::error(
                "SCN005",
                format!("unknown worker command '{other}'"),
                Span::default(),
            );
            (5, report(cmd, &label, "error", 5, &[d], None, None))
        }
    }
}

fn worker_opt_u32(
    cmd: &str,
    label: &str,
    req: &Value,
    key: &str,
) -> Result<Option<u32>, (i32, Value)> {
    match req.get(key) {
        None => Ok(None),
        Some(v) => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => Ok(Some(n)),
            None => {
                let d = Diagnostic::error(
                    "SCN005",
                    format!("'{key}' must be an integer in 0..={}", u32::MAX),
                    Span::default(),
                );
                Err((5, report(cmd, label, "error", 5, &[d], None, None)))
            }
        },
    }
}

fn parse_worker_render_opts(
    cmd: &str,
    label: &str,
    req: &Value,
) -> Result<RenderOptions, (i32, Value)> {
    let backend = match req.get("backend").and_then(Value::as_str) {
        Some(b) => match Backend::from_name(b) {
            Some(bk) => Some(bk),
            None => {
                let d = Diagnostic::error(
                    "RND001",
                    format!("unsupported backend '{b}'"),
                    Span::default(),
                );
                return Err((5, report(cmd, label, "error", 5, &[d], None, None)));
            }
        },
        None => None,
    };
    let upscale = match req.get("upscale").and_then(Value::as_u64) {
        None => None,
        Some(1) => Some(1),
        Some(2) => Some(2),
        Some(other) => {
            let d = Diagnostic::error(
                "SCN005",
                format!("upscale {other} must be 1 or 2"),
                Span::default(),
            );
            return Err((5, report(cmd, label, "error", 5, &[d], None, None)));
        }
    };
    let tonemap = match req.get("tonemap").and_then(Value::as_str) {
        Some(t) => match Tonemap::from_name(t) {
            Some(tm) => Some(tm),
            None => {
                let d =
                    Diagnostic::error("SCN099", format!("unknown tonemap '{t}'"), Span::default());
                return Err((5, report(cmd, label, "error", 5, &[d], None, None)));
            }
        },
        None => None,
    };
    Ok(RenderOptions {
        width: worker_opt_u32(cmd, label, req, "width")?,
        height: worker_opt_u32(cmd, label, req, "height")?,
        samples: worker_opt_u32(cmd, label, req, "samples")?,
        seed: match req.get("seed") {
            None => None,
            Some(v) => match v.as_u64() {
                Some(n) => Some(n),
                None => {
                    let d = Diagnostic::error(
                        "SCN005",
                        "'seed' must be a non-negative integer",
                        Span::default(),
                    );
                    return Err((5, report(cmd, label, "error", 5, &[d], None, None)));
                }
            },
        },
        backend,
        tonemap,
        exposure: req
            .get("exposure")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        shutter: req.get("shutter").and_then(Value::as_f64).map(|v| v as f32),
        fps: worker_opt_u32(cmd, label, req, "fps")?,
        preview: req.get("preview").and_then(Value::as_bool).unwrap_or(false),
        denoise: req.get("denoise").and_then(Value::as_bool).unwrap_or(false),
        neural: req.get("neural").and_then(Value::as_bool).unwrap_or(false)
            || req.get("upscale").and_then(Value::as_u64) == Some(2),
        upscale,
        restir: req.get("restir").and_then(Value::as_bool).unwrap_or(false),
        post_passes: Vec::new(),
        quality: req
            .get("quality")
            .and_then(Value::as_str)
            .and_then(umbra::QualityPreset::from_name),
        seed_mode: req
            .get("seed_mode")
            .and_then(Value::as_str)
            .and_then(umbra::SeedMode::from_name)
            .unwrap_or_default(),
    })
}

fn parse_worker_frame_range(
    cmd: &str,
    label: &str,
    req: &Value,
) -> Result<(u32, u32), (i32, Value)> {
    let range = if let (Some(s), Some(e)) = (
        req.get("start_frame").and_then(Value::as_u64),
        req.get("end_frame").and_then(Value::as_u64),
    ) {
        Some((s, e))
    } else if let Some(spec) = req.get("frames").and_then(Value::as_str) {
        spec.split_once(':')
            .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)))
    } else {
        None
    };
    let Some((s, e)) = range else {
        let d = Diagnostic::error(
            "SCN005",
            "worker request requires start_frame/end_frame or frames 'START:END'",
            Span::default(),
        );
        return Err((5, report(cmd, label, "error", 5, &[d], None, None)));
    };
    if s > e || e > u32::MAX as u64 || e - s + 1 > 1000 {
        let d = Diagnostic::error(
            "SCN005",
            format!("invalid frame range {s}:{e} (expected start<=end and <=1000 frames)"),
            Span::default(),
        );
        return Err((5, report(cmd, label, "error", 5, &[d], None, None)));
    }
    Ok((s as u32, e as u32))
}
