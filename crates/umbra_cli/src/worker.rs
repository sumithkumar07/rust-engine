use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use umbra::{Backend, Diagnostic, ExportFormat, RenderOptions, SceneOptions, Span, Tonemap};

use crate::report::{
    check_report_scene_json, err_to_report, quality_json, report, status_of, tonemap_name,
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
            let backend = match req.get("backend").and_then(Value::as_str) {
                Some(b) => match Backend::from_name(b) {
                    Some(bk) => Some(bk),
                    None => {
                        let d = Diagnostic::error(
                            "RND001",
                            format!("unsupported backend '{b}'"),
                            Span::default(),
                        );
                        return (5, report(cmd, &label, "error", 5, &[d], None, None));
                    }
                },
                None => None,
            };
            let tonemap = match req.get("tonemap").and_then(Value::as_str) {
                Some(t) => match Tonemap::from_name(t) {
                    Some(tm) => Some(tm),
                    None => {
                        let d = Diagnostic::error(
                            "SCN099",
                            format!("unknown tonemap '{t}'"),
                            Span::default(),
                        );
                        return (5, report(cmd, &label, "error", 5, &[d], None, None));
                    }
                },
                None => None,
            };
            let ropts = RenderOptions {
                width: req.get("width").and_then(Value::as_u64).map(|v| v as u32),
                height: req.get("height").and_then(Value::as_u64).map(|v| v as u32),
                samples: req.get("samples").and_then(Value::as_u64).map(|v| v as u32),
                seed: req.get("seed").and_then(Value::as_u64),
                backend,
                tonemap,
                exposure: req
                    .get("exposure")
                    .and_then(Value::as_f64)
                    .map(|v| v as f32),
                preview: req.get("preview").and_then(Value::as_bool).unwrap_or(false),
                denoise: req.get("denoise").and_then(Value::as_bool).unwrap_or(false),
                restir: req.get("restir").and_then(Value::as_bool).unwrap_or(false),
                post_passes: Vec::new(),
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
                        "rays": out.framebuffer.rays,
                        "duration_ms": out.duration_ms,
                        "output": out_path,
                        "output_sha256": sha,
                        "quality": quality_json(&out.quality),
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
