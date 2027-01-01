use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use umbra::{Backend, ExportFormat, QualityPreset, RenderOptions, SceneOptions, SeedMode};

use crate::report::{check_report_scene_json, diagnostics_json, err_to_report, quality_json};

pub fn run_mcp_stdio() -> i32 {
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
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                let _ = writeln!(stdout, "{err}");
                let _ = stdout.flush();
                continue;
            }
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        if method.starts_with("notifications/") {
            continue;
        }
        let Some(id) = id else {
            continue;
        };
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "umbra", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_defs() }
            }),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let (is_err, payload) = dispatch_tool(name, &args);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "isError": is_err,
                        "content": tool_result_content(name, &args, is_err, &payload)
                    }
                })
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {other}") }
            }),
        };
        if writeln!(stdout, "{resp}").is_err() || stdout.flush().is_err() {
            break;
        }
    }
    0
}

/// MCP content blocks for a tool result: always the JSON text block,
/// plus a base64 PNG `image` block for render/storyboard so a connected
/// model can actually see what it rendered without filesystem access.
fn tool_result_content(name: &str, args: &Value, is_err: bool, payload: &Value) -> Value {
    let mut content = vec![json!({
        "type": "text",
        "text": serde_json::to_string(payload).unwrap_or_else(|_| "{}".into())
    })];
    if !is_err && matches!(name, "umbra_render" | "umbra_storyboard") {
        let path = payload
            .get("output")
            .and_then(Value::as_str)
            .or_else(|| args.get("out_path").and_then(Value::as_str));
        if let Some(path) = path {
            if let Ok(bytes) = std::fs::read(path) {
                if bytes.starts_with(b"\x89PNG") {
                    content.push(json!({
                        "type": "image",
                        "data": base64_encode(&bytes),
                        "mimeType": "image/png"
                    }));
                }
            }
        }
    }
    Value::Array(content)
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn tool_defs() -> Value {
    json!([
        {
            "name": "umbra_spec",
            "description": "Return Umbra's compact live DSL + CLI specification (<900 tokens).",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
        },
        {
            "name": "umbra_check",
            "description": "Validate .umbra script/file and return diagnostics + spatial/visibility audit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "frame": { "type": "number" },
                    "strict": { "type": "boolean" }
                }
            }
        },
        {
            "name": "umbra_render",
            "description": "Render .umbra script/file to PNG; returns quality telemetry JSON plus the PNG as an MCP image content block.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "out_path": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "frame": { "type": "number" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "samples": { "type": "integer" },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "exposure": { "type": "number" },
                    "shutter": { "type": "number" },
                    "denoise": { "type": "boolean" },
                    "neural": { "type": "boolean" },
                    "upscale": { "type": "integer", "enum": [1, 2] },
                    "quality": { "type": "string", "enum": ["preview", "draft", "final"] },
                    "seed_mode": { "type": "string", "enum": ["temporal", "stable"] },
                    "strict": { "type": "boolean" }
                }
            }
        },
        {
            "name": "umbra_render_sequence",
            "description": "Render an inclusive animation frame range to sequential PNG frames, muxed .mp4 (with audio tracks if defined and ffmpeg present), or mixed .wav audio track.",
            "inputSchema": {
                "type": "object",
                "required": ["start_frame", "end_frame", "out_path"],
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "start_frame": { "type": "integer" },
                    "end_frame": { "type": "integer" },
                    "out_path": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "samples": { "type": "integer" },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "exposure": { "type": "number" },
                    "shutter": { "type": "number" },
                    "fps": { "type": "integer" },
                    "denoise": { "type": "boolean" },
                    "neural": { "type": "boolean" },
                    "upscale": { "type": "integer", "enum": [1, 2] },
                    "quality": { "type": "string", "enum": ["preview", "draft", "final"] },
                    "seed_mode": { "type": "string", "enum": ["temporal", "stable"] }
                }
            }
        },
        {
            "name": "umbra_storyboard",
            "description": "Render a compact contact-sheet storyboard PNG with labeled keyframe tiles; returns JSON plus the sheet as an MCP image content block.",
            "inputSchema": {
                "type": "object",
                "required": ["start_frame", "end_frame", "out_path"],
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "start_frame": { "type": "integer" },
                    "end_frame": { "type": "integer" },
                    "count": { "type": "integer" },
                    "out_path": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "samples": { "type": "integer" },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "exposure": { "type": "number" },
                    "shutter": { "type": "number" },
                    "denoise": { "type": "boolean" },
                    "neural": { "type": "boolean" },
                    "upscale": { "type": "integer", "enum": [1, 2] },
                    "quality": { "type": "string", "enum": ["preview", "draft", "final"] },
                    "seed_mode": { "type": "string", "enum": ["temporal", "stable"] },
                    "strict": { "type": "boolean" }
                }
            }
        },
        {
            "name": "umbra_movie",
            "description": "Render a .movie file (shots + timed dialogue) to MP4 with burned-in subtitles and muxed audio (needs ffmpeg).",
            "inputSchema": {
                "type": "object",
                "required": ["file", "out_path"],
                "properties": {
                    "file": { "type": "string" },
                    "out_path": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "samples": { "type": "integer" },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "neural": { "type": "boolean" },
                    "upscale": { "type": "integer", "enum": [1, 2] },
                    "quality": { "type": "string", "enum": ["preview", "draft", "final"] },
                    "seed_mode": { "type": "string", "enum": ["temporal", "stable"] },
                    "strict": { "type": "boolean" }
                }
            }
        },
        {
            "name": "umbra_export",
            "description": "Export .umbra script/file to glb, obj, stl, 3mf, usda, usdc, ply, fbx, or abc.",
            "inputSchema": {
                "type": "object",
                "required": ["format", "out_path"],
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "format": { "type": "string" },
                    "out_path": { "type": "string" }
                }
            }
        }
    ])
}

fn load_source(args: &Value) -> Result<(String, String, Option<PathBuf>), (bool, Value)> {
    let base_dir = args
        .get("base_dir")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    if let Some(script) = args.get("script").and_then(Value::as_str) {
        return Ok((script.to_string(), "<inline>".into(), base_dir));
    }
    if let Some(file) = args.get("file").and_then(Value::as_str) {
        let p = Path::new(file);
        match umbra::read_script_file(p) {
            Ok(src) => {
                let bd = base_dir.or_else(|| Some(umbra::script_base_dir(p)));
                return Ok((src, file.to_string(), bd));
            }
            Err(e) => {
                let (_, v) = err_to_report("check", file, &e);
                return Err((true, v));
            }
        }
    }
    Err((
        true,
        json!({ "error": "expected either 'script' or 'file' parameter" }),
    ))
}

fn dispatch_tool(name: &str, args: &Value) -> (bool, Value) {
    match name {
        "umbra_spec" => (
            false,
            json!({
                "schema": "umbra/spec/v1",
                "spec": umbra::spec(),
            }),
        ),
        "umbra_check" => {
            let (src, label, base_dir) = match load_source(args) {
                Ok(x) => x,
                Err(e) => return e,
            };
            let opts = SceneOptions {
                base_dir,
                frame: args.get("frame").and_then(Value::as_f64).map(|v| v as f32),
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            match umbra::check(&src, &opts) {
                Ok(rep) => (
                    false,
                    json!({
                        "status": "ok",
                        "diagnostics": diagnostics_json(&rep.diagnostics, &label),
                        "scene": check_report_scene_json(&rep),
                    }),
                ),
                Err(e) => {
                    let (_, v) = err_to_report("check", &label, &e);
                    (true, v)
                }
            }
        }
        "umbra_render" => {
            let (src, label, base_dir) = match load_source(args) {
                Ok(x) => x,
                Err(e) => return e,
            };
            let opts = SceneOptions {
                base_dir,
                frame: args.get("frame").and_then(Value::as_f64).map(|v| v as f32),
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            let ropts = match parse_render_args(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let owned_out;
            let out_path = match args.get("out_path").and_then(Value::as_str) {
                Some(p) => Some(p),
                None => {
                    owned_out = std::env::temp_dir()
                        .join("umbra_mcp_preview.png")
                        .to_string_lossy()
                        .to_string();
                    Some(owned_out.as_str())
                }
            };
            if let Some(p) = out_path {
                match umbra::render_to_png(&src, &opts, &ropts, Path::new(p)) {
                    Ok((out, sha)) => (
                        false,
                        json!({
                            "status": "ok",
                            "backend": out.backend,
                            "width": out.framebuffer.width,
                            "height": out.framebuffer.height,
                            "samples": out.compiled.render.samples,
                            "denoise": out.compiled.render.denoise,
                            "neural": out.compiled.render.neural,
                            "upscale": out.compiled.render.upscale,
                            "rays": out.framebuffer.rays,
                            "duration_ms": out.duration_ms,
                            "output": p,
                            "output_sha256": sha,
                            "quality": quality_json(&out.quality),
                        }),
                    ),
                    Err(e) => {
                        let (_, v) = err_to_report("render", &label, &e);
                        (true, v)
                    }
                }
            } else {
                match umbra::render(&src, &opts, &ropts) {
                    Ok(out) => (
                        false,
                        json!({
                            "status": "ok",
                            "backend": out.backend,
                            "width": out.framebuffer.width,
                            "height": out.framebuffer.height,
                            "samples": out.compiled.render.samples,
                            "denoise": out.compiled.render.denoise,
                            "neural": out.compiled.render.neural,
                            "upscale": out.compiled.render.upscale,
                            "rays": out.framebuffer.rays,
                            "duration_ms": out.duration_ms,
                            "output_sha256": umbra::sha256_hex(&out.framebuffer.rgb),
                            "quality": quality_json(&out.quality),
                        }),
                    ),
                    Err(e) => {
                        let (_, v) = err_to_report("render", &label, &e);
                        (true, v)
                    }
                }
            }
        }
        "umbra_export" => {
            let (src, label, base_dir) = match load_source(args) {
                Ok(x) => x,
                Err(e) => return e,
            };
            let fmt_str = args.get("format").and_then(Value::as_str).unwrap_or("glb");
            let Some(fmt) = ExportFormat::from_name(fmt_str) else {
                return (
                    true,
                    json!({ "error": format!("unsupported export format '{fmt_str}'") }),
                );
            };
            let out_path = args
                .get("out_path")
                .and_then(Value::as_str)
                .unwrap_or("export.glb");
            let opts = SceneOptions {
                base_dir,
                ..Default::default()
            };
            match umbra::export(&src, &opts, fmt, Path::new(out_path)) {
                Ok(res) => (
                    false,
                    json!({
                        "status": "ok",
                        "format": res.format,
                        "output": res.output.to_string_lossy(),
                        "output_sha256": res.sha256,
                        "bytes": res.bytes,
                    }),
                ),
                Err(e) => {
                    let (_, v) = err_to_report("export", &label, &e);
                    (true, v)
                }
            }
        }
        "umbra_render_sequence" => {
            let (src, label, base_dir) = match load_source(args) {
                Ok(x) => x,
                Err(e) => return e,
            };
            let (start_frame, end_frame) = match parse_mcp_frame_range(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let ropts = match parse_render_args(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let out_path = args
                .get("out_path")
                .and_then(Value::as_str)
                .unwrap_or("frame.png");
            let opts = SceneOptions {
                base_dir,
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            match umbra::render_frames(
                &src,
                &opts,
                &ropts,
                start_frame..=end_frame,
                Path::new(out_path),
            ) {
                Ok(seq) => {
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
                    (
                        false,
                        json!({
                            "status": "ok",
                            "backend": seq.backend,
                            "width": seq.width,
                            "height": seq.height,
                            "fps": seq.fps,
                            "shutter": seq.shutter,
                            "neural": seq.neural,
                            "upscale": seq.upscale,
                            "frame_range": [start_frame, end_frame],
                            "frames": frames_v,
                            "video_output": seq.video_output.as_ref().map(|p| p.to_string_lossy().to_string()),
                            "video_sha256": seq.video_sha256,
                            "audio_output": seq.audio_output.as_ref().map(|p| p.to_string_lossy().to_string()),
                            "audio_sha256": seq.audio_sha256,
                            "audio_lufs": seq.audio_lufs.map(|v| (v * 100.0).round() / 100.0),
                            "audio_peak_db": seq.audio_peak_db.map(|v| (v * 100.0).round() / 100.0),
                            "rays": seq.total_rays,
                            "duration_ms": seq.total_duration_ms,
                        }),
                    )
                }
                Err(e) => {
                    let (_, v) = err_to_report("render", &label, &e);
                    (true, v)
                }
            }
        }
        "umbra_storyboard" => {
            let (src, label, base_dir) = match load_source(args) {
                Ok(x) => x,
                Err(e) => return e,
            };
            let (start_frame, end_frame) = match parse_mcp_frame_range(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let count = args
                .get("count")
                .and_then(Value::as_u64)
                .unwrap_or(6)
                .min(u32::MAX as u64) as u32;
            let ropts = match parse_render_args(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let out_path = args
                .get("out_path")
                .and_then(Value::as_str)
                .unwrap_or("storyboard.png");
            let opts = SceneOptions {
                base_dir,
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            match umbra::render_storyboard(
                &src,
                &opts,
                &ropts,
                start_frame..=end_frame,
                count,
                Path::new(out_path),
            ) {
                Ok(sb) => {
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
                    (
                        false,
                        json!({
                            "status": "ok",
                            "backend": sb.backend,
                            "width": sb.width,
                            "height": sb.height,
                            "tile_width": sb.tile_width,
                            "tile_height": sb.tile_height,
                            "columns": sb.columns,
                            "rows": sb.rows,
                            "samples": sb.samples,
                            "denoise": sb.denoise,
                            "neural": sb.neural,
                            "upscale": sb.upscale,
                            "frame_range": [start_frame, end_frame],
                            "tiles": tiles_v,
                            "rays": sb.total_rays,
                            "duration_ms": sb.total_duration_ms,
                            "output": sb.output.to_string_lossy(),
                            "output_sha256": sb.sha256,
                        }),
                    )
                }
                Err(e) => {
                    let (_, v) = err_to_report("render", &label, &e);
                    (true, v)
                }
            }
        }
        "umbra_movie" => {
            let Some(file) = args.get("file").and_then(Value::as_str) else {
                return (
                    true,
                    json!({ "error": "missing string 'file' (.movie path)" }),
                );
            };
            let out_path = args
                .get("out_path")
                .and_then(Value::as_str)
                .unwrap_or("movie.mp4");
            let ropts = match parse_render_args(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let opts = SceneOptions {
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            match umbra::render_movie_dsl(Path::new(file), Path::new(out_path), &opts, &ropts) {
                Ok(out) => (
                    false,
                    json!({
                        "status": "ok",
                        "title": out.title,
                        "fps": out.fps,
                        "total_frames": out.total_frames,
                        "duration_seconds": out.duration_seconds,
                        "dialogue_lines": out.dialogue.len(),
                        "output": out_path,
                        "manifest": out.manifest_path.to_string_lossy(),
                    }),
                ),
                Err(e) => {
                    let (_, v) = err_to_report("movie", file, &e);
                    (true, v)
                }
            }
        }
        other => (true, json!({ "error": format!("unknown tool '{other}'") })),
    }
}

fn parse_render_args(args: &Value) -> Result<RenderOptions, (bool, Value)> {
    let backend = match args.get("backend").and_then(Value::as_str) {
        Some(b) => match Backend::from_name(b) {
            Some(bk) => Some(bk),
            None => {
                return Err((true, json!({ "error": format!("unknown backend '{b}'") })));
            }
        },
        None => None,
    };
    let quality = match args.get("quality").and_then(Value::as_str) {
        Some(q) => match QualityPreset::from_name(q) {
            Some(p) => Some(p),
            None => {
                return Err((
                    true,
                    json!({ "error": format!("unknown quality preset '{q}' (preview, draft, final)") }),
                ));
            }
        },
        None => None,
    };
    let seed_mode = match args.get("seed_mode").and_then(Value::as_str) {
        Some(m) => match SeedMode::from_name(m) {
            Some(v) => v,
            None => {
                return Err((
                    true,
                    json!({ "error": format!("unknown seed_mode '{m}' (temporal, stable)") }),
                ));
            }
        },
        None => SeedMode::default(),
    };
    Ok(RenderOptions {
        quality,
        seed_mode,
        width: args.get("width").and_then(Value::as_u64).map(|v| v as u32),
        height: args.get("height").and_then(Value::as_u64).map(|v| v as u32),
        samples: args
            .get("samples")
            .and_then(Value::as_u64)
            .map(|v| v as u32),
        backend,
        exposure: args
            .get("exposure")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        shutter: args
            .get("shutter")
            .and_then(Value::as_f64)
            .map(|v| v as f32),
        fps: args.get("fps").and_then(Value::as_u64).map(|v| v as u32),
        denoise: args
            .get("denoise")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        neural: args.get("neural").and_then(Value::as_bool).unwrap_or(false)
            || args.get("upscale").and_then(Value::as_u64) == Some(2),
        upscale: match args.get("upscale").and_then(Value::as_u64) {
            None => None,
            Some(1) => Some(1),
            Some(2) => Some(2),
            Some(other) => {
                return Err((
                    true,
                    json!({ "error": format!("upscale {other} must be 1 or 2") }),
                ));
            }
        },
        ..Default::default()
    })
}

fn parse_mcp_frame_range(args: &Value) -> Result<(u32, u32), (bool, Value)> {
    let Some(start) = args.get("start_frame").and_then(Value::as_u64) else {
        return Err((true, json!({ "error": "missing integer 'start_frame'" })));
    };
    let Some(end) = args.get("end_frame").and_then(Value::as_u64) else {
        return Err((true, json!({ "error": "missing integer 'end_frame'" })));
    };
    if start > end || end - start + 1 > 1000 {
        return Err((
            true,
            json!({ "error": format!("invalid frame range {start}:{end} (expected start<=end and <=1000 frames)") }),
        ));
    }
    Ok((start as u32, end as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn render_result_includes_mcp_image_block() {
        let dir = std::env::temp_dir().join("umbra_mcp_image_test");
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("preview.png");
        let scene = r#"scene "t" {
            render { width 32; height 18; samples 1; seed 1; }
            camera main { pos [0, 1, 4]; target [0, 0.5, 0]; fov 40; }
            material m { base [0.8, 0.3, 0.2]; roughness 0.7; }
            part "box" { mesh box 1 1 1; material m; pos [0, 0.5, 0]; }
            light key { type directional; direction [-0.5, -1, -0.5]; power 3; }
            environment { color [0.2, 0.25, 0.3]; strength 1.0; }
        }"#;
        let args = json!({ "script": scene, "out_path": out.to_string_lossy() });
        let (is_err, payload) = dispatch_tool("umbra_render", &args);
        assert!(!is_err, "render failed: {payload}");
        let content = tool_result_content("umbra_render", &args, is_err, &payload);
        let blocks = content.as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[1]["type"], "image");
        assert_eq!(blocks[1]["mimeType"], "image/png");
        assert!(blocks[1]["data"].as_str().unwrap().len() > 100);
        // Movie tool is advertised.
        let defs = tool_defs();
        assert!(defs
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["name"] == "umbra_movie"));
    }
}
