use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use umbra::{Backend, ExportFormat, RenderOptions, SceneOptions};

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
        if id.is_none() || method.starts_with("notifications/") {
            continue;
        }
        let id = id.unwrap();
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
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into())
                        }]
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
                    "strict": { "type": "boolean" }
                }
            }
        },
        {
            "name": "umbra_render",
            "description": "Render .umbra script/file (CPU or warm GPU) to PNG and return quality telemetry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "out_path": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "samples": { "type": "integer" },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "exposure": { "type": "number" },
                    "denoise": { "type": "boolean" },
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
            let backend = match args.get("backend").and_then(Value::as_str) {
                Some(b) => match Backend::from_name(b) {
                    Some(bk) => Some(bk),
                    None => {
                        return (true, json!({ "error": format!("unknown backend '{b}'") }));
                    }
                },
                None => None,
            };
            let opts = SceneOptions {
                base_dir,
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            let ropts = RenderOptions {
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
                denoise: args
                    .get("denoise")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                ..Default::default()
            };
            let out_path = args.get("out_path").and_then(Value::as_str);
            if let Some(p) = out_path {
                match umbra::render_to_png(&src, &opts, &ropts, Path::new(p)) {
                    Ok((out, sha)) => (
                        false,
                        json!({
                            "status": "ok",
                            "backend": out.backend,
                            "width": out.framebuffer.width,
                            "height": out.framebuffer.height,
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
        other => (true, json!({ "error": format!("unknown tool '{other}'") })),
    }
}
