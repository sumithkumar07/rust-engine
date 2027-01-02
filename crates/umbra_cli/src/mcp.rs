use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use serde_json::{json, Value};
use umbra::{
    Backend, Diagnostic, ExportFormat, QualityPreset, RenderOptions, SceneOptions, SeedMode, Span,
};

use crate::report::{
    check_report_scene_json, description_json, diagnostics_json, err_to_report, quality_json,
    report,
};

type SharedStdout = Arc<Mutex<io::Stdout>>;

/// Every tool-level error uses the same `umbra/report/v1` shape as
/// engine errors (schema/status/exit_code/diagnostics), never a bare
/// `{"error": ...}` object, so agents have one error contract.
fn tool_error(command: &str, code: &'static str, message: impl Into<String>) -> (bool, Value) {
    let d = Diagnostic::error(code, message, Span::default());
    (true, report(command, "-", "error", 5, &[d], None, None))
}

/// Optional u32 argument with range validation: values above u32::MAX
/// (or negative / fractional) are errors, never silently truncated.
fn opt_u32(args: &Value, key: &str) -> Result<Option<u32>, (bool, Value)> {
    match args.get(key) {
        None => Ok(None),
        Some(v) => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => Ok(Some(n)),
            None => Err(tool_error(
                "render",
                "SCN005",
                format!("'{key}' must be an integer in 0..={}", u32::MAX),
            )),
        },
    }
}

fn opt_finite_f32(args: &Value, key: &str) -> Result<Option<f32>, (bool, Value)> {
    match args.get(key) {
        None => Ok(None),
        Some(v) => match v.as_f64().filter(|n| n.is_finite()) {
            Some(n) => Ok(Some(n as f32)),
            None => Err(tool_error(
                "render",
                "SCN005",
                format!("'{key}' must be a finite number"),
            )),
        },
    }
}

enum ServerEvent {
    Input(String),
    InputError(String),
    Eof,
    Finished(String),
}

struct PendingRequest {
    cancelled: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

#[derive(Clone)]
struct RequestContext {
    cancelled: Arc<AtomicBool>,
    progress_token: Option<Value>,
    last_progress: Arc<Mutex<Option<Value>>>,
    stdout: SharedStdout,
}

impl RequestContext {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn progress(&self, done: usize, total: usize, message: String) {
        let Some(token) = &self.progress_token else {
            return;
        };
        let params = json!({
            "progressToken": token,
            "progress": done,
            "total": total,
            "message": message,
        });
        if let Ok(mut last) = self.last_progress.lock() {
            *last = Some(params.clone());
        }
        write_message(
            &self.stdout,
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": params,
            }),
        );
    }

    fn last_progress(&self) -> Option<Value> {
        self.last_progress
            .lock()
            .ok()
            .and_then(|progress| progress.clone())
    }
}

pub fn run_mcp_stdio() -> i32 {
    let (events_tx, events_rx) = mpsc::channel();
    let input_tx = events_tx.clone();
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            match line {
                Ok(line) => {
                    if input_tx.send(ServerEvent::Input(line)).is_err() {
                        return;
                    }
                }
                Err(error) => {
                    let _ = input_tx.send(ServerEvent::InputError(error.to_string()));
                    break;
                }
            }
        }
        let _ = input_tx.send(ServerEvent::Eof);
    });

    let stdout = Arc::new(Mutex::new(io::stdout()));
    let mut pending: HashMap<String, PendingRequest> = HashMap::new();
    let mut input_closed = false;
    while !input_closed || !pending.is_empty() {
        let Ok(event) = events_rx.recv() else {
            break;
        };
        match event {
            ServerEvent::Input(raw) => {
                handle_message(raw, &stdout, &events_tx, &mut pending);
            }
            ServerEvent::InputError(error) => {
                write_message(
                    &stdout,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("input error: {error}") }
                    }),
                );
            }
            // EOF does not cancel pending calls: pipelined clients may
            // close stdin and still expect every queued response.
            ServerEvent::Eof => input_closed = true,
            ServerEvent::Finished(key) => {
                if let Some(request) = pending.remove(&key) {
                    let _ = request.handle.join();
                }
            }
        }
    }
    0
}

fn write_message(stdout: &SharedStdout, message: &Value) {
    if let Ok(mut stdout) = stdout.lock() {
        let _ = writeln!(stdout, "{message}");
        let _ = stdout.flush();
    }
}

fn request_key(id: &Value) -> String {
    id.to_string()
}

fn handle_message(
    raw: String,
    stdout: &SharedStdout,
    events_tx: &mpsc::Sender<ServerEvent>,
    pending: &mut HashMap<String, PendingRequest>,
) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let req: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            write_message(
                stdout,
                &json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }),
            );
            return;
        }
    };
    // JSON-RPC 2.0 validation: object envelope, "jsonrpc":"2.0",
    // string method, id string/integer/null, params object/array.
    let rpc_error = |id: Value, code: i64, message: &str| {
        write_message(
            stdout,
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": message }
            }),
        );
    };
    let Some(obj) = req.as_object() else {
        rpc_error(
            Value::Null,
            -32600,
            "invalid request: expected a JSON object",
        );
        return;
    };
    let raw_id = obj.get("id").cloned();
    let id_valid = match &raw_id {
        None | Some(Value::Null) | Some(Value::String(_)) => true,
        Some(v) => v.as_i64().is_some() || v.as_u64().is_some(),
    };
    if !id_valid {
        rpc_error(
            Value::Null,
            -32600,
            "invalid request: id must be string, integer, or null",
        );
        return;
    }
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        rpc_error(
            raw_id.clone().unwrap_or(Value::Null),
            -32600,
            "invalid request: jsonrpc must be \"2.0\"",
        );
        return;
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        rpc_error(
            raw_id.clone().unwrap_or(Value::Null),
            -32600,
            "invalid request: method must be a string",
        );
        return;
    };
    let method = method.to_string();
    let method = method.as_str();
    if let Some(params) = obj.get("params") {
        if !params.is_object() && !params.is_array() {
            rpc_error(
                raw_id.clone().unwrap_or(Value::Null),
                -32602,
                "invalid params: expected object",
            );
            return;
        }
    }
    let id = raw_id;
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    if method == "notifications/cancelled" {
        if let Some(request_id) = params.get("requestId") {
            if let Some(request) = pending.get(&request_key(request_id)) {
                request.cancelled.store(true, Ordering::Relaxed);
            }
        }
        return;
    }
    if method.starts_with("notifications/") {
        return;
    }
    let Some(id) = id else {
        return;
    };
    if method == "tools/call" {
        let key = request_key(&id);
        if pending.contains_key(&key) {
            write_message(
                stdout,
                &json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32600, "message": "request id is already in use" }
                }),
            );
            return;
        }
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            rpc_error(
                id,
                -32602,
                "invalid params: tools/call requires string 'name'",
            );
            return;
        };
        let name = name.to_string();
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        if !args.is_object() {
            rpc_error(id, -32602, "invalid params: 'arguments' must be an object");
            return;
        }
        let progress_token = params
            .get("_meta")
            .and_then(|meta| meta.get("progressToken"))
            .cloned();
        // MCP progress tokens are strings or integers, not floats/objects.
        let progress_token =
            progress_token.filter(|token| token.is_string() || token.is_i64() || token.is_u64());
        let cancelled = Arc::new(AtomicBool::new(false));
        let context = RequestContext {
            cancelled: Arc::clone(&cancelled),
            progress_token,
            last_progress: Arc::new(Mutex::new(None)),
            stdout: Arc::clone(stdout),
        };
        let response_stdout = Arc::clone(stdout);
        let done_tx = events_tx.clone();
        let thread_key = key.clone();
        let handle = thread::spawn(move || {
            // A panicking tool must still answer and signal Finished;
            // otherwise the request hangs and EOF never exits the server.
            let dispatched = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dispatch_tool_with_context(&name, &args, &context)
            }));
            let (is_err, payload) = match dispatched {
                Ok(result) => result,
                Err(_) => tool_error(
                    "mcp",
                    "RND008",
                    format!("tool {name} panicked; server remains available"),
                ),
            };
            let was_cancelled = payload["cancelled"].as_bool() == Some(true)
                || payload["diagnostics"]
                    .as_array()
                    .is_some_and(|diagnostics| diagnostics.iter().any(|d| d["code"] == "RND007"));
            let response = if was_cancelled {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32800,
                        "message": "Request cancelled",
                        "data": cancellation_data(&name, &args, &payload, context.last_progress())
                    }
                })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "isError": is_err,
                        "content": tool_result_content(&name, &args, is_err, &payload)
                    }
                })
            };
            write_message(&response_stdout, &response);
            let _ = done_tx.send(ServerEvent::Finished(thread_key));
        });
        pending.insert(key, PendingRequest { cancelled, handle });
        return;
    }

    let response = match method {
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
        other => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("method not found: {other}") }
        }),
    };
    write_message(stdout, &response);
}

fn cancellation_data(
    name: &str,
    args: &Value,
    partial_result: &Value,
    last_progress: Option<Value>,
) -> Value {
    let mut recovery = json!({
        "tool": name,
        "last_progress": last_progress,
        "partial_result": partial_result,
    });
    if name == "umbra_movie" {
        if let Some(out_path) = args.get("out_path").and_then(Value::as_str) {
            let frames_dir = Path::new(out_path)
                .with_extension("umbra-movie")
                .join("frames");
            let mut retry_args = args.clone();
            retry_args["resume"] = json!(true);
            recovery["recovery"] = json!({
                "frames_dir": frames_dir.to_string_lossy(),
                "retry_tool": "umbra_movie",
                "retry_arguments": retry_args,
            });
        }
    }
    recovery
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
                    "width": { "type": "integer", "minimum": 0 },
                    "height": { "type": "integer", "minimum": 0 },
                    "samples": { "type": "integer", "minimum": 0 },
                    "seed": { "type": "integer", "minimum": 0 },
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
            "description": "Render an inclusive animation frame range with per-frame MCP progress and frame-boundary cancellation. Completed PNGs are preserved; returns their paths and hashes.",
            "inputSchema": {
                "type": "object",
                "required": ["start_frame", "end_frame", "out_path"],
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "start_frame": { "type": "integer", "minimum": 0 },
                    "end_frame": { "type": "integer", "minimum": 0 },
                    "out_path": { "type": "string" },
                    "width": { "type": "integer", "minimum": 0 },
                    "height": { "type": "integer", "minimum": 0 },
                    "samples": { "type": "integer", "minimum": 0 },
                    "seed": { "type": "integer", "minimum": 0 },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "exposure": { "type": "number" },
                    "shutter": { "type": "number" },
                    "fps": { "type": "integer", "minimum": 0 },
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
            "name": "umbra_storyboard",
            "description": "Render a compact contact-sheet storyboard PNG with labeled keyframe tiles; returns JSON plus the sheet as an MCP image content block.",
            "inputSchema": {
                "type": "object",
                "required": ["start_frame", "end_frame", "out_path"],
                "properties": {
                    "script": { "type": "string" },
                    "file": { "type": "string" },
                    "base_dir": { "type": "string" },
                    "start_frame": { "type": "integer", "minimum": 0 },
                    "end_frame": { "type": "integer", "minimum": 0 },
                    "count": { "type": "integer", "minimum": 0 },
                    "out_path": { "type": "string" },
                    "width": { "type": "integer", "minimum": 0 },
                    "height": { "type": "integer", "minimum": 0 },
                    "samples": { "type": "integer", "minimum": 0 },
                    "seed": { "type": "integer", "minimum": 0 },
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
            "description": "Render a .movie file to MP4 with per-frame MCP progress and frame-boundary cancellation. Completed frames are preserved; set resume=true to reuse them after interruption (needs ffmpeg).",
            "inputSchema": {
                "type": "object",
                "required": ["file", "out_path"],
                "properties": {
                    "file": { "type": "string" },
                    "out_path": { "type": "string" },
                    "width": { "type": "integer", "minimum": 0 },
                    "height": { "type": "integer", "minimum": 0 },
                    "samples": { "type": "integer", "minimum": 0 },
                    "seed": { "type": "integer", "minimum": 0 },
                    "backend": { "type": "string", "enum": ["cpu", "gpu", "raster", "gpu-raster"] },
                    "neural": { "type": "boolean" },
                    "upscale": { "type": "integer", "enum": [1, 2] },
                    "quality": { "type": "string", "enum": ["preview", "draft", "final"] },
                    "seed_mode": { "type": "string", "enum": ["temporal", "stable"] },
                    "strict": { "type": "boolean" },
                    "fps": { "type": "integer", "minimum": 0 },
                    "resume": { "type": "boolean", "description": "Reuse completed frame PNGs left by an interrupted render." }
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
                    "format": { "type": "string", "enum": ["glb", "obj", "stl", "3mf", "usda", "usdc", "ply", "fbx", "abc"] },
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
    Err(tool_error(
        "check",
        "SCN005",
        "expected either 'script' or 'file' parameter",
    ))
}

#[cfg(test)]
fn dispatch_tool(name: &str, args: &Value) -> (bool, Value) {
    let context = RequestContext {
        cancelled: Arc::new(AtomicBool::new(false)),
        progress_token: None,
        last_progress: Arc::new(Mutex::new(None)),
        stdout: Arc::new(Mutex::new(io::stdout())),
    };
    dispatch_tool_with_context(name, args, &context)
}

fn dispatch_tool_with_context(name: &str, args: &Value, context: &RequestContext) -> (bool, Value) {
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
                frame: match opt_finite_f32(args, "frame") {
                    Ok(f) => f,
                    Err(e) => return e,
                },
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
                frame: match opt_finite_f32(args, "frame") {
                    Ok(f) => f,
                    Err(e) => return e,
                },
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
                    // Unique per request: concurrent renders without
                    // out_path must not race on one fixed temp PNG.
                    static PREVIEW_SEQ: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let seq = PREVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
                    let nanos = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    owned_out = std::env::temp_dir()
                        .join(format!(
                            "umbra_mcp_preview_{}_{seq}_{nanos}.png",
                            std::process::id()
                        ))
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
                        "description": description_json(&out.description),
                            "description": description_json(&out.description),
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
                        "description": description_json(&out.description),
                            "description": description_json(&out.description),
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
            let Some(fmt_str) = args.get("format").and_then(Value::as_str) else {
                return tool_error("export", "SCN005", "missing string 'format'");
            };
            let Some(fmt) = ExportFormat::from_name(fmt_str) else {
                return tool_error(
                    "export",
                    "IO004",
                    format!("unsupported export format '{fmt_str}'"),
                );
            };
            let Some(out_path) = args.get("out_path").and_then(Value::as_str) else {
                return tool_error("export", "SCN005", "missing string 'out_path'");
            };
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
            let Some(out_path) = args.get("out_path").and_then(Value::as_str) else {
                return tool_error("render", "SCN005", "missing string 'out_path'");
            };
            let opts = SceneOptions {
                base_dir,
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            let progress_context = context.clone();
            let mut progress = move |frame: u32, done: usize, total: usize| {
                progress_context.progress(
                    done,
                    total,
                    format!("Rendered frame {frame} ({done}/{total})"),
                );
            };
            let cancel_context = context.clone();
            let cancelled = move || cancel_context.is_cancelled();
            match umbra::render_frames_with_progress_and_cancel(
                &src,
                &opts,
                &ropts,
                start_frame..=end_frame,
                Path::new(out_path),
                Some(&mut progress),
                Some(&cancelled),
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
                            "cancelled": seq.cancelled,
                            "partial_frames_dir": seq.partial_frames_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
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
            let count = match opt_u32(args, "count") {
                Ok(c) => c.unwrap_or(6),
                Err(e) => return e,
            };
            let ropts = match parse_render_args(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let Some(out_path) = args.get("out_path").and_then(Value::as_str) else {
                return tool_error("render", "SCN005", "missing string 'out_path'");
            };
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
                return tool_error("movie", "SCN005", "missing string 'file' (.movie path)");
            };
            let Some(out_path) = args.get("out_path").and_then(Value::as_str) else {
                return tool_error("movie", "SCN005", "missing string 'out_path'");
            };
            let ropts = match parse_render_args(args) {
                Ok(r) => r,
                Err(e) => return e,
            };
            let opts = SceneOptions {
                strict: args.get("strict").and_then(Value::as_bool).unwrap_or(false),
                ..Default::default()
            };
            let progress_context = context.clone();
            let progress = Arc::new(move |p: &umbra::MovieProgress| {
                progress_context.progress(
                    p.frames_done as usize,
                    p.total_frames as usize,
                    format!(
                        "Shot '{}' frame {} ({}/{}){}",
                        p.shot_name,
                        p.scene_frame,
                        p.frames_done,
                        p.total_frames,
                        if p.resumed { " (resumed)" } else { "" }
                    ),
                );
            });
            let cancel_context = context.clone();
            let movie_opts = umbra::MovieRenderOptions {
                resume: args.get("resume").and_then(Value::as_bool).unwrap_or(false),
                progress: Some(progress),
                cancelled: Some(Arc::new(move || cancel_context.is_cancelled())),
            };
            match umbra::render_movie_dsl_with_options(
                Path::new(file),
                Path::new(out_path),
                &opts,
                &ropts,
                &movie_opts,
            ) {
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
                        "work_dir": Path::new(out_path).with_extension("umbra-movie").to_string_lossy(),
                        "frames_dir": Path::new(out_path).with_extension("umbra-movie").join("frames").to_string_lossy(),
                        "audio_output": out.audio_output.as_ref().map(|p| p.to_string_lossy().to_string()),
                        "resumed_frames": out.resumed_frames,
                    }),
                ),
                Err(e) => {
                    let (_, v) = err_to_report("movie", file, &e);
                    (true, v)
                }
            }
        }
        other => tool_error("mcp", "SCN005", format!("unknown tool '{other}'")),
    }
}

fn parse_render_args(args: &Value) -> Result<RenderOptions, (bool, Value)> {
    let backend = match args.get("backend").and_then(Value::as_str) {
        Some(b) => match Backend::from_name(b) {
            Some(bk) => Some(bk),
            None => {
                return Err(tool_error(
                    "render",
                    "RND001",
                    format!("unknown backend '{b}'"),
                ));
            }
        },
        None => None,
    };
    let quality = match args.get("quality").and_then(Value::as_str) {
        Some(q) => match QualityPreset::from_name(q) {
            Some(p) => Some(p),
            None => {
                return Err(tool_error(
                    "render",
                    "SCN005",
                    format!("unknown quality preset '{q}' (preview, draft, final)"),
                ));
            }
        },
        None => None,
    };
    let seed_mode = match args.get("seed_mode").and_then(Value::as_str) {
        Some(m) => match SeedMode::from_name(m) {
            Some(v) => v,
            None => {
                return Err(tool_error(
                    "render",
                    "SCN005",
                    format!("unknown seed_mode '{m}' (temporal, stable)"),
                ));
            }
        },
        None => SeedMode::default(),
    };
    Ok(RenderOptions {
        quality,
        seed_mode,
        width: opt_u32(args, "width")?,
        height: opt_u32(args, "height")?,
        samples: opt_u32(args, "samples")?,
        seed: match args.get("seed") {
            None => None,
            Some(v) => match v.as_u64() {
                Some(n) => Some(n),
                None => {
                    return Err(tool_error(
                        "render",
                        "SCN005",
                        "'seed' must be a non-negative integer",
                    ))
                }
            },
        },
        backend,
        exposure: opt_finite_f32(args, "exposure")?,
        shutter: opt_finite_f32(args, "shutter")?,
        fps: opt_u32(args, "fps")?,
        denoise: args
            .get("denoise")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        neural: args.get("neural").and_then(Value::as_bool).unwrap_or(false)
            || args.get("upscale").and_then(Value::as_u64) == Some(2),
        upscale: match args.get("upscale") {
            None => None,
            Some(v) if v.as_u64() == Some(1) => Some(1),
            Some(v) if v.as_u64() == Some(2) => Some(2),
            Some(v) => {
                let other = v.to_string();
                return Err(tool_error(
                    "render",
                    "SCN005",
                    format!("upscale {other} must be 1 or 2"),
                ));
            }
        },
        ..Default::default()
    })
}

fn parse_mcp_frame_range(args: &Value) -> Result<(u32, u32), (bool, Value)> {
    let Some(start) = args.get("start_frame").and_then(Value::as_u64) else {
        return Err(tool_error(
            "render",
            "SCN005",
            "missing integer 'start_frame'",
        ));
    };
    let Some(end) = args.get("end_frame").and_then(Value::as_u64) else {
        return Err(tool_error(
            "render",
            "SCN005",
            "missing integer 'end_frame'",
        ));
    };
    if start > end || end > u32::MAX as u64 || end - start + 1 > 1000 {
        return Err(tool_error(
            "render",
            "SCN005",
            format!("invalid frame range {start}:{end} (expected start<=end and <=1000 frames)"),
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
    fn concurrent_preview_temp_paths_are_unique_and_errors_unified() {
        let scene = "scene \"t\" { render { width 16; height 9; samples 1; } camera main { pos [0,1,4]; target [0,0,0]; } part \"b\" { mesh box 1 1 1; } }";
        let args = json!({ "script": scene });
        let (e1, p1) = dispatch_tool("umbra_render", &args);
        let (e2, p2) = dispatch_tool("umbra_render", &args);
        assert!(!e1 && !e2, "{p1} {p2}");
        assert_ne!(p1["output"], p2["output"]);
        let (is_err, payload) = dispatch_tool("umbra_render", &json!({}));
        assert!(is_err);
        assert_eq!(payload["schema"], "umbra/report/v1");
        assert!(payload.get("error").is_none());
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
        // Schema/dispatch alignment: seed + strict advertised where read.
        let defs_text = tool_defs().to_string();
        assert!(defs_text.contains("\"seed\""), "{defs_text}");
        let seq = tool_defs()
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["name"] == "umbra_render_sequence")
            .unwrap()
            .clone();
        assert!(seq["inputSchema"]["properties"].get("strict").is_some());
        // Movie tool is advertised.
        let defs = tool_defs();
        assert!(defs
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["name"] == "umbra_movie"));
    }
}
