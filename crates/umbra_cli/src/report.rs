use serde_json::{json, Value};
use umbra::{
    CheckReport, CompiledScene, Diagnostic, ImageDescription, RenderQualityAudit, Severity,
    SpatialAudit, Tonemap, UmbraError,
};

pub const SCHEMA: &str = "umbra/report/v1";

/// Report-size caps (limit-test diagnostic noise): JSON reports keep
/// the most important entries plus explicit totals, instead of
/// hundreds of penetration warnings / audit rows burying real signals.
pub const MAX_REPORT_DIAGNOSTICS: usize = 100;
pub const MAX_REPORT_AUDIT_PARTS: usize = 100;
pub const MAX_REPORT_AUDIT_ISSUES: usize = 50;

pub fn round3(v: f32) -> f64 {
    ((v as f64) * 1000.0).round() / 1000.0
}

pub fn tonemap_name(t: Tonemap) -> &'static str {
    match t {
        Tonemap::Agx => "agx",
        Tonemap::Aces => "aces",
        Tonemap::None => "none",
    }
}

pub fn status_of(diags: &[Diagnostic]) -> &'static str {
    if diags.iter().any(|d| d.severity == Severity::Error) {
        "error"
    } else if diags.iter().any(|d| d.severity == Severity::Warning) {
        "warning"
    } else {
        "ok"
    }
}

pub fn diagnostics_json(diags: &[Diagnostic], input: &str) -> Vec<Value> {
    // Errors first (stable within severity) so diagnostics[0] is always
    // the primary failure, even when SCN008 audit warnings precede it
    // in the facade's diagnostic list.
    let mut ordered: Vec<&Diagnostic> = diags.iter().collect();
    ordered.sort_by_key(|d| match d.severity {
        Severity::Error => 0,
        Severity::Warning => 1,
        _ => 2,
    });
    // Cap report diagnostics (errors first, above): assembled scenes
    // can carry hundreds of warnings; the full count travels in
    // `diagnostics_total` / `diagnostics_truncated` on the report.
    ordered.truncate(MAX_REPORT_DIAGNOSTICS);
    ordered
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

pub fn audit_json(a: &SpatialAudit) -> Value {
    let parts: Vec<Value> = a
        .parts
        .iter()
        .take(MAX_REPORT_AUDIT_PARTS)
        .map(|p| {
            json!({
                "name": p.name,
                "triangles": p.triangles,
                "bbox_min": p.bbox_min,
                "bbox_max": p.bbox_max,
                "in_frustum": p.in_frustum,
                "visible_rays": p.visible_rays,
                "coverage_pct": round3(p.coverage_pct),
            })
        })
        .collect();
    // Issues: keep audit_truncated + deepest penetrations first when
    // capping; small audits keep their original order untouched.
    let mut issue_refs: Vec<_> = a.issues.iter().collect();
    if issue_refs.len() > MAX_REPORT_AUDIT_ISSUES {
        issue_refs.sort_by(|x, y| {
            let rank = |i: &&umbra::SpatialIssue| match i.kind {
                "audit_truncated" => 0,
                "penetration" => 1,
                _ => 2,
            };
            rank(x)
                .cmp(&rank(y))
                .then_with(|| {
                    y.value
                        .partial_cmp(&x.value)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| x.message.cmp(&y.message))
        });
        issue_refs.truncate(MAX_REPORT_AUDIT_ISSUES);
    }
    let penetration_total = a.issues.iter().filter(|i| i.kind == "penetration").count();
    let issues: Vec<Value> = issue_refs
        .iter()
        .copied()
        .map(|iss| {
            let mut v = json!({
                "kind": iss.kind,
                "severity": iss.severity,
                "parts": iss.parts,
                "value": round3(iss.value),
                "message": iss.message,
                "hint": iss.hint,
            });
            if let Some(m) = iss.mtv {
                v["mtv"] = json!(m);
            }
            v
        })
        .collect();
    json!({
        "camera_clearance": round3(a.camera_clearance),
        "camera_inside_solid": a.camera_inside_solid,
        "visible_hero_parts": a.visible_hero_parts,
        "pair_total_parts": a.pair_total_parts,
        "pair_checked": a.pair_checked,
        "audit_truncated": a.audit_truncated,
        "parts_total": a.parts.len(),
        "parts_truncated": a.parts.len().saturating_sub(parts.len()),
        "issues_total": a.issues.len(),
        "issues_truncated": a.issues.len().saturating_sub(issues.len()),
        "penetration_total": penetration_total,
        "parts": parts,
        "issues": issues,
    })
}

pub fn quality_json(q: &RenderQualityAudit) -> Value {
    json!({
        "mean_luminance": round3(q.mean_luminance),
        "luma_p10": round3(q.luma_p10),
        "luma_p50": round3(q.luma_p50),
        "luma_p99": round3(q.luma_p99),
        "black_pct": round3(q.black_pct),
        "blown_pct": round3(q.blown_pct),
        "non_finite_pixels": q.non_finite_pixels,
        "visible_parts": q.visible_parts,
        "strict_passed": q.strict_passed,
        "strict_failures": q.strict_failures,
    })
}

pub fn scene_json(scene: &CompiledScene, camera: &str, audit: &SpatialAudit) -> Value {
    let mut v = json!({
        "nodes": scene.stats.nodes,
        "triangles": scene.stats.triangles,
        "materials": scene.stats.materials,
        "lights": scene.stats.lights,
        "blas_count": scene.stats.blas_count,
        "tlas_instances": scene.stats.tlas_instances,
        "camera": camera,
        "audit": audit_json(audit),
    });
    if let Some((min, max)) = scene.stats.bounds {
        v["bounds"] = json!({ "min": min, "max": max });
    } else {
        v["bounds"] = json!({
            "min": [scene.bounds.min.x, scene.bounds.min.y, scene.bounds.min.z],
            "max": [scene.bounds.max.x, scene.bounds.max.y, scene.bounds.max.z],
        });
    }
    v
}

pub fn check_report_scene_json(rep: &CheckReport) -> Value {
    scene_json(&rep.compiled, &rep.camera_name, &rep.audit)
}

pub fn report(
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
        "diagnostics_total": diags.len(),
        "diagnostics_truncated": diags.len().saturating_sub(MAX_REPORT_DIAGNOSTICS),
    });
    if let Some(s) = scene {
        v["scene"] = s;
    }
    if let Some(r) = render {
        v["render"] = r;
    }
    v
}

pub fn err_to_report(cmd: &str, input: &str, err: &UmbraError) -> (i32, Value) {
    let code = err.exit_code();
    let diags = err.diagnostics();
    let scene_v = match err {
        UmbraError::Validation { scene: Some(s), .. }
        | UmbraError::Io { scene: Some(s), .. }
        | UmbraError::Render { scene: Some(s), .. }
        | UmbraError::Usage { scene: Some(s), .. } => Some(check_report_scene_json(s)),
        _ => None,
    };
    let render_v = match err {
        UmbraError::Validation {
            render: Some(r), ..
        } => Some(json!({
            "backend": r.backend,
            "width": r.framebuffer.width,
            "height": r.framebuffer.height,
            "samples": r.compiled.render.samples,
            "seed": r.compiled.render.seed,
            "tonemap": tonemap_name(r.compiled.render.tonemap),
            "exposure": r.compiled.render.exposure,
            "denoise": r.compiled.render.denoise,
            "rays": r.framebuffer.rays,
            "duration_ms": r.duration_ms,
            "quality": quality_json(&r.quality),
            "description": description_json(&r.description),
        })),
        _ => None,
    };
    (
        code,
        report(cmd, input, "error", code, diags, scene_v, render_v),
    )
}

pub fn description_json(d: &ImageDescription) -> Value {
    json!({
        "summary": d.summary,
        "exposure": d.exposure,
        "mean_luminance": round3(d.mean_luminance),
        "brightness_grid": d.brightness_grid.iter().map(|v| round3(*v)).collect::<Vec<_>>(),
        "brightest_region": d.brightest_region,
        "dominant_colors": d.dominant_colors.iter()
            .map(|(hex, pct)| json!({"hex": hex, "pct": round3(*pct)}))
            .collect::<Vec<_>>(),
        "layout": d.layout.iter()
            .map(|(name, region, cov)| json!({"part": name, "region": region, "coverage_pct": round3(*cov)}))
            .collect::<Vec<_>>(),
    })
}
