//! Reading render settings, audio tracks, and overlays from DSL.

use crate::*;

pub(crate) fn read_render(
    stmt: &Statement,
    settings: &mut RenderSettings,
    errors: &mut Vec<Diagnostic>,
) {
    for e in &stmt.entries {
        match e.key.as_str() {
            "width" | "height" | "samples" | "max_bounces" => {
                let Some(v) = e.value.as_number() else {
                    bad_value(e, "positive integer", errors);
                    continue;
                };
                let max = match e.key.as_str() {
                    "width" | "height" => 8192.0,
                    "samples" => 4096.0,
                    _ => 64.0,
                };
                if !v.is_finite() || v < 1.0 || v > max || v.fract() != 0.0 {
                    errors.push(Diagnostic::error(
                        "SCN005",
                        format!("'{}' must be an integer in 1..={max:.0}", e.key),
                        e.span,
                    ));
                    continue;
                }
                match e.key.as_str() {
                    "width" => settings.width = v as u32,
                    "height" => settings.height = v as u32,
                    "samples" => settings.samples = v as u32,
                    _ => settings.max_bounces = v as u32,
                }
            }
            "seed" => {
                if let Some(v) = e.value.as_number() {
                    if v < 0.0 {
                        errors.push(Diagnostic::error("SCN005", "'seed' must be >= 0", e.span));
                    } else {
                        settings.seed = v as u64;
                    }
                } else {
                    bad_value(e, "non-negative integer", errors);
                }
            }
            "tonemap" => {
                let name = e.value.as_str().unwrap_or("");
                if let Some(t) = Tonemap::from_name(name) {
                    settings.tonemap = t;
                } else {
                    errors.push(
                        Diagnostic::error("SCN005", format!("unknown tonemap '{name}'"), e.span)
                            .with_hint("valid: agx, aces, none"),
                    );
                }
            }
            "output" => settings.output = e.value.as_str().map(|s| s.to_string()),
            "backend" => settings.backend = e.value.as_str().unwrap_or("cpu").to_string(),
            "denoise" => {
                if let Some(b) = e.value.as_bool() {
                    settings.denoise = b;
                } else {
                    bad_value(e, "true or false", errors);
                }
            }
            "restir" => {
                if let Some(b) = e.value.as_bool() {
                    settings.restir = b;
                } else {
                    bad_value(e, "true or false", errors);
                }
            }
            "neural" => {
                if let Some(b) = e.value.as_bool() {
                    settings.neural = b;
                } else {
                    bad_value(e, "true or false", errors);
                }
            }
            "upscale" => {
                if let Some(v) = e.value.as_number() {
                    if v.fract() != 0.0 || (v as i32 != 1 && v as i32 != 2) {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'upscale' must be 1 or 2",
                            e.span,
                        ));
                    } else {
                        settings.upscale = v as u32;
                    }
                } else {
                    bad_value(e, "integer 1 or 2", errors);
                }
            }
            "exposure" => {
                if let Some(v) = e.value.as_number() {
                    if v.is_finite() {
                        settings.exposure = v.clamp(-20.0, 20.0);
                    } else {
                        bad_value(e, "finite EV number", errors);
                    }
                } else {
                    bad_value(e, "EV number", errors);
                }
            }
            "shutter" => {
                if let Some(v) = e.value.as_number() {
                    if v.is_finite() && (0.0..=1.0).contains(&v) {
                        settings.shutter = v;
                    } else {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'shutter' must be in 0.0..=1.0",
                            e.span,
                        ));
                    }
                } else {
                    bad_value(e, "shutter duration in 0.0..=1.0", errors);
                }
            }
            "fps" => {
                if let Some(v) = e.value.as_number() {
                    if v.fract() != 0.0 || !(1.0..=120.0).contains(&v) {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'fps' must be an integer in 1..=120",
                            e.span,
                        ));
                    } else {
                        settings.fps = v as u32;
                    }
                } else {
                    bad_value(e, "integer fps in 1..=120", errors);
                }
            }
            "bpm" => {
                if let Some(v) = e.value.as_number() {
                    if v.is_finite() && (1.0..=300.0).contains(&v) {
                        settings.bpm = v;
                    } else {
                        errors.push(Diagnostic::error(
                            "SCN005",
                            "'bpm' must be in 1..=300",
                            e.span,
                        ));
                    }
                } else {
                    bad_value(e, "number in 1..=300", errors);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn read_audio(
    stmt: &Statement,
    loader: Option<&dyn AssetLoader>,
    errors: &mut Vec<Diagnostic>,
) -> Option<AudioTrack> {
    let name = stmt.name.clone().unwrap_or_default();
    let has_path = stmt.entries.iter().any(|e| e.key == "path");
    let kind_str = key_opt_str(stmt, "type").unwrap_or_else(|| {
        if has_path {
            "clip".to_string()
        } else {
            "synth".to_string()
        }
    });
    let kind = match kind_str.as_str() {
        "clip" => AudioTrackKind::Clip,
        "synth" => AudioTrackKind::Synth,
        _ => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown audio type '{kind_str}'"),
                    stmt.span,
                )
                .with_hint("valid audio types: clip, synth"),
            );
            return None;
        }
    };

    let mut resolved_path = None;
    let mut synth = String::from("chime");
    let mut freq = 0.0f32;
    let mut start_frame = 0.0f32;
    let mut start_beat = None;
    let mut frame_explicit = false;
    let mut duration_sec = if kind == AudioTrackKind::Synth {
        1.0
    } else {
        0.0
    };
    let mut gain = 1.0f32;
    let mut pan = 0.0f32;
    let mut fade_in_sec = 0.01f32;
    let mut fade_out_sec = 0.05f32;

    for e in &stmt.entries {
        match e.key.as_str() {
            "type" => {}
            "path" => {
                let Some(path) = e.value.as_str() else {
                    bad_value(e, "quoted relative WAV path", errors);
                    continue;
                };
                if !path.to_ascii_lowercase().ends_with(".wav") {
                    errors.push(
                        Diagnostic::error(
                            "IO004",
                            format!("audio clip '{path}' must be a .wav file"),
                            e.span,
                        )
                        .with_hint("provide a .wav audio clip or use synth boom|whoosh|chime|pad|kick|click"),
                    );
                    continue;
                }
                match loader {
                    Some(l) => match l.resolve_audio_path(path, e.span) {
                        Ok(p) => resolved_path = Some(p),
                        Err(d) => errors.push(d),
                    },
                    None => errors.push(Diagnostic::error(
                        "IO001",
                        format!("audio clip '{path}' requires an asset loader"),
                        e.span,
                    )),
                }
            }
            "synth" => {
                let Some(s) = e.value.as_str() else {
                    bad_value(e, "boom|whoosh|chime|pad|kick|click", errors);
                    continue;
                };
                if matches!(s, "boom" | "whoosh" | "chime" | "pad" | "kick" | "click") {
                    synth = s.to_string();
                } else {
                    errors.push(
                        Diagnostic::error("DSL004", format!("unknown audio synth '{s}'"), e.span)
                            .with_hint("valid synths: boom, whoosh, chime, pad, kick, click"),
                    );
                }
            }
            "freq" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n > 10.0 {
                        freq = n.clamp(15.0, 16_000.0);
                    } else {
                        bad_value(e, "frequency > 10 Hz", errors);
                    }
                } else {
                    bad_value(e, "frequency in Hz", errors);
                }
            }
            "frame" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_frame = n;
                        frame_explicit = true;
                    } else {
                        bad_value(e, "non-negative frame number", errors);
                    }
                } else {
                    bad_value(e, "frame number", errors);
                }
            }
            "beat" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_beat = Some(n);
                    } else {
                        bad_value(e, "non-negative beat number", errors);
                    }
                } else {
                    bad_value(e, "beat number", errors);
                }
            }
            "duration" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        duration_sec = n.min(3600.0);
                    } else {
                        bad_value(e, "non-negative seconds", errors);
                    }
                } else {
                    bad_value(e, "duration in seconds", errors);
                }
            }
            "gain" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        gain = n.clamp(0.0, 16.0);
                    } else {
                        bad_value(e, "non-negative gain", errors);
                    }
                } else {
                    bad_value(e, "gain multiplier", errors);
                }
            }
            "pan" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() {
                        pan = n.clamp(-1.0, 1.0);
                    } else {
                        bad_value(e, "pan in -1..1", errors);
                    }
                } else {
                    bad_value(e, "pan in -1..1", errors);
                }
            }
            "fade_in" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        fade_in_sec = n.min(60.0);
                    } else {
                        bad_value(e, "non-negative seconds", errors);
                    }
                } else {
                    bad_value(e, "fade_in seconds", errors);
                }
            }
            "fade_out" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        fade_out_sec = n.min(60.0);
                    } else {
                        bad_value(e, "non-negative seconds", errors);
                    }
                } else {
                    bad_value(e, "fade_out seconds", errors);
                }
            }
            _ => {}
        }
    }

    if kind == AudioTrackKind::Clip && resolved_path.is_none() && !has_path {
        errors.push(Diagnostic::error(
            "IO001",
            format!("audio clip '{name}' requires path \"...wav\""),
            stmt.span,
        ));
    }

    Some(AudioTrack {
        name,
        kind,
        resolved_path,
        synth,
        freq,
        start_frame,
        start_beat,
        frame_explicit,
        duration_sec,
        gain,
        pan,
        fade_in_sec,
        fade_out_sec,
        span: stmt.span,
    })
}

pub(crate) fn read_overlay(stmt: &Statement, errors: &mut Vec<Diagnostic>) -> Option<OverlaySpec> {
    let name = stmt.name.clone().unwrap_or_default();
    let kind_str = key_opt_str(stmt, "type").unwrap_or_else(|| "title".to_string());
    let kind = match kind_str.as_str() {
        "title" => OverlayKind::Title,
        "subtitle" => OverlayKind::Subtitle,
        "fade" => OverlayKind::Fade,
        "bars" => OverlayKind::Bars,
        _ => {
            errors.push(
                Diagnostic::error(
                    "DSL004",
                    format!("unknown overlay type '{kind_str}'"),
                    stmt.span,
                )
                .with_hint("valid overlay types: title, subtitle, fade, bars"),
            );
            return None;
        }
    };

    let mut text = String::new();
    let mut color = [1.0, 1.0, 1.0];
    let mut bg = match kind {
        OverlayKind::Title | OverlayKind::Subtitle => [0.04, 0.04, 0.06, 0.72],
        OverlayKind::Fade | OverlayKind::Bars => [0.0, 0.0, 0.0, 1.0],
    };
    let mut start_frame = 0.0f32;
    let mut end_frame = 1_000_000.0f32;
    let mut start_beat = None;
    let mut end_beat = None;
    let mut start_explicit = false;
    let mut end_explicit = false;
    let mut fade_frames = match kind {
        OverlayKind::Title | OverlayKind::Fade => 6.0,
        OverlayKind::Subtitle => 3.0,
        OverlayKind::Bars => 0.0,
    };
    let mut size = match kind {
        OverlayKind::Title => 2.0,
        OverlayKind::Subtitle => 1.5,
        OverlayKind::Bars => 2.39,
        OverlayKind::Fade => 1.0,
    };
    let mut pos = None;
    let mut align = match kind {
        OverlayKind::Subtitle => OverlayAlign::Bottom,
        _ => OverlayAlign::Center,
    };

    for e in &stmt.entries {
        match e.key.as_str() {
            "type" => {}
            "text" => {
                if let Some(s) = e.value.as_str() {
                    text = s.to_string();
                } else {
                    bad_value(e, "quoted overlay string", errors);
                }
            }
            "color" => {
                if let Some(v) = e.value.as_vec3() {
                    color = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                    ];
                } else {
                    bad_value(e, "vec3 [r, g, b]", errors);
                }
            }
            "bg" => {
                if let Some(v) = e.value.as_vec4() {
                    bg = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                        v[3].clamp(0.0, 1.0),
                    ];
                } else if let Some(v) = e.value.as_vec3() {
                    bg = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                        bg[3],
                    ];
                } else {
                    bad_value(e, "vec4 [r, g, b, a] or vec3 [r, g, b]", errors);
                }
            }
            "start_frame" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_frame = n;
                        start_explicit = true;
                    } else {
                        bad_value(e, "non-negative frame", errors);
                    }
                } else {
                    bad_value(e, "frame number", errors);
                }
            }
            "end_frame" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        end_frame = n;
                        end_explicit = true;
                    } else {
                        bad_value(e, "non-negative frame", errors);
                    }
                } else {
                    bad_value(e, "frame number", errors);
                }
            }
            "start_beat" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        start_beat = Some(n);
                    } else {
                        bad_value(e, "non-negative beat", errors);
                    }
                } else {
                    bad_value(e, "beat number", errors);
                }
            }
            "end_beat" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        end_beat = Some(n);
                    } else {
                        bad_value(e, "non-negative beat", errors);
                    }
                } else {
                    bad_value(e, "beat number", errors);
                }
            }
            "fade" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n >= 0.0 {
                        fade_frames = n.clamp(0.0, 600.0);
                    } else {
                        bad_value(e, "non-negative frame fade", errors);
                    }
                } else {
                    bad_value(e, "fade frames", errors);
                }
            }
            "size" => {
                if let Some(n) = e.value.as_number() {
                    if n.is_finite() && n > 0.0 {
                        size = n.clamp(0.02, 10.0);
                    } else {
                        bad_value(e, "positive size/scale", errors);
                    }
                } else {
                    bad_value(e, "positive number", errors);
                }
            }
            "pos" => {
                if let Some(items) = e.value.as_list() {
                    if items.len() == 2 {
                        if let (Some(x), Some(y)) = (items[0].as_number(), items[1].as_number()) {
                            pos = Some([x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)]);
                            continue;
                        }
                    }
                }
                bad_value(e, "normalized [x, y] in 0..1", errors);
            }
            "align" => {
                let s = e.value.as_str().unwrap_or("");
                match s {
                    "center" => align = OverlayAlign::Center,
                    "top" => align = OverlayAlign::Top,
                    "bottom" => align = OverlayAlign::Bottom,
                    _ => {
                        errors.push(
                            Diagnostic::error("DSL004", format!("unknown align '{s}'"), e.span)
                                .with_hint("valid align: center, top, bottom"),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    if matches!(kind, OverlayKind::Title | OverlayKind::Subtitle) && text.trim().is_empty() {
        errors.push(Diagnostic::error(
            "DSL004",
            format!("overlay '{name}' requires non-empty text \"...\""),
            stmt.span,
        ));
    }

    Some(OverlaySpec {
        name,
        kind,
        text,
        color,
        bg,
        start_frame,
        end_frame,
        start_beat,
        end_beat,
        start_explicit,
        end_explicit,
        fade_frames,
        size,
        pos,
        align,
    })
}
