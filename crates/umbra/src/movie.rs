//! Thin director layer: the smallest useful shot/movie abstraction an agent
//! can drive (Phase A of the movie-engine roadmap, see `docs/PLAN.md`).
//!
//! A [`Movie`] is an ordered list of [`Shot`]s. Each shot is one Umbra scene
//! (DSL source) plus the inclusive scene-frame range to render from it; the
//! scene's own `animate` keyframes and camera define the motion and framing,
//! so a cut is simply the next shot's scene. [`render_movie`] validates the
//! movie, checks every shot before rendering anything (fail fast), renders
//! each shot through the existing frame-sequence path, renumbers frames
//! globally (`frames/frame_0000.png`, ...), and writes a JSON manifest
//! (`umbra/movie/v1`) with per-frame hashes and timings. Assembling video
//! (e.g. with ffmpeg) and audio are deliberately out of scope here.

use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::{
    check, render_frames, Diagnostic, FrameEntry, RenderOptions, SceneOptions, Span, UmbraError,
};

/// Manifest schema identifier written by [`render_movie`].
pub const MOVIE_MANIFEST_SCHEMA: &str = "umbra/movie/v1";

/// One shot: a scene plus the inclusive range of scene frames to render.
#[derive(Clone, Debug)]
pub struct Shot {
    /// Short unique name, e.g. `"opening"`. Used in the manifest.
    pub name: String,
    /// Umbra DSL scene source for this shot (modeling, animation, camera).
    pub scene: String,
    /// Inclusive scene-frame range, e.g. `0..=59` for 5 s at 12 fps.
    pub frames: RangeInclusive<u32>,
    /// Optional human/agent note describing the intended framing.
    pub camera_note: Option<String>,
}

impl Shot {
    pub fn new(
        name: impl Into<String>,
        scene: impl Into<String>,
        frames: RangeInclusive<u32>,
    ) -> Self {
        Self {
            name: name.into(),
            scene: scene.into(),
            frames,
            camera_note: None,
        }
    }

    pub fn with_camera_note(mut self, note: impl Into<String>) -> Self {
        self.camera_note = Some(note.into());
        self
    }

    /// Number of frames this shot contributes (0 for an empty range).
    pub fn frame_count(&self) -> u64 {
        let (start, end) = (*self.frames.start(), *self.frames.end());
        if end >= start {
            u64::from(end - start) + 1
        } else {
            0
        }
    }
}

/// An ordered list of shots at a fixed frame rate.
#[derive(Clone, Debug)]
pub struct Movie {
    pub title: String,
    pub fps: u32,
    pub shots: Vec<Shot>,
}

impl Movie {
    pub fn new(title: impl Into<String>, fps: u32, shots: Vec<Shot>) -> Self {
        Self {
            title: title.into(),
            fps,
            shots,
        }
    }

    pub fn total_frames(&self) -> u64 {
        self.shots.iter().map(Shot::frame_count).sum()
    }

    /// Runtime in seconds at `fps` (0.0 when `fps` is 0).
    pub fn duration_seconds(&self) -> f64 {
        if self.fps == 0 {
            0.0
        } else {
            self.total_frames() as f64 / f64::from(self.fps)
        }
    }

    /// Structural validation only; scene sources are checked in
    /// [`render_movie`] before any frame is rendered.
    pub fn validate(&self) -> Result<(), UmbraError> {
        let mut diags = Vec::new();
        if self.title.trim().is_empty() {
            diags.push(Diagnostic::error(
                "MOV001",
                "movie title must not be empty",
                Span::default(),
            ));
        }
        if !(1..=240).contains(&self.fps) {
            diags.push(
                Diagnostic::error(
                    "MOV002",
                    format!("movie fps {} is outside 1..=240", self.fps),
                    Span::default(),
                )
                .with_hint("12 or 24 fps is typical for an animated short"),
            );
        }
        if self.shots.is_empty() {
            diags.push(Diagnostic::error(
                "MOV003",
                "movie must contain at least one shot",
                Span::default(),
            ));
        }
        let mut names = HashSet::new();
        for shot in &self.shots {
            if shot.name.trim().is_empty() {
                diags.push(Diagnostic::error(
                    "MOV004",
                    "shot name must not be empty",
                    Span::default(),
                ));
            } else if !names.insert(shot.name.clone()) {
                diags.push(Diagnostic::error(
                    "MOV005",
                    format!("duplicate shot name '{}'", shot.name),
                    Span::default(),
                ));
            }
            if shot.frame_count() == 0 {
                diags.push(
                    Diagnostic::error(
                        "MOV006",
                        format!(
                            "shot '{}' has an empty frame range {}..={}",
                            shot.name,
                            shot.frames.start(),
                            shot.frames.end()
                        ),
                        Span::default(),
                    )
                    .with_hint("frame ranges are inclusive, e.g. 0..=59"),
                );
            }
            if shot.scene.trim().is_empty() {
                diags.push(Diagnostic::error(
                    "MOV007",
                    format!("shot '{}' has an empty scene source", shot.name),
                    Span::default(),
                ));
            }
        }
        if diags.is_empty() {
            Ok(())
        } else {
            Err(UmbraError::Usage {
                diagnostics: diags,
                scene: None,
            })
        }
    }
}

/// Rendered result for one shot. `frames[i].output` points at the globally
/// renumbered PNG; `frames[i].frame` keeps the original scene frame number.
#[derive(Clone, Debug)]
pub struct ShotOutput {
    pub name: String,
    pub camera_note: Option<String>,
    /// Global frame index of this shot's first frame.
    pub first_frame: u64,
    pub frames: Vec<FrameEntry>,
    pub backend: &'static str,
    pub duration_ms: u64,
}

/// Rendered result for a whole movie.
#[derive(Clone, Debug)]
pub struct MovieOutput {
    pub title: String,
    pub fps: u32,
    pub shots: Vec<ShotOutput>,
    pub total_frames: u64,
    pub duration_seconds: f64,
    pub total_duration_ms: u64,
    /// Path of the written `manifest.json` (`umbra/movie/v1`).
    pub manifest_path: PathBuf,
}

fn io_error(message: String) -> UmbraError {
    UmbraError::Io {
        diagnostics: vec![Diagnostic::error("IO002", message, Span::default())],
        scene: None,
    }
}

/// Validate, check, and render every shot into `out_dir`.
///
/// Frames land in `out_dir/frames/frame_0000.png` with global numbering in
/// shot order, ready for an external assembler, e.g.
/// `ffmpeg -framerate <fps> -i frames/frame_%04d.png out.mp4`.
/// A `manifest.json` describing shots, frames, hashes, and timings is
/// written beside them. Nothing is rendered if validation or any shot
/// check fails.
pub fn render_movie(
    movie: &Movie,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    out_dir: &Path,
) -> Result<MovieOutput, UmbraError> {
    movie.validate()?;
    for shot in &movie.shots {
        check(&shot.scene, opts).map_err(|mut e| {
            // Tag diagnostics with the shot so an agent knows which scene to fix.
            let diags = match &mut e {
                UmbraError::Validation { diagnostics, .. }
                | UmbraError::Parse { diagnostics }
                | UmbraError::Io { diagnostics, .. }
                | UmbraError::Render { diagnostics, .. }
                | UmbraError::Usage { diagnostics, .. } => diagnostics,
            };
            for d in diags.iter_mut() {
                d.message = format!("shot '{}': {}", shot.name, d.message);
            }
            e
        })?;
    }

    let frames_dir = out_dir.join("frames");
    std::fs::create_dir_all(&frames_dir)
        .map_err(|e| io_error(format!("cannot create {}: {e}", frames_dir.display())))?;

    let total_t0 = Instant::now();
    let mut shot_outputs = Vec::new();
    let mut global: u64 = 0;
    for (index, shot) in movie.shots.iter().enumerate() {
        let shot_t0 = Instant::now();
        let staging = frames_dir.join(format!(".shot{index:02}_{{frame}}.png"));
        let seq = render_frames(
            &shot.scene,
            opts,
            render_opts,
            shot.frames.clone(),
            &staging,
        )?;
        let first_frame = global;
        let mut entries = Vec::with_capacity(seq.frames.len());
        for mut entry in seq.frames {
            let dest = frames_dir.join(format!("frame_{global:04}.png"));
            std::fs::rename(&entry.output, &dest).map_err(|e| {
                io_error(format!(
                    "cannot move {} to {}: {e}",
                    entry.output.display(),
                    dest.display()
                ))
            })?;
            entry.output = dest;
            entries.push(entry);
            global += 1;
        }
        shot_outputs.push(ShotOutput {
            name: shot.name.clone(),
            camera_note: shot.camera_note.clone(),
            first_frame,
            frames: entries,
            backend: seq.backend,
            duration_ms: shot_t0.elapsed().as_millis() as u64,
        });
    }

    let output = MovieOutput {
        title: movie.title.clone(),
        fps: movie.fps,
        shots: shot_outputs,
        total_frames: global,
        duration_seconds: movie.duration_seconds(),
        total_duration_ms: total_t0.elapsed().as_millis() as u64,
        manifest_path: out_dir.join("manifest.json"),
    };
    std::fs::write(&output.manifest_path, manifest_json(&output))
        .map_err(|e| io_error(format!("cannot write manifest: {e}")))?;
    Ok(output)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn manifest_json(output: &MovieOutput) -> String {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"schema\": \"{MOVIE_MANIFEST_SCHEMA}\",\n"));
    s.push_str(&format!(
        "  \"title\": \"{}\",\n",
        json_escape(&output.title)
    ));
    s.push_str(&format!("  \"fps\": {},\n", output.fps));
    s.push_str(&format!("  \"total_frames\": {},\n", output.total_frames));
    s.push_str(&format!(
        "  \"duration_seconds\": {:.3},\n",
        output.duration_seconds
    ));
    s.push_str(&format!(
        "  \"total_duration_ms\": {},\n",
        output.total_duration_ms
    ));
    s.push_str("  \"shots\": [\n");
    for (i, shot) in output.shots.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!(
            "      \"name\": \"{}\",\n",
            json_escape(&shot.name)
        ));
        match &shot.camera_note {
            Some(note) => s.push_str(&format!(
                "      \"camera_note\": \"{}\",\n",
                json_escape(note)
            )),
            None => s.push_str("      \"camera_note\": null,\n"),
        }
        s.push_str(&format!("      \"first_frame\": {},\n", shot.first_frame));
        s.push_str(&format!("      \"frame_count\": {},\n", shot.frames.len()));
        s.push_str(&format!("      \"backend\": \"{}\",\n", shot.backend));
        s.push_str(&format!("      \"duration_ms\": {},\n", shot.duration_ms));
        s.push_str("      \"frames\": [\n");
        for (j, frame) in shot.frames.iter().enumerate() {
            let file = frame
                .output
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            s.push_str(&format!(
                "        {{\"global_frame\": {}, \"scene_frame\": {}, \"file\": \"frames/{}\", \"sha256\": \"{}\", \"duration_ms\": {}}}{}\n",
                shot.first_frame + j as u64,
                frame.frame,
                json_escape(&file),
                frame.sha256,
                frame.duration_ms,
                if j + 1 == shot.frames.len() { "" } else { "," }
            ));
        }
        s.push_str("      ]\n");
        s.push_str(if i + 1 == output.shots.len() {
            "    }\n"
        } else {
            "    },\n"
        });
    }
    s.push_str("  ]\n}\n");
    s
}
