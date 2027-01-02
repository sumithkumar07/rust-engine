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
use std::sync::Arc;
use std::time::Instant;

use crate::{
    check, render_frames_with_progress_and_cancel, scene_audio_clips, Diagnostic, FrameEntry,
    RenderOptions, SceneOptions, Span, UmbraError,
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
    /// Per-shot asset root: relative import/texture/audio paths in this
    /// shot resolve (sandboxed) against this directory instead of the
    /// movie-level `SceneOptions::base_dir`.
    pub base_dir: Option<PathBuf>,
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
            base_dir: None,
        }
    }

    pub fn with_camera_note(mut self, note: impl Into<String>) -> Self {
        self.camera_note = Some(note.into());
        self
    }

    pub fn with_base_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.base_dir = Some(dir.into());
        self
    }

    fn scene_options(&self, opts: &SceneOptions) -> SceneOptions {
        let mut effective = opts.clone();
        if self.base_dir.is_some() {
            effective.base_dir = self.base_dir.clone();
        }
        effective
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
    /// Dialogue lines with global (movie-level) timing, for subtitles/audio.
    pub dialogue: Vec<DialogueLine>,
}

/// One spoken line. Timing is global movie seconds. `audio` is an optional
/// user-supplied WAV (PCM16) path relative to the movie file; without it a
/// soft placeholder tone is generated (no TTS — see docs/PLAN.md Phase C).
#[derive(Clone, Debug)]
pub struct DialogueLine {
    pub speaker: String,
    pub start_seconds: f64,
    pub duration_seconds: f64,
    pub text: String,
    pub audio: Option<String>,
}

impl Movie {
    pub fn new(title: impl Into<String>, fps: u32, shots: Vec<Shot>) -> Self {
        Self {
            title: title.into(),
            fps,
            shots,
            dialogue: Vec::new(),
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
        if self.shots.len() > 10_000 {
            diags.push(Diagnostic::error(
                "MOV003",
                "movie exceeds 10,000 shot safety limit",
                Span::default(),
            ));
        }
        if self.total_frames() > 1_000_000 {
            diags.push(Diagnostic::error(
                "MOV006",
                "movie exceeds 1,000,000 total frame safety limit",
                Span::default(),
            ));
        }
        for line in &self.dialogue {
            if !line.start_seconds.is_finite()
                || !line.duration_seconds.is_finite()
                || line.start_seconds < 0.0
                || line.duration_seconds <= 0.0
                || line.start_seconds > 86_400.0
                || line.duration_seconds > 86_400.0
            {
                diags.push(Diagnostic::error(
                    "MOV021",
                    "dialogue timing must be finite, start >= 0, duration > 0, both <= 86400s",
                    Span::default(),
                ));
                break;
            }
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
    /// Frames reused from a previous render (`--resume`); their
    /// `rays`/`duration_ms` are 0 and hashes are of the existing files.
    pub resumed_frames: u64,
}

/// Progress event emitted after each movie frame is written (or
/// reused under resume), so long renders never go silent.
#[derive(Clone, Debug)]
pub struct MovieProgress {
    pub shot_index: usize,
    pub shot_name: String,
    /// Scene frame number just completed.
    pub scene_frame: u32,
    /// Global frames completed so far (1-based count).
    pub frames_done: u64,
    pub total_frames: u64,
    pub elapsed_ms: u64,
    pub resumed: bool,
}

/// Movie progress callback (see [`MovieProgress`]).
pub type MovieProgressCallback = Arc<dyn Fn(&MovieProgress) + Send + Sync>;
pub type MovieCancelCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Options for [`render_movie_with_options`] /
/// [`render_movie_dsl_with_options`].
#[derive(Clone, Default)]
pub struct MovieRenderOptions {
    /// Reuse existing non-empty PNG frames in the output frames
    /// directory instead of re-rendering them (interrupted renders
    /// resume where they stopped). Invalid/empty files re-render.
    pub resume: bool,
    /// Called after every frame (rendered or resumed).
    pub progress: Option<MovieProgressCallback>,
    /// Checked between frames; completed PNGs are kept for `resume`.
    pub cancelled: Option<MovieCancelCheck>,
}

impl std::fmt::Debug for MovieRenderOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MovieRenderOptions")
            .field("resume", &self.resume)
            .field("progress", &self.progress.as_ref().map(|_| "<callback>"))
            .field("cancelled", &self.cancelled.as_ref().map(|_| "<callback>"))
            .finish()
    }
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
    pub dialogue: Vec<DialogueLine>,
    /// Path of the written `manifest.json` (`umbra/movie/v1`).
    pub manifest_path: PathBuf,
    /// Frames reused under resume (0 for a fresh render).
    pub resumed_frames: u64,
    /// Mixed movie audio WAV (scene audio + dialogue), when the
    /// `.movie` pipeline wrote one.
    pub audio_output: Option<PathBuf>,
    pub audio_lufs: Option<f32>,
    pub audio_peak_db: Option<f32>,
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
    render_movie_with_options(
        movie,
        opts,
        render_opts,
        out_dir,
        &MovieRenderOptions::default(),
    )
}

/// [`render_movie`] with progress reporting and resume: existing
/// valid PNG frames are reused when `movie_opts.resume` is set, and
/// `movie_opts.progress` fires after every frame.
pub fn render_movie_with_options(
    movie: &Movie,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    out_dir: &Path,
    movie_opts: &MovieRenderOptions,
) -> Result<MovieOutput, UmbraError> {
    movie.validate()?;
    for shot in &movie.shots {
        check(&shot.scene, &shot.scene_options(opts)).map_err(|mut e| {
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
    let total_frames = movie.total_frames();
    let mut shot_outputs = Vec::new();
    let mut global: u64 = 0;
    let mut total_resumed: u64 = 0;
    let emit =
        |shot_index: usize, shot_name: &str, scene_frame: u32, frames_done: u64, resumed: bool| {
            if let Some(cb) = &movie_opts.progress {
                cb(&MovieProgress {
                    shot_index,
                    shot_name: shot_name.to_string(),
                    scene_frame,
                    frames_done,
                    total_frames,
                    elapsed_ms: total_t0.elapsed().as_millis() as u64,
                    resumed,
                });
            }
        };
    for (index, shot) in movie.shots.iter().enumerate() {
        let shot_t0 = Instant::now();
        let first_frame = global;
        let scene_frames: Vec<u32> = shot.frames.clone().collect();
        let mut entries: Vec<FrameEntry> = Vec::with_capacity(scene_frames.len());
        let mut backend: &'static str = "resumed";
        let mut shot_resumed: u64 = 0;
        // Walk the shot in segments of resumed vs missing frames so
        // progress stays in frame order and missing ranges still
        // render as one sequence (cache/temporal session intact).
        let mut pos = 0usize;
        while pos < scene_frames.len() {
            let dest = frames_dir.join(format!("frame_{:04}.png", first_frame + pos as u64));
            let reusable = movie_opts.resume && is_valid_png_file(&dest);
            let mut seg_end = pos + 1;
            while seg_end < scene_frames.len() {
                let d = frames_dir.join(format!("frame_{:04}.png", first_frame + seg_end as u64));
                if (movie_opts.resume && is_valid_png_file(&d)) != reusable {
                    break;
                }
                seg_end += 1;
            }
            if reusable {
                for (off, &scene_frame) in scene_frames[pos..seg_end].iter().enumerate() {
                    let dest = frames_dir
                        .join(format!("frame_{:04}.png", first_frame + (pos + off) as u64));
                    let sha = std::fs::read(&dest)
                        .map(|b| crate::sha256_hex(&b))
                        .unwrap_or_default();
                    entries.push(FrameEntry {
                        frame: scene_frame,
                        output: dest,
                        sha256: sha,
                        rays: 0,
                        duration_ms: 0,
                    });
                    shot_resumed += 1;
                    emit(
                        index,
                        &shot.name,
                        scene_frame,
                        first_frame + (pos + off) as u64 + 1,
                        true,
                    );
                    if movie_opts.cancelled.as_ref().is_some_and(|check| check()) {
                        return Err(UmbraError::Usage {
                            diagnostics: vec![Diagnostic::error(
                                "RND007",
                                format!(
                                    "movie render cancelled after {} frames; completed frames are kept in {}",
                                    first_frame + (pos + off) as u64 + 1,
                                    frames_dir.display()
                                ),
                                Span::default(),
                            )
                            .with_hint(
                                "re-run with --resume (CLI) or resume=true (umbra_movie) to reuse completed frames",
                            )],
                            scene: None,
                        });
                    }
                }
            } else {
                let staging = frames_dir.join(format!(".shot{index:02}_{{frame}}.png"));
                let seg_first_global = first_frame + pos as u64;
                let mut cb = |scene_frame: u32, done: usize, _total: usize| {
                    emit(
                        index,
                        &shot.name,
                        scene_frame,
                        seg_first_global + done as u64,
                        false,
                    );
                };
                let seq = render_frames_with_progress_and_cancel(
                    &shot.scene,
                    &shot.scene_options(opts),
                    render_opts,
                    scene_frames[pos]..=scene_frames[seg_end - 1],
                    &staging,
                    Some(&mut cb),
                    movie_opts.cancelled.as_deref(),
                )?;
                backend = seq.backend;
                let sequence_cancelled = seq.cancelled;
                for (off, mut entry) in seq.frames.into_iter().enumerate() {
                    let dest = frames_dir
                        .join(format!("frame_{:04}.png", first_frame + (pos + off) as u64));
                    std::fs::rename(&entry.output, &dest).map_err(|e| {
                        io_error(format!(
                            "cannot move {} to {}: {e}",
                            entry.output.display(),
                            dest.display()
                        ))
                    })?;
                    entry.output = dest;
                    entries.push(entry);
                }
                if sequence_cancelled {
                    return Err(UmbraError::Usage {
                        diagnostics: vec![Diagnostic::error(
                            "RND007",
                            format!(
                                "movie render cancelled after {} frames; completed frames are kept in {}",
                                global + entries.len() as u64,
                                frames_dir.display()
                            ),
                            Span::default(),
                        )
                        .with_hint("re-run with --resume (CLI) or resume=true (umbra_movie) to reuse completed frames")],
                        scene: None,
                    });
                }
            }
            pos = seg_end;
        }
        global += scene_frames.len() as u64;
        total_resumed += shot_resumed;
        shot_outputs.push(ShotOutput {
            name: shot.name.clone(),
            camera_note: shot.camera_note.clone(),
            first_frame,
            frames: entries,
            backend,
            duration_ms: shot_t0.elapsed().as_millis() as u64,
            resumed_frames: shot_resumed,
        });
    }

    let output = MovieOutput {
        title: movie.title.clone(),
        fps: movie.fps,
        shots: shot_outputs,
        total_frames: global,
        duration_seconds: movie.duration_seconds(),
        total_duration_ms: total_t0.elapsed().as_millis() as u64,
        dialogue: movie.dialogue.clone(),
        manifest_path: out_dir.join("manifest.json"),
        resumed_frames: total_resumed,
        audio_output: None,
        audio_lufs: None,
        audio_peak_db: None,
    };
    std::fs::write(&output.manifest_path, manifest_json(&output))
        .map_err(|e| io_error(format!("cannot write manifest: {e}")))?;
    Ok(output)
}

/// Resume reuse gate: file exists, is non-empty, and starts with the
/// PNG signature (a truncated frame from an interrupted render is
/// re-rendered, never trusted).
fn is_valid_png_file(path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    if f.metadata().map(|m| m.len()).unwrap_or(0) < 33 {
        return false;
    }
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && magic == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]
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
    s.push_str(&format!(
        "  \"resumed_frames\": {},\n",
        output.resumed_frames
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
        s.push_str(&format!(
            "      \"resumed_frames\": {},\n",
            shot.resumed_frames
        ));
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
    s.push_str("  ],\n  \"dialogue\": [\n");
    for (i, d) in output.dialogue.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"speaker\": \"{}\", \"start_seconds\": {:.3}, \"duration_seconds\": {:.3}, \"text\": \"{}\", \"audio\": {}}}{}\n",
            json_escape(&d.speaker), d.start_seconds, d.duration_seconds,
            json_escape(&d.text),
            d.audio.as_ref().map(|a| format!("\"{}\"", json_escape(a))).unwrap_or_else(|| "null".into()),
            if i + 1 == output.dialogue.len() { "" } else { "," }
        ));
    }
    s.push_str("  ]\n}\n");
    s
}

// ---------------------------------------------------------------------------
// Phase C: .movie DSL + dialogue/subtitles/audio.
//
// ```text
// movie "The Lost Lamp" {
//   fps 12; width 480; height 270; samples 8;
//   shot "opening" {
//     scene "shot1.umbra"; frames 0..71; camera "wide, cottage at dusk";
//     dialogue "Milo" at 1.0 for 2.5 "The lamp is out again!";
//     dialogue "Zib"  at 4.0 for 2.0 "Then we relight it." audio "zib1.wav";
//   }
// }
// ```
// Dialogue timing is shot-relative seconds; it is converted to global
// movie timing on compile. Diagnostics: MOV010+ (parse), MOV020+ (semantic).

/// Parsed `.movie` file: a [`Movie`] plus render settings from the file.
#[derive(Clone, Debug)]
pub struct MovieDsl {
    pub movie: Movie,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub samples: Option<u32>,
    pub quality: Option<crate::QualityPreset>,
    pub seed_mode: Option<crate::SeedMode>,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Num(f64),
    Range(u32, u32),
    LBrace,
    RBrace,
    Semi,
}

fn tokenize_movie(src: &str) -> Result<Vec<(Tok, u32)>, UmbraError> {
    let mut toks = Vec::new();
    let mut line = 1u32;
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let err = |msg: String, line: u32| UmbraError::Parse {
        diagnostics: vec![Diagnostic::error(
            "MOV010",
            msg,
            Span {
                line: line as usize,
                column: 1,
                ..Span::default()
            },
        )],
    };
    while i < chars.len() {
        let c = chars[i];
        match c {
            '\n' => {
                line += 1;
                i += 1;
            }
            c if c.is_whitespace() => i += 1,
            '/' if chars.get(i + 1) == Some(&'/') => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '{' => {
                toks.push((Tok::LBrace, line));
                i += 1;
            }
            '}' => {
                toks.push((Tok::RBrace, line));
                i += 1;
            }
            ';' => {
                toks.push((Tok::Semi, line));
                i += 1;
            }
            '"' => {
                let start = line;
                i += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        i += 1;
                        s.push(match chars[i] {
                            'n' => '\n',
                            other => other,
                        });
                    } else {
                        if chars[i] == '\n' {
                            line += 1;
                        }
                        s.push(chars[i]);
                    }
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(err("unterminated string in .movie file".into(), start));
                }
                i += 1;
                toks.push((Tok::Str(s), start));
            }
            c if c.is_ascii_digit()
                || (c == '-' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) =>
            {
                let start = i;
                if c == '-' {
                    i += 1;
                }
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                // frame range 0..59
                if chars.get(i) == Some(&'.') && chars.get(i + 1) == Some(&'.') {
                    let a: String = chars[start..i].iter().collect();
                    i += 2;
                    let bstart = i;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    let b: String = chars[bstart..i].iter().collect();
                    let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) else {
                        return Err(err("bad frame range".into(), line));
                    };
                    toks.push((Tok::Range(a, b), line));
                } else {
                    if chars.get(i) == Some(&'.') {
                        i += 1;
                        while i < chars.len() && chars[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    let text: String = chars[start..i].iter().collect();
                    let n: f64 = text
                        .parse()
                        .map_err(|_| err(format!("bad number '{text}'"), line))?;
                    toks.push((Tok::Num(n), line));
                }
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                toks.push((Tok::Ident(chars[start..i].iter().collect()), line));
            }
            other => {
                return Err(err(
                    format!("unexpected character '{other}' in .movie file"),
                    line,
                ))
            }
        }
    }
    Ok(toks)
}

struct MovieParser {
    toks: Vec<(Tok, u32)>,
    pos: usize,
}

impl MovieParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|(t, _)| t)
    }
    fn line(&self) -> u32 {
        self.toks.get(self.pos).map(|(_, l)| *l).unwrap_or(1)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).map(|(t, _)| t.clone());
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn err(&self, code: &'static str, msg: String) -> UmbraError {
        UmbraError::Parse {
            diagnostics: vec![Diagnostic::error(
                code,
                msg,
                Span {
                    line: self.line() as usize,
                    column: 1,
                    ..Span::default()
                },
            )
            .with_hint("see docs/DSL.md (.movie format) or `umbra spec`")],
        }
    }
    fn expect_ident(&mut self, want: &str) -> Result<(), UmbraError> {
        match self.next() {
            Some(Tok::Ident(s)) if s == want => Ok(()),
            other => Err(self.err("MOV011", format!("expected '{want}', found {other:?}"))),
        }
    }
    fn expect_str(&mut self, what: &str) -> Result<String, UmbraError> {
        match self.next() {
            Some(Tok::Str(s)) => Ok(s),
            other => Err(self.err("MOV011", format!("expected {what} string, found {other:?}"))),
        }
    }
    fn expect_word(&mut self, what: &str) -> Result<String, UmbraError> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(self.err("MOV011", format!("expected {what} word, found {other:?}"))),
        }
    }
    fn expect_num(&mut self, what: &str) -> Result<f64, UmbraError> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(n),
            other => Err(self.err("MOV011", format!("expected {what} number, found {other:?}"))),
        }
    }
    fn expect(&mut self, want: &Tok) -> Result<(), UmbraError> {
        match self.next() {
            Some(t) if &t == want => Ok(()),
            other => Err(self.err("MOV011", format!("expected {want:?}, found {other:?}"))),
        }
    }
    fn semi(&mut self) {
        if self.peek() == Some(&Tok::Semi) {
            self.pos += 1;
        }
    }
}

/// Parse a `.movie` file. Scene files are resolved relative to `base_dir`
/// and read into shot scene sources; dialogue timing becomes global.
pub fn parse_movie(source: &str, base_dir: &Path) -> Result<MovieDsl, UmbraError> {
    if source.len() > 1024 * 1024 {
        return Err(UmbraError::Parse {
            diagnostics: vec![Diagnostic::error(
                "MOV010",
                "movie source exceeds 1,048,576 byte limit",
                Span::default(),
            )],
        });
    }
    let mut p = MovieParser {
        toks: tokenize_movie(source)?,
        pos: 0,
    };
    p.expect_ident("movie")?;
    let title = p.expect_str("movie title")?;
    p.expect(&Tok::LBrace)?;
    let (mut fps, mut width, mut height, mut samples) = (12u32, None, None, None);
    let (mut quality, mut seed_mode) = (None, None);
    let mut shots: Vec<Shot> = Vec::new();
    let mut dialogue: Vec<DialogueLine> = Vec::new();
    let mut shot_start_frame: u64 = 0;
    loop {
        match p.next() {
            Some(Tok::RBrace) | None => break,
            Some(Tok::Ident(kw)) => {
                match kw.as_str() {
                    "fps" | "width" | "height" | "samples" => {
                        let max = match kw.as_str() {
                            "fps" => 240.0,
                            "samples" => 4096.0,
                            _ => 8192.0,
                        };
                        let v = p.expect_num(&kw)?;
                        if !v.is_finite() || v.fract() != 0.0 || !(1.0..=max).contains(&v) {
                            return Err(p.err(
                                "MOV014",
                                format!("movie {kw} must be an integer in 1..={max:.0}"),
                            ));
                        }
                        match kw.as_str() {
                            "fps" => fps = v as u32,
                            "width" => width = Some(v as u32),
                            "height" => height = Some(v as u32),
                            _ => samples = Some(v as u32),
                        }
                        p.semi();
                    }
                    "quality" => {
                        let name = p.expect_word("quality preset")?;
                        quality = Some(crate::QualityPreset::from_name(&name).ok_or_else(|| {
                            p.err("MOV014", format!("unknown quality preset '{name}' (preview, draft, final)"))
                        })?);
                        p.semi();
                    }
                    "seed_mode" => {
                        let name = p.expect_word("seed mode")?;
                        seed_mode = Some(crate::SeedMode::from_name(&name).ok_or_else(|| {
                            p.err("MOV014", format!("unknown seed_mode '{name}' (temporal, stable)"))
                        })?);
                        p.semi();
                    }
                    "shot" => {
                        let name = p.expect_str("shot name")?;
                        p.expect(&Tok::LBrace)?;
                        let (mut scene_file, mut frames, mut camera) =
                            (None::<String>, None::<(u32, u32)>, None::<String>);
                        let mut lines: Vec<DialogueLine> = Vec::new();
                        loop {
                            match p.next() {
                            Some(Tok::RBrace) | None => break,
                            Some(Tok::Ident(k)) => match k.as_str() {
                                "scene" => { scene_file = Some(p.expect_str("scene file")?); p.semi(); }
                                "frames" => match p.next() {
                                    Some(Tok::Range(a, b)) => { frames = Some((a, b)); p.semi(); }
                                    other => return Err(p.err("MOV012", format!("shot '{name}': frames needs a range like 0..59, found {other:?}"))),
                                },
                                "camera" => { camera = Some(p.expect_str("camera note")?); p.semi(); }
                                "dialogue" => {
                                    let speaker = p.expect_str("dialogue speaker")?;
                                    p.expect_ident("at")?;
                                    let at = p.expect_num("dialogue start seconds")?;
                                    p.expect_ident("for")?;
                                    let dur = p.expect_num("dialogue duration seconds")?;
                                    let text = p.expect_str("dialogue text")?;
                                    let mut audio = None;
                                    if matches!(p.peek(), Some(Tok::Ident(s)) if s == "audio") {
                                        p.pos += 1;
                                        audio = Some(p.expect_str("dialogue audio wav")?);
                                    }
                                    p.semi();
                                    if !at.is_finite()
                                        || !dur.is_finite()
                                        || at < 0.0
                                        || dur <= 0.0
                                        || at > 86_400.0
                                        || dur > 86_400.0
                                    {
                                        return Err(p.err("MOV021", format!("shot '{name}': dialogue timing must be at >= 0 and for > 0")));
                                    }
                                    lines.push(DialogueLine {
                                        speaker,
                                        start_seconds: at, // shot-relative for now
                                        duration_seconds: dur,
                                        text,
                                        audio,
                                    });
                                }
                                other => return Err(p.err("MOV013", format!("shot '{name}': unknown key '{other}' (scene, frames, camera, dialogue)"))),
                            },
                            other => return Err(p.err("MOV013", format!("shot '{name}': unexpected {other:?}"))),
                        }
                        }
                        let Some(scene_file) = scene_file else {
                            return Err(p.err("MOV020", format!("shot '{name}' has no scene file")));
                        };
                        if scene_file.contains("..") || Path::new(&scene_file).is_absolute() {
                            return Err(p.err("MOV022", format!("shot '{name}': scene path must stay inside the movie directory")));
                        }
                        let (a, b) = frames.unwrap_or((0, 59));
                        let scene_src = std::fs::read_to_string(base_dir.join(&scene_file))
                            .map_err(|e| {
                                p.err(
                                    "MOV023",
                                    format!("shot '{name}': cannot read scene '{scene_file}': {e}"),
                                )
                            })?;
                        let shot_seconds = shot_start_frame as f64 / f64::from(fps.max(1));
                        for mut d in lines {
                            d.start_seconds += shot_seconds;
                            dialogue.push(d);
                        }
                        let mut shot =
                            Shot::new(name, scene_src, a..=b).with_base_dir(base_dir.to_path_buf());
                        if let Some(note) = camera {
                            shot = shot.with_camera_note(note);
                        }
                        shot_start_frame += shot.frame_count();
                        shots.push(shot);
                    }
                    other => {
                        return Err(p.err(
                            "MOV014",
                            format!(
                                "unknown movie key '{other}' (fps, width, height, samples, quality, seed_mode, shot)"
                            ),
                        ))
                    }
                }
            }
            other => return Err(p.err("MOV014", format!("unexpected {other:?} in movie body"))),
        }
    }
    let mut movie = Movie::new(title, fps, shots);
    movie.dialogue = dialogue;
    movie.validate()?;
    Ok(MovieDsl {
        movie,
        width,
        height,
        samples,
        quality,
        seed_mode,
    })
}

/// SRT subtitle text for the movie's dialogue (global timing).
pub fn subtitles_srt(movie: &Movie) -> String {
    fn ts(sec: f64) -> String {
        let sec = if sec.is_finite() {
            sec.clamp(0.0, 86_400.0)
        } else {
            0.0
        };
        let ms = (sec * 1000.0).round() as u64;
        format!(
            "{:02}:{:02}:{:02},{:03}",
            ms / 3_600_000,
            (ms / 60_000) % 60,
            (ms / 1000) % 60,
            ms % 1000
        )
    }
    let mut out = String::new();
    for (i, d) in movie.dialogue.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}: {}\n\n",
            i + 1,
            ts(d.start_seconds),
            ts(d.start_seconds + d.duration_seconds),
            d.speaker,
            d.text
        ));
    }
    out
}

const AUDIO_RATE: u32 = 22_050;

/// Build the dialogue audio track as 16-bit mono WAV bytes: user WAVs
/// (PCM16, any rate/channels, resampled nearest) mixed at their line
/// offsets, otherwise a soft placeholder tone per line (pitch varies by
/// speaker). Placeholder only — this is not speech/TTS.
pub fn dialogue_wav(movie: &Movie, base_dir: &Path) -> Result<Vec<u8>, UmbraError> {
    let total = (movie.duration_seconds() * f64::from(AUDIO_RATE)).ceil() as usize
        + AUDIO_RATE as usize / 2;
    let mut mix = vec![0f32; total.max(1)];
    for d in &movie.dialogue {
        let start = (d.start_seconds * f64::from(AUDIO_RATE)) as usize;
        let len = (d.duration_seconds * f64::from(AUDIO_RATE)) as usize;
        if let Some(rel) = &d.audio {
            if rel.contains("..") || Path::new(rel).is_absolute() {
                return Err(io_error(format!(
                    "dialogue audio path '{rel}' must stay inside the movie directory"
                )));
            }
            let bytes = std::fs::read(base_dir.join(rel))
                .map_err(|e| io_error(format!("cannot read dialogue audio '{rel}': {e}")))?;
            let (rate, samples) = parse_wav_pcm16(&bytes)
                .ok_or_else(|| io_error(format!("dialogue audio '{rel}' is not a PCM16 WAV")))?;
            for i in 0..len.min(mix.len().saturating_sub(start)) {
                let src = (i as f64 * f64::from(rate) / f64::from(AUDIO_RATE)) as usize;
                if let Some(&s) = samples.get(src) {
                    mix[start + i] += s;
                }
            }
        } else {
            // Placeholder: gentle two-tone blip, pitch keyed by speaker name.
            let hash: u32 = d
                .speaker
                .bytes()
                .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
            let freq = 220.0 + f64::from(hash % 220);
            for i in 0..len.min(mix.len().saturating_sub(start)) {
                let t = i as f64 / f64::from(AUDIO_RATE);
                let env = ((i as f64 / len.max(1) as f64) * std::f64::consts::PI).sin();
                let f = if (t * 3.0) as u32 % 2 == 0 {
                    freq
                } else {
                    freq * 1.25
                };
                mix[start + i] += (0.16 * env * (2.0 * std::f64::consts::PI * f * t).sin()) as f32;
            }
        }
    }
    let mut wav = Vec::with_capacity(44 + mix.len() * 2);
    let data_len = (mix.len() * 2) as u32;
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&AUDIO_RATE.to_le_bytes());
    wav.extend_from_slice(&(AUDIO_RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for s in mix {
        wav.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    Ok(wav)
}

fn parse_wav_pcm16(bytes: &[u8]) -> Option<(u32, Vec<f32>)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut rate = 0u32;
    let mut channels = 1u16;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body = bytes.get(pos + 8..pos + 8 + size)?;
        match id {
            b"fmt " => {
                if u16::from_le_bytes(body.get(0..2)?.try_into().ok()?) != 1 {
                    return None;
                }
                channels = u16::from_le_bytes(body.get(2..4)?.try_into().ok()?);
                rate = u32::from_le_bytes(body.get(4..8)?.try_into().ok()?);
                if u16::from_le_bytes(body.get(14..16)?.try_into().ok()?) != 16 {
                    return None;
                }
            }
            b"data" => {
                if rate == 0 {
                    return None;
                }
                let ch = usize::from(channels.max(1));
                let mut out = Vec::new();
                for frame in body.chunks_exact(2 * ch) {
                    let mut acc = 0f32;
                    for c in 0..ch {
                        acc += f32::from(i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]))
                            / 32768.0;
                    }
                    out.push(acc / ch as f32);
                }
                return Some((rate, out));
            }
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    None
}

/// Mix the full movie audio timeline to a stereo WAV: every shot's
/// scene `audio` tracks (offset to the shot, capped at the shot end)
/// plus dialogue (user WAVs / placeholder tones), loudness-normalized
/// together to -16 LUFS. Scene audio is never silently dropped.
fn write_movie_audio(
    movie: &Movie,
    opts: &SceneOptions,
    base_dir: &Path,
    wav_path: &Path,
) -> Result<(f32, f32), UmbraError> {
    let mut clips: Vec<umbra_io::AudioClipSpec> = Vec::new();
    let mut diags: Vec<Diagnostic> = Vec::new();
    let fps = movie.fps.max(1);
    let mut shot_start_frame: u64 = 0;
    for shot in &movie.shots {
        let shot_offset = shot_start_frame as f32 / fps as f32;
        let shot_end = (shot_start_frame + shot.frame_count()) as f32 / fps as f32;
        let report = check(&shot.scene, &shot.scene_options(opts))?;
        if !report.compiled.audio_tracks.is_empty() {
            let mut shot_clips = scene_audio_clips(
                &report.compiled.audio_tracks,
                *shot.frames.start(),
                fps,
                report.compiled.render.bpm,
                report.compiled.render.seed,
                shot_offset,
                Some(shot_end),
                &mut diags,
                Some(&report),
            )?;
            clips.append(&mut shot_clips);
        }
        shot_start_frame += shot.frame_count();
    }
    for d in &movie.dialogue {
        let samples: Vec<[f32; 2]> = if let Some(rel) = &d.audio {
            if rel.contains("..") || Path::new(rel).is_absolute() {
                return Err(io_error(format!(
                    "dialogue audio path '{rel}' must stay inside the movie directory"
                )));
            }
            {
                let report =
                    umbra_io::read_wav_stereo_48k_report(&base_dir.join(rel).to_string_lossy())
                        .map_err(|e| {
                            io_error(format!("cannot read dialogue audio '{rel}': {e}"))
                        })?;
                for w in &report.warnings {
                    eprintln!("warning[AUD001]: {w}");
                }
                report.samples
            }
        } else {
            // Placeholder: gentle two-tone blip, pitch keyed by speaker.
            let hash: u32 = d
                .speaker
                .bytes()
                .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
            let freq = 220.0 + f64::from(hash % 220);
            let len = (d.duration_seconds * 48_000.0) as usize;
            (0..len)
                .map(|i| {
                    let t = i as f64 / 48_000.0;
                    let env = ((i as f64 / len.max(1) as f64) * std::f64::consts::PI).sin();
                    let f = if (t * 3.0) as u32 % 2 == 0 {
                        freq
                    } else {
                        freq * 1.25
                    };
                    let v = (0.16 * env * (2.0 * std::f64::consts::PI * f * t).sin()) as f32;
                    [v, v]
                })
                .collect()
        };
        clips.push(umbra_io::AudioClipSpec {
            name: format!("dialogue:{}", d.speaker),
            start_sec: d.start_seconds as f32,
            duration_sec: d.duration_seconds as f32,
            gain: 1.0,
            pan: 0.0,
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            source: umbra_io::AudioSource::WavSamples(samples),
        });
    }
    let duration = movie.duration_seconds().max(0.1) as f32;
    let mixed = umbra_io::mix_audio_timeline(duration, -16.0, &clips)
        .map_err(|e| io_error(format!("movie audio mix failed: {e}")))?;
    umbra_io::write_wav_pcm16(
        &wav_path.to_string_lossy(),
        mixed.sample_rate,
        &mixed.samples,
    )
    .map_err(|e| io_error(format!("cannot write movie audio: {e}")))?;
    Ok((mixed.integrated_lufs, mixed.peak_dbfs))
}

/// PNG height from the IHDR header (for subtitle font scaling).
fn png_height(path: &Path) -> Option<u32> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 24 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    Some(u32::from_be_bytes(bytes[20..24].try_into().ok()?))
}

/// Render a `.movie` file end-to-end: frames via [`render_movie`], sidecar
/// `.srt` + dialogue `.wav` beside the output, then ffmpeg assembles the
/// MP4 with burned-in subtitles and the audio track muxed. Returns the
/// movie output (manifest includes dialogue). Requires ffmpeg on PATH.
pub fn render_movie_dsl(
    movie_path: &Path,
    out_mp4: &Path,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
) -> Result<MovieOutput, UmbraError> {
    render_movie_dsl_with_options(
        movie_path,
        out_mp4,
        opts,
        render_opts,
        &MovieRenderOptions::default(),
    )
}

/// [`render_movie_dsl`] with progress reporting and resume.
pub fn render_movie_dsl_with_options(
    movie_path: &Path,
    out_mp4: &Path,
    opts: &SceneOptions,
    render_opts: &RenderOptions,
    movie_opts: &MovieRenderOptions,
) -> Result<MovieOutput, UmbraError> {
    let base_dir = movie_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let source = std::fs::read_to_string(movie_path).map_err(|e| {
        io_error(format!(
            "cannot read movie file {}: {e}",
            movie_path.display()
        ))
    })?;
    let parsed = parse_movie(&source, &base_dir)?;
    let mut ro = render_opts.clone();
    if ro.width.is_none() {
        ro.width = parsed.width;
    }
    if ro.height.is_none() {
        ro.height = parsed.height;
    }
    if ro.samples.is_none() {
        ro.samples = parsed.samples;
    }
    if ro.quality.is_none() {
        ro.quality = parsed.quality;
    }
    if parsed.seed_mode.is_some() && ro.seed_mode == crate::SeedMode::default() {
        ro.seed_mode = parsed.seed_mode.unwrap_or_default();
    }
    let work = out_mp4.with_extension("umbra-movie");
    let mut output = render_movie_with_options(&parsed.movie, opts, &ro, &work, movie_opts)?;
    let srt_path = out_mp4.with_extension("srt");
    std::fs::write(&srt_path, subtitles_srt(&parsed.movie))
        .map_err(|e| io_error(format!("cannot write subtitles: {e}")))?;
    let wav_path = work.join("movie_audio.wav");
    let (audio_lufs, audio_peak_db) = write_movie_audio(&parsed.movie, opts, &base_dir, &wav_path)?;
    output.audio_output = Some(wav_path.clone());
    output.audio_lufs = Some(audio_lufs);
    output.audio_peak_db = Some(audio_peak_db);
    // Burn subtitles when there is dialogue; escape path for filter syntax.
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        &parsed.movie.fps.to_string(),
        "-i",
    ])
    .arg(work.join("frames/frame_%04d.png"))
    .arg("-i")
    .arg(&wav_path);
    if !parsed.movie.dialogue.is_empty() {
        let srt = srt_path
            .to_string_lossy()
            .replace('\\', "/")
            .replace(':', "\\:")
            .replace('\'', "\\'");
        // Subtitle size relative to output height (15 at 270p), so
        // burned dialogue matches overlay text scale at any output
        // resolution / neural upscale.
        let out_h = png_height(&work.join("frames/frame_0000.png")).unwrap_or(270);
        let font_size = ((15.0 * out_h as f32 / 270.0).round() as u32).clamp(10, 64);
        cmd.args([
            "-vf",
            &format!(
                "subtitles='{srt}':force_style='FontSize={font_size},PrimaryColour=&HFFFFFF,Outline=1'"
            ),
        ]);
    }
    cmd.args([
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
    ])
    .arg(out_mp4);
    let status = cmd
        .status()
        .map_err(|e| io_error(format!("cannot run ffmpeg (needed for .mp4): {e}")))?;
    if !status.success() {
        return Err(io_error(format!(
            "ffmpeg failed assembling {}",
            out_mp4.display()
        )));
    }
    Ok(output)
}
