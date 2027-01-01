//! Limit-test pipeline fixes: movie scene audio, single-render WAV,
//! movie progress/resume, diagnostic caps, overlay upscale scale,
//! neural spp guidance.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn tmpdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "umbra-limit-fixes-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const AUDIO_SCENE: &str = r#"scene "audio_shot" {
    render { width 64; height 36; samples 2; fps 12; bpm 120; seed 5; }
    camera main { pos [0, 1.0, 4.0]; target [0, 0.5, 0]; fov 40; }
    material m { base [0.3, 0.5, 0.8]; roughness 0.4; }
    part box1 { mesh box 1 1 1; material m; ground true; }
    light sun { type directional; direction [-0.3, -1.0, -0.4]; power 3; }
    audio bed { type synth; synth pad; beat 0; duration 1.0; gain 0.8; }
    environment { color [0.05, 0.05, 0.08]; strength 1.0; }
}"#;

fn wav_rms(path: &std::path::Path, start_sec: f64, end_sec: f64) -> f64 {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    // 48 kHz stereo PCM16 from the movie mixer.
    let samples: Vec<i16> = bytes[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    let a = (start_sec * 48_000.0 * 2.0) as usize;
    let b = ((end_sec * 48_000.0 * 2.0) as usize).min(samples.len());
    assert!(b > a, "wav too short: {} samples", samples.len());
    let mean_sq = samples[a..b]
        .iter()
        .map(|s| (*s as f64 / 32768.0).powi(2))
        .sum::<f64>()
        / (b - a) as f64;
    mean_sq.sqrt()
}

#[test]
fn frame_sequence_cancellation_keeps_completed_frames() {
    let dir = tmpdir("sequence-cancel");
    let output = dir.join("frame.png");
    let stopped = Arc::new(AtomicBool::new(false));
    let progress_stopped = Arc::clone(&stopped);
    let mut progress = move |_frame: u32, done: usize, _total: usize| {
        if done == 1 {
            progress_stopped.store(true, Ordering::Relaxed);
        }
    };
    let check_cancel = Arc::clone(&stopped);
    let cancelled = move || check_cancel.load(Ordering::Relaxed);
    let result = umbra::render_frames_with_progress_and_cancel(
        AUDIO_SCENE,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions {
            width: Some(32),
            height: Some(18),
            samples: Some(1),
            backend: Some(umbra::Backend::Raster),
            ..Default::default()
        },
        0..=4,
        &output,
        Some(&mut progress),
        Some(&cancelled),
    )
    .unwrap();

    assert!(result.cancelled);
    assert_eq!(result.frames.len(), 1);
    assert!(result.frames[0].output.exists());
}

#[test]
fn cancelled_movie_resumes_from_preserved_frames() {
    let dir = tmpdir("movie-cancel");
    let movie = umbra::Movie::new(
        "cancel and resume",
        12,
        vec![umbra::Shot::new("one", AUDIO_SCENE, 0..=4)],
    );
    let stop = Arc::new(AtomicBool::new(false));
    let progress_stop = Arc::clone(&stop);
    let cancel_stop = Arc::clone(&stop);
    let options = umbra::MovieRenderOptions {
        progress: Some(Arc::new(move |progress: &umbra::MovieProgress| {
            if progress.frames_done == 1 {
                progress_stop.store(true, Ordering::Relaxed);
            }
        })),
        cancelled: Some(Arc::new(move || cancel_stop.load(Ordering::Relaxed))),
        ..Default::default()
    };
    let render_options = umbra::RenderOptions {
        width: Some(32),
        height: Some(18),
        samples: Some(1),
        backend: Some(umbra::Backend::Raster),
        ..Default::default()
    };
    let error = umbra::render_movie_with_options(
        &movie,
        &umbra::SceneOptions::default(),
        &render_options,
        &dir,
        &options,
    )
    .unwrap_err();
    assert!(error.message().contains("cancelled"));
    assert!(dir.join("frames/frame_0000.png").exists());

    let resumed = umbra::render_movie_with_options(
        &movie,
        &umbra::SceneOptions::default(),
        &render_options,
        &dir,
        &umbra::MovieRenderOptions {
            resume: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(resumed.resumed_frames, 1);
    assert_eq!(resumed.total_frames, 5);
    assert!(resumed.manifest_path.exists());
}

#[test]
fn movie_mixes_scene_audio_with_dialogue_and_reports_progress() {
    if !umbra::ffmpeg_available() {
        return; // mp4 assembly needs ffmpeg; covered where present
    }
    let dir = tmpdir("movie-audio");
    std::fs::write(dir.join("shot.umbra"), AUDIO_SCENE).unwrap();
    let movie_src = r#"movie "Audio Test" {
        fps 12; width 64; height 36; samples 2;
        shot "one" { scene "shot.umbra"; frames 0..11;
            dialogue "Hero" at 0.1 for 0.8 "Hello!"; }
    }"#;
    let movie_path = dir.join("film.movie");
    std::fs::write(&movie_path, movie_src).unwrap();
    let progress = Arc::new(Mutex::new(Vec::new()));
    let sink = progress.clone();
    let movie_opts = umbra::MovieRenderOptions {
        resume: false,
        progress: Some(Arc::new(move |p: &umbra::MovieProgress| {
            sink.lock().unwrap().push((p.frames_done, p.total_frames));
        })),
        ..Default::default()
    };
    let out_mp4 = dir.join("film.mp4");
    let out = umbra::render_movie_dsl_with_options(
        &movie_path,
        &out_mp4,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions {
            backend: Some(umbra::Backend::Raster),
            ..Default::default()
        },
        &movie_opts,
    )
    .expect("movie renders");
    assert!(out_mp4.exists());
    assert_eq!(out.total_frames, 12);
    let events = progress.lock().unwrap();
    assert_eq!(events.len(), 12, "one progress event per frame");
    assert_eq!(events.last().copied(), Some((12, 12)));
    drop(events);
    // Scene pad + dialogue both in the mix, loudness sane.
    let wav = out.audio_output.clone().expect("movie audio written");
    assert!(
        wav_rms(&wav, 0.05, 0.95) > 0.01,
        "scene/dialogue audio silent"
    );
    let lufs = out.audio_lufs.expect("lufs reported");
    assert!(lufs > -24.0 && lufs < -8.0, "lufs={lufs}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn movie_resume_reuses_valid_frames_and_rerenders_missing_or_corrupt() {
    let dir = tmpdir("resume");
    let movie = umbra::Movie::new(
        "resume",
        12,
        vec![umbra::Shot::new("one", AUDIO_SCENE, 0..=3)],
    );
    let ropts = umbra::RenderOptions {
        backend: Some(umbra::Backend::Raster),
        ..Default::default()
    };
    let out_dir = dir.join("out");
    let first =
        umbra::render_movie(&movie, &umbra::SceneOptions::default(), &ropts, &out_dir).unwrap();
    assert_eq!(first.resumed_frames, 0);
    let frame0_sha = first.shots[0].frames[0].sha256.clone();
    // Simulate interruption damage: frame 2 missing, frame 3 corrupt.
    std::fs::remove_file(out_dir.join("frames/frame_0002.png")).unwrap();
    std::fs::write(out_dir.join("frames/frame_0003.png"), b"not a png").unwrap();

    let progress = Arc::new(Mutex::new(Vec::new()));
    let sink = progress.clone();
    let movie_opts = umbra::MovieRenderOptions {
        resume: true,
        progress: Some(Arc::new(move |p: &umbra::MovieProgress| {
            sink.lock().unwrap().push(p.resumed);
        })),
        ..Default::default()
    };
    let second = umbra::render_movie_with_options(
        &movie,
        &umbra::SceneOptions::default(),
        &ropts,
        &out_dir,
        &movie_opts,
    )
    .unwrap();
    assert_eq!(second.resumed_frames, 2);
    assert_eq!(second.shots[0].frames[0].sha256, frame0_sha);
    assert_eq!(
        *progress.lock().unwrap(),
        vec![true, true, false, false],
        "progress marks resumed vs rendered in frame order"
    );
    for i in 0..4 {
        let f = out_dir.join(format!("frames/frame_{i:04}.png"));
        assert!(std::fs::metadata(&f).unwrap().len() > 33);
    }
    let manifest = std::fs::read_to_string(&second.manifest_path).unwrap();
    assert!(manifest.contains("\"resumed_frames\": 2"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn single_render_audio_wav_mixes_full_scene() {
    let dir = tmpdir("wav");
    let wav = dir.join("mix.wav");
    let out = umbra::render_audio(
        AUDIO_SCENE,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions::default(),
        &wav,
    )
    .expect("single-render wav works");
    assert!(wav.exists());
    assert_eq!(out.audio_output.as_deref(), Some(wav.as_path()));
    assert!(wav_rms(&wav, 0.05, 0.95) > 0.01);
    let lufs = out.audio_lufs.unwrap();
    assert!(lufs > -24.0 && lufs < -8.0, "lufs={lufs}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn penetration_warnings_are_capped_with_summary_and_assets_do_not_self_warn() {
    // 40 coincident boxes: hundreds of penetration pairs.
    let mut src = String::from(
        r#"scene "pile" {
        render { width 64; height 36; samples 1; seed 1; }
        camera main { pos [0, 2, 8]; target [0, 0.5, 0]; fov 40; }
        material m { base [0.8, 0.8, 0.8]; roughness 0.9; }
        part "floor" { mesh plane 20; material m; }
"#,
    );
    for i in 0..40 {
        src.push_str(&format!(
            "part \"b{i}\" {{ mesh box 1 1 1; material m; pos [{}, 0.5, 0]; }}\n",
            i as f32 * 0.01
        ));
    }
    src.push_str(
        "light key { type directional; direction [-0.5, -1, -0.5]; power 3; }\n\
         environment { color [0.2, 0.2, 0.2]; strength 1.0; }\n}",
    );
    let report = umbra::check(&src, &umbra::SceneOptions::default()).unwrap();
    let scn008: Vec<_> = report
        .diagnostics
        .iter()
        .filter(|d| d.code == "SCN008")
        .collect();
    assert!(
        scn008.len() <= 22,
        "penetration warnings capped, got {}",
        scn008.len()
    );
    assert!(
        scn008
            .iter()
            .any(|d| d.message.contains("penetration summary")),
        "summary diagnostic present: {:?}",
        scn008.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    // Audit itself stays complete; strict verdict unchanged.
    assert!(
        report
            .audit
            .issues
            .iter()
            .filter(|i| i.kind == "penetration")
            .count()
            > 100
    );
    let strict = umbra::check(
        &src,
        &umbra::SceneOptions {
            strict: true,
            ..Default::default()
        },
    );
    assert!(strict.is_err(), "strict still rejects deep penetration");

    // Asset presets: intentional intra-asset contact is not a warning.
    let asset_scene = r#"scene "assets" {
        render { width 160; height 90; samples 4; seed 7; }
        camera main { pos [0, 1.6, 8]; target [0, 1, 0]; fov 42; }
        use set_night as set { }
        use cottage as home { pos [-2.4, 0, -1.6]; rot 12; }
        use tree as pine { pos [3.1, 0, -2]; scale 1.2; }
        use robot as hero { pos [-0.8, 0, 0]; rot 90; }
    }"#;
    let report = umbra::check(asset_scene, &umbra::SceneOptions::default()).unwrap();
    assert!(
        report.diagnostics.iter().all(|d| !d.message.contains("__")),
        "no intra-asset penetration warnings: {:?}",
        report.diagnostics
    );
}

#[test]
fn overlay_text_scales_with_neural_upscale() {
    let scene = r#"scene "overlay" {
        render { width 128; height 72; samples 16; seed 3; }
        camera main { pos [0, 1, 5]; target [0, 0.5, 0]; fov 40; }
        material m { base [0.05, 0.05, 0.05]; roughness 0.9; }
        part "floor" { mesh plane 10; material m; }
        light key { type directional; direction [0, -1, 0]; power 1; }
        overlay title { type title; text "ACT I"; color [1, 1, 1]; start_frame 0; end_frame 12; size 2; }
        environment { color [0.01, 0.01, 0.01]; strength 1.0; }
    }"#;
    fn bright_bbox_height(rgb: &[u8], w: u32, h: u32) -> u32 {
        let mut min_y = h;
        let mut max_y = 0u32;
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                if rgb[i] > 200 && rgb[i + 1] > 200 && rgb[i + 2] > 200 {
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        max_y.saturating_sub(min_y) + 1
    }
    let native = umbra::render(
        scene,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions {
            backend: Some(umbra::Backend::Raster),
            ..Default::default()
        },
    )
    .unwrap();
    let native_h = bright_bbox_height(
        &native.framebuffer.rgb,
        native.framebuffer.width,
        native.framebuffer.height,
    );
    // Same trace resolution, 2x output via neural upscale.
    let up = umbra::render(
        scene,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions {
            width: Some(256),
            height: Some(144),
            samples: Some(16),
            backend: Some(umbra::Backend::Cpu),
            upscale: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(up.framebuffer.width, 256);
    let up_h = bright_bbox_height(
        &up.framebuffer.rgb,
        up.framebuffer.width,
        up.framebuffer.height,
    );
    assert!(
        up_h >= native_h * 3 / 2,
        "overlay text should scale with upscale: native {native_h}px, upscaled {up_h}px"
    );
}

#[test]
fn neural_below_recommended_spp_warns_rnd006() {
    let scene = r#"scene "n" {
        render { width 32; height 18; samples 4; seed 1; }
        camera main { pos [0, 1, 5]; target [0, 0.5, 0]; fov 40; }
        material m { base [0.8, 0.8, 0.8]; roughness 0.9; }
        part "floor" { mesh plane 10; material m; }
        light key { type directional; direction [0, -1, 0]; power 2; }
    }"#;
    let low = umbra::render(
        scene,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions {
            backend: Some(umbra::Backend::Cpu),
            neural: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        low.diagnostics.iter().any(|d| d.code == "RND006"),
        "low-spp neural warns: {:?}",
        low.diagnostics
    );
    let ok = umbra::render(
        scene,
        &umbra::SceneOptions::default(),
        &umbra::RenderOptions {
            samples: Some(16),
            backend: Some(umbra::Backend::Cpu),
            neural: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(ok.diagnostics.iter().all(|d| d.code != "RND006"));
}
