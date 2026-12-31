//! Phase C: asset library, .movie DSL, dialogue/subtitles/audio.
use std::path::PathBuf;

fn tmpdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("umbra-phase-c-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn asset_presets_expand_deterministically_and_check() {
    for preset in umbra::ASSET_PRESETS {
        let a = umbra::asset_dsl(preset, "thing", &umbra::AssetParams::default()).unwrap();
        let b = umbra::asset_dsl(preset, "thing", &umbra::AssetParams::default()).unwrap();
        assert_eq!(a, b, "preset {preset} not deterministic");
        assert!(
            a.contains("thing"),
            "preset {preset} missing instance names"
        );
    }
    let scene = r#"scene "assets" {
        render { width 160; height 90; samples 4; seed 7; }
        camera main { pos [0, 1.6, 8]; target [0, 1, 0]; fov 42; }
        use set_night as set { }
        use cottage as home { pos [-2.4, 0, -1.6]; rot 12; }
        use lamp as lamp1 { pos [1.8, 0, -0.6]; }
        use tree as pine { pos [3.1, 0, -2]; scale 1.2; }
        use robot as hero { pos [-0.8, 0, 0]; rot 90; color [0.2, 0.5, 0.9]; }
        use alien as zib { pos [0.7, 0, 0]; rot -90; }
        use star as spark { pos [0, 2.6, -1]; scale 0.8; }
        use rock as boulder { pos [-2.8, 0, 0.8]; }
        use signpost as sign { pos [2.6, 0, 0.6]; rot -15; }
        play "hero" { clip wave; from 0; to 23; }
        play "zib" { clip idle; from 0; to 23; }
    }"#;
    let report = umbra::check(scene, &umbra::SceneOptions::default())
        .unwrap_or_else(|e| panic!("asset scene failed check: {}", e.message()));
    assert!(report
        .diagnostics
        .iter()
        .all(|d| d.severity != umbra::Severity::Error));
    // Unknown preset is a structured diagnostic listing the library.
    let err = umbra::expand_scene_assets("use dragon as d { }\n").unwrap_err();
    assert_eq!(err.diagnostics()[0].code, "AST001");
    assert!(err.diagnostics()[0]
        .hint
        .as_deref()
        .unwrap_or("")
        .contains("robot"));
}

#[test]
fn movie_dsl_parses_dialogue_to_global_timing_and_srt() {
    let dir = tmpdir("parse");
    std::fs::write(dir.join("a.umbra"), "scene \"a\" { camera main { pos [0,1,5]; target [0,1,0]; fov 40; } part \"g\" { mesh plane 10; } }").unwrap();
    std::fs::write(dir.join("b.umbra"), "scene \"b\" { camera main { pos [0,1,5]; target [0,1,0]; fov 40; } part \"g\" { mesh plane 10; } }").unwrap();
    let src = r#"movie "Test Film" {
        fps 12; width 320; height 180; samples 4;
        shot "one" { scene "a.umbra"; frames 0..23; camera "wide";
            dialogue "Hero" at 0.5 for 1.5 "Hello there!"; }
        shot "two" { scene "b.umbra"; frames 0..11;
            dialogue "Zib" at 0.25 for 1.0 "Hi back." audio "zib.wav"; }
    }"#;
    let parsed = umbra::parse_movie(src, &dir).unwrap();
    assert_eq!(parsed.movie.title, "Test Film");
    assert_eq!(parsed.movie.total_frames(), 36);
    assert_eq!(parsed.width, Some(320));
    assert_eq!(parsed.movie.dialogue.len(), 2);
    assert!((parsed.movie.dialogue[0].start_seconds - 0.5).abs() < 1e-9);
    // Shot two starts at frame 24 = 2.0s, so its line lands at 2.25s global.
    assert!((parsed.movie.dialogue[1].start_seconds - 2.25).abs() < 1e-9);
    let srt = umbra::movie::subtitles_srt(&parsed.movie);
    assert!(srt.contains("00:00:00,500 --> 00:00:02,000"));
    assert!(srt.contains("Hero: Hello there!"));
    assert!(srt.contains("00:00:02,250 --> 00:00:03,250"));
}

#[test]
fn movie_dsl_diagnostics_are_structured() {
    let dir = tmpdir("diag");
    let err = umbra::parse_movie("movie \"X\" { shot \"s\" { frames 0..9; } }", &dir).unwrap_err();
    assert_eq!(err.diagnostics()[0].code, "MOV020");
    let err = umbra::parse_movie("movie \"X\" { bogus 3; }", &dir).unwrap_err();
    assert_eq!(err.diagnostics()[0].code, "MOV014");
    let err = umbra::parse_movie(
        "movie \"X\" { shot \"s\" { scene \"../escape.umbra\"; frames 0..9; } }",
        &dir,
    )
    .unwrap_err();
    assert_eq!(err.diagnostics()[0].code, "MOV022");
}

#[test]
fn dialogue_wav_has_placeholder_tone_and_user_wav_mix() {
    let dir = tmpdir("audio");
    let mut movie = umbra::Movie::new(
        "A",
        12,
        vec![umbra::Shot::new("s", "scene \"s\" {}", 0..=23)],
    );
    movie.dialogue.push(umbra::DialogueLine {
        speaker: "Hero".into(),
        start_seconds: 0.25,
        duration_seconds: 1.0,
        text: "Hi".into(),
        audio: None,
    });
    let wav = umbra::movie::dialogue_wav(&movie, &dir).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    // Non-silent somewhere in the line window.
    let samples: Vec<i16> = wav[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    assert!(
        samples.iter().any(|s| s.abs() > 1000),
        "placeholder tone missing"
    );
    assert!(
        samples[..2000].iter().all(|s| *s == 0),
        "audio before line should be silent"
    );
}
