use umbra::{render_movie, Backend, Movie, RenderOptions, SceneOptions, Shot};

const SCENE: &str = r#"
scene "tiny" {
    render { width 64; height 36; samples 4; seed 7; tonemap "agx"; }
    camera main { pos [0, 1.0, 4.0]; target [0, 0.8, 0]; fov 40; }
    material white { base [0.8, 0.8, 0.8]; roughness 0.9; }
    material red { base [0.75, 0.12, 0.10]; roughness 0.8; }
    part "floor" { mesh plane 8; material white; }
    part "ball" { mesh sphere 0.4; material red; pos [0, 0.4, 0]; }
    animate "ball" {
        pos 0 [-0.8, 0.4, 0];
        pos 2 [0.8, 0.4, 0];
    }
    environment { color [0.05, 0.05, 0.08]; strength 1.0; }
}
"#;

fn codes(movie: &Movie) -> Vec<&'static str> {
    movie
        .validate()
        .expect_err("movie should be invalid")
        .diagnostics()
        .iter()
        .map(|d| d.code)
        .collect()
}

#[test]
#[allow(clippy::reversed_empty_ranges)] // deliberately empty range under test
fn validation_rejects_bad_movies_with_mov_codes() {
    assert!(codes(&Movie::new("", 12, vec![Shot::new("a", SCENE, 0..=1)])).contains(&"MOV001"));
    assert!(codes(&Movie::new("t", 0, vec![Shot::new("a", SCENE, 0..=1)])).contains(&"MOV002"));
    assert!(codes(&Movie::new("t", 12, vec![])).contains(&"MOV003"));
    assert!(codes(&Movie::new(
        "t",
        12,
        vec![Shot::new("a", SCENE, 0..=1), Shot::new("a", SCENE, 0..=1)]
    ))
    .contains(&"MOV005"));
    // Empty inclusive range (start > end) — deliberately reversed.
    assert!(codes(&Movie::new("t", 12, vec![Shot::new("a", SCENE, 2..=1)])).contains(&"MOV006"));
    assert!(codes(&Movie::new("t", 12, vec![Shot::new("a", "  ", 0..=1)])).contains(&"MOV007"));
}

#[test]
fn duration_and_frame_counts() {
    let movie = Movie::new(
        "short",
        12,
        vec![
            Shot::new("one", SCENE, 0..=59),
            Shot::new("two", SCENE, 10..=69),
        ],
    );
    assert_eq!(movie.total_frames(), 120);
    assert!((movie.duration_seconds() - 10.0).abs() < 1e-9);
    assert!(movie.validate().is_ok());
}

#[test]
fn render_movie_writes_global_frames_and_manifest() {
    let out_dir = std::env::temp_dir().join(format!("umbra-movie-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    let movie = Movie::new(
        "tiny \"quoted\" short",
        12,
        vec![
            Shot::new("opening", SCENE, 0..=1).with_camera_note("wide"),
            Shot::new("closing", SCENE, 1..=2),
        ],
    );
    let render_opts = RenderOptions {
        backend: Some(Backend::Raster),
        ..Default::default()
    };
    let out = render_movie(&movie, &SceneOptions::default(), &render_opts, &out_dir)
        .expect("movie should render");
    assert_eq!(out.total_frames, 4);
    assert_eq!(out.shots.len(), 2);
    assert_eq!(out.shots[0].first_frame, 0);
    assert_eq!(out.shots[1].first_frame, 2);
    for i in 0..4 {
        let frame = out_dir.join(format!("frames/frame_{i:04}.png"));
        assert!(frame.exists(), "missing {}", frame.display());
    }
    // Scene frame numbers are preserved alongside global numbering.
    assert_eq!(out.shots[1].frames[0].frame, 1);
    assert!(out.shots.iter().all(|s| s
        .frames
        .iter()
        .all(|f| f.sha256.len() == 64 && f.output.exists())));

    let manifest = std::fs::read_to_string(&out.manifest_path).expect("manifest readable");
    assert!(manifest.contains("\"schema\": \"umbra/movie/v1\""));
    assert!(manifest.contains("\"total_frames\": 4"));
    assert!(manifest.contains("tiny \\\"quoted\\\" short"));
    assert!(manifest.contains("\"camera_note\": \"wide\""));
    assert!(manifest.contains("\"file\": \"frames/frame_0003.png\""));
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn render_movie_fails_fast_on_bad_shot_scene() {
    let out_dir = std::env::temp_dir().join(format!("umbra-movie-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    let movie = Movie::new(
        "bad",
        12,
        vec![
            Shot::new("good", SCENE, 0..=0),
            Shot::new(
                "broken",
                "scene \"x\" { part \"a\" { mesh sphere 1; material nope; } }",
                0..=0,
            ),
        ],
    );
    let err = render_movie(
        &movie,
        &SceneOptions::default(),
        &RenderOptions::default(),
        &out_dir,
    )
    .expect_err("broken shot must fail");
    assert!(
        err.diagnostics()
            .iter()
            .any(|d| d.message.contains("shot 'broken'")),
        "diagnostics should name the shot: {:?}",
        err.diagnostics()
    );
    // Fail fast: no frames rendered for the good shot either.
    assert!(!out_dir.join("frames/frame_0000.png").exists());
    let _ = std::fs::remove_dir_all(&out_dir);
}
