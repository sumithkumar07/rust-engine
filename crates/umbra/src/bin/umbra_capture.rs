#![forbid(unsafe_code)]

//! Synthetic G-buffer + clean reference exporter (`.ucap`) for training tiny neural renderers.

use std::path::{Path, PathBuf};

use umbra::{GpuPathTracer, NeuralCaptureFrame};
use umbra_scene::{compile, evaluate_at_frame, validate};

struct Config {
    scene: Option<PathBuf>,
    manifest: Option<PathBuf>,
    out_dir: PathBuf,
    frames: (u32, u32),
    width: u32,
    height: u32,
    noisy_spp: u32,
    ref_spp: u32,
    seed: u64,
    half_in: bool,
}

fn parse_frames(s: &str) -> Result<(u32, u32), String> {
    if let Some((a, b)) = s.split_once(':') {
        let f0: u32 = a.parse().map_err(|_| format!("invalid frame '{a}'"))?;
        let f1: u32 = b.parse().map_err(|_| format!("invalid frame '{b}'"))?;
        if f1 < f0 || f1 - f0 > 1000 {
            return Err(format!("invalid frame range '{s}'"));
        }
        Ok((f0, f1))
    } else {
        let f: u32 = s.parse().map_err(|_| format!("invalid frame '{s}'"))?;
        Ok((f, f))
    }
}

fn parse_args() -> Result<Config, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err(
            "usage: umbra_capture <scene.umbra> | --manifest <file> --out-dir <dir> [--frames 0:3] [--width 640] [--height 360] [--noisy-spp 2] [--ref-spp 192] [--seed 42] [--half-in]".into(),
        );
    }
    let mut cfg = Config {
        scene: None,
        manifest: None,
        out_dir: PathBuf::from("captures"),
        frames: (0, 0),
        width: 480,
        height: 270,
        noisy_spp: 2,
        ref_spp: 192,
        seed: 42,
        half_in: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                cfg.manifest = Some(PathBuf::from(
                    args.get(i).ok_or("--manifest missing value")?,
                ));
            }
            "--out-dir" => {
                i += 1;
                cfg.out_dir = PathBuf::from(args.get(i).ok_or("--out-dir missing value")?);
            }
            "--frames" => {
                i += 1;
                cfg.frames = parse_frames(args.get(i).ok_or("--frames missing value")?)?;
            }
            "--width" => {
                i += 1;
                cfg.width = args
                    .get(i)
                    .ok_or("--width missing value")?
                    .parse()
                    .map_err(|_| "invalid width".to_string())?;
            }
            "--height" => {
                i += 1;
                cfg.height = args
                    .get(i)
                    .ok_or("--height missing value")?
                    .parse()
                    .map_err(|_| "invalid height".to_string())?;
            }
            "--noisy-spp" => {
                i += 1;
                cfg.noisy_spp = args
                    .get(i)
                    .ok_or("--noisy-spp missing value")?
                    .parse()
                    .map_err(|_| "invalid noisy-spp".to_string())?;
            }
            "--ref-spp" => {
                i += 1;
                cfg.ref_spp = args
                    .get(i)
                    .ok_or("--ref-spp missing value")?
                    .parse()
                    .map_err(|_| "invalid ref-spp".to_string())?;
            }
            "--seed" => {
                i += 1;
                cfg.seed = args
                    .get(i)
                    .ok_or("--seed missing value")?
                    .parse()
                    .map_err(|_| "invalid seed".to_string())?;
            }
            "--half-in" => {
                cfg.half_in = true;
            }
            other if !other.starts_with('-') => {
                cfg.scene = Some(PathBuf::from(other));
            }
            bad => return Err(format!("unknown option '{bad}'")),
        }
        i += 1;
    }
    Ok(cfg)
}

fn process_scene(
    scene_path: &Path,
    tag: &str,
    frames: (u32, u32),
    cfg: &Config,
    scene_idx: u64,
) -> Result<usize, String> {
    let source = std::fs::read_to_string(scene_path)
        .map_err(|e| format!("failed to read {}: {e}", scene_path.display()))?;
    let doc = umbra_dsl::parse(&source)
        .map_err(|diags| format!("parse error in {}: {:?}", scene_path.display(), diags))?;
    let (mut graph, diags) = umbra_scene::build_from_document(&doc);
    let mut errs: Vec<_> = diags
        .into_iter()
        .filter(|d| d.severity == umbra_dsl::Severity::Error)
        .collect();
    errs.extend(
        validate(&graph)
            .into_iter()
            .filter(|d| d.severity == umbra_dsl::Severity::Error),
    );
    if !errs.is_empty() {
        return Err(format!(
            "scene error in {}: {:?}",
            scene_path.display(),
            errs
        ));
    }

    let mut written = 0usize;
    for f in frames.0..=frames.1 {
        evaluate_at_frame(&mut graph, f as f32);
        let compiled = compile(&graph).map_err(|e| format!("compile error: {e:?}"))?;

        let frame_seed = cfg
            .seed
            .wrapping_add(scene_idx.wrapping_mul(100_003))
            .wrapping_add((f as u64).wrapping_mul(7919));

        if cfg.noisy_spp > 0 {
            let mut in_settings = compiled.render.clone();
            in_settings.width = cfg.width;
            in_settings.height = cfg.height;
            in_settings.samples = cfg.noisy_spp;
            in_settings.denoise = false;
            in_settings.seed = frame_seed;
            let cap_in: NeuralCaptureFrame = GpuPathTracer
                .capture_guides(&compiled, &in_settings)
                .map_err(|e| format!("GPU capture failed: {e}"))?;
            let in_path = cfg.out_dir.join(format!("{tag}_f{f:04}_in.ucap"));
            cap_in
                .write_ucap(&in_path)
                .map_err(|e| format!("write {}: {e}", in_path.display()))?;
            written += 1;

            if cfg.half_in && cfg.width >= 8 && cfg.height >= 8 {
                let mut half_settings = in_settings.clone();
                half_settings.width = cfg.width / 2;
                half_settings.height = cfg.height / 2;
                half_settings.seed = frame_seed.wrapping_add(31_337);
                let cap_half = GpuPathTracer
                    .capture_guides(&compiled, &half_settings)
                    .map_err(|e| format!("GPU half capture failed: {e}"))?;
                let half_path = cfg.out_dir.join(format!("{tag}_f{f:04}_half.ucap"));
                cap_half
                    .write_ucap(&half_path)
                    .map_err(|e| format!("write {}: {e}", half_path.display()))?;
                written += 1;
            }
        }

        if cfg.ref_spp > 0 {
            let mut ref_settings = compiled.render.clone();
            ref_settings.width = cfg.width;
            ref_settings.height = cfg.height;
            ref_settings.samples = cfg.ref_spp;
            ref_settings.denoise = false;
            ref_settings.seed = frame_seed.wrapping_add(900_000);
            let cap_ref = GpuPathTracer
                .capture_guides(&compiled, &ref_settings)
                .map_err(|e| format!("GPU ref capture failed: {e}"))?;
            let ref_path = cfg.out_dir.join(format!("{tag}_f{f:04}_ref.ucap"));
            cap_ref
                .write_ucap(&ref_path)
                .map_err(|e| format!("write {}: {e}", ref_path.display()))?;
            written += 1;
        }
    }
    Ok(written)
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };
    if !GpuPathTracer::is_available() {
        eprintln!("no GPU adapter available for umbra_capture");
        std::process::exit(4);
    }

    let mut total_files = 0usize;
    if let Some(manifest) = &cfg.manifest {
        let text = match std::fs::read_to_string(manifest) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("failed to read manifest {}: {e}", manifest.display());
                std::process::exit(3);
            }
        };
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = trimmed.split('\t').collect();
            let sp = PathBuf::from(parts[0]);
            let tag = parts
                .get(1)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("scene_{idx:04}"));
            let frames = match parts.get(2) {
                Some(fr) => match parse_frames(fr) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("manifest line {}: {e}", idx + 1);
                        std::process::exit(2);
                    }
                },
                None => cfg.frames,
            };
            match process_scene(&sp, &tag, frames, &cfg, idx as u64) {
                Ok(n) => total_files += n,
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
        }
    } else if let Some(scene) = &cfg.scene {
        let tag = scene
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scene");
        match process_scene(scene, tag, cfg.frames, &cfg, 0) {
            Ok(n) => total_files += n,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    } else {
        eprintln!("either <scene.umbra> or --manifest must be specified");
        std::process::exit(2);
    }

    println!(
        "{{\"status\":\"ok\",\"files_written\":{},\"out_dir\":\"{}\"}}",
        total_files,
        cfg.out_dir.display().to_string().replace('\\', "\\\\")
    );
}
