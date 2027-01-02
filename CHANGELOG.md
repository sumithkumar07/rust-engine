# Changelog

All notable changes to Umbra. Versioning is pre-1.0: anything may
change between 0.x releases.

## Unreleased

- Professional presentation: README, brand SVGs, contributing/code of
  conduct, docs index, agent movie-making skill, showcase example.
- P2 quick wins: WAV >10-minute truncation is now an `AUD001` warning
  (never silent); rotation-aware OBB collisions in physics and OBB MTV
  in the spatial audit; structured image-description oracle
  (`render.description`) for text-only agents; GPU evidence matrix
  (docs/GPU.md).

## 0.1.0 (2026-12 – 2027-01)

- Deterministic headless Rust engine: DSL + span diagnostics, spatial
  audit, CPU path tracer/rasterizer, glTF/OBJ/STL/USDA/PLY/FBX-subset
  interchange, JSON CLI (`umbra/report/v1`), 7-tool MCP server.
- Movie engine: director layer, `.movie` DSL with dialogue/subtitles,
  biped characters + clips + IK, asset library, SDF sculpting, physics,
  particles, audio synth/mixer with loudness normalization, overlays,
  MP4/WAV export, progress + resume.
- Hardening: quality presets, stable seeds, visual goldens, >22,000
  malformed-input fuzz tests, allocation caps, feature-truth docs.
- Neural denoiser + 2x upscale (experimental): WGSL GPU inference and
  verified pure-Rust CPU inference with the same embedded weights;
  fine-tuned on dense/dark scenes.
- CI (Ubuntu + Windows + CPU-only), MCP progress/cancellation, software
  GPU adapters gated with typed `RND003`.
