<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/umbra-dark.svg">
    <img alt="Umbra" src="docs/brand/umbra-light.svg" width="400">
  </picture>

**The AI movie engine: an agent makes short 3D animated films by prompt — modeling, animation, and rendering done natively in code.**

[Quickstart](#quickstart) · [Gallery](#gallery) · [Example films](#example-films) · [Make a film](skills/umbra-movie/SKILL.md) · [Docs](docs/) · [Feature status](docs/FEATURES.md)

![The Lamplighter — art-directed showcase scene rendered in Umbra](docs/images/lamplighter-hero.svg)

*"The Lamplighter" — every mesh, material, light, and camera move written in code. CPU path tracer, final preset 1280×720 / 128 spp, denoised. Scene: [`examples/showcase/`](examples/showcase/).*

</div>

> [!WARNING]
> **Umbra is early (`0.1.0`) and will change a lot, with no backward
> compatibility before `1.0`.** The deterministic CPU engine and agent
> loop are the reliability target; GPU, neural, Python, and plugin
> surfaces are experimental — see [docs/FEATURES.md](docs/FEATURES.md).

Connect an agent (Claude or any MCP client) and prompt in simple scenes —
*"make a short 3D animated movie about a robot and a lamp"* — and the
agent writes scenes, reads structured diagnostics, self-corrects,
renders, inspects, and iterates. Real, inspectable 3D production driven
by an agent: not AI-slop video generation, and not a GUI editor. Pure
headless Rust, deterministic per backend: same script + seed, same
pixels.

- **Modeling in code.** Procedural DSL with CSG booleans, SDF sculpting +
  marching cubes, Catmull-Clark subdivision, spline tubes, lathe/extrude,
  taper/bend, arrays, cyclorama sets, and an asset library
  (`use robot|cottage|lamp|tree|… as hero`).
- **Characters & animation.** Biped rig preset, rigid part attachment,
  intent clips (`walk|wave|point|lift|look_at|idle`) with crossfades,
  2-bone IK, squash morphs, easing, camera/light tracking, storyboard
  contact sheets, shutter motion blur.
- **Simulation & FX.** Deterministic rigid-body physics (rotation-aware
  OBB collisions, trajectory caching), instanced particle emitters.
- **Path tracing.** CPU path tracer (BVH, NEE+MIS, RIS, GGX/clearcoat,
  transmission/dispersion, HDRI, fog, DOF, AgX/ACES), fast CPU
  rasterizer, experimental headless `wgpu` GPU path tracer + temporal
  denoise, embedded neural denoiser + 2× super-resolution (CPU inference
  verified; GPU experimental).
- **Sound & delivery.** Pure-Rust WAV/synth mixer, BS.1770-4 loudness
  normalization, dialogue with burned subtitles + sidecar `.srt`,
  title/fade/bars overlays, `.mp4` (H.264+AAC via ffmpeg) and `.wav`
  export, movie progress + `--resume`.
- **Built for agents.** `write -> check -> render -> inspect` loop with
  span-tracked diagnostics and did-you-mean hints, one-JSON-object
  `--json` contract (`umbra/report/v1`), spatial/visibility audit,
  structured image description for text-only agents, 7-tool MCP server
  (render/storyboard return PNG image blocks; progress + cancellation),
  persistent worker mode, and a live `umbra spec` generated from the
  parser tables.

## Gallery

Every frame below was rendered by Umbra itself — no external renderer,
no AI image generation. Settings are stated per image; full notes in
[docs/GALLERY.md](docs/GALLERY.md).

![Lamplighter wave keyframe](docs/images/lamplighter-wave.svg)

*Showcase keyframe, draft preset 960×540 / 32 spp, CPU path tracer +
denoise. SDF-sculpted robot, subdivision cottage, fog, DOF, bloom.*

![The Lost Lamp close-up with burned subtitle](docs/images/lost-lamp-closeup.svg)

*"The Lost Lamp" dialogue close-up from the 30 s example short —
asset presets, rigged characters, burned subtitles. Preview
480×270 / 8 spp, CPU (shown 2× nearest-neighbor).*

![Limit-test film contact sheet](docs/images/limit-test-contact.svg)

*Limit-test film contact sheet: every system combined (assets, SDF,
physics, particles, IK, dialogue, overlays). Traced 480×270 / 6 spp +
neural CPU 2× upscale — deliberately beyond the quality budget, grain
and lifted blacks included.*

![Neural denoiser before and after retraining](docs/images/neural-before-after.svg)

*Embedded neural denoiser at 4 spp, before vs after dense/dark-scene
retraining (+1.13 dB held-out at 4 spp). CPU inference, same weights
as the GPU WGSL path.*

![GPU neural Lost Lamp close-up](docs/images/gpu-neural-lamp.svg)

*GPU neural 2× on an RTX 3050: 640×360 output at 8 spp in 98 ms
(verified; see [docs/GPU.md](docs/GPU.md) evidence matrix).*

## Quickstart

Requires a Rust toolchain; `ffmpeg` on PATH only for `.mp4` output.

```bash
git clone https://github.com/sumithkumar07/rust-engine
cd rust-engine
cargo run --release --bin umbra -- spec --json
cargo run --release --bin umbra -- check examples/cornell.umbra --json
cargo run --release --bin umbra -- render examples/cornell.umbra --quality preview -o preview.png --json
cargo run --release --bin umbra -- check examples/showcase/showcase.umbra --json
```

Or use it as a library — depend on the single facade crate `umbra`
(`crates/umbra`); internal crates are implementation details. The agent
contract (library, CLI, MCP, rules) is in [AGENTS.md](AGENTS.md).

## Example films

| Example | What it proves | Run |
|---|---|---|
| [`examples/lost_lamp/`](examples/lost_lamp/) | 30 s short, asset presets + dialogue + subtitles | `cargo run --release --bin umbra -- movie examples/lost_lamp/lost_lamp.movie -o lost_lamp.mp4 --json` |
| [`examples/short_rigged/`](examples/short_rigged/) | 15 s rigged-character short (director layer) | `cargo run --release --example short_rigged -- short-out cpu` |
| [`examples/showcase/`](examples/showcase/) | "The Lamplighter" art-directed hero scene | see its README |
| [`examples/cornell.umbra`](examples/cornell.umbra) | Determinism / lighting reference | quickstart above |

Honest scope: placeholder dialogue tones are not speech (no TTS or
lip-sync yet), no facial rig or cloth, imported glTF animation/skinning
not yet supported. Quality ceiling today is stylized and sharp at
draft/final presets, not photoreal.

## Status: solid vs experimental

Solid (tested, agent-path): DSL + diagnostics + audit, director/movie
DSL, characters/clips/IK, asset presets, MCP, CSG/SDF/subdiv, physics,
particles, audio, CPU path tracer + raster, glTF/OBJ/STL interchange.
Experimental: GPU backends and GPU neural (see
[docs/GPU.md](docs/GPU.md) evidence matrix), Python bindings, plugin
post-passes, VDB (library-only), 3MF and Umbra-specific containers.
Full table with evidence: [docs/FEATURES.md](docs/FEATURES.md).

## Docs

[Docs index](docs/) · [DSL](docs/DSL.md) · [CLI contract](docs/CLI.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md) ·
[GPU evidence](docs/GPU.md) · [Plan](docs/PLAN.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

Licensed under [Apache-2.0](LICENSE).
