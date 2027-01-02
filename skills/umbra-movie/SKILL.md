---
name: umbra-movie
description: Make a short 3D animated film in Umbra from a prompt — write scenes, check diagnostics, render shots, assemble MP4. Use when asked to create an animated movie/video/short with Umbra.
---

# Make a film in Umbra

Umbra is a headless deterministic 3D engine. You are the film crew:
model, animate, light, shoot, and render natively in the DSL. Loop:
**write -> check -> read diagnostics -> render -> inspect -> iterate.**
Never render a scene you have not checked.

## 1. Learn the language live

```bash
umbra spec --json        # <900-token DSL + CLI spec from parser tables
```

Read `AGENTS.md` in the repo for the full contract. Prefer the MCP
server (`umbra mcp`, 7 tools) or CLI with `--json` (stdout is exactly
one `umbra/report/v1` object).

## 2. Plan the film

3-5 shots, 12 fps, 5-6 s per shot is a good first short. One `.movie`
file holds shots + timed dialogue; each shot is one `.umbra` scene
(a cut = next scene). Use asset presets first (`use robot as hero`,
`cottage`, `lamp`, `tree`, `set_night`), art-direct later.

## 3. Write and check each scene

```bash
umbra check shot1.umbra --json
```

Fix every error diagnostic using its code/span/hint (did-you-mean
included). Warnings (penetration `SCN008`) are allowed; `--strict` is
the hard gate. Characters: `character`/`use robot as hero`, then
`play "hero" { clip walk; from 0; to 59; move [3,0,0]; }`.

## 4. Preview, inspect, iterate

```bash
umbra render shot1.umbra --quality preview -o preview.png --json
umbra render shot1.umbra --frames 0:71 --storyboard 6 -o board.png --json
```

Inspect the PNG if you have vision; otherwise read
`render.description` (exposure, brightness grid, dominant colors,
part layout by screen region) plus `scene.audit` (coverage,
penetration, camera clearance) and `render.quality`. Iterate on
composition/lighting at preview; presets: preview 480x270/16spp,
draft 960x540/32spp, final 1280x720/128spp. Use `--seed-mode stable`
for animation to avoid noise boiling. `--neural --upscale 2` is
experimental; below 16 spp expect grain/lifted blacks on dense scenes
(`RND006` warns).

## 5. Render the movie

```bash
umbra movie film.movie -o film.mp4 --json   # needs ffmpeg; --resume reuses frames
```

Dialogue lines take a user WAV per line or placeholder tones — tones
are not speech; say so. Scene `audio` tracks mix with dialogue,
loudness-normalized together. Report progress from stderr
(`umbra/progress/v1` in JSON mode); long renders are normal — state
settings and frame count, never promise a time you have not measured.

## Honest limits

No TTS/lip-sync/facial rig/cloth yet; imported glTF animation not yet
supported; GPU/neural-GPU experimental (CPU path is the verified one).
Ceiling today: stylized and sharp at draft/final, not photoreal.
