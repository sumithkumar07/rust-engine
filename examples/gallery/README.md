# Gallery scenes

The three README gallery frames, rendered by Umbra itself (CPU path
tracer, denoised, AgX). Reproduce them exactly:

```bash
umbra render examples/gallery/night.umbra --frame 80 --width 960 --height 540 --samples 64 --denoise --post-pass bloom --post-pass vignette -o night.png
umbra render examples/gallery/day.umbra --frame 80 --width 960 --height 540 --samples 64 --denoise --post-pass vignette -o day.png
umbra render examples/gallery/materials.umbra --width 960 --height 540 --samples 96 --denoise --post-pass bloom --post-pass vignette -o materials.png
```

- `night.umbra` — cinematic night: warm lamp/window key against deep
  indigo, SDF robot waving, cottage, fog, DOF.
- `day.umbra` — same set relit for bright stylized day.
- `materials.umbra` — glass transmission/dispersion, gold/chrome/copper,
  clearcoat ceramic and candy on a checker cyclorama.
