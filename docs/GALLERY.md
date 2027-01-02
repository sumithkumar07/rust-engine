# Gallery

All images rendered by Umbra. Captions state the exact settings so the
quality claims are checkable, not marketing. Scenes and reproduction
commands: [`examples/gallery/`](../examples/gallery/).

| Image | Scene | Backend | Resolution / samples | Notes |
|---|---|---|---|---|
| `images/gallery-night.svg` | `examples/gallery/night.umbra` frame 80 | CPU path tracer | 960×540, 64 spp, denoised, bloom + vignette | Cinematic night hero; warm lamp/window key, deep indigo sky, SDF robot, ~167k triangles |
| `images/gallery-day.svg` | `examples/gallery/day.umbra` frame 80 | CPU path tracer | 960×540, 64 spp, denoised, vignette | Same set relit for bright stylized day |
| `images/gallery-materials.svg` | `examples/gallery/materials.umbra` | CPU path tracer | 960×540, 96 spp, denoised, bloom + vignette | Glass transmission/dispersion, gold/chrome/copper, clearcoat |

Quality ceiling today: stylized and sharp at draft/final presets, not
photoreal. No facial rig, cloth, or texture maps — detail is procedural
geometry and material nodes.
