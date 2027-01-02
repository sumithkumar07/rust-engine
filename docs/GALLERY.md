# Gallery

All images rendered by Umbra. Captions state the exact settings so the
quality claims are checkable, not marketing.

| Image | Scene | Backend | Resolution / samples | Notes |
|---|---|---|---|---|
| `images/lamplighter-hero.svg` | `examples/showcase/showcase.umbra` | CPU path tracer | 1280×720, 128 spp (final preset), denoised | Art-directed hero still; ~167k triangles |
| `images/lamplighter-wave.svg` | showcase keyframe | CPU path tracer | 960×540, 32 spp (draft preset), denoised | SDF robot, subdiv cottage, fog, DOF, bloom |
| `images/neural-before-after.svg` | showcase frame 80 | CPU neural 1× | 256×144, 4 spp | Before vs after dense/dark retraining, +1.13 dB held-out @4 spp |

Quality ceiling today: stylized and sharp at draft/final presets, not
photoreal. No facial rig, cloth, or texture maps — detail is procedural
geometry and material nodes.
