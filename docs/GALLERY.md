# Gallery

All images rendered by Umbra. Captions state the exact settings so the
quality claims are checkable, not marketing.

| Image | Scene | Backend | Resolution / samples | Notes |
|---|---|---|---|---|
| `images/lamplighter-hero.svg` | `examples/showcase/showcase.umbra` | CPU path tracer | 1280×720, 128 spp (final preset), denoised | Art-directed hero still; ~167k triangles |
| `images/lamplighter-wave.svg` | showcase keyframe | CPU path tracer | 960×540, 32 spp (draft preset), denoised | SDF robot, subdiv cottage, fog, DOF, bloom |
| `images/lost-lamp-closeup.svg` | `examples/lost_lamp/` | CPU path tracer | 480×270, 8 spp (preview), denoised | Shown 2× nearest-neighbor; dialogue subtitle burned in |
| `images/limit-test-contact.svg` | limit-test film (20 s, 240 frames) | CPU + neural 2× | traced 480×270, 6 spp | Every system combined; low-spp neural grain/lifted blacks visible — honest limit |
| `images/neural-before-after.svg` | showcase frame 80 | CPU neural 1× | 256×144, 4 spp | Before vs after dense/dark retraining, +1.13 dB held-out @4 spp |
| `images/gpu-neural-lamp.svg` | Lost Lamp close-up | GPU (RTX 3050) + neural 2× | 640×360 output, 8 spp | 98 ms measured; see [GPU.md](GPU.md) |

Quality ceiling today: stylized and sharp at draft/final presets, not
photoreal. No facial rig, cloth, or texture maps — detail is procedural
geometry and material nodes.
