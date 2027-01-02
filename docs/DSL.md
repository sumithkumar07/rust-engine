# Umbra DSL (`.umbra`) and Movie Files (`.movie`)

Generated from the live parser tables: the block below is verbatim
`umbra spec` output. If this file and `umbra spec` disagree, `umbra spec`
wins and this file is stale (a docs-consistency test guards the statement
list). Unknown keys are errors (DSL002) with did-you-mean hints, including
inside `scene { ... }`.

## Lexical rules
- Comments: `//` to end of line. Statements/entries end with `;`.
- Names are quoted strings or identifiers; vectors are `[x, y, z]`.
- `let name = expr;` variables with arithmetic are supported.
- Every token carries a span; diagnostics report file/line/column + hint.

## Live spec

```text
# Umbra DSL Spec (Y-up, meters, degrees RHS, `;` terminates every entry)
Statements & live allowed keys:
- scene "title" { ... }
- render { width height samples seed tonemap exposure max_bounces output backend denoise restir neural upscale shutter fps bpm }
- camera <name> { type pos target up fov size aperture focus_distance exposure track }
- material <name> { base metallic roughness emission emission_strength opacity ior transmission dispersion clearcoat clearcoat_roughness base_texture roughness_texture metallic_texture normal_texture emission_texture node }
- part <name> { mesh material pos rot scale on ground subdiv bevel taper bend array radial_array mirror union subtract intersect weld repair manifold visible check_self_intersection min_wall_thickness skeleton skin morph physics mass restitution friction velocity track attach }
- group <name> { pos rot scale on ground track attach }
- instance <name> { mesh material pos rot scale on ground visible track }
- light <name> { type shape pos rot direction angle color power radius track }
- environment { color strength hdri sky sun_direction turbidity fog_density ground_fade gravity }
- import "<path>" as <alias>;
- animate <name> { pos rot scale target fov morph power color base emission emission_strength roughness metallic opacity interpolation }
- skeleton <name> { bone ik }
- audio <name> { type path synth freq frame beat duration gain pan fade_in fade_out }
- overlay <name> { type text color bg start_frame end_frame start_beat end_beat fade size pos align }
- emitter <name> { shape size material pos dir spread speed gravity rate count lifetime start_frame seed }
- character <name> { height leg arm shoulder_width hip_width pos rot }
- play <name> { clip from to speed amplitude crossfade move yaw pitch }
Vars/Math: let w = 1.5; pos [w*0.5, (w+0.2)/2, -0.5];
Shapes (`mesh`): plane W [D] | box W H D | sphere R | cylinder R H | cone R H | torus R r | disk R | cyclorama W [H] [R]
extrude H [x0,z0,...] | lathe SEGS [r0,y0,...] [DEG] | tube R [SEGS] [x0,y0,z0,...] | sdf [RES] sphere|box|capsule|torus ... (smooth_union|smooth_sub|union|sub|intersect)
Part ops (in order): pos [x,y,z]; rot [rx,ry,rz]; scale s|[sx,sy,sz]; physics dynamic|static;
ground true|y; on "earlier_part.top|bottom|left|right|front|back|center" [gap];
subdiv 1..3; bevel w; taper k; bend deg; array N [dx,dy,dz]; radial_array N deg [ax,ay,az] ([ox,oy,oz]); mirror [nx,ny,nz];
union|subtract|intersect "earlier"; weld [eps]; repair true; manifold true|false; visible false;
skeleton <skel>; skin auto; morph <name> [dx,dy,dz] ([cx,cy,cz] r | squash);
Skeleton: bone <n> <parent|none> [p] [r]; ik <name> <u_b> <l_b> <e_b> ([pole]);
Animate <target>: interpolation linear|step|ease_in|ease_out|smooth|bounce; pos|rot|scale|target|fov|power|color|base|emission|emission_strength|roughness|metallic|opacity;
Lights: type area|directional|point; shape rect [w,h] | disk r | sphere r; direction [x,y,z]; angle deg; power W; track <node>;
Environment: ground_fade true|dist; sky true|false; sun_direction [x,y,z]; fog_density d;
Audio: type clip|synth; path "rel.wav"; synth boom|whoosh|chime|pad|kick|click; frame F | beat B;
Overlay: type title|subtitle|fade|bars; text "..."; start_frame A | start_beat B; end_frame C; align top|center|bottom;
Nodes: node base|emission|roughness|metallic|bump checker|noise|marble|voronoi|ramp|fresnel ...; clearcoat 0..1; hdri "f.exr";
Imports: import "rel.glb|gltf|obj|stl|usda|usdc|ply|fbx|abc" as <alias>; instance <alias> { pos ...; };
Character: character "robot" { height leg arm shoulder_width hip_width pos rot } biped joints root hips spine chest neck head shoulder/elbow/wrist_l/r hip/knee/ankle_l/r; attach "<character>.<joint>" on part/group;
Play: play "robot" { clip idle|walk|wave|point|lift|look_at; from F; to F; speed amplitude crossfade move [dx,dy,dz] yaw pitch };
Assets: use robot|alien|star|tree|cottage|lamp|rock|signpost|set_day|set_night as <name> { pos [x,y,z]; rot yaw; scale s; color [r,g,b]; } (characters: play "<name>" clips);
Movie file (.movie): movie "T" { fps 12; quality preview|draft|final; seed_mode temporal|stable; width 480; height 270; samples 8; shot "s" { scene "s.umbra"; frames 0..59; camera "wide"; dialogue "Hero" at 1.0 for 2.5 "Hi!"; } } -> umbra movie file.movie -o out.mp4;
CLI/MCP: umbra spec | check|render|export|pack|batch FILE [--json --quality preview|draft|final --seed-mode temporal|stable --preview --strict --exposure EV --shutter 0..1 --fps N --frames A:B --storyboard N --backend cpu|gpu|raster|gpu-raster --denoise --neural --upscale 1|2] [-o out.png|out.mp4|mix.wav] | mcp | worker | movie FILE -o out.mp4
```

## .movie format

```text
movie "Title" {
  fps 12; quality preview|draft|final; seed_mode temporal|stable;
  width 480; height 270; samples 8;
  shot "opening" {
    scene "shot1.umbra"; frames 0..59; camera "wide";
    dialogue "Hero" at 1.0 for 2.5 "Hi!" audio "hero.wav";
  }
}
```

Render with `umbra movie film.movie -o film.mp4 [--resume] [--json]`.
Dialogue timing is shot-relative seconds; subtitles are burned in and an
`.srt` sidecar written. Scene `audio` tracks mix with dialogue.
`--resume` reuses completed frames after an interruption/cancellation.

## Notes
- The first camera defined is the active camera.
- Imports: `import "rel.glb" as alias;` then `instance alias { ... }`.
- Physics bodies bake trajectories from their authored base pose;
  keyframing a dynamic body does not change its initial conditions.
