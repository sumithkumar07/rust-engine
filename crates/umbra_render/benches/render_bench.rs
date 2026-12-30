#![forbid(unsafe_code)]

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use umbra_render::{CpuPathTracer, RenderBackend};
use umbra_scene::{build_from_document, compile};

fn bench_cornell_and_instancing(c: &mut Criterion) {
    let cornell_src = include_str!("../../../examples/cornell.umbra");
    let cornell_doc = umbra_dsl::parse(cornell_src).unwrap();
    let (cornell_graph, _) = build_from_document(&cornell_doc);
    let cornell_scene = compile(&cornell_graph).unwrap();
    let mut cornell_settings = cornell_scene.render.clone();
    cornell_settings.width = 240;
    cornell_settings.height = 135;
    cornell_settings.samples = 4;

    c.bench_function("cornell_240x135_4spp", |b| {
        b.iter(|| {
            black_box(
                CpuPathTracer
                    .render(black_box(&cornell_scene), black_box(&cornell_settings))
                    .unwrap(),
            );
        });
    });

    let mut inst_src = String::from(
        r#"
        render { width 240; height 135; samples 4; seed 42; }
        camera main { pos [11, 8, 28]; target [11, 0, 11]; fov 45; }
        material chrome { base [0.85, 0.85, 0.9]; metallic 0.8; roughness 0.2; }
        material floor_m { base [0.6, 0.6, 0.65]; roughness 0.8; }
        part "floor" { mesh plane 40; material floor_m; pos [11, -0.5, 11]; }
        part "orb" { mesh sphere 0.45; material chrome; pos [0, 0, 0]; }
        light sun { type directional; direction [-0.4, -1.0, -0.3]; power 3.0; }
        "#,
    );
    for i in 1..100 {
        let x = (i % 10) as f32 * 2.4;
        let z = (i / 10) as f32 * 2.4;
        inst_src.push_str(&format!(
            "instance \"orb\" {{ pos [{x:.2}, 0.0, {z:.2}]; }}\n"
        ));
    }
    let inst_doc = umbra_dsl::parse(&inst_src).unwrap();
    let (inst_graph, _) = build_from_document(&inst_doc);

    c.bench_function("instanced_100_spheres_compile_tlas", |b| {
        b.iter(|| black_box(compile(black_box(&inst_graph)).unwrap()));
    });

    let inst_scene = compile(&inst_graph).unwrap();
    c.bench_function("instanced_100_spheres_render_240x135_4spp", |b| {
        b.iter(|| {
            black_box(
                CpuPathTracer
                    .render(black_box(&inst_scene), black_box(&inst_scene.render))
                    .unwrap(),
            );
        });
    });
}

criterion_group!(benches, bench_cornell_and_instancing);
criterion_main!(benches);
