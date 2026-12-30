#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use umbra_geom::Bvh;
use umbra_math::{Mat4, Ray, Vec3};
use umbra_render::{Framebuffer, RenderBackend, RenderError};
use umbra_scene::{AreaShape, CompiledScene, LightKind, RenderSettings, Tonemap, Triangle};
use wgpu::util::DeviceExt;

const PATH_TRACE_WGSL: &str = include_str!("path_trace.wgsl");
const RASTER_WGSL: &str = include_str!("raster.wgsl");

struct ThreadWake(Thread);

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => thread::park(),
        }
    }
}

struct ByteWriter(Vec<u8>);

impl ByteWriter {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn push_f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_vec3(&mut self, v: Vec3) {
        self.push_f32(v.x);
        self.push_f32(v.y);
        self.push_f32(v.z);
    }

    fn finish_non_empty(mut self, min_len: usize) -> Vec<u8> {
        if self.0.len() < min_len {
            self.0.resize(min_len, 0);
        }
        let rem = self.0.len() % 16;
        if rem != 0 {
            self.0.resize(self.0.len() + (16 - rem), 0);
        }
        self.0
    }
}

struct GpuState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pt_layout: wgpu::BindGroupLayout,
    pt_pipeline: wgpu::ComputePipeline,
    raster_layout: wgpu::BindGroupLayout,
    raster_pipeline: wgpu::RenderPipeline,
}

static GPU_STATE: OnceLock<Result<GpuState, String>> = OnceLock::new();

fn get_gpu_state() -> Result<&'static GpuState, RenderError> {
    GPU_STATE
        .get_or_init(|| init_gpu_state().map_err(|e| e.0))
        .as_ref()
        .map_err(|msg| RenderError(msg.clone()))
}

fn init_gpu_state() -> Result<GpuState, RenderError> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .or_else(|| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
    })
    .ok_or_else(|| RenderError("no headless wgpu GPU/fallback adapter available".into()))?;

    let (device, queue) = block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("umbra_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| RenderError(format!("failed to create wgpu device: {e}")))?;

    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("umbra_path_trace"),
        source: wgpu::ShaderSource::Wgsl(PATH_TRACE_WGSL.into()),
    });
    let pt_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pt_layout"),
        entries: &[
            bind_entry(0, wgpu::BufferBindingType::Uniform),
            bind_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            bind_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            bind_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
            bind_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let pt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pt_pl"),
        bind_group_layouts: &[&pt_layout],
        push_constant_ranges: &[],
    });
    let pt_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pt_pipe"),
        layout: Some(&pt_pl),
        module: &pt_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let raster_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("umbra_raster"),
        source: wgpu::ShaderSource::Wgsl(RASTER_WGSL.into()),
    });
    let raster_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raster_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let raster_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raster_pl"),
        bind_group_layouts: &[&raster_layout],
        push_constant_ranges: &[],
    });
    let attrs = [
        wgpu::VertexAttribute {
            offset: 0,
            shader_location: 0,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 12,
            shader_location: 1,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 24,
            shader_location: 2,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 36,
            shader_location: 3,
            format: wgpu::VertexFormat::Float32x3,
        },
        wgpu::VertexAttribute {
            offset: 48,
            shader_location: 4,
            format: wgpu::VertexFormat::Float32x2,
        },
    ];
    let raster_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raster_pipe"),
        layout: Some(&raster_pl),
        vertex: wgpu::VertexState {
            module: &raster_shader,
            entry_point: Some("vs_main"),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: 56,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &raster_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    if let Some(err) = block_on(device.pop_error_scope()) {
        return Err(RenderError(format!("wgpu pipeline init error: {err}")));
    }

    Ok(GpuState {
        device,
        queue,
        pt_layout,
        pt_pipeline,
        raster_layout,
        raster_pipeline,
    })
}

fn flatten_gpu_geometry(scene: &CompiledScene) -> (Vec<Triangle>, Vec<i32>, Bvh) {
    if !scene.use_tlas && !scene.triangles.is_empty() {
        return (
            scene.triangles.clone(),
            scene.tri_light_ids.clone(),
            scene.bvh.clone(),
        );
    }
    let mut tris = Vec::new();
    let mut tri_light_ids = Vec::new();
    for inst in &scene.tlas.instances {
        if inst.singular {
            continue;
        }
        let Some(blas) = scene.blases.get(inst.blas_id as usize) else {
            continue;
        };
        for (li, local) in blas.tris.iter().enumerate() {
            let v0 = inst.transform.transform_point(local.v0);
            let e1 = inst.transform.transform_vec(local.e1);
            let e2 = inst.transform.transform_vec(local.e2);
            let area = 0.5 * e1.cross(e2).length();
            if area < 1e-12 {
                continue;
            }
            let n0 = inst
                .normal_matrix
                .transform_vec(local.n0)
                .normalize_or(Vec3::Y);
            let n1 = inst
                .normal_matrix
                .transform_vec(local.n1)
                .normalize_or(Vec3::Y);
            let n2 = inst
                .normal_matrix
                .transform_vec(local.n2)
                .normalize_or(Vec3::Y);
            let light_id = inst.emissive_tri_light_ids.get(li).copied().unwrap_or(-1);
            tri_light_ids.push(light_id);
            tris.push(Triangle {
                v0,
                e1,
                e2,
                n0,
                n1,
                n2,
                uv0: local.uv0,
                uv1: local.uv1,
                uv2: local.uv2,
                material_id: inst.material_id,
                area,
                emissive: inst.emissive,
            });
        }
    }
    let bvh = Bvh::build(&tris);
    (tris, tri_light_ids, bvh)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPathTracer;

impl GpuPathTracer {
    pub fn is_available() -> bool {
        get_gpu_state().is_ok()
    }
}

impl RenderBackend for GpuPathTracer {
    fn name(&self) -> &'static str {
        "gpu"
    }

    fn render(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError> {
        let w = settings.width;
        let h = settings.height;
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(RenderError("invalid render resolution".into()));
        }
        let samples = settings.samples.max(1);
        let state = get_gpu_state()?;
        let device = &state.device;
        let queue = &state.queue;
        let (tris, tri_light_ids, bvh) = flatten_gpu_geometry(scene);
        let bvh_nodes = bvh.nodes_view();
        let bvh_order = bvh.order();

        let mat_offset_v4 = 0u32;
        let light_offset_v4 = (scene.materials.len() as u32) * 5;
        let tex_meta_offset_v4 = light_offset_v4 + (scene.lights.len() as u32) * 5;
        let tex_pix_offset_v4 = tex_meta_offset_v4 + (scene.textures.len() as u32);

        let mut params_w = ByteWriter::new();
        let cam = &scene.camera;
        params_w.push_vec3(cam.pos);
        params_w.push_f32((cam.fov_y.to_radians() * 0.5).tan());
        params_w.push_vec3(cam.forward);
        params_w.push_f32(cam.orthographic_size.unwrap_or(0.0));
        params_w.push_vec3(cam.right);
        params_w.push_f32(cam.aperture);
        params_w.push_vec3(cam.up);
        params_w.push_f32(cam.focus_distance);
        params_w.push_vec3(scene.environment.color);
        params_w.push_f32(scene.environment.strength);
        params_w.push_u32(w);
        params_w.push_u32(h);
        params_w.push_u32(samples);
        params_w.push_u32((settings.seed & 0xffff_ffff) as u32);
        params_w.push_u32(settings.max_bounces);
        params_w.push_u32(match settings.tonemap {
            Tonemap::Agx => 0,
            Tonemap::Aces => 1,
            Tonemap::None => 2,
        });
        params_w.push_u32(scene.lights.len() as u32);
        params_w.push_u32(bvh_nodes.len() as u32);
        params_w.push_u32(bvh_order.len() as u32);
        params_w.push_i32(scene.environment.hdri.map(|i| i as i32).unwrap_or(-1));
        params_w.push_u32(u32::from(cam.orthographic_size.is_some()));
        params_w.push_u32(mat_offset_v4);
        params_w.push_u32(light_offset_v4);
        params_w.push_u32(tex_meta_offset_v4);
        params_w.push_u32(tex_pix_offset_v4);
        params_w.push_u32(0);
        params_w.push_u32(0);
        params_w.push_u32(0);
        params_w.push_u32(0);
        params_w.push_u32(0);
        let params_bytes = params_w.finish_non_empty(160);

        let mut nodes_w = ByteWriter::new();
        for n in &bvh_nodes {
            nodes_w.push_vec3(n.bounds.min);
            nodes_w.push_u32(n.left_first);
            nodes_w.push_vec3(n.bounds.max);
            nodes_w.push_u32(n.count);
        }
        let nodes_bytes = nodes_w.finish_non_empty(32);

        // Emit triangles directly in BVH leaf order to keep traversal 4 storage buffers cleanly.
        let mut tris_w = ByteWriter::new();
        for &orig_idx in bvh_order {
            let idx = orig_idx as usize;
            let t = &tris[idx];
            tris_w.push_vec3(t.v0);
            tris_w.push_u32(t.material_id);
            tris_w.push_vec3(t.e1);
            tris_w.push_f32(t.area);
            tris_w.push_vec3(t.e2);
            tris_w.push_i32(tri_light_ids.get(idx).copied().unwrap_or(-1));
            tris_w.push_vec3(t.n0);
            tris_w.push_u32(u32::from(t.emissive));
            tris_w.push_vec3(t.n1);
            tris_w.push_u32(0);
            tris_w.push_vec3(t.n2);
            tris_w.push_u32(0);
            tris_w.push_f32(t.uv0.x);
            tris_w.push_f32(t.uv0.y);
            tris_w.push_f32(t.uv1.x);
            tris_w.push_f32(t.uv1.y);
            tris_w.push_f32(t.uv2.x);
            tris_w.push_f32(t.uv2.y);
            tris_w.push_f32(0.0);
            tris_w.push_f32(0.0);
        }
        let tris_bytes = tris_w.finish_non_empty(128);

        let mut scene_w = ByteWriter::new();
        for m in &scene.materials {
            scene_w.push_vec3(m.base);
            scene_w.push_f32(m.opacity);
            scene_w.push_vec3(m.radiance());
            scene_w.push_f32(m.ior);
            scene_w.push_f32(m.roughness);
            scene_w.push_f32(m.metallic);
            scene_w.push_f32(m.clearcoat);
            scene_w.push_f32(m.clearcoat_roughness);
            scene_w.push_f32(m.transmission);
            scene_w.push_f32(m.base_texture.map(|i| i as f32).unwrap_or(-1.0));
            scene_w.push_f32(m.roughness_texture.map(|i| i as f32).unwrap_or(-1.0));
            scene_w.push_f32(m.metallic_texture.map(|i| i as f32).unwrap_or(-1.0));
            scene_w.push_f32(m.normal_texture.map(|i| i as f32).unwrap_or(-1.0));
            scene_w.push_f32(m.emission_texture.map(|i| i as f32).unwrap_or(-1.0));
            scene_w.push_f32(m.emission_strength);
            scene_w.push_f32(0.0);
        }
        for lt in &scene.lights {
            match lt.kind {
                LightKind::Area { shape, normal } => match shape {
                    AreaShape::Rect { u, v, area } => {
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(lt.position);
                        scene_w.push_vec3(normal);
                        scene_w.push_f32(area);
                        scene_w.push_vec3(lt.radiance);
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(u);
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(v);
                        scene_w.push_f32(0.0);
                    }
                    AreaShape::Disk { u, v, area } => {
                        scene_w.push_f32(1.0);
                        scene_w.push_vec3(lt.position);
                        scene_w.push_vec3(normal);
                        scene_w.push_f32(area);
                        scene_w.push_vec3(lt.radiance);
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(u);
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(v);
                        scene_w.push_f32(0.0);
                    }
                    AreaShape::Triangle { v0, e1, e2, area } => {
                        scene_w.push_f32(2.0);
                        scene_w.push_vec3(v0);
                        scene_w.push_vec3(normal);
                        scene_w.push_f32(area);
                        scene_w.push_vec3(lt.radiance);
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(e1);
                        scene_w.push_f32(0.0);
                        scene_w.push_vec3(e2);
                        scene_w.push_f32(0.0);
                    }
                },
                LightKind::Point { .. } => {
                    scene_w.push_f32(3.0);
                    scene_w.push_vec3(lt.position);
                    scene_w.push_vec3(Vec3::Y);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(lt.radiance);
                    for _ in 0..9 {
                        scene_w.push_f32(0.0);
                    }
                }
                LightKind::Directional { direction, .. } => {
                    scene_w.push_f32(4.0);
                    scene_w.push_vec3(Vec3::ZERO);
                    scene_w.push_vec3(direction);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(lt.radiance);
                    for _ in 0..9 {
                        scene_w.push_f32(0.0);
                    }
                }
            }
        }
        let mut offset = 0u32;
        for tex in &scene.textures {
            scene_w.push_f32(offset as f32);
            scene_w.push_f32(tex.width as f32);
            scene_w.push_f32(tex.height as f32);
            scene_w.push_f32(0.0);
            offset = offset.saturating_add(tex.pixels.len() as u32);
        }
        for tex in &scene.textures {
            for &[r, g, b, a] in &tex.pixels {
                scene_w.push_f32(r);
                scene_w.push_f32(g);
                scene_w.push_f32(b);
                scene_w.push_f32(a);
            }
        }
        let scene_bytes = scene_w.finish_non_empty(16);

        let out_size = (w as u64) * (h as u64) * 16;

        let make_storage = |label: &str, data: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let mut params_bytes = params_bytes;
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &params_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bvh_buf = make_storage("bvh_nodes", &nodes_bytes);
        let tri_buf = make_storage("tris", &tris_bytes);
        let scene_buf = make_storage("scene_data", &scene_bytes);

        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_pixels"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_pixels"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pt_bg"),
            layout: &state.pt_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bvh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tri_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        // Dispatch in bounded sample chunks so Windows WDDM quantum/TDR timers never stall
        // heavy multi-sample compute shaders; accumulate HDR linear radiance across passes.
        const GPU_SAMPLE_CHUNK: u32 = 16;
        let mut sample_start = 0u32;
        while sample_start < samples {
            let chunk_samples = (samples - sample_start).min(GPU_SAMPLE_CHUNK);
            params_bytes[140..144].copy_from_slice(&sample_start.to_le_bytes());
            params_bytes[144..148].copy_from_slice(&chunk_samples.to_le_bytes());
            queue.write_buffer(&params_buf, 0, &params_bytes);

            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pt_enc"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pt_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&state.pt_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            if sample_start + chunk_samples >= samples {
                encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_size);
            }
            queue.submit(Some(encoder.finish()));
            device.poll(wgpu::Maintain::Wait);
            if let Some(err) = block_on(device.pop_error_scope()) {
                return Err(RenderError(format!("wgpu compute validation error: {err}")));
            }
            sample_start += chunk_samples;
        }

        let rgb = readback_hdr_accum_to_rgb(device, &staging_buf, w, h, samples, settings.tonemap)?;
        Ok(Framebuffer {
            width: w,
            height: h,
            rgb,
            rays: (w as u64) * (h as u64) * (samples as u64),
        })
    }
}

fn bind_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn readback_hdr_accum_to_rgb(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    w: u32,
    h: u32,
    samples: u32,
    tonemap: Tonemap,
) -> Result<Vec<u8>, RenderError> {
    let slice = staging.slice(..);
    let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let status_ok = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let r2 = Arc::clone(&ready);
    let s2 = Arc::clone(&status_ok);
    slice.map_async(wgpu::MapMode::Read, move |res| {
        s2.store(res.is_ok(), std::sync::atomic::Ordering::SeqCst);
        r2.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    device.poll(wgpu::Maintain::Wait);
    if !ready.load(std::sync::atomic::Ordering::SeqCst)
        || !status_ok.load(std::sync::atomic::Ordering::SeqCst)
    {
        return Err(RenderError("failed to map GPU output buffer".into()));
    }
    let data = slice.get_mapped_range();
    let count = (w as usize) * (h as usize);
    let inv_samples = 1.0 / (samples.max(1) as f32);
    let mut rgb = Vec::with_capacity(count * 3);
    for chunk in data.as_chunks::<16>().0.iter().take(count) {
        let r = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * inv_samples;
        let g = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) * inv_samples;
        let b = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]) * inv_samples;
        rgb.extend_from_slice(&umbra_render::tonemap_to_srgb_bytes(
            Vec3::new(r, g, b),
            tonemap,
        ));
    }
    drop(data);
    staging.unmap();
    Ok(rgb)
}

/// Fast headless hardware rasterization preview backend via `wgpu` offscreen targets.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuRasterPreview;

impl RenderBackend for GpuRasterPreview {
    fn name(&self) -> &'static str {
        "gpu-raster"
    }

    fn render(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError> {
        let w = settings.width;
        let h = settings.height;
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(RenderError("invalid render resolution".into()));
        }
        let state = get_gpu_state()?;
        let device = &state.device;
        let queue = &state.queue;
        let (tris, _, _) = flatten_gpu_geometry(scene);

        // Interleaved vertex buffer: pos(3) + normal(3) + base(3) + emission(3) + pbr(2) = 14 floats = 56 bytes
        let mut vb = ByteWriter::new();
        for tri in &tris {
            let mat = &scene.materials[tri.material_id as usize];
            let em = mat.radiance();
            let v0 = tri.v0;
            let v1 = tri.v0 + tri.e1;
            let v2 = tri.v0 + tri.e2;
            for (pos, norm) in [(v0, tri.n0), (v1, tri.n1), (v2, tri.n2)] {
                vb.push_vec3(pos);
                vb.push_vec3(norm);
                vb.push_vec3(mat.base);
                vb.push_vec3(em);
                vb.push_f32(mat.roughness);
                vb.push_f32(mat.metallic);
            }
        }
        let vert_count = (tris.len() * 3) as u32;
        let vb_bytes = vb.finish_non_empty(56);

        let aspect = w as f32 / h as f32;
        let view_proj = camera_view_proj(scene, aspect);
        let (light_dir, light_color) = primary_light(scene);

        let mut ubo = ByteWriter::new();
        for &val in &view_proj.m {
            ubo.push_f32(val);
        }
        ubo.push_vec3(scene.camera.pos);
        ubo.push_f32(1.0);
        ubo.push_vec3(scene.environment.color * scene.environment.strength);
        ubo.push_f32(1.0);
        ubo.push_vec3(light_dir);
        ubo.push_f32(0.0);
        ubo.push_vec3(light_color);
        ubo.push_f32(1.0);
        ubo.push_u32(0);
        ubo.push_u32(0);
        ubo.push_u32(0);
        ubo.push_u32(0);
        let ubo_bytes = ubo.finish_non_empty(16);

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raster_vb"),
            contents: &vb_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ubo_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raster_ubo"),
            contents: &ubo_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raster_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raster_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster_bg"),
            layout: &state.raster_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo_buf.as_entire_binding(),
            }],
        });

        let padded_bytes_per_row = (w * 4).div_ceil(256) * 256;
        let copy_size = (padded_bytes_per_row as u64) * (h as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster_staging"),
            size: copy_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg_lin = scene.environment.color * scene.environment.strength;
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raster_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg_lin.x.max(0.0) as f64,
                            g: bg_lin.y.max(0.0) as f64,
                            b: bg_lin.z.max(0.0) as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&state.raster_pipeline);
            rpass.set_bind_group(0, &bind_group, &[]);
            if vert_count > 0 {
                rpass.set_vertex_buffer(0, vertex_buf.slice(..));
                rpass.draw(0..vert_count, 0..1);
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        if let Some(err) = block_on(device.pop_error_scope()) {
            return Err(RenderError(format!("wgpu raster validation error: {err}")));
        }

        let slice = staging.slice(..);
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ok = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r2 = Arc::clone(&ready);
        let o2 = Arc::clone(&ok);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            o2.store(res.is_ok(), std::sync::atomic::Ordering::SeqCst);
            r2.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        device.poll(wgpu::Maintain::Wait);
        if !ready.load(std::sync::atomic::Ordering::SeqCst)
            || !ok.load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err(RenderError(
                "failed to read back raster render target".into(),
            ));
        }
        let data = slice.get_mapped_range();
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for y in 0..(h as usize) {
            let row = &data[y * padded_bytes_per_row as usize..][..(w as usize) * 4];
            for px in row.as_chunks::<4>().0 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
        }
        drop(data);
        staging.unmap();
        Ok(Framebuffer {
            width: w,
            height: h,
            rgb,
            rays: (w as u64) * (h as u64),
        })
    }
}

fn camera_view_proj(scene: &CompiledScene, aspect: f32) -> Mat4 {
    let cam = &scene.camera;
    let view = Mat4 {
        m: [
            cam.right.x,
            cam.up.x,
            cam.forward.x,
            0.0,
            cam.right.y,
            cam.up.y,
            cam.forward.y,
            0.0,
            cam.right.z,
            cam.up.z,
            cam.forward.z,
            0.0,
            -cam.right.dot(cam.pos),
            -cam.up.dot(cam.pos),
            -cam.forward.dot(cam.pos),
            1.0,
        ],
    };
    let near = 0.05f32;
    let far = 500.0f32;
    let proj = if let Some(ortho) = cam.orthographic_size {
        let hh = ortho * 0.5;
        let hw = hh * aspect;
        Mat4 {
            m: [
                1.0 / hw,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / hh,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0 / (far - near),
                0.0,
                0.0,
                0.0,
                -near / (far - near),
                1.0,
            ],
        }
    } else {
        let f = 1.0 / (cam.fov_y.to_radians() * 0.5).tan();
        Mat4 {
            m: [
                f / aspect,
                0.0,
                0.0,
                0.0,
                0.0,
                f,
                0.0,
                0.0,
                0.0,
                0.0,
                far / (far - near),
                1.0,
                0.0,
                0.0,
                -(near * far) / (far - near),
                0.0,
            ],
        }
    };
    let _ = Ray::new(Vec3::ZERO, Vec3::Z);
    proj * view
}

fn primary_light(scene: &CompiledScene) -> (Vec3, Vec3) {
    for lt in &scene.lights {
        if let LightKind::Directional { direction, .. } = lt.kind {
            return (direction.normalize_or(-Vec3::Y), lt.radiance);
        }
    }
    if let Some(lt) = scene.lights.first() {
        return (
            Vec3::new(-0.3, -1.0, -0.3).normalize(),
            lt.radiance.min(Vec3::splat(3.0)),
        );
    }
    (Vec3::new(-0.3, -1.0, -0.3).normalize(), Vec3::splat(1.2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use umbra_render::CpuPathTracer;
    use umbra_scene::{build_from_document, compile};

    #[test]
    fn gpu_path_tracer_and_raster_work_when_adapter_present() {
        if !GpuPathTracer::is_available() {
            let doc = umbra_dsl::parse(include_str!("../../../examples/cornell.umbra")).unwrap();
            let (graph, _) = build_from_document(&doc);
            let scene = compile(&graph).unwrap();
            assert!(GpuPathTracer.render(&scene, &scene.render).is_err());
            return;
        }
        let doc = umbra_dsl::parse(include_str!("../../../examples/cornell.umbra")).unwrap();
        let (graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");
        let scene = compile(&graph).unwrap();
        let mut settings = scene.render.clone();
        settings.width = 64;
        settings.height = 48;
        settings.samples = 64;
        settings.seed = 42;

        let cpu = CpuPathTracer.render(&scene, &settings).unwrap();
        let gpu_a = GpuPathTracer.render(&scene, &settings).unwrap();
        let gpu_b = GpuPathTracer.render(&scene, &settings).unwrap();
        assert_eq!(gpu_a.rgb, gpu_b.rgb, "GPU render must be deterministic");

        let cpu_mean: f64 = cpu.rgb.iter().map(|&v| v as f64).sum::<f64>() / cpu.rgb.len() as f64;
        let gpu_mean: f64 =
            gpu_a.rgb.iter().map(|&v| v as f64).sum::<f64>() / gpu_a.rgb.len() as f64;
        let abs_diff: f64 = cpu
            .rgb
            .iter()
            .zip(&gpu_a.rgb)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / cpu.rgb.len() as f64;
        assert!(
            (cpu_mean - gpu_mean).abs() < 8.0 && abs_diff < 18.0,
            "CPU/GPU mismatch: cpu_mean={cpu_mean}, gpu_mean={gpu_mean}, mae={abs_diff}"
        );

        let raster = GpuRasterPreview.render(&scene, &settings).unwrap();
        let raster_warm = GpuRasterPreview.render(&scene, &settings).unwrap();
        assert_eq!(
            raster.rgb, raster_warm.rgb,
            "GPU raster must be deterministic"
        );
        let r_mean: f64 =
            raster.rgb.iter().map(|&v| v as f64).sum::<f64>() / raster.rgb.len() as f64;
        assert!(
            r_mean > 5.0 && r_mean < 245.0,
            "unexpected raster mean {r_mean}"
        );
    }
}
