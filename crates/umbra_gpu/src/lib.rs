#![forbid(unsafe_code)]

mod denoise;
mod neural;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use umbra_geom::Bvh;
use umbra_math::{Aabb, Mat4, Ray, Vec3};
use umbra_render::{finalize_framebuffer, Framebuffer, PixelAccum, RenderBackend, RenderError};
use umbra_scene::material_nodes::{NodeSlot, NoiseKind, ShaderNodeOp};
use umbra_scene::{AreaShape, Camera, CompiledScene, LightKind, RenderSettings, Tonemap, Triangle};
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

#[derive(Clone, Copy)]
struct BlasSpan {
    node_off: u32,
    tri_off: u32,
}

struct CachedGeom {
    sig: (u64, u64, usize),
    bvh_buf: Arc<wgpu::Buffer>,
    tri_buf: Arc<wgpu::Buffer>,
    node_count: u32,
    tri_count: u32,
    blas_spans: Vec<BlasSpan>,
}

struct CachedSceneData {
    sig: (u64, u64, usize),
    buf: Arc<wgpu::Buffer>,
}

pub(crate) struct CachedOutput {
    capacity: u64,
    hdr_capacity: u64,
    out_buf: Arc<wgpu::Buffer>,
    ping_buf: Arc<wgpu::Buffer>,
    pong_buf: Arc<wgpu::Buffer>,
    staging_buf: Arc<wgpu::Buffer>,
}

struct CachedBlasBuild {
    nodes: Vec<umbra_geom::BvhNodeView>,
    order: Vec<u32>,
}

#[derive(Default)]
struct GpuSceneCache {
    blas_bvhs: HashMap<(u64, u64, usize), Arc<CachedBlasBuild>>,
    geom: Option<CachedGeom>,
    scene_data: Option<CachedSceneData>,
    output_pool: Vec<CachedOutput>,
    neural_arenas: Option<neural::CachedNeuralArenas>,
}

pub(crate) struct GpuState {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pt_layout: wgpu::BindGroupLayout,
    pt_pipeline: wgpu::ComputePipeline,
    raster_layout: wgpu::BindGroupLayout,
    raster_pipeline: wgpu::RenderPipeline,
    pub(crate) denoise: denoise::DenoisePipelines,
    pub(crate) neural: neural::NeuralPipelines,
    cache: Mutex<GpuSceneCache>,
    exec_lock: Mutex<()>,
}

static GPU_STATE: OnceLock<Result<GpuState, String>> = OnceLock::new();

fn get_gpu_state() -> Result<&'static GpuState, RenderError> {
    GPU_STATE
        .get_or_init(|| {
            // Native driver failures during adapter/device/pipeline creation
            // must surface as a typed RND003, never take the process down
            // without a report (seen on GPU-less Windows CI runners).
            match std::panic::catch_unwind(init_gpu_state) {
                Ok(r) => r.map_err(|e| e.0),
                Err(_) => Err(
                    "no headless wgpu GPU/fallback adapter available (driver panicked during GPU init)"
                        .to_string(),
                ),
            }
        })
        .as_ref()
        .map_err(|msg| RenderError(msg.clone()))
}

/// Software rasterizers (WARP / Microsoft Basic Render Driver on GPU-less
/// Windows runners, llvmpipe, SwiftShader) can abort the process natively
/// during compute dispatch instead of returning an error, which breaks the
/// JSON report contract. Reject them unless explicitly opted in.
fn is_software_adapter(name: &str, device_type: wgpu::DeviceType) -> bool {
    if device_type == wgpu::DeviceType::Cpu {
        return true;
    }
    let n = name.to_ascii_lowercase();
    [
        "microsoft basic render",
        "warp",
        "llvmpipe",
        "swiftshader",
        "software rasterizer",
    ]
    .iter()
    .any(|m| n.contains(m))
}

fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty())
}

fn init_gpu_state() -> Result<GpuState, RenderError> {
    if env_flag("UMBRA_DISABLE_GPU") {
        return Err(RenderError(
            "no headless wgpu GPU/fallback adapter available (UMBRA_DISABLE_GPU set)".into(),
        ));
    }
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let allow_software = env_flag("UMBRA_GPU_ALLOW_SOFTWARE");
    // Enumerate so a real GPU is preferred over a software fallback that
    // request_adapter might return first on GPU-less machines.
    let mut adapters = instance.enumerate_adapters(wgpu::Backends::all());
    adapters.sort_by_key(|a| match a.get_info().device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    });
    let mut rejected_software: Option<String> = None;
    let mut chosen = None;
    for adapter in adapters {
        let info = adapter.get_info();
        if !allow_software && is_software_adapter(&info.name, info.device_type) {
            rejected_software = Some(info.name);
            continue;
        }
        chosen = Some(adapter);
        break;
    }
    let adapter = match chosen {
        Some(a) => a,
        None => {
            return Err(RenderError(match rejected_software {
                Some(name) => format!(
                    "no headless wgpu GPU/fallback adapter available (only software adapter '{name}'; set UMBRA_GPU_ALLOW_SOFTWARE=1 to use it)"
                ),
                None => "no headless wgpu GPU/fallback adapter available".into(),
            }))
        }
    };

    let adapter_limits = adapter.limits();
    let min_ubo_align = adapter_limits.min_uniform_buffer_offset_alignment;
    let (device, queue) = block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("umbra_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits),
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
    let denoise = denoise::init_denoise_pipelines(&device, min_ubo_align);
    let neural = neural::init_neural_pipelines(&device, min_ubo_align)?;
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
        denoise,
        neural,
        cache: Mutex::new(GpuSceneCache::default()),
        exec_lock: Mutex::new(()),
    })
}

fn hash_bytes_128(slice: &[u8]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    for chunk in slice.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        let v = u64::from_le_bytes(buf);
        h1 ^= v;
        h1 = h1.wrapping_mul(0x100_0000_01b3);
        h2 = h2
            .wrapping_add(v)
            .rotate_left(17)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    (h1, h2)
}

fn hash_f32_vec(h1: &mut u64, h2: &mut u64, v: f32) {
    let x = v.to_bits() as u64;
    *h1 = (*h1 ^ x).wrapping_mul(0x100_0000_01b3);
    *h2 = (*h2)
        .wrapping_add(x ^ 0x517c_c1b7_2722_0a95)
        .rotate_left(13);
}

fn hash_vec3(h1: &mut u64, h2: &mut u64, v: Vec3) {
    hash_f32_vec(h1, h2, v.x);
    hash_f32_vec(h1, h2, v.y);
    hash_f32_vec(h1, h2, v.z);
}

fn hash_tri(h1: &mut u64, h2: &mut u64, t: &Triangle) {
    hash_vec3(h1, h2, t.v0);
    hash_vec3(h1, h2, t.e1);
    hash_vec3(h1, h2, t.e2);
    hash_vec3(h1, h2, t.n0);
    *h1 = (*h1 ^ (t.material_id as u64)).wrapping_mul(0x100_0000_01b3);
    *h2 = (*h2 ^ u64::from(t.emissive)).rotate_left(9);
}

fn dense_base_light_id(ids: &[i32]) -> Option<i32> {
    let first = *ids.first()?;
    if first < 0 {
        return None;
    }
    for (k, &id) in ids.iter().enumerate() {
        if id != first + k as i32 {
            return None;
        }
    }
    Some(first)
}

/// Expand grouped mesh lights (Phase D) back to per-triangle GPU lights:
/// the WGSL sampler is unchanged, so GPU light count still scales with
/// emissive triangles (documented limitation), while CPU sampling uses
/// the grouped mesh light. Returns (lights, base index per scene light).
fn expand_gpu_lights(scene: &CompiledScene) -> (Vec<umbra_scene::Light>, Vec<i32>) {
    let mut out = Vec::new();
    let mut bases = Vec::with_capacity(scene.lights.len());
    for lt in &scene.lights {
        bases.push(out.len() as i32);
        match &lt.kind {
            LightKind::Area {
                shape: AreaShape::Mesh { triangles, .. },
                ..
            } => {
                for tri in triangles.iter() {
                    out.push(umbra_scene::Light {
                        name: lt.name.clone(),
                        position: tri.centroid(),
                        kind: LightKind::Area {
                            shape: AreaShape::Triangle {
                                v0: tri.v0,
                                e1: tri.e1,
                                e2: tri.e2,
                                area: tri.area,
                            },
                            normal: tri.normal(),
                        },
                        color: lt.color,
                        power: lt.power,
                        radiance: lt.radiance,
                    });
                }
            }
            _ => out.push(lt.clone()),
        }
    }
    (out, bases)
}

fn can_use_gpu_tlas(scene: &CompiledScene) -> bool {
    if !scene.use_tlas || scene.tlas.instances.is_empty() || scene.blases.is_empty() {
        return false;
    }
    scene.tlas.instances.iter().all(|inst| {
        inst.singular
            || !inst.emissive
            || (inst.emissive_tri_light_ids.len() == scene.blases[inst.blas_id as usize].tris.len()
                && (dense_base_light_id(&inst.emissive_tri_light_ids).is_some()
                    || (inst.emissive_tri_light_ids.first().is_some_and(|&f| f >= 0)
                        && inst
                            .emissive_tri_light_ids
                            .iter()
                            .all(|&id| id == inst.emissive_tri_light_ids[0]))))
    })
}

fn push_tri_bytes(w: &mut ByteWriter, t: &Triangle, light_id: i32, orig_tri_idx: u32) {
    w.push_vec3(t.v0);
    w.push_u32(t.material_id);
    w.push_vec3(t.e1);
    w.push_f32(t.area);
    w.push_vec3(t.e2);
    w.push_i32(light_id);
    w.push_vec3(t.n0);
    w.push_u32(u32::from(t.emissive));
    w.push_vec3(t.n1);
    w.push_u32(orig_tri_idx);
    w.push_vec3(t.n2);
    w.push_u32(0);
    w.push_f32(t.uv0.x);
    w.push_f32(t.uv0.y);
    w.push_f32(t.uv1.x);
    w.push_f32(t.uv1.y);
    w.push_f32(t.uv2.x);
    w.push_f32(t.uv2.y);
    w.push_f32(0.0);
    w.push_f32(0.0);
}

fn push_mat4_rows(w: &mut ByteWriter, m: &Mat4) {
    for row in 0..3 {
        w.push_f32(m.m[row]);
        w.push_f32(m.m[4 + row]);
        w.push_f32(m.m[8 + row]);
        w.push_f32(m.m[12 + row]);
    }
}

fn push_mat3_rows(w: &mut ByteWriter, m: &umbra_math::Mat3) {
    for row in 0..3 {
        w.push_f32(m.m[row]);
        w.push_f32(m.m[3 + row]);
        w.push_f32(m.m[6 + row]);
        w.push_f32(0.0);
    }
}

fn flatten_gpu_geometry(scene: &CompiledScene) -> (Vec<Triangle>, Vec<i32>, Bvh) {
    let (_gpu_lights, bases) = expand_gpu_lights(scene);
    if !scene.use_tlas && !scene.triangles.is_empty() {
        // Remap grouped ids to expanded per-triangle ids by occurrence.
        let mut seen: std::collections::HashMap<i32, i32> = std::collections::HashMap::new();
        let remapped: Vec<i32> = scene
            .tri_light_ids
            .iter()
            .map(|&id| {
                if id < 0 {
                    -1
                } else {
                    let n = seen.entry(id).or_insert(0);
                    let expanded = bases.get(id as usize).copied().unwrap_or(-1) + *n;
                    *n += 1;
                    expanded
                }
            })
            .collect();
        return (scene.triangles.clone(), remapped, scene.bvh.clone());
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
            let group_id = inst.emissive_tri_light_ids.get(li).copied().unwrap_or(-1);
            let light_id = if group_id < 0 {
                -1
            } else {
                // Position among this instance's kept emissive triangles.
                let kept_before = inst
                    .emissive_tri_light_ids
                    .iter()
                    .take(li)
                    .filter(|&&id| id == group_id)
                    .count() as i32;
                bases.get(group_id as usize).copied().unwrap_or(-1) + kept_before
            };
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

/// Raw 16-channel-per-pixel GPU neural training capture frame (`hdr`, `albedo`, `roughness`,
/// `normal`, `metallic`, `world_pos`, `has_hit`) paired with camera basis metadata.
#[derive(Clone, Debug)]
pub struct NeuralCaptureFrame {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub cam_pos: [f32; 3],
    pub cam_forward: [f32; 3],
    pub cam_right: [f32; 3],
    pub cam_up: [f32; 3],
    pub fov_tan: f32,
    pub ortho_size: f32,
    pub has_ortho: bool,
    pub data: Vec<f32>,
}

impl NeuralCaptureFrame {
    /// Serializes as a compact 128-byte-header `.ucap` (`UMBRCAP1`) float32 stream.
    pub fn write_ucap(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write as _;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut hdr = Vec::with_capacity(128);
        hdr.extend_from_slice(b"UMBRCAP1");
        hdr.extend_from_slice(&self.width.to_le_bytes());
        hdr.extend_from_slice(&self.height.to_le_bytes());
        hdr.extend_from_slice(&self.samples.to_le_bytes());
        hdr.extend_from_slice(&16u32.to_le_bytes());
        for v in self.cam_pos {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.cam_forward {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.cam_right {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.cam_up {
            hdr.extend_from_slice(&v.to_le_bytes());
        }
        hdr.extend_from_slice(&self.fov_tan.to_le_bytes());
        hdr.extend_from_slice(&self.ortho_size.to_le_bytes());
        hdr.extend_from_slice(&u32::from(self.has_ortho).to_le_bytes());
        hdr.resize(128, 0);

        let f = std::fs::File::create(path)?;
        let mut bw = std::io::BufWriter::with_capacity(1 << 20, f);
        bw.write_all(&hdr)?;
        let mut buf = Vec::with_capacity(self.data.len().min(65536) * 4);
        for chunk in self.data.chunks(65536) {
            buf.clear();
            for &v in chunk {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            bw.write_all(&buf)?;
        }
        bw.flush()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPathTracer;

impl GpuPathTracer {
    pub fn is_available() -> bool {
        get_gpu_state().is_ok()
    }

    /// Traces `settings.samples` on GPU with full G-buffer guides (`hdr`, `albedo`, `rough`,
    /// `normal`, `metal`, `world_pos`, `has_hit`) without running denoising or tonemapping.
    pub fn capture_guides(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<NeuralCaptureFrame, RenderError> {
        let w = settings.width;
        let h = settings.height;
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(RenderError("invalid capture resolution".into()));
        }
        let samples = settings.samples.max(1);
        let state = get_gpu_state()?;
        let out_size = (w as u64) * (h as u64) * 4 * 16;
        let hdr_size = (w as u64) * (h as u64) * 16;
        let out_slot = acquire_output_buffers(state, out_size, hdr_size);
        let data = {
            let _exec = state.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
            dispatch_pt_into_output_locked(state, scene, settings, true, 0, true, &out_slot)?;
            readback_capture_channels(
                &state.device,
                &out_slot.staging_buf,
                out_size,
                w,
                h,
                samples,
            )?
        };
        release_output_buffers(state, out_slot);

        let c = &scene.camera;
        Ok(NeuralCaptureFrame {
            width: w,
            height: h,
            samples,
            cam_pos: [c.pos.x, c.pos.y, c.pos.z],
            cam_forward: [c.forward.x, c.forward.y, c.forward.z],
            cam_right: [c.right.x, c.right.y, c.right.z],
            cam_up: [c.up.x, c.up.y, c.up.z],
            fov_tan: (c.fov_y.to_radians() * 0.5).tan(),
            ortho_size: c.orthographic_size.unwrap_or(0.0),
            has_ortho: c.orthographic_size.is_some(),
            data,
        })
    }
}

fn readback_capture_channels(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    byte_len: u64,
    w: u32,
    h: u32,
    samples: u32,
) -> Result<Vec<f32>, RenderError> {
    let slice = staging.slice(0..byte_len);
    let result_slot: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> =
        Arc::new(Mutex::new(None));
    let slot_clone = Arc::clone(&result_slot);
    slice.map_async(wgpu::MapMode::Read, move |res| {
        *slot_clone.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    });
    device.poll(wgpu::Maintain::Wait);
    match result_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
        Some(Ok(())) => {}
        Some(Err(e)) => return Err(RenderError(format!("failed to map capture buffer: {e}"))),
        None => return Err(RenderError("capture map_async callback missing".into())),
    }
    let mapped = slice.get_mapped_range();
    let count = (w as usize) * (h as usize);
    let inv = 1.0 / (samples.max(1) as f32);
    let rf32 = |b: &[u8]| {
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if v.is_finite() {
            v
        } else {
            0.0
        }
    };
    let mut out = Vec::with_capacity(count * 16);
    for px in mapped.as_chunks::<64>().0.iter().take(count) {
        let hr = (rf32(&px[0..4]) * inv).clamp(0.0, 64.0);
        let hg = (rf32(&px[4..8]) * inv).clamp(0.0, 64.0);
        let hb = (rf32(&px[8..12]) * inv).clamp(0.0, 64.0);
        let ar = (rf32(&px[16..20]) * inv).clamp(0.0, 1.0);
        let ag = (rf32(&px[20..24]) * inv).clamp(0.0, 1.0);
        let ab = (rf32(&px[24..28]) * inv).clamp(0.0, 1.0);
        let rough = (rf32(&px[28..32]) * inv).clamp(0.04, 1.0);
        let n = Vec3::new(rf32(&px[32..36]), rf32(&px[36..40]), rf32(&px[40..44]))
            .normalize_or(Vec3::Y);
        let metal = (rf32(&px[44..48]) * inv).clamp(0.0, 1.0);
        let wx = rf32(&px[48..52]) * inv;
        let wy = rf32(&px[52..56]) * inv;
        let wz = rf32(&px[56..60]) * inv;
        let hit = (rf32(&px[60..64]) * inv).clamp(0.0, 1.0);
        out.extend_from_slice(&[
            hr, hg, hb, 1.0, ar, ag, ab, rough, n.x, n.y, n.z, metal, wx, wy, wz, hit,
        ]);
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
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
        let do_neural = settings.neural && w >= 8 && h >= 8;
        let use_2x = do_neural
            && settings.upscale == 2
            && w >= 16
            && h >= 16
            && w.is_multiple_of(2)
            && h.is_multiple_of(2);
        let do_denoise = !do_neural && settings.denoise && w >= 3 && h >= 3;
        let want_guides = do_neural || do_denoise;
        let in_w = if use_2x { w / 2 } else { w };
        let in_h = if use_2x { h / 2 } else { h };
        let samples = settings.samples.max(1);
        let state = get_gpu_state()?;
        let stride_v4 = if want_guides { 4u64 } else { 1u64 };
        let hdr_size = (w as u64) * (h as u64) * 16;
        let trace_out_size = (in_w as u64) * (in_h as u64) * stride_v4 * 16;
        let out_size = trace_out_size.max(hdr_size);
        let out_slot = acquire_output_buffers(state, out_size, hdr_size);

        let mut trace_settings = settings.clone();
        trace_settings.width = in_w;
        trace_settings.height = in_h;

        let result = {
            let _exec = state.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
            dispatch_pt_into_output_locked(
                state,
                scene,
                &trace_settings,
                want_guides,
                0,
                !want_guides,
                &out_slot,
            )?;
            if do_neural {
                neural::run_gpu_neural(
                    state,
                    &out_slot.out_buf,
                    &out_slot.staging_buf,
                    None,
                    None,
                    &scene.camera,
                    in_w,
                    in_h,
                    w,
                    h,
                    samples,
                    use_2x,
                )?;
                readback_denoised_colors(&state.device, &out_slot.staging_buf, hdr_size, w, h)?
            } else if do_denoise {
                denoise::run_gpu_denoise(
                    state,
                    &out_slot.out_buf,
                    &out_slot.ping_buf,
                    &out_slot.pong_buf,
                    &out_slot.staging_buf,
                    None,
                    None,
                    w,
                    h,
                    samples,
                )?;
                readback_denoised_colors(&state.device, &out_slot.staging_buf, hdr_size, w, h)?
            } else {
                readback_hdr_accum(
                    &state.device,
                    &out_slot.staging_buf,
                    trace_out_size,
                    w,
                    h,
                    samples,
                    false,
                )?
            }
        };
        release_output_buffers(state, out_slot);

        let (accum, non_finite) = result;
        let rays = (in_w as u64) * (in_h as u64) * (samples as u64);
        let mut post_settings = settings.clone();
        if do_denoise || do_neural {
            post_settings.denoise = false;
            post_settings.neural = false;
        }
        Ok(finalize_framebuffer(
            &accum,
            w,
            h,
            &post_settings,
            rays,
            non_finite,
        ))
    }

    fn render_linear(
        &self,
        scene: &CompiledScene,
        settings: &RenderSettings,
    ) -> Result<(Vec<PixelAccum>, u64), RenderError> {
        let (accum, rays, _non_finite) = render_gpu_hdr(scene, settings, true)?;
        Ok((accum, rays))
    }
}

/// Persistent GPU sequence session holding VRAM temporal reprojection history (`history_buf`)
/// and executing multi-subframe shutter accumulation + GPU À-Trous / neural denoising inside VRAM
/// before a single staging readback per video frame.
#[derive(Default)]
pub struct GpuTemporalSession {
    history_buf: Option<wgpu::Buffer>,
    history_cap: u64,
    prev_w: u32,
    prev_h: u32,
    prev_camera: Option<Camera>,
    prev_neural: bool,
    prev_upscale: u32,
    frame_index: u32,
}

impl GpuTemporalSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.prev_camera = None;
        self.prev_w = 0;
        self.prev_h = 0;
        self.prev_neural = false;
        self.prev_upscale = 0;
        self.frame_index = 0;
    }

    pub fn frame_count(&self) -> u32 {
        self.frame_index
    }

    pub fn render_frame(
        &mut self,
        sub_scenes: &[(&CompiledScene, RenderSettings)],
        final_settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError> {
        let state = get_gpu_state()?;
        let w = final_settings.width;
        let h = final_settings.height;
        if w == 0 || h == 0 || w > 8192 || h > 8192 {
            return Err(RenderError("invalid render resolution".into()));
        }
        let do_neural = final_settings.neural && w >= 8 && h >= 8;
        let use_2x = do_neural
            && final_settings.upscale == 2
            && w >= 16
            && h >= 16
            && w.is_multiple_of(2)
            && h.is_multiple_of(2);
        let do_denoise = !do_neural && final_settings.denoise && w >= 3 && h >= 3;
        let in_w = if use_2x { w / 2 } else { w };
        let in_h = if use_2x { h / 2 } else { h };
        let cur_upscale = if use_2x { 2u32 } else { 1u32 };
        let hist_size = (in_w as u64) * (in_h as u64) * 4 * 16;
        let fits_hist = hist_size <= 128 * 1024 * 1024;
        let need_hist = (do_denoise || do_neural) && fits_hist;
        let mut same_dim_prev = self.prev_w == in_w
            && self.prev_h == in_h
            && self.prev_camera.is_some()
            && self.prev_neural == do_neural
            && self.prev_upscale == cur_upscale;
        if need_hist && self.history_cap < hist_size {
            self.history_buf = Some(state.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("temporal_history"),
                size: hist_size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.history_cap = hist_size;
            same_dim_prev = false;
        }
        let prev_cam_owned = if same_dim_prev && need_hist {
            self.prev_camera
        } else {
            None
        };
        let active_hist = if need_hist {
            self.history_buf.as_ref()
        } else {
            None
        };
        let fb = render_subframes_vram(
            state,
            sub_scenes,
            final_settings,
            active_hist,
            prev_cam_owned.as_ref(),
        )?;
        if need_hist {
            self.prev_w = in_w;
            self.prev_h = in_h;
            self.prev_camera = sub_scenes.first().map(|(c, _)| c.camera);
            self.prev_neural = do_neural;
            self.prev_upscale = cur_upscale;
            self.frame_index = self.frame_index.saturating_add(1);
        } else {
            self.prev_camera = None;
            self.prev_neural = false;
            self.prev_upscale = 0;
        }
        Ok(fb)
    }

    /// Renders 1+ shutter sub-frames with in-VRAM accumulation + GPU À-Trous / neural denoising
    /// without allocating a persistent temporal history buffer (ideal for isolated stills/storyboard tiles).
    pub fn render_stateless(
        sub_scenes: &[(&CompiledScene, RenderSettings)],
        final_settings: &RenderSettings,
    ) -> Result<Framebuffer, RenderError> {
        let state = get_gpu_state()?;
        render_subframes_vram(state, sub_scenes, final_settings, None, None)
    }
}

fn render_subframes_vram(
    state: &GpuState,
    sub_scenes: &[(&CompiledScene, RenderSettings)],
    final_settings: &RenderSettings,
    history_buf: Option<&wgpu::Buffer>,
    prev_cam: Option<&Camera>,
) -> Result<Framebuffer, RenderError> {
    if sub_scenes.is_empty() {
        return Err(RenderError("render requires at least one sub-frame".into()));
    }
    let w = final_settings.width;
    let h = final_settings.height;
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return Err(RenderError("invalid render resolution".into()));
    }
    let do_neural = final_settings.neural && w >= 8 && h >= 8;
    let use_2x = do_neural
        && final_settings.upscale == 2
        && w >= 16
        && h >= 16
        && w.is_multiple_of(2)
        && h.is_multiple_of(2);
    let do_denoise = !do_neural && final_settings.denoise && w >= 3 && h >= 3;
    let want_guides = do_neural || do_denoise;
    let in_w = if use_2x { w / 2 } else { w };
    let in_h = if use_2x { h / 2 } else { h };
    let stride_v4 = if want_guides { 4u64 } else { 1u64 };
    let hdr_size = (w as u64) * (h as u64) * 16;
    let trace_out_size = (in_w as u64) * (in_h as u64) * stride_v4 * 16;
    let out_size = trace_out_size.max(hdr_size);

    let out_slot = acquire_output_buffers(state, out_size, hdr_size);
    let mut total_samples = 0u32;
    let cur_cam = sub_scenes.first().unwrap().0.camera;
    let res = {
        let _exec = state.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        for (idx, &(sub_scene, ref sub_settings)) in sub_scenes.iter().enumerate() {
            let s = sub_settings.samples.max(1);
            let accum_mode = u32::from(idx > 0);
            let copy_to_staging = !want_guides && idx + 1 == sub_scenes.len();
            let mut trace_settings = sub_settings.clone();
            trace_settings.width = in_w;
            trace_settings.height = in_h;
            dispatch_pt_into_output_locked(
                state,
                sub_scene,
                &trace_settings,
                want_guides,
                accum_mode,
                copy_to_staging,
                &out_slot,
            )?;
            total_samples = total_samples.saturating_add(s);
        }
        if do_neural {
            neural::run_gpu_neural(
                state,
                &out_slot.out_buf,
                &out_slot.staging_buf,
                history_buf,
                prev_cam,
                &cur_cam,
                in_w,
                in_h,
                w,
                h,
                total_samples,
                use_2x,
            )?;
            readback_denoised_colors(&state.device, &out_slot.staging_buf, hdr_size, w, h)?
        } else if do_denoise {
            denoise::run_gpu_denoise(
                state,
                &out_slot.out_buf,
                &out_slot.ping_buf,
                &out_slot.pong_buf,
                &out_slot.staging_buf,
                history_buf,
                prev_cam,
                w,
                h,
                total_samples,
            )?;
            readback_denoised_colors(&state.device, &out_slot.staging_buf, hdr_size, w, h)?
        } else {
            readback_hdr_accum(
                &state.device,
                &out_slot.staging_buf,
                trace_out_size,
                w,
                h,
                total_samples,
                false,
            )?
        }
    };
    release_output_buffers(state, out_slot);

    let (accum, non_finite) = res;
    let total_rays = (in_w as u64) * (in_h as u64) * (total_samples as u64);
    let mut post_settings = final_settings.clone();
    if do_denoise || do_neural {
        post_settings.denoise = false;
        post_settings.neural = false;
    }
    Ok(finalize_framebuffer(
        &accum,
        w,
        h,
        &post_settings,
        total_rays,
        non_finite,
    ))
}

fn acquire_output_buffers(state: &GpuState, out_size: u64, hdr_size: u64) -> CachedOutput {
    let pooled = {
        let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .output_pool
            .iter()
            .position(|o| o.capacity >= out_size && o.hdr_capacity >= hdr_size)
            .map(|idx| guard.output_pool.swap_remove(idx))
    };
    if let Some(item) = pooled {
        return item;
    }
    let out_buf = Arc::new(state.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out_pixels"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }));
    let ping_buf = Arc::new(state.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("denoise_ping"),
        size: hdr_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }));
    let pong_buf = Arc::new(state.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("denoise_pong"),
        size: hdr_size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    }));
    let staging_buf = Arc::new(state.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging_pixels"),
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }));
    CachedOutput {
        capacity: out_size,
        hdr_capacity: hdr_size,
        out_buf,
        ping_buf,
        pong_buf,
        staging_buf,
    }
}

fn release_output_buffers(state: &GpuState, item: CachedOutput) {
    let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.output_pool.len() < 4 {
        guard.output_pool.push(item);
    }
}

fn render_gpu_hdr(
    scene: &CompiledScene,
    settings: &RenderSettings,
    want_guides: bool,
) -> Result<(Vec<PixelAccum>, u64, u64), RenderError> {
    let w = settings.width;
    let h = settings.height;
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return Err(RenderError("invalid render resolution".into()));
    }
    let samples = settings.samples.max(1);
    let state = get_gpu_state()?;
    let stride_v4 = if want_guides { 4u64 } else { 1u64 };
    let hdr_size = (w as u64) * (h as u64) * 16;
    let out_size = (w as u64) * (h as u64) * stride_v4 * 16;
    let out_slot = acquire_output_buffers(state, out_size, hdr_size);
    let res = {
        let _exec = state.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        dispatch_pt_into_output_locked(state, scene, settings, want_guides, 0, true, &out_slot)?;
        readback_hdr_accum(
            &state.device,
            &out_slot.staging_buf,
            out_size,
            w,
            h,
            samples,
            want_guides,
        )?
    };
    release_output_buffers(state, out_slot);
    Ok((res.0, (w as u64) * (h as u64) * (samples as u64), res.1))
}

fn dispatch_pt_into_output_locked(
    state: &GpuState,
    scene: &CompiledScene,
    settings: &RenderSettings,
    do_denoise: bool,
    accum_mode: u32,
    copy_to_staging: bool,
    out_slot: &CachedOutput,
) -> Result<(), RenderError> {
    let w = settings.width;
    let h = settings.height;
    let samples = settings.samples.max(1);
    let device = &state.device;
    let queue = &state.queue;
    let use_tlas_gpu = can_use_gpu_tlas(scene);

    let (geom_sig, node_count, tri_count, blas_spans, bvh_buf, tri_buf) = if use_tlas_gpu {
        let mut h1 = 0x517c_c1b7_2722_0a95u64 ^ (scene.blases.len() as u64);
        let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
        let mut total_tris = 0usize;
        let mut blas_keys = Vec::with_capacity(scene.blases.len());
        for blas in &scene.blases {
            let mut bh1 = 0xcbf2_9ce4_8422_2325u64 ^ (blas.tris.len() as u64);
            let mut bh2 = 0x9e37_79b9_7f4a_7c15u64;
            for t in &blas.tris {
                hash_tri(&mut bh1, &mut bh2, t);
            }
            h1 = (h1 ^ bh1).wrapping_mul(0x100_0000_01b3);
            h2 = h2.wrapping_add(bh2).rotate_left(7);
            total_tris += blas.tris.len();
            blas_keys.push((bh1, bh2, blas.tris.len()));
        }
        let sig = (h1, h2, total_tris.wrapping_add(0x1_0000_0000));

        let cached_hit = {
            let guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.geom.as_ref().filter(|g| g.sig == sig).map(|g| {
                (
                    g.node_count,
                    g.tri_count,
                    g.blas_spans.clone(),
                    Arc::clone(&g.bvh_buf),
                    Arc::clone(&g.tri_buf),
                )
            })
        };
        if let Some((nc, tc, spans, bb, tb)) = cached_hit {
            (sig, nc, tc, spans, bb, tb)
        } else {
            let mut nodes_w = ByteWriter::new();
            let mut tris_w = ByteWriter::new();
            let mut spans = Vec::with_capacity(scene.blases.len());
            let mut cur_node_off = 0u32;
            let mut cur_tri_off = 0u32;
            for (bi, blas) in scene.blases.iter().enumerate() {
                let key = blas_keys[bi];
                let cached_bvh = {
                    let guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
                    guard.blas_bvhs.get(&key).cloned()
                };
                let bvh_data = if let Some(b) = cached_bvh {
                    b
                } else {
                    let built = Bvh::build(&blas.tris);
                    let arc = Arc::new(CachedBlasBuild {
                        nodes: built.nodes_view(),
                        order: built.order().to_vec(),
                    });
                    let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.blas_bvhs.len() >= 256 {
                        guard.blas_bvhs.clear();
                    }
                    guard.blas_bvhs.insert(key, Arc::clone(&arc));
                    arc
                };
                spans.push(BlasSpan {
                    node_off: cur_node_off,
                    tri_off: cur_tri_off,
                });
                for n in &bvh_data.nodes {
                    nodes_w.push_vec3(n.bounds.min);
                    let lf = if n.count > 0 {
                        n.left_first + cur_tri_off
                    } else {
                        n.left_first + cur_node_off
                    };
                    nodes_w.push_u32(lf);
                    nodes_w.push_vec3(n.bounds.max);
                    nodes_w.push_u32(n.count);
                }
                for &orig_idx in &bvh_data.order {
                    let t = &blas.tris[orig_idx as usize];
                    push_tri_bytes(&mut tris_w, t, -1, orig_idx);
                }
                cur_node_off += bvh_data.nodes.len() as u32;
                cur_tri_off += bvh_data.order.len() as u32;
            }
            let nodes_bytes = nodes_w.finish_non_empty(32);
            let tris_bytes = tris_w.finish_non_empty(128);
            let bb = Arc::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("bvh_nodes"),
                    contents: &nodes_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            );
            let tb = Arc::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tris"),
                    contents: &tris_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            );
            let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.geom = Some(CachedGeom {
                sig,
                bvh_buf: Arc::clone(&bb),
                tri_buf: Arc::clone(&tb),
                node_count: cur_node_off,
                tri_count: cur_tri_off,
                blas_spans: spans.clone(),
            });
            (sig, cur_node_off, cur_tri_off, spans, bb, tb)
        }
    } else {
        let mut h1 = 0xcbf2_9ce4_8422_2325u64;
        let mut h2 = 0x517c_c1b7_2722_0a95u64;
        let tri_count_est = if !scene.use_tlas && !scene.triangles.is_empty() {
            for t in &scene.triangles {
                hash_tri(&mut h1, &mut h2, t);
            }
            for &lid in &scene.tri_light_ids {
                h1 = (h1 ^ lid as u64).wrapping_mul(0x100_0000_01b3);
            }
            scene.triangles.len()
        } else {
            for inst in &scene.tlas.instances {
                hash_f32_vec(&mut h1, &mut h2, inst.world_bounds.min.x);
                hash_f32_vec(&mut h1, &mut h2, inst.world_bounds.max.z);
                for v in inst.transform.m {
                    hash_f32_vec(&mut h1, &mut h2, v);
                }
                h1 = (h1 ^ inst.blas_id as u64 ^ ((inst.material_id as u64) << 16))
                    .wrapping_mul(0x100_0000_01b3);
                if let Some(b) = scene.blases.get(inst.blas_id as usize) {
                    h2 = h2.wrapping_add(b.tris.len() as u64).rotate_left(11);
                    for t in &b.tris {
                        hash_tri(&mut h1, &mut h2, t);
                    }
                }
            }
            scene.tlas.instances.len()
        };
        let sig = (h1, h2, tri_count_est);

        let cached_hit = {
            let guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.geom.as_ref().filter(|g| g.sig == sig).map(|g| {
                (
                    g.node_count,
                    g.tri_count,
                    Arc::clone(&g.bvh_buf),
                    Arc::clone(&g.tri_buf),
                )
            })
        };
        if let Some((nc, tc, bb, tb)) = cached_hit {
            (sig, nc, tc, Vec::new(), bb, tb)
        } else {
            let (tris, tri_light_ids, bvh) = flatten_gpu_geometry(scene);
            let bvh_nodes = bvh.nodes_view();
            let bvh_order = bvh.order();
            let mut nodes_w = ByteWriter::new();
            for n in &bvh_nodes {
                nodes_w.push_vec3(n.bounds.min);
                nodes_w.push_u32(n.left_first);
                nodes_w.push_vec3(n.bounds.max);
                nodes_w.push_u32(n.count);
            }
            let nodes_bytes = nodes_w.finish_non_empty(32);

            let mut tris_w = ByteWriter::new();
            for &orig_idx in bvh_order {
                let idx = orig_idx as usize;
                let t = &tris[idx];
                push_tri_bytes(
                    &mut tris_w,
                    t,
                    tri_light_ids.get(idx).copied().unwrap_or(-1),
                    orig_idx,
                );
            }
            let tris_bytes = tris_w.finish_non_empty(128);
            let nc = bvh_nodes.len() as u32;
            let tc = bvh_order.len() as u32;
            let bb = Arc::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("bvh_nodes"),
                    contents: &nodes_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            );
            let tb = Arc::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tris"),
                    contents: &tris_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            );
            let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.geom = Some(CachedGeom {
                sig,
                bvh_buf: Arc::clone(&bb),
                tri_buf: Arc::clone(&tb),
                node_count: nc,
                tri_count: tc,
                blas_spans: Vec::new(),
            });
            (sig, nc, tc, Vec::new(), bb, tb)
        }
    };
    let _ = geom_sig;

    let mut mat_node_vecs: Vec<[f32; 4]> = Vec::new();
    let mut mat_graph_ranges: Vec<(u32, u32)> = Vec::with_capacity(scene.materials.len());
    for m in &scene.materials {
        if let Some(graph) = &m.graph {
            if !graph.nodes.is_empty() {
                let start = mat_node_vecs.len() as u32;
                pack_material_graph(graph, &mut mat_node_vecs);
                mat_graph_ranges.push((start, graph.nodes.len() as u32));
                continue;
            }
        }
        mat_graph_ranges.push((0, 0));
    }

    let (gpu_lights, gpu_light_bases) = expand_gpu_lights(scene);
    let mat_offset_v4 = 0u32;
    let light_offset_v4 = (scene.materials.len() as u32) * 6;
    let tex_meta_offset_v4 = light_offset_v4 + (gpu_lights.len() as u32) * 5;
    let tex_pix_offset_v4 = tex_meta_offset_v4 + (scene.textures.len() as u32);
    let tex_pix_total_v4: u32 = scene.textures.iter().map(|t| t.pixels.len() as u32).sum();
    let mat_node_offset_v4 = tex_pix_offset_v4 + tex_pix_total_v4;

    let mut scene_w = ByteWriter::new();
    for (mi, m) in scene.materials.iter().enumerate() {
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
        scene_w.push_f32(m.dispersion);
        let (g_start, g_count) = mat_graph_ranges[mi];
        scene_w.push_f32(g_start as f32);
        scene_w.push_f32(g_count as f32);
        scene_w.push_f32(0.0);
        scene_w.push_f32(0.0);
    }
    for lt in &gpu_lights {
        match &lt.kind {
            LightKind::Area { shape, normal } => match shape {
                AreaShape::Rect { u, v, area } => {
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(lt.position);
                    scene_w.push_vec3(*normal);
                    scene_w.push_f32(*area);
                    scene_w.push_vec3(lt.radiance);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(*u);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(*v);
                    scene_w.push_f32(0.0);
                }
                AreaShape::Disk { u, v, area } => {
                    scene_w.push_f32(1.0);
                    scene_w.push_vec3(lt.position);
                    scene_w.push_vec3(*normal);
                    scene_w.push_f32(*area);
                    scene_w.push_vec3(lt.radiance);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(*u);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(*v);
                    scene_w.push_f32(0.0);
                }
                AreaShape::Triangle { v0, e1, e2, area } => {
                    scene_w.push_f32(2.0);
                    scene_w.push_vec3(*v0);
                    scene_w.push_vec3(*normal);
                    scene_w.push_f32(*area);
                    scene_w.push_vec3(lt.radiance);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(*e1);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(*e2);
                    scene_w.push_f32(0.0);
                }
                AreaShape::Mesh { .. } => {
                    // Unreachable: expand_gpu_lights splits mesh groups.
                    scene_w.push_f32(3.0);
                    scene_w.push_vec3(lt.position);
                    scene_w.push_vec3(Vec3::Y);
                    scene_w.push_f32(0.0);
                    scene_w.push_vec3(Vec3::ZERO);
                    for _ in 0..9 {
                        scene_w.push_f32(0.0);
                    }
                }
            },
            LightKind::Point { .. } => {
                scene_w.push_f32(3.0);
                scene_w.push_vec3(lt.position);
                scene_w.push_vec3(Vec3::Y);
                scene_w.push_f32(0.0);
                scene_w.push_vec3(lt.color * lt.power / (4.0 * std::f32::consts::PI));
                scene_w.push_f32(0.0);
                scene_w.push_vec3(lt.radiance);
                for _ in 0..5 {
                    scene_w.push_f32(0.0);
                }
            }
            LightKind::Directional { direction, .. } => {
                scene_w.push_f32(4.0);
                scene_w.push_vec3(Vec3::ZERO);
                scene_w.push_vec3(*direction);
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
    for [a, b, c, d] in &mat_node_vecs {
        scene_w.push_f32(*a);
        scene_w.push_f32(*b);
        scene_w.push_f32(*c);
        scene_w.push_f32(*d);
    }

    let tlas_node_offset_v4 = mat_node_offset_v4 + (mat_node_vecs.len() as u32);
    let mut tlas_node_count = 0u32;
    let mut tlas_inst_offset_v4 = tlas_node_offset_v4;
    if use_tlas_gpu {
        let valid_insts: Vec<_> = scene
            .tlas
            .instances
            .iter()
            .filter(|i| !i.singular && (i.blas_id as usize) < blas_spans.len())
            .collect();
        let inst_bounds: Vec<Aabb> = valid_insts.iter().map(|i| i.world_bounds).collect();
        let tl_bvh = Bvh::build_aabbs(&inst_bounds, 2);
        let tl_nodes = tl_bvh.nodes_view();
        let tl_order = tl_bvh.order();
        tlas_node_count = tl_nodes.len() as u32;
        for tn in &tl_nodes {
            scene_w.push_vec3(tn.bounds.min);
            scene_w.push_u32(tn.left_first);
            scene_w.push_vec3(tn.bounds.max);
            scene_w.push_u32(tn.count);
        }
        tlas_inst_offset_v4 = tlas_node_offset_v4 + tlas_node_count * 2;
        for &orig_inst_idx in tl_order {
            let inst = valid_insts[orig_inst_idx as usize];
            let span = blas_spans[inst.blas_id as usize];
            let base_light = if inst.emissive {
                match inst.emissive_tri_light_ids.first() {
                    Some(&gid) if gid >= 0 => {
                        gpu_light_bases.get(gid as usize).copied().unwrap_or(-1)
                    }
                    _ => -1,
                }
            } else {
                -1
            };
            push_mat4_rows(&mut scene_w, &inst.inv_transform);
            push_mat4_rows(&mut scene_w, &inst.transform);
            push_mat3_rows(&mut scene_w, &inst.normal_matrix);
            scene_w.push_u32(span.node_off);
            scene_w.push_u32(span.tri_off);
            scene_w.push_u32(inst.material_id);
            scene_w.push_i32(base_light);
        }
    }

    let scene_bytes = scene_w.finish_non_empty(16);
    let scene_h = hash_bytes_128(&scene_bytes);
    let scene_sig = (scene_h.0, scene_h.1, scene_bytes.len());
    let scene_buf = {
        let cached = {
            let guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .scene_data
                .as_ref()
                .filter(|s| s.sig == scene_sig)
                .map(|s| Arc::clone(&s.buf))
        };
        if let Some(sb) = cached {
            sb
        } else {
            let sb = Arc::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("scene_data"),
                    contents: &scene_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            );
            let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.scene_data = Some(CachedSceneData {
                sig: scene_sig,
                buf: Arc::clone(&sb),
            });
            sb
        }
    };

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
    params_w.push_vec3(scene.environment.sun_direction);
    params_w.push_f32(scene.environment.turbidity);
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
    params_w.push_u32(gpu_lights.len() as u32);
    params_w.push_u32(node_count);
    params_w.push_u32(tri_count);
    params_w.push_i32(scene.environment.hdri.map(|i| i as i32).unwrap_or(-1));
    params_w.push_u32(u32::from(cam.orthographic_size.is_some()));
    params_w.push_u32(u32::from(scene.environment.sky));
    params_w.push_u32(mat_offset_v4);
    params_w.push_u32(light_offset_v4);
    params_w.push_u32(tex_meta_offset_v4);
    params_w.push_u32(tex_pix_offset_v4);
    params_w.push_u32(mat_node_offset_v4);
    params_w.push_f32(scene.environment.fog_density);
    params_w.push_u32(u32::from(do_denoise));
    params_w.push_u32(u32::from(settings.restir && gpu_lights.len() > 1));
    params_w.push_u32(0); // sample_start at byte 176..180
    params_w.push_u32(0); // chunk_samples at byte 180..184
    params_w.push_f32(scene.environment.ground_fade); // 184..188
    let explicit_light_count = gpu_lights
        .iter()
        .take_while(|l| !l.name.ends_with(":emitter"))
        .count() as u32;
    params_w.push_u32(tlas_node_count); // 188..192
    params_w.push_u32(tlas_node_offset_v4); // 192..196
    params_w.push_u32(tlas_inst_offset_v4); // 196..200
    params_w.push_u32(explicit_light_count); // 200..204
    params_w.push_u32(accum_mode); // 204..208
    let mut params_bytes = params_w.finish_non_empty(208);

    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: &params_bytes,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let stride_v4 = if do_denoise { 4u64 } else { 1u64 };
    let out_size = (w as u64) * (h as u64) * stride_v4 * 16;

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
                resource: out_slot.out_buf.as_entire_binding(),
            },
        ],
    });

    const GPU_SAMPLE_CHUNK: u32 = 16;
    let mut sample_start = 0u32;
    while sample_start < samples {
        let chunk_samples = (samples - sample_start).min(GPU_SAMPLE_CHUNK);
        params_bytes[176..180].copy_from_slice(&sample_start.to_le_bytes());
        params_bytes[180..184].copy_from_slice(&chunk_samples.to_le_bytes());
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
        if copy_to_staging && sample_start + chunk_samples >= samples {
            encoder.copy_buffer_to_buffer(&out_slot.out_buf, 0, &out_slot.staging_buf, 0, out_size);
        }
        queue.submit(Some(encoder.finish()));
        device.poll(wgpu::Maintain::Wait);
        if let Some(err) = block_on(device.pop_error_scope()) {
            return Err(RenderError(format!("wgpu compute validation error: {err}")));
        }
        sample_start += chunk_samples;
    }
    Ok(())
}

fn readback_denoised_colors(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    byte_len: u64,
    w: u32,
    h: u32,
) -> Result<(Vec<PixelAccum>, u64), RenderError> {
    let slice = staging.slice(0..byte_len);
    let result_slot: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> =
        Arc::new(Mutex::new(None));
    let slot_clone = Arc::clone(&result_slot);
    slice.map_async(wgpu::MapMode::Read, move |res| {
        *slot_clone.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    });
    device.poll(wgpu::Maintain::Wait);
    let mapped = result_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    match mapped {
        Some(Ok(())) => {}
        Some(Err(e)) => return Err(RenderError(format!("failed to map GPU output buffer: {e}"))),
        None => {
            return Err(RenderError(
                "failed to map GPU output buffer: callback not invoked".into(),
            ));
        }
    }
    let data = slice.get_mapped_range();
    let count = (w as usize) * (h as usize);
    let mut non_finite = 0u64;
    let mut accum = Vec::with_capacity(count);
    for chunk in data.as_chunks::<16>().0.iter().take(count) {
        let color = Vec3::new(
            f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
        );
        if !color.is_finite() {
            non_finite += 1;
        }
        accum.push(PixelAccum {
            color,
            albedo: Vec3::ZERO,
            normal: Vec3::Y,
            ..Default::default()
        });
    }
    drop(data);
    staging.unmap();
    Ok((accum, non_finite))
}

fn readback_hdr_accum(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    byte_len: u64,
    w: u32,
    h: u32,
    samples: u32,
    do_denoise: bool,
) -> Result<(Vec<PixelAccum>, u64), RenderError> {
    let slice = staging.slice(0..byte_len);
    let result_slot: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> =
        Arc::new(Mutex::new(None));
    let slot_clone = Arc::clone(&result_slot);
    slice.map_async(wgpu::MapMode::Read, move |res| {
        *slot_clone.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    });
    device.poll(wgpu::Maintain::Wait);
    let mapped = result_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    match mapped {
        Some(Ok(())) => {}
        Some(Err(e)) => return Err(RenderError(format!("failed to map GPU output buffer: {e}"))),
        None => {
            return Err(RenderError(
                "failed to map GPU output buffer: callback not invoked".into(),
            ));
        }
    }
    let data = slice.get_mapped_range();
    let count = (w as usize) * (h as usize);
    let inv_samples = 1.0 / (samples.max(1) as f32);
    let mut non_finite = 0u64;
    let read_vec3 = |bytes: &[u8]| {
        Vec3::new(
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        )
    };
    let mut accum = Vec::with_capacity(count);
    if do_denoise {
        for chunk in data.as_chunks::<64>().0.iter().take(count) {
            let color = read_vec3(&chunk[0..16]) * inv_samples;
            let albedo = read_vec3(&chunk[16..32]) * inv_samples;
            let normal = read_vec3(&chunk[32..48]).normalize_or(Vec3::Y);
            if !color.is_finite() {
                non_finite += 1;
            }
            accum.push(PixelAccum {
                color,
                albedo,
                normal,
                ..Default::default()
            });
        }
    } else {
        for chunk in data.as_chunks::<16>().0.iter().take(count) {
            let color = read_vec3(chunk) * inv_samples;
            if !color.is_finite() {
                non_finite += 1;
            }
            accum.push(PixelAccum {
                color,
                albedo: Vec3::ZERO,
                normal: Vec3::Y,
                ..Default::default()
            });
        }
    }
    drop(data);
    staging.unmap();
    Ok((accum, non_finite))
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

fn slot_to_id(slot: NodeSlot) -> f32 {
    match slot {
        NodeSlot::Base => 0.0,
        NodeSlot::Roughness => 1.0,
        NodeSlot::Metallic => 2.0,
        NodeSlot::Emission => 3.0,
        NodeSlot::Bump => 4.0,
    }
}

fn noise_to_id(kind: NoiseKind) -> f32 {
    match kind {
        NoiseKind::Checker => 0.0,
        NoiseKind::ValueFbm => 1.0,
        NoiseKind::Marble => 2.0,
        NoiseKind::Voronoi => 3.0,
    }
}

fn pack_material_graph(
    graph: &umbra_scene::material_nodes::MaterialGraph,
    out: &mut Vec<[f32; 4]>,
) {
    for (slot, op) in &graph.nodes {
        let sid = slot_to_id(*slot);
        match op {
            ShaderNodeOp::Pattern {
                kind,
                scale,
                octaves,
                distortion,
                color_a,
                color_b,
            } => {
                out.push([0.0, sid, noise_to_id(*kind), *scale]);
                out.push([*octaves as f32, *distortion, color_a.x, color_a.y]);
                out.push([color_a.z, color_b.x, color_b.y, color_b.z]);
            }
            ShaderNodeOp::ColorRamp {
                scale,
                octaves,
                stops,
            } => {
                out.push([1.0, sid, *octaves as f32, *scale]);
                out.push([stops.len() as f32, 0.0, 0.0, 0.0]);
                for st in stops {
                    out.push([st.t, st.color.x, st.color.y, st.color.z]);
                }
            }
            ShaderNodeOp::FresnelMix { ior, a, b } => {
                out.push([2.0, sid, *ior, 0.0]);
                out.push([0.0, 0.0, a.x, a.y]);
                out.push([a.z, b.x, b.y, b.z]);
            }
            ShaderNodeOp::ScalarPattern {
                kind,
                scale,
                octaves,
                min_v,
                max_v,
            } => {
                out.push([3.0, sid, noise_to_id(*kind), *scale]);
                out.push([*octaves as f32, *min_v, *max_v, 0.0]);
            }
            ShaderNodeOp::BumpNoise {
                kind,
                scale,
                octaves,
                strength,
            } => {
                out.push([4.0, sid, noise_to_id(*kind), *scale]);
                out.push([*octaves as f32, *strength, 0.0, 0.0]);
            }
        }
    }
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
        ubo.push_f32(2.0f32.powf(settings.exposure.clamp(-20.0, 20.0)));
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

        let _exec = state.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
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
            non_finite_pixels: 0,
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
        if let LightKind::Directional { direction, .. } = &lt.kind {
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

    fn gpu_ready_or_skip() -> bool {
        match get_gpu_state() {
            Ok(_) => true,
            Err(e) if e.0.contains("no headless wgpu") => false,
            Err(e) => panic!("GPU init/shader validation failed despite adapter: {e}"),
        }
    }

    #[test]
    fn software_adapters_are_gated() {
        // GPU-less Windows CI runners expose WARP; dispatching compute on it
        // aborted the CLI with empty stdout/stderr instead of RND003.
        assert!(is_software_adapter(
            "Microsoft Basic Render Driver",
            wgpu::DeviceType::Cpu
        ));
        assert!(is_software_adapter(
            "Microsoft Basic Render Driver",
            wgpu::DeviceType::Other
        ));
        assert!(is_software_adapter(
            "llvmpipe (LLVM 17)",
            wgpu::DeviceType::Cpu
        ));
        assert!(is_software_adapter(
            "SwiftShader Device",
            wgpu::DeviceType::VirtualGpu
        ));
        assert!(!is_software_adapter(
            "NVIDIA GeForce RTX 3050",
            wgpu::DeviceType::DiscreteGpu
        ));
        assert!(!is_software_adapter(
            "Intel(R) UHD Graphics",
            wgpu::DeviceType::IntegratedGpu
        ));
    }

    #[test]
    fn gpu_path_tracer_and_raster_work_when_adapter_present() {
        if !gpu_ready_or_skip() {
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
        let mse: f64 = cpu
            .rgb
            .iter()
            .zip(&gpu_a.rgb)
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum::<f64>()
            / cpu.rgb.len() as f64;
        let psnr = if mse > 1e-9 {
            10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
        } else {
            99.0
        };
        assert!(
            (cpu_mean - gpu_mean).abs() < 8.0 && abs_diff < 18.0 && psnr > 18.0,
            "CPU/GPU mismatch: cpu_mean={cpu_mean}, gpu_mean={gpu_mean}, mae={abs_diff}, psnr={psnr:.2}dB"
        );

        // Multi-scene check: verify chunked GPU parity on mechanical.umbra (with fixed area light pos)
        let mech_doc =
            umbra_dsl::parse(include_str!("../../../examples/mechanical.umbra")).unwrap();
        let (mech_graph, mech_diags) = build_from_document(&mech_doc);
        assert!(mech_diags.is_empty(), "{mech_diags:?}");
        let mech_scene = compile(&mech_graph).unwrap();
        let mech_cpu = CpuPathTracer.render(&mech_scene, &settings).unwrap();
        let mech_gpu = GpuPathTracer.render(&mech_scene, &settings).unwrap();
        let mech_mae: f64 = mech_cpu
            .rgb
            .iter()
            .zip(&mech_gpu.rgb)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / mech_cpu.rgb.len() as f64;
        assert!(
            mech_mae < 18.0,
            "mechanical CPU/GPU parity failed: mae={mech_mae}"
        );

        // Verify point-light irradiance parity on CPU vs GPU (catches 4*PI*r^2 unit mismatches).
        let pt_src = r#"
            camera main { pos [0, 1.5, 4.0]; target [0, 0.5, 0]; fov 42; }
            material white { base [0.8, 0.8, 0.8]; roughness 0.8; }
            part "floor" { mesh plane 8; material white; }
            part "cube"  { mesh box 1 1 1; material white; pos [0, 0.5, 0]; }
            light bulb   { type point; radius 0.1; pos [1.5, 2.5, 1.5]; power 80; }
        "#;
        let pt_doc = umbra_dsl::parse(pt_src).unwrap();
        let (pt_graph, pt_diags) = build_from_document(&pt_doc);
        assert!(pt_diags.is_empty(), "{pt_diags:?}");
        let pt_scene = compile(&pt_graph).unwrap();
        let pt_cpu = CpuPathTracer.render(&pt_scene, &settings).unwrap();
        let pt_gpu = GpuPathTracer.render(&pt_scene, &settings).unwrap();
        let pt_mae: f64 = pt_cpu
            .rgb
            .iter()
            .zip(&pt_gpu.rgb)
            .map(|(&a, &b)| (a as f64 - b as f64).abs())
            .sum::<f64>()
            / pt_cpu.rgb.len() as f64;
        assert!(
            pt_mae < 18.0,
            "point-light CPU/GPU parity failed: mae={pt_mae}"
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

    #[test]
    fn gpu_feature_parity_material_graph_sky_fog_dispersion_restir_and_denoise() {
        use umbra_render::CpuPathTracer;
        use umbra_scene::{build_from_document, compile};

        if !gpu_ready_or_skip() {
            return;
        }

        let mae_psnr = |a: &[u8], b: &[u8]| -> (f64, f64) {
            let mae = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (x as f64 - y as f64).abs())
                .sum::<f64>()
                / a.len() as f64;
            let mse = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let d = x as f64 - y as f64;
                    d * d
                })
                .sum::<f64>()
                / a.len() as f64;
            let psnr = if mse > 1e-9 {
                10.0 * (255.0_f64 * 255.0_f64 / mse).log10()
            } else {
                99.0
            };
            (mae, psnr)
        };

        // 1. Procedural MaterialGraph parity (checker, marble, voronoi roughness, ramp, fresnel, bump)
        let mat_src = r#"
            camera main { pos [0, 2.0, 5.2]; target [0, 0.7, 0]; fov 45; }
            material floor_chk {
                roughness 0.7;
                node base checker 2.0 [0.85, 0.85, 0.85] [0.22, 0.24, 0.28];
            }
            material marble_s {
                metallic 0.1;
                node base marble 3.0 [0.92, 0.88, 0.82] [0.25, 0.42, 0.58] 4 2.5;
                node roughness voronoi 5.0 0.15 0.65 3;
                node bump noise 8.0 0.02 3;
            }
            material ramp_s {
                roughness 0.35;
                node base ramp 3.0 0.0 [0.15, 0.25, 0.55] 1.0 [0.92, 0.55, 0.2];
            }
            material fresnel_s {
                roughness 0.25;
                node base fresnel 1.45 [0.75, 0.18, 0.18] [0.95, 0.95, 0.95];
            }
            part floor { mesh plane 10 10; material floor_chk; }
            part left  { mesh sphere 0.75; material marble_s; pos [-1.5, 0.75, 0]; }
            part mid   { mesh sphere 0.75; material ramp_s;   pos [0.0, 0.75, 0]; }
            part right { mesh sphere 0.75; material fresnel_s; pos [1.5, 0.75, 0]; }
            light sun  { type directional; direction [-0.5, -1.0, -0.4]; power 3.5; }
        "#;
        let doc_m = umbra_dsl::parse(mat_src).unwrap();
        let (gm, dm) = build_from_document(&doc_m);
        assert!(dm.is_empty(), "{dm:?}");
        let sm = compile(&gm).unwrap();
        let mut settings = sm.render.clone();
        settings.width = 64;
        settings.height = 48;
        settings.samples = 64;
        settings.seed = 42;
        let cpu_m = CpuPathTracer.render(&sm, &settings).unwrap();
        let gpu_m = GpuPathTracer.render(&sm, &settings).unwrap();
        let (mae_m, psnr_m) = mae_psnr(&cpu_m.rgb, &gpu_m.rgb);
        assert!(
            mae_m < 18.0 && psnr_m > 18.0,
            "MaterialGraph CPU/GPU mismatch: mae={mae_m:.2}, psnr={psnr_m:.2}dB"
        );

        // 2. Physical sky + volumetric fog + dispersion + ReSTIR (RIS) multi-light parity
        let sky_src = r#"
            camera main { pos [0, 1.5, 4.5]; target [0, 0.7, 0]; fov 45; }
            material ground_m { base [0.55, 0.55, 0.52]; roughness 0.8; }
            material glass_m {
                base [0.96, 0.99, 1.0];
                roughness 0.04;
                transmission 0.92;
                ior 1.52;
                dispersion 0.08;
            }
            part floor { mesh plane 14 14; material ground_m; }
            part prism { mesh sphere 0.8; material glass_m; pos [0, 0.8, 0]; }
            light p1 { type point; pos [-2.0, 2.5, 1.5]; power 50; }
            light p2 { type point; pos [2.0, 2.5, 1.5]; power 50; }
            environment { sky true; sun_direction [0.4, 0.65, 0.35]; turbidity 2.5; fog_density 0.03; }
        "#;
        let doc_s = umbra_dsl::parse(sky_src).unwrap();
        let (gs, ds) = build_from_document(&doc_s);
        assert!(ds.is_empty(), "{ds:?}");
        let ss = compile(&gs).unwrap();
        let mut sky_settings = ss.render.clone();
        sky_settings.width = 64;
        sky_settings.height = 48;
        sky_settings.samples = 64;
        sky_settings.exposure = -1.5;
        sky_settings.restir = true;
        let cpu_s = CpuPathTracer.render(&ss, &sky_settings).unwrap();
        let gpu_s = GpuPathTracer.render(&ss, &sky_settings).unwrap();
        let (mae_s, psnr_s) = mae_psnr(&cpu_s.rgb, &gpu_s.rgb);
        let c_mean: f64 = cpu_s.rgb.iter().map(|&v| v as f64).sum::<f64>() / cpu_s.rgb.len() as f64;
        let g_mean: f64 = gpu_s.rgb.iter().map(|&v| v as f64).sum::<f64>() / gpu_s.rgb.len() as f64;
        assert!(
            mae_s < 18.0 && psnr_s > 18.0,
            "Sky/Fog/Dispersion/RIS CPU/GPU mismatch: c_mean={c_mean:.2}, g_mean={g_mean:.2}, mae={mae_s:.2}, psnr={psnr_s:.2}dB"
        );

        // 3. GPU denoiser (--denoise) on Cornell vs CPU denoised
        let doc_c = umbra_dsl::parse(include_str!("../../../examples/cornell.umbra")).unwrap();
        let (gc, dc) = build_from_document(&doc_c);
        assert!(dc.is_empty(), "{dc:?}");
        let sc = compile(&gc).unwrap();
        let mut dn_settings = sc.render.clone();
        dn_settings.width = 64;
        dn_settings.height = 48;
        dn_settings.samples = 48;
        dn_settings.denoise = true;
        let cpu_dn = CpuPathTracer.render(&sc, &dn_settings).unwrap();
        let gpu_dn = GpuPathTracer.render(&sc, &dn_settings).unwrap();
        let (mae_dn, psnr_dn) = mae_psnr(&cpu_dn.rgb, &gpu_dn.rgb);
        assert!(
            mae_dn < 14.0 && psnr_dn > 20.0,
            "Denoised CPU/GPU mismatch: mae={mae_dn:.2}, psnr={psnr_dn:.2}dB"
        );

        // 4. M2 stochastic opacity cutouts, ground_fade, subdiv, tube & cyclorama parity
        let m2_src = r#"
            camera main { pos [0, 1.8, 5.2]; target [0, 0.7, 0]; fov 45; }
            material floor_m { base [0.65, 0.65, 0.62]; roughness 0.8; }
            material ghost_m { base [0.9, 0.25, 0.2]; roughness 0.35; opacity 0.45; }
            material solid_m { base [0.2, 0.55, 0.9]; roughness 0.3; }
            part floor { mesh plane 16; material floor_m; }
            part veil  { mesh box 1.2 1.2 0.25; material ghost_m; pos [0, 0.6, 0.9]; }
            part back  { mesh box 1.0 1.0 1.0; material solid_m; subdiv 2; pos [0, 0.5, -0.4]; }
            part vine  { mesh tube 0.08 [[-1.2, 0.2, 0], [-0.4, 1.1, 0.2], [0.8, 0.5, -0.1]]; material solid_m; }
            light key  { type directional; direction [-0.4, -1.0, -0.5]; power 3.2; }
            environment { sky true; sun_direction [0.3, 0.6, 0.4]; turbidity 2.5; ground_fade 8.0; }
        "#;
        let doc_2 = umbra_dsl::parse(m2_src).unwrap();
        let (g2, d2) = build_from_document(&doc_2);
        assert!(d2.is_empty(), "{d2:?}");
        let s2 = compile(&g2).unwrap();
        let mut s2_opts = s2.render.clone();
        s2_opts.width = 64;
        s2_opts.height = 48;
        s2_opts.samples = 64;
        s2_opts.exposure = -1.2;
        let cpu_2 = CpuPathTracer.render(&s2, &s2_opts).unwrap();
        let gpu_2 = GpuPathTracer.render(&s2, &s2_opts).unwrap();
        let (mae_2, psnr_2) = mae_psnr(&cpu_2.rgb, &gpu_2.rgb);
        assert!(
            mae_2 < 16.0 && psnr_2 > 19.0,
            "M2 opacity/ground_fade CPU/GPU mismatch: mae={mae_2:.2}, psnr={psnr_2:.2}dB"
        );

        // 5. M3 GPU two-level TLAS+BLAS instancing parity (triggered via >1 instances sharing a mesh)
        let inst_src = r#"
            camera main { pos [0, 3.0, 7.5]; target [0, 0.8, 0]; fov 45; }
            material floor_m { base [0.6, 0.6, 0.6]; roughness 0.8; }
            material pillar_m { base [0.85, 0.45, 0.2]; roughness 0.35; }
            part floor { mesh plane 16; material floor_m; }
            part pillar { mesh box 0.7 1.4 0.7; material pillar_m; pos [-1.8, 0.7, 0]; }
            instance pillar { pos [0.0, 0.7, -0.5]; rot [0, 25, 0]; }
            instance pillar { pos [1.8, 0.7, 0.2]; rot [0, -25, 0]; }
            light sun { type directional; direction [-0.4, -1.0, -0.5]; power 3.0; }
        "#;
        let doc_i = umbra_dsl::parse(inst_src).unwrap();
        let (gi, di) = build_from_document(&doc_i);
        assert!(di.is_empty(), "{di:?}");
        let si = compile(&gi).unwrap();
        assert!(si.use_tlas);
        let mut i_opts = si.render.clone();
        i_opts.width = 64;
        i_opts.height = 48;
        i_opts.samples = 48;
        let cpu_i = CpuPathTracer.render(&si, &i_opts).unwrap();
        let gpu_i = GpuPathTracer.render(&si, &i_opts).unwrap();
        let (mae_i, psnr_i) = mae_psnr(&cpu_i.rgb, &gpu_i.rgb);
        assert!(
            mae_i < 12.0 && psnr_i > 21.0,
            "M3 GPU TLAS instancing CPU/GPU mismatch: mae={mae_i:.2}, psnr={psnr_i:.2}dB"
        );
    }

    #[test]
    fn step3b_gpu_temporal_reprojection_and_vram_shutter_work() {
        if !GpuPathTracer::is_available() {
            return;
        }
        let src = r#"
            camera main { pos [0, 1.5, 5.2]; target [0, 0.7, 0]; fov 45; }
            material floor_m { base [0.6, 0.6, 0.6]; roughness 0.85; }
            material back_m  { base [0.75, 0.35, 0.25]; roughness 0.9; }
            material cube_m  { base [0.25, 0.55, 0.9]; roughness 0.35; }
            part floor { mesh plane 14; material floor_m; }
            part back  { mesh box 8 4 0.3; material back_m; pos [0, 2.0, -2.2]; }
            part cube  { mesh box 1 1 1; material cube_m; pos [-1.2, 0.5, 0]; }
            animate cube { pos 0 [-1.2, 0.5, 0]; pos 10 [1.2, 0.5, 0]; }
            animate main { pos 0 [0, 1.5, 5.2]; pos 10 [0.6, 1.6, 5.0]; }
            light area_key { type area; shape rect [2.5, 2.5]; pos [-1.0, 3.8, 1.5]; rot [-70, -15, 0]; power 85; color [1.0, 0.96, 0.9]; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");

        let mut session = GpuTemporalSession::new();
        // Frame 0 + Frame 1 temporal reprojection with moving camera + moving cube under noisy GI + soft area light.
        umbra_scene::evaluate_at_frame(&mut graph, 0.0);
        let c0 = compile(&graph).unwrap();
        let mut s0 = c0.render.clone();
        s0.width = 64;
        s0.height = 48;
        s0.samples = 4;
        s0.denoise = true;
        let fb0 = session.render_frame(&[(&c0, s0.clone())], &s0).unwrap();
        assert_eq!(fb0.width, 64);
        assert_eq!(fb0.non_finite_pixels, 0);

        umbra_scene::evaluate_at_frame(&mut graph, 1.0);
        let c1 = compile(&graph).unwrap();
        let mut s1 = s0.clone();
        s1.seed = 99;
        let fb1 = session.render_frame(&[(&c1, s1.clone())], &s1).unwrap();
        assert_eq!(session.frame_count(), 2);
        assert_eq!(fb1.non_finite_pixels, 0);

        // Frame 2 temporal + GPU denoised vs 128-spp reference improves PSNR over noisy 4-spp.
        umbra_scene::evaluate_at_frame(&mut graph, 2.0);
        let c2 = compile(&graph).unwrap();
        let mut s2 = s0.clone();
        s2.seed = 199;
        let fb2 = session.render_frame(&[(&c2, s2.clone())], &s2).unwrap();
        let mut s2_raw = s2.clone();
        s2_raw.denoise = false;
        let fb2_raw = GpuPathTracer.render(&c2, &s2_raw).unwrap();
        let mut s2_ref = s2.clone();
        s2_ref.samples = 128;
        s2_ref.denoise = false;
        let fb2_ref = GpuPathTracer.render(&c2, &s2_ref).unwrap();
        let psnr = |a: &[u8], b: &[u8]| -> f64 {
            let mse: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let d = x as f64 - y as f64;
                    d * d
                })
                .sum::<f64>()
                / a.len().max(1) as f64;
            10.0 * (255.0 * 255.0 / mse.max(1e-6)).log10()
        };
        let psnr_dn = psnr(&fb2.rgb, &fb2_ref.rgb);
        let psnr_raw = psnr(&fb2_raw.rgb, &fb2_ref.rgb);
        assert!(
            psnr_dn > psnr_raw + 1.5,
            "GPU temporal+atrous must meaningfully improve PSNR vs raw 4-spp: dn={psnr_dn:.2}dB raw={psnr_raw:.2}dB"
        );

        // In-VRAM shutter accumulation across 3 sub-frames produces smooth motion trail without intermediate readbacks.
        let mut sub_scenes = Vec::new();
        for step in 0..3 {
            let f = 3.0 + 0.8 * ((step as f32 + 0.5) / 3.0);
            umbra_scene::evaluate_at_frame(&mut graph, f);
            let sc = compile(&graph).unwrap();
            let mut ss = s0.clone();
            ss.samples = 4;
            ss.seed = 500 + step as u64;
            sub_scenes.push((sc, ss));
        }
        let refs: Vec<(&CompiledScene, RenderSettings)> =
            sub_scenes.iter().map(|(c, s)| (c, s.clone())).collect();
        let fb_shutter = session.render_frame(&refs, &s0).unwrap();
        assert_eq!(fb_shutter.rays, 64 * 48 * 12);
        assert_eq!(fb_shutter.non_finite_pixels, 0);

        // Extended G-buffer capture exports finite hdr, albedo, rough, normal, metal, world_pos, hit.
        let mut s_cap = s0.clone();
        s_cap.samples = 4;
        let cap = GpuPathTracer.capture_guides(&c0, &s_cap).unwrap();
        assert_eq!(cap.data.len(), 64 * 48 * 16);
        assert!(cap.data.iter().all(|v| v.is_finite()));
        // Floor pixels have roughness ~0.85, cube pixels ~0.35 -> both appear inside [0.3, 0.9].
        let has_cube_rough = cap
            .data
            .as_chunks::<16>()
            .0
            .iter()
            .any(|px| px[7] < 0.5 && px[15] > 0.5);
        assert!(
            has_cube_rough,
            "capture should record low-roughness cube hit"
        );
    }

    #[test]
    fn step4_neural_1x_2x_and_temporal_vram_work() {
        if !GpuPathTracer::is_available() {
            return;
        }
        let src = r#"
            camera main { pos [0, 1.5, 5.2]; target [0, 0.7, 0]; fov 45; }
            material floor_m { base [0.6, 0.6, 0.6]; roughness 0.85; }
            material back_m  { base [0.75, 0.35, 0.25]; roughness 0.9; }
            material cube_m  { base [0.25, 0.55, 0.9]; roughness 0.35; }
            part floor { mesh plane 14; material floor_m; }
            part back  { mesh box 8 4 0.3; material back_m; pos [0, 2.0, -2.2]; }
            part cube  { mesh box 1 1 1; material cube_m; pos [-1.0, 0.5, 0]; }
            animate cube { pos 0 [-1.0, 0.5, 0]; pos 10 [1.0, 0.5, 0]; }
            animate main { pos 0 [0, 1.5, 5.2]; pos 10 [0.4, 1.6, 5.0]; }
            light area_key { type area; shape rect [2.5, 2.5]; pos [-1.0, 3.8, 1.5]; rot [-70, -15, 0]; power 85; color [1.0, 0.96, 0.9]; }
        "#;
        let doc = umbra_dsl::parse(src).unwrap();
        let (mut graph, diags) = build_from_document(&doc);
        assert!(diags.is_empty(), "{diags:?}");

        umbra_scene::evaluate_at_frame(&mut graph, 0.0);
        let c0 = compile(&graph).unwrap();
        let mut s_base = c0.render.clone();
        s_base.width = 64;
        s_base.height = 48;
        s_base.samples = 2;

        let fb_raw = GpuPathTracer.render(&c0, &s_base).unwrap();
        let mut s_ref = s_base.clone();
        s_ref.samples = 128;
        let fb_ref = GpuPathTracer.render(&c0, &s_ref).unwrap();

        let mut s_1x = s_base.clone();
        s_1x.neural = true;
        s_1x.upscale = 1;
        let fb_1x = GpuPathTracer.render(&c0, &s_1x).unwrap();
        assert_eq!(fb_1x.non_finite_pixels, 0);
        assert_eq!(fb_1x.rays, 64 * 48 * 2);

        let mut s_2x = s_base.clone();
        s_2x.neural = true;
        s_2x.upscale = 2;
        let fb_2x = GpuPathTracer.render(&c0, &s_2x).unwrap();
        assert_eq!(fb_2x.non_finite_pixels, 0);
        assert_eq!(fb_2x.rays, 32 * 24 * 2);

        let psnr = |a: &[u8], b: &[u8]| -> f64 {
            let mse: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| {
                    let d = x as f64 - y as f64;
                    d * d
                })
                .sum::<f64>()
                / a.len().max(1) as f64;
            10.0 * (255.0 * 255.0 / mse.max(1e-6)).log10()
        };
        let p_raw = psnr(&fb_raw.rgb, &fb_ref.rgb);
        let p_1x = psnr(&fb_1x.rgb, &fb_ref.rgb);
        let p_2x = psnr(&fb_2x.rgb, &fb_ref.rgb);
        assert!(
            p_1x > p_raw + 1.5,
            "neural 1x should beat raw: {p_1x:.2} vs {p_raw:.2}"
        );
        assert!(
            p_2x > p_raw + 1.0,
            "neural 2x should beat raw: {p_2x:.2} vs {p_raw:.2}"
        );

        // Temporal neural session across frames 0, 1, 2 (both 1x and 2x).
        let mut session = GpuTemporalSession::new();
        for f in 0..3 {
            umbra_scene::evaluate_at_frame(&mut graph, f as f32);
            let sc = compile(&graph).unwrap();
            let mut ss = s_1x.clone();
            ss.seed = 42 + f;
            let fb = session.render_frame(&[(&sc, ss.clone())], &ss).unwrap();
            assert_eq!(fb.non_finite_pixels, 0);
        }
        assert_eq!(session.frame_count(), 3);

        for f in 0..3 {
            umbra_scene::evaluate_at_frame(&mut graph, f as f32);
            let sc = compile(&graph).unwrap();
            let mut ss = s_2x.clone();
            ss.seed = 142 + f;
            let fb = session.render_frame(&[(&sc, ss.clone())], &ss).unwrap();
            assert_eq!(fb.non_finite_pixels, 0);
            assert_eq!(fb.rays, 32 * 24 * 2);
        }
        assert_eq!(session.frame_count(), 6);

        // Tiled 1280x720 1x + 2x must succeed under wgpu storage buffer limits with zero NaNs.
        let mut s_hd_1x = s_1x.clone();
        s_hd_1x.width = 1280;
        s_hd_1x.height = 720;
        let fb_hd_1x = GpuPathTracer.render(&c0, &s_hd_1x).unwrap();
        assert_eq!(fb_hd_1x.width, 1280);
        assert_eq!(fb_hd_1x.height, 720);
        assert_eq!(fb_hd_1x.non_finite_pixels, 0);

        let mut s_hd_2x = s_2x.clone();
        s_hd_2x.width = 1280;
        s_hd_2x.height = 720;
        let fb_hd_2x = GpuPathTracer.render(&c0, &s_hd_2x).unwrap();
        assert_eq!(fb_hd_2x.width, 1280);
        assert_eq!(fb_hd_2x.height, 720);
        assert_eq!(fb_hd_2x.non_finite_pixels, 0);
    }
}
