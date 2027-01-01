#![forbid(unsafe_code)]

use std::num::NonZeroU64;
use std::sync::Arc;

use umbra_render::RenderError;
use umbra_scene::Camera;
use wgpu::util::DeviceExt;

use crate::{block_on, ByteWriter, GpuState};

const NEURAL_WGSL: &str = include_str!("neural.wgsl");
// Weights live base64-encoded in weights/*.uwts.b64 (UTF-8 text, no
// binary blobs in the repo); decoded once by umbra_render, shared with
// the CPU inference path. See weights/README.md for SHA-256s.

#[derive(Clone, Copy)]
pub(crate) struct LayerMeta {
    pub out_v4: u32,
    pub in_v4: u32,
    pub kh: u32,
    pub kw: u32,
    pub w_off: u32,
    pub b_off: u32,
}

pub(crate) struct NeuralModelGpu {
    pub base_c: u32,
    pub mid_c: u32,
    pub deep_c: u32,
    pub layers: Vec<LayerMeta>,
    pub weights_buf: wgpu::Buffer,
}

pub(crate) struct CachedNeuralArenas {
    pub cap_a: u64,
    pub cap_b: u64,
    pub arena_a: Arc<wgpu::Buffer>,
    pub arena_b: Arc<wgpu::Buffer>,
}

pub(crate) struct NeuralPipelines {
    pub layout: wgpu::BindGroupLayout,
    pub preprocess_pipe: wgpu::ComputePipeline,
    pub pool_pipe: wgpu::ComputePipeline,
    pub conv_pipe: wgpu::ComputePipeline,
    pub remod_1x_pipe: wgpu::ComputePipeline,
    pub remod_2x_pipe: wgpu::ComputePipeline,
    pub history_pipe: wgpu::ComputePipeline,
    pub model_1x: NeuralModelGpu,
    pub model_2x: NeuralModelGpu,
    pub uniform_stride: usize,
}

fn parse_and_upload_uwts(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
) -> Result<NeuralModelGpu, RenderError> {
    if bytes.len() < 32 || &bytes[0..8] != b"UMBRWTS2" {
        return Err(RenderError(format!(
            "invalid UMBRWTS2 weights blob for {label}"
        )));
    }
    let ru32 = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let _kind_id = ru32(8);
    let base_c = ru32(12);
    let mid_c = ru32(16);
    let deep_c = ru32(20);
    let layer_count = ru32(24) as usize;
    let mut off = 32usize;
    let mut layers = Vec::with_capacity(layer_count);
    let mut words: Vec<u32> = Vec::new();

    for _ in 0..layer_count {
        if off + 24 > bytes.len() {
            return Err(RenderError(format!("truncated layer header in {label}")));
        }
        let out_c = ru32(off);
        let in_c = ru32(off + 4);
        let kh = ru32(off + 8);
        let kw = ru32(off + 12);
        let w_words = ru32(off + 16) as usize;
        let b_words = ru32(off + 20) as usize;
        off += 24;
        let total_bytes = (w_words + b_words) * 4;
        if off + total_bytes > bytes.len() {
            return Err(RenderError(format!("truncated layer payload in {label}")));
        }
        let w_off = words.len() as u32;
        for wi in 0..w_words {
            words.push(ru32(off + wi * 4));
        }
        let b_off = words.len() as u32;
        for bi in 0..b_words {
            words.push(ru32(off + (w_words + bi) * 4));
        }
        off += total_bytes;
        layers.push(LayerMeta {
            out_v4: out_c / 4,
            in_v4: in_c / 4,
            kh,
            kw,
            w_off,
            b_off,
        });
    }

    let mut raw_bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        raw_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &raw_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });

    Ok(NeuralModelGpu {
        base_c,
        mid_c,
        deep_c,
        layers,
        weights_buf,
    })
}

pub(crate) fn init_neural_pipelines(
    device: &wgpu::Device,
    min_ubo_align: u32,
) -> Result<NeuralPipelines, RenderError> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("umbra_neural_wgsl"),
        source: wgpu::ShaderSource::Wgsl(NEURAL_WGSL.into()),
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("neural_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(192),
                },
                count: None,
            },
            nb_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            nb_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            nb_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            nb_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("neural_pl"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });

    let make_pipe = |label: &str, entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };

    let preprocess_pipe = make_pipe("neural_pre_pipe", "preprocess_input");
    let pool_pipe = make_pipe("neural_pool_pipe", "avg_pool_2x2");
    let conv_pipe = make_pipe("neural_conv_pipe", "conv_layer");
    let remod_1x_pipe = make_pipe("neural_remod1x_pipe", "kpn_remod_1x");
    let remod_2x_pipe = make_pipe("neural_remod2x_pipe", "kpn_remod_2x");
    let history_pipe = make_pipe("neural_hist_pipe", "write_neural_history");

    let model_1x = parse_and_upload_uwts(
        device,
        "uwts_1x",
        umbra_render::neural_cpu::embedded_weights(false)?,
    )?;
    let model_2x = parse_and_upload_uwts(
        device,
        "uwts_2x",
        umbra_render::neural_cpu::embedded_weights(true)?,
    )?;
    let uniform_stride = (min_ubo_align as usize).max(256);

    Ok(NeuralPipelines {
        layout,
        preprocess_pipe,
        pool_pipe,
        conv_pipe,
        remod_1x_pipe,
        remod_2x_pipe,
        history_pipe,
        model_1x,
        model_2x,
        uniform_stride,
    })
}

fn nb_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

#[derive(Clone, Copy)]
struct DispatchDesc {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    in_v4: u32,
    out_v4: u32,
    up_v4: u32,
    skip_v4: u32,
    kh: u32,
    kw: u32,
    src_off: u32,
    skip_off: u32,
    dst_off: u32,
    w_off: u32,
    b_off: u32,
    src_buf_flag: u32,
    dst_buf_flag: u32,
    skip_buf_flag: u32,
    act_silu: u32,
    extra_off: u32,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    pipe_kind: u8, // 0=pre, 1=pool, 2=conv, 3=remod1x, 4=remod2x, 5=hist
}

#[allow(clippy::too_many_arguments)]
fn encode_params(
    dst: &mut [u8],
    prev_cam: Option<&Camera>,
    cur_cam: &Camera,
    inv_samples: f32,
    full_w: u32,
    full_h: u32,
    d: &DispatchDesc,
    hist_valid_span: u32,
    tile_y0: u32,
    tile_full_in_h: u32,
) {
    let mut w = ByteWriter::new();
    if let Some(p) = prev_cam {
        w.push_vec3(p.pos);
        w.push_f32((p.fov_y.to_radians() * 0.5).tan());
        w.push_vec3(p.forward);
        w.push_f32(p.orthographic_size.unwrap_or(0.0));
        w.push_vec3(p.right);
        w.push_f32(inv_samples);
        w.push_vec3(p.up);
        w.push_u32(1);
    } else {
        w.push_f32(0.0);
        w.push_f32(0.0);
        w.push_f32(0.0);
        w.push_f32(0.0);
        w.push_f32(0.0);
        w.push_f32(0.0);
        w.push_f32(-1.0);
        w.push_f32(0.0);
        w.push_f32(1.0);
        w.push_f32(0.0);
        w.push_f32(0.0);
        w.push_f32(inv_samples);
        w.push_f32(0.0);
        w.push_f32(1.0);
        w.push_f32(0.0);
        w.push_u32(0);
    }
    w.push_vec3(cur_cam.pos);
    w.push_u32(u32::from(
        prev_cam.is_some_and(|c| c.orthographic_size.is_some()),
    ));
    w.push_vec3(cur_cam.forward);
    w.push_u32(full_w);

    w.push_u32(full_h);
    w.push_u32(d.in_w);
    w.push_u32(d.in_h);
    w.push_u32(d.out_w);

    w.push_u32(d.out_h);
    w.push_u32(d.in_v4);
    w.push_u32(d.out_v4);
    w.push_u32(d.up_v4);

    w.push_u32(d.skip_v4);
    w.push_u32(d.kh);
    w.push_u32(d.kw);
    w.push_u32(d.src_off);

    w.push_u32(d.skip_off);
    w.push_u32(d.dst_off);
    w.push_u32(d.w_off);
    w.push_u32(d.b_off);

    w.push_u32(d.src_buf_flag);
    w.push_u32(d.dst_buf_flag);
    w.push_u32(d.skip_buf_flag);
    w.push_u32(d.act_silu);

    w.push_u32(d.extra_off);
    w.push_u32(hist_valid_span);
    w.push_u32(tile_y0);
    w.push_u32(tile_full_in_h);

    let b = w.finish_non_empty(192);
    dst[..192].copy_from_slice(&b[..192]);
}

fn acquire_arenas(state: &GpuState, px_count: u64, out_px_count: u64) -> CachedNeuralArenas {
    let need_a = px_count * 34 * 16;
    let need_b = (px_count * 16).max(out_px_count) * 16;
    let pooled = {
        let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .neural_arenas
            .take()
            .filter(|a| a.cap_a >= need_a && a.cap_b >= need_b)
    };
    if let Some(a) = pooled {
        return a;
    }
    let arena_a = Arc::new(state.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("neural_arena_a"),
        size: need_a.max(256),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }));
    let arena_b = Arc::new(state.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("neural_arena_b"),
        size: need_b.max(256),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }));
    CachedNeuralArenas {
        cap_a: need_a.max(256),
        cap_b: need_b.max(256),
        arena_a,
        arena_b,
    }
}

fn release_arenas(state: &GpuState, arenas: CachedNeuralArenas) {
    let mut guard = state.cache.lock().unwrap_or_else(|e| e.into_inner());
    let keep = guard
        .neural_arenas
        .as_ref()
        .is_none_or(|prev| arenas.cap_a >= prev.cap_a);
    if keep {
        guard.neural_arenas = Some(arenas);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gpu_neural(
    state: &GpuState,
    raw_accum: &wgpu::Buffer,
    staging_buf: &wgpu::Buffer,
    history_buf: Option<&wgpu::Buffer>,
    prev_cam: Option<&Camera>,
    cur_cam: &Camera,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    total_samples: u32,
    is_2x: bool,
) -> Result<(), RenderError> {
    const MAX_TILE_PX: u32 = 230_000;
    if in_w * in_h <= MAX_TILE_PX {
        return run_gpu_neural_tile(
            state,
            raw_accum,
            staging_buf,
            history_buf,
            prev_cam,
            cur_cam,
            in_w,
            in_h,
            out_w,
            out_h,
            0,
            in_h,
            0,
            in_h,
            out_w,
            out_h,
            total_samples,
            is_2x,
        );
    }

    let halo_in = if in_w <= 2800 {
        24u32
    } else if in_w <= 4096 {
        16u32
    } else {
        8u32
    };
    let max_tile_h = ((MAX_TILE_PX / in_w.max(1)) & !3).max(halo_in * 2 + 8);
    let usable_h = (max_tile_h.saturating_sub(halo_in * 2) & !3).max(8);

    let mut valid_y0 = 0u32;
    while valid_y0 < in_h {
        let valid_y1 = (valid_y0 + usable_h).min(in_h);
        // Align tile_y0 to a 4-pixel boundary so adjacent tiles share identical 2x2 pooling phases.
        let mut ty0 = valid_y0.saturating_sub(halo_in) & !3;
        let ty1 = (valid_y1 + halo_in).min(in_h);
        if ty1 == in_h && ty1 - ty0 < 8 && in_h >= 8 {
            ty0 = (in_h - 8) & !3;
        }
        let tile_in_h = ty1 - ty0;
        let tile_out_h = if is_2x { tile_in_h * 2 } else { tile_in_h };
        let valid_y0_local = valid_y0 - ty0;
        let valid_y1_local = valid_y1 - ty0;

        run_gpu_neural_tile(
            state,
            raw_accum,
            staging_buf,
            history_buf,
            prev_cam,
            cur_cam,
            in_w,
            tile_in_h,
            out_w,
            tile_out_h,
            valid_y0_local,
            valid_y1_local,
            ty0,
            in_h,
            out_w,
            out_h,
            total_samples,
            is_2x,
        )?;
        valid_y0 = valid_y1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_neural_tile(
    state: &GpuState,
    raw_accum: &wgpu::Buffer,
    staging_buf: &wgpu::Buffer,
    history_buf: Option<&wgpu::Buffer>,
    prev_cam: Option<&Camera>,
    cur_cam: &Camera,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    valid_y0_local: u32,
    valid_y1_local: u32,
    tile_y0: u32,
    full_in_h: u32,
    full_out_w: u32,
    full_out_h: u32,
    total_samples: u32,
    is_2x: bool,
) -> Result<(), RenderError> {
    let np = &state.neural;
    let model = if is_2x { &np.model_2x } else { &np.model_1x };
    let inv_samples = 1.0 / (total_samples.max(1) as f32);

    let p = in_w * in_h;
    let w1 = (in_w / 2).max(1);
    let h1 = (in_h / 2).max(1);
    let w2 = (w1 / 2).max(1);
    let h2 = (h1 / 2).max(1);

    let base_v4 = model.base_c / 4;
    let mid_v4 = model.mid_c / 4;
    let deep_v4 = model.deep_c / 4;

    let a_xin = 0u32;
    let a_e0 = 4 * p;
    let a_tmp = (4 + base_v4) * p; // for base_c=48 -> 16 * p
    let a_out_log = (16 + 12) * p; // 28 * p
    let b_tmp = 0u32;
    let b_e1 = base_v4 * p; // 12 * p

    let arenas = acquire_arenas(state, p as u64, (out_w as u64) * (out_h as u64));
    let layers = &model.layers;

    let conv = |li: usize,
                in_w: u32,
                in_h: u32,
                out_w: u32,
                out_h: u32,
                src_off: u32,
                src_f: u32,
                dst_off: u32,
                dst_f: u32,
                silu: bool| {
        let m = layers[li];
        DispatchDesc {
            in_w,
            in_h,
            out_w,
            out_h,
            in_v4: m.in_v4,
            out_v4: m.out_v4,
            up_v4: 0,
            skip_v4: 0,
            kh: m.kh,
            kw: m.kw,
            src_off,
            skip_off: 0,
            dst_off,
            w_off: m.w_off,
            b_off: m.b_off,
            src_buf_flag: src_f,
            dst_buf_flag: dst_f,
            skip_buf_flag: 0,
            act_silu: u32::from(silu),
            extra_off: a_xin,
            wg_x: out_w.div_ceil(8),
            wg_y: out_h.div_ceil(8),
            wg_z: m.out_v4.div_ceil(4),
            pipe_kind: 2,
        }
    };

    let up_conv = |li: usize,
                   in_w: u32,
                   in_h: u32,
                   out_w: u32,
                   out_h: u32,
                   up_v4: u32,
                   skip_v4: u32,
                   src_off: u32,
                   src_f: u32,
                   skip_off: u32,
                   skip_f: u32,
                   dst_off: u32,
                   dst_f: u32| {
        let m = layers[li];
        DispatchDesc {
            in_w,
            in_h,
            out_w,
            out_h,
            in_v4: m.in_v4,
            out_v4: m.out_v4,
            up_v4,
            skip_v4,
            kh: m.kh,
            kw: m.kw,
            src_off,
            skip_off,
            dst_off,
            w_off: m.w_off,
            b_off: m.b_off,
            src_buf_flag: src_f,
            dst_buf_flag: dst_f,
            skip_buf_flag: skip_f,
            act_silu: 1,
            extra_off: a_xin,
            wg_x: out_w.div_ceil(8),
            wg_y: out_h.div_ceil(8),
            wg_z: m.out_v4.div_ceil(4),
            pipe_kind: 2,
        }
    };

    let pool = |pw: u32,
                ph: u32,
                ow: u32,
                oh: u32,
                v4: u32,
                src_off: u32,
                src_f: u32,
                dst_off: u32,
                dst_f: u32| DispatchDesc {
        in_w: pw,
        in_h: ph,
        out_w: ow,
        out_h: oh,
        in_v4: v4,
        out_v4: v4,
        up_v4: 0,
        skip_v4: 0,
        kh: 2,
        kw: 2,
        src_off,
        skip_off: 0,
        dst_off,
        w_off: 0,
        b_off: 0,
        src_buf_flag: src_f,
        dst_buf_flag: dst_f,
        skip_buf_flag: 0,
        act_silu: 0,
        extra_off: 0,
        wg_x: ow.div_ceil(8),
        wg_y: oh.div_ceil(8),
        wg_z: v4,
        pipe_kind: 1,
    };

    let mut passes: Vec<DispatchDesc> = Vec::with_capacity(18);
    // 0: preprocess -> arena_a[a_xin]
    passes.push(DispatchDesc {
        in_w,
        in_h,
        out_w: in_w,
        out_h: in_h,
        in_v4: 4,
        out_v4: 4,
        up_v4: 0,
        skip_v4: 0,
        kh: 1,
        kw: 1,
        src_off: 0,
        skip_off: 0,
        dst_off: a_xin,
        w_off: 0,
        b_off: 0,
        src_buf_flag: 0,
        dst_buf_flag: 0,
        skip_buf_flag: 0,
        act_silu: 0,
        extra_off: a_xin,
        wg_x: in_w.div_ceil(8),
        wg_y: in_h.div_ceil(8),
        wg_z: 1,
        pipe_kind: 0,
    });

    // Encoder + bottleneck:
    passes.push(conv(0, in_w, in_h, in_w, in_h, a_xin, 0, b_tmp, 1, true)); // enc0_a
    passes.push(conv(1, in_w, in_h, in_w, in_h, b_tmp, 1, a_e0, 0, true)); // enc0_b -> skip0 in A
    passes.push(pool(in_w, in_h, w1, h1, base_v4, a_e0, 0, b_tmp, 1)); // pool0 -> B
    passes.push(conv(2, w1, h1, w1, h1, b_tmp, 1, a_tmp, 0, true)); // down0 -> A
    passes.push(conv(3, w1, h1, w1, h1, a_tmp, 0, b_e1, 1, true)); // enc1_a -> skip1 in B
    passes.push(pool(w1, h1, w2, h2, mid_v4, b_e1, 1, a_tmp, 0)); // pool1 -> A
    passes.push(conv(4, w2, h2, w2, h2, a_tmp, 0, b_tmp, 1, true)); // down1 -> B
    passes.push(conv(5, w2, h2, w2, h2, b_tmp, 1, a_tmp, 0, true)); // mid_a -> A

    if !is_2x {
        // 1x has mid_b -> b_tmp in B; decoder proceeds seamlessly.
        passes.push(conv(6, w2, h2, w2, h2, a_tmp, 0, b_tmp, 1, true)); // mid_b -> B
        passes.push(up_conv(
            7, w2, h2, w1, h1, deep_v4, mid_v4, b_tmp, 1, b_e1, 1, a_tmp, 0,
        )); // up1_proj
        passes.push(conv(8, w1, h1, w1, h1, a_tmp, 0, b_tmp, 1, true)); // dec1_a -> B
        passes.push(up_conv(
            9, w1, h1, in_w, in_h, mid_v4, base_v4, b_tmp, 1, a_e0, 0, a_tmp, 0,
        )); // up0_proj
        passes.push(conv(10, in_w, in_h, in_w, in_h, a_tmp, 0, b_tmp, 1, true)); // dec0_a -> B
        passes.push(conv(11, in_w, in_h, in_w, in_h, b_tmp, 1, a_tmp, 0, false)); // head -> A
        passes.push(DispatchDesc {
            in_w,
            in_h,
            out_w,
            out_h,
            in_v4: 4,
            out_v4: 1,
            up_v4: 0,
            skip_v4: 0,
            kh: 3,
            kw: 3,
            src_off: a_tmp,
            skip_off: a_out_log,
            dst_off: b_tmp,
            w_off: 0,
            b_off: 0,
            src_buf_flag: 0,
            dst_buf_flag: 1,
            skip_buf_flag: 0,
            act_silu: 0,
            extra_off: a_xin,
            wg_x: out_w.div_ceil(8),
            wg_y: out_h.div_ceil(8),
            wg_z: 1,
            pipe_kind: 3,
        });
        if history_buf.is_some() {
            passes.push(DispatchDesc {
                in_w,
                in_h,
                out_w: in_w,
                out_h: in_h,
                in_v4: 1,
                out_v4: 4,
                up_v4: 0,
                skip_v4: 0,
                kh: 1,
                kw: 1,
                src_off: a_out_log,
                skip_off: 0,
                dst_off: 0,
                w_off: 0,
                b_off: 0,
                src_buf_flag: 0,
                dst_buf_flag: 1,
                skip_buf_flag: 0,
                act_silu: 0,
                extra_off: 0,
                wg_x: in_w.div_ceil(8),
                wg_y: in_h.div_ceil(8),
                wg_z: 1,
                pipe_kind: 5,
            });
        }
    } else {
        // 2x skips mid_b: mid_a is in a_tmp (A) -> up1_proj reads A + b_e1 (B), writes a_tmp? Wait:
        // Avoid reading & writing overlapping a_tmp: up1_proj reads a_tmp (1.5P) and writes b_tmp (4P), OR mirror:
        // Actually up1_proj writes a_tmp+2*p (or simple: copy? Wait: mid_a was in a_tmp [16P..17.5P]; copy mid_a -> b_tmp or compute a_tmp+2*p!).
        // Even cleaner: write up1_proj into b_tmp (16*P2 <= 4P)! Then dec1_a reads b_tmp -> writes a_tmp!
        passes.push(up_conv(
            6, w2, h2, w1, h1, deep_v4, mid_v4, a_tmp, 0, b_e1, 1, b_tmp, 1,
        )); // up1_proj -> B!
        passes.push(conv(7, w1, h1, w1, h1, b_tmp, 1, a_tmp, 0, true)); // dec1_a -> A
                                                                        // up0_proj reads a_tmp (`d1`, 4*P2 <= 1*P) + a_e0 (`E0`) -> writes b_tmp (12*P) -> completely disjoint A & B!
        passes.push(up_conv(
            8, w1, h1, in_w, in_h, mid_v4, base_v4, a_tmp, 0, a_e0, 0, b_tmp, 1,
        )); // up0_proj -> B!
        passes.push(conv(9, in_w, in_h, in_w, in_h, b_tmp, 1, a_tmp, 0, true)); // dec0_a -> A (wait: 12*P -> 12*P fits inside a_tmp!)
        passes.push(conv(10, in_w, in_h, in_w, in_h, a_tmp, 0, b_tmp, 1, false)); // ps_head -> B (`16*P_half` = `4*P_full`? Wait `kpn_remod_2x` reads `arena_a`!)
                                                                                  // Note `ps_val` reads `arena_a`: so put `ps_head` in `a_tmp` (`conv(10)` reads `b_tmp`, writes `a_tmp`)!
                                                                                  // Thus swap dec0_a & up0_proj cleanly:
        passes.pop();
        passes.pop();
        passes.pop();
        // Wait: trace cleanly from dec1_a:
        // up1_proj(6): a_tmp (mid_a) + b_e1 -> a_tmp + 2*P? Wait `mid_a` is ONLY 1.5*P (`24*P4`), so `a_tmp` offset `a_tmp + 2*p` (`18P..22P`) is 100% disjoint from `mid_a` (`16P..17.5P`)!
        passes.pop(); // remove up1_proj above
        let a_d1 = a_tmp + 2 * p;
        passes.push(up_conv(
            6, w2, h2, w1, h1, deep_v4, mid_v4, a_tmp, 0, b_e1, 1, a_d1, 0,
        )); // up1 -> A[a_d1]
        passes.push(conv(7, w1, h1, w1, h1, a_d1, 0, b_tmp, 1, true)); // dec1_a -> B[b_tmp]
        passes.push(up_conv(
            8, w1, h1, in_w, in_h, mid_v4, base_v4, b_tmp, 1, a_e0, 0, a_tmp, 0,
        )); // up0 -> A[a_tmp]
        passes.push(conv(9, in_w, in_h, in_w, in_h, a_tmp, 0, b_tmp, 1, true)); // dec0_a -> B[b_tmp]
        passes.push(conv(10, in_w, in_h, in_w, in_h, b_tmp, 1, a_tmp, 0, false)); // ps_head -> A[a_tmp] (16*p)!
        passes.push(DispatchDesc {
            in_w,
            in_h,
            out_w,
            out_h,
            in_v4: 16,
            out_v4: 1,
            up_v4: 0,
            skip_v4: 0,
            kh: 3,
            kw: 3,
            src_off: a_tmp,
            skip_off: a_e0,
            dst_off: b_tmp,
            w_off: 0,
            b_off: 0,
            src_buf_flag: 0,
            dst_buf_flag: 1,
            skip_buf_flag: 0,
            act_silu: 0,
            extra_off: a_xin,
            wg_x: out_w.div_ceil(8),
            wg_y: out_h.div_ceil(8),
            wg_z: 1,
            pipe_kind: 4,
        });
        if history_buf.is_some() {
            passes.push(DispatchDesc {
                in_w,
                in_h,
                out_w,
                out_h,
                in_v4: 1,
                out_v4: 4,
                up_v4: 0,
                skip_v4: 0,
                kh: 2,
                kw: 2,
                src_off: a_e0,
                skip_off: 0,
                dst_off: 0,
                w_off: 0,
                b_off: 0,
                src_buf_flag: 0,
                dst_buf_flag: 1,
                skip_buf_flag: 0,
                act_silu: 0,
                extra_off: 0,
                wg_x: in_w.div_ceil(8),
                wg_y: in_h.div_ceil(8),
                wg_z: 1,
                pipe_kind: 5,
            });
        }
    }

    let stride = np.uniform_stride;
    let hist_valid_span = (valid_y0_local & 0xffff) | ((valid_y1_local & 0xffff) << 16);
    let mut ubo_bytes = vec![0u8; stride * passes.len()];
    for (pi, d) in passes.iter().enumerate() {
        let pcam = if d.pipe_kind == 0 && history_buf.is_some() {
            prev_cam
        } else {
            None
        };
        encode_params(
            &mut ubo_bytes[pi * stride..],
            pcam,
            cur_cam,
            inv_samples,
            full_out_w,
            full_out_h,
            d,
            hist_valid_span,
            tile_y0,
            full_in_h,
        );
    }

    let ubo_buf = state
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("neural_ubo"),
            contents: &ubo_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let make_bg = |label: &str, buf4: &wgpu::Buffer| {
        state.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &np.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ubo_buf,
                        offset: 0,
                        size: NonZeroU64::new(192),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: raw_accum.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: model.weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: arenas.arena_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buf4.as_entire_binding(),
                },
            ],
        })
    };

    let bg_main = make_bg("neural_bg_main", &arenas.arena_b);
    let bg_hist = history_buf.map(|hb| make_bg("neural_bg_hist", hb));

    state.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = state
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("neural_enc"),
        });

    for (pi, d) in passes.iter().enumerate() {
        let pipe = match d.pipe_kind {
            0 => &np.preprocess_pipe,
            1 => &np.pool_pipe,
            2 => &np.conv_pipe,
            3 => &np.remod_1x_pipe,
            4 => &np.remod_2x_pipe,
            _ => &np.history_pipe,
        };
        let bg = if d.pipe_kind == 0 || d.pipe_kind == 5 {
            bg_hist.as_ref().unwrap_or(&bg_main)
        } else {
            &bg_main
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("neural_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[((pi * stride) as u32)]);
        pass.dispatch_workgroups(d.wg_x, d.wg_y, d.wg_z);
    }

    let scale = if is_2x { 2u64 } else { 1u64 };
    let src_row_off = (valid_y0_local as u64) * scale;
    let dst_row_off = ((tile_y0 + valid_y0_local) as u64) * scale;
    let valid_rows = ((valid_y1_local - valid_y0_local) as u64) * scale;
    let row_bytes = (out_w as u64) * 16;
    encoder.copy_buffer_to_buffer(
        &arenas.arena_b,
        src_row_off * row_bytes,
        staging_buf,
        dst_row_off * row_bytes,
        valid_rows * row_bytes,
    );

    state.queue.submit(Some(encoder.finish()));
    state.device.poll(wgpu::Maintain::Wait);
    let err = block_on(state.device.pop_error_scope());
    release_arenas(state, arenas);
    if let Some(e) = err {
        return Err(RenderError(format!("wgpu neural compute error: {e}")));
    }
    Ok(())
}
