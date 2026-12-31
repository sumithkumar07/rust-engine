#![forbid(unsafe_code)]

use std::num::NonZeroU64;

use umbra_render::RenderError;
use umbra_scene::Camera;
use wgpu::util::DeviceExt;

use crate::{block_on, ByteWriter, GpuState};

const DENOISE_WGSL: &str = include_str!("denoise.wgsl");

pub(crate) struct DenoisePipelines {
    pub layout: wgpu::BindGroupLayout,
    pub prefilter_pipeline: wgpu::ComputePipeline,
    pub history_pipeline: wgpu::ComputePipeline,
    pub atrous_pipeline: wgpu::ComputePipeline,
    pub dummy_history_buf: wgpu::Buffer,
    pub uniform_stride: usize,
}

pub(crate) fn init_denoise_pipelines(
    device: &wgpu::Device,
    min_ubo_align: u32,
) -> DenoisePipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("umbra_denoise"),
        source: wgpu::ShaderSource::Wgsl(DENOISE_WGSL.into()),
    });

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("denoise_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(96),
                },
                count: None,
            },
            super_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            super_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            super_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            super_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("denoise_pl"),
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

    let prefilter_pipeline = make_pipe("denoise_prefilter_pipe", "prefilter_and_temporal");
    let history_pipeline = make_pipe("denoise_history_pipe", "update_history");
    let atrous_pipeline = make_pipe("denoise_atrous_pipe", "atrous_pass");

    let dummy_history_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dummy_temporal_history"),
        size: 64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let uniform_stride = (min_ubo_align as usize).max(256);
    DenoisePipelines {
        layout,
        prefilter_pipeline,
        history_pipeline,
        atrous_pipeline,
        dummy_history_buf,
        uniform_stride,
    }
}

fn super_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

#[allow(clippy::too_many_arguments)]
fn push_denoise_params(
    dst: &mut [u8],
    prev_cam: Option<&Camera>,
    width: u32,
    height: u32,
    inv_samples: f32,
    step_size: i32,
    c_phi: f32,
    write_history: bool,
    ping_to_pong: bool,
) {
    let mut w = ByteWriter::new();
    if let Some(cam) = prev_cam {
        w.push_vec3(cam.pos);
        w.push_f32((cam.fov_y.to_radians() * 0.5).tan());
        w.push_vec3(cam.forward);
        w.push_f32(cam.orthographic_size.unwrap_or(0.0));
        w.push_vec3(cam.right);
        w.push_f32(inv_samples);
        w.push_vec3(cam.up);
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
    w.push_u32(width);
    w.push_u32(height);
    w.push_i32(step_size);
    w.push_f32(c_phi);
    w.push_u32(prev_cam.is_some_and(|c| c.orthographic_size.is_some()) as u32);
    w.push_u32(u32::from(write_history));
    w.push_u32(u32::from(ping_to_pong));
    w.push_f32(0.28);
    let bytes = w.finish_non_empty(96);
    dst[..96].copy_from_slice(&bytes[..96]);
}

/// Runs GPU firefly median prefilter, optional temporal reprojection + history update,
/// and 4-pass À-Trous edge-preserving smoothing entirely inside VRAM, copying the final
/// normalized HDR buffer (`w * h * 16` bytes) into `staging_buf`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gpu_denoise(
    state: &GpuState,
    raw_accum: &wgpu::Buffer,
    ping_buf: &wgpu::Buffer,
    pong_buf: &wgpu::Buffer,
    staging_buf: &wgpu::Buffer,
    history_buf: Option<&wgpu::Buffer>,
    prev_cam: Option<&Camera>,
    width: u32,
    height: u32,
    total_samples: u32,
) -> Result<(), RenderError> {
    let dp = &state.denoise;
    let inv_samples = 1.0 / (total_samples.max(1) as f32);
    let write_history = history_buf.is_some();
    let hist_ref = history_buf.unwrap_or(&dp.dummy_history_buf);

    // Slots: 0 = prefilter, 1 = update_history (optional), 2..=5 = 4 atrous passes.
    let stride = dp.uniform_stride;
    let slot_count = 6usize;
    let mut ubo_bytes = vec![0u8; stride * slot_count];
    push_denoise_params(
        &mut ubo_bytes[0..],
        prev_cam,
        width,
        height,
        inv_samples,
        1,
        0.45,
        write_history,
        true,
    );
    push_denoise_params(
        &mut ubo_bytes[stride..],
        prev_cam,
        width,
        height,
        inv_samples,
        1,
        0.45,
        write_history,
        true,
    );
    for pass_idx in 0..4usize {
        let step = 1i32 << pass_idx;
        let c_phi = 0.45f32 / (1u32 << pass_idx) as f32;
        let ping_to_pong = pass_idx % 2 == 0;
        let off = (2 + pass_idx) * stride;
        push_denoise_params(
            &mut ubo_bytes[off..],
            prev_cam,
            width,
            height,
            inv_samples,
            step,
            c_phi,
            false,
            ping_to_pong,
        );
    }

    let ubo_buf = state
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoise_ubo"),
            contents: &ubo_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

    let bg = state.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("denoise_bg"),
        layout: &dp.layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &ubo_buf,
                    offset: 0,
                    size: NonZeroU64::new(96),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: raw_accum.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ping_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: pong_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: hist_ref.as_entire_binding(),
            },
        ],
    });

    let wg_x = width.div_ceil(8);
    let wg_y = height.div_ceil(8);
    let hdr_bytes = (width as u64) * (height as u64) * 16;

    state.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = state
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("denoise_enc"),
        });

    let mut run_pass = |label: &str, pipeline: &wgpu::ComputePipeline, slot: usize| {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[((slot * stride) as u32)]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    };

    run_pass("denoise_prefilter", &dp.prefilter_pipeline, 0);
    if write_history {
        run_pass("denoise_history", &dp.history_pipeline, 1);
    }
    for pass_idx in 0..4usize {
        run_pass("denoise_atrous", &dp.atrous_pipeline, 2 + pass_idx);
    }
    encoder.copy_buffer_to_buffer(ping_buf, 0, staging_buf, 0, hdr_bytes);

    state.queue.submit(Some(encoder.finish()));
    state.device.poll(wgpu::Maintain::Wait);
    if let Some(err) = block_on(state.device.pop_error_scope()) {
        return Err(RenderError(format!("wgpu denoise validation error: {err}")));
    }
    Ok(())
}
