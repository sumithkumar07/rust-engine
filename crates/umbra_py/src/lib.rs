use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use umbra_dsl::Severity;
use umbra_gpu::{GpuPathTracer, GpuRasterPreview};
use umbra_render::{CpuPathTracer, RenderBackend};
use umbra_scene::{build_from_document, compile, validate};

/// Stateful Python scene builder that mirrors the `.umbra` DSL cleanly.
#[pyclass(name = "Scene")]
#[derive(Clone, Debug, Default)]
pub struct PyScene {
    title: String,
    lines: Vec<String>,
}

#[pymethods]
impl PyScene {
    #[new]
    #[pyo3(signature = (title = "Python Scene"))]
    fn new(title: &str) -> Self {
        Self {
            title: title.to_string(),
            lines: Vec::new(),
        }
    }

    #[pyo3(signature = (pos, target, fov = 45.0, up = [0.0, 1.0, 0.0]))]
    fn set_camera(&mut self, pos: [f32; 3], target: [f32; 3], fov: f32, up: [f32; 3]) {
        self.lines.push(format!(
            "camera main {{ pos [{:.5}, {:.5}, {:.5}]; target [{:.5}, {:.5}, {:.5}]; up [{:.5}, {:.5}, {:.5}]; fov {:.4}; }}",
            pos[0], pos[1], pos[2], target[0], target[1], target[2], up[0], up[1], up[2], fov
        ));
    }

    #[pyo3(signature = (name, base = [0.8, 0.8, 0.8], roughness = 0.5, metallic = 0.0, emission = [0.0, 0.0, 0.0]))]
    fn add_material(
        &mut self,
        name: &str,
        base: [f32; 3],
        roughness: f32,
        metallic: f32,
        emission: [f32; 3],
    ) {
        self.lines.push(format!(
            "material \"{name}\" {{ base [{:.5}, {:.5}, {:.5}]; roughness {:.5}; metallic {:.5}; emission [{:.5}, {:.5}, {:.5}]; }}",
            base[0], base[1], base[2], roughness, metallic, emission[0], emission[1], emission[2]
        ));
    }

    #[pyo3(signature = (name, size = [1.0, 1.0, 1.0], pos = [0.0, 0.0, 0.0], material = "default", bevel = 0.0, subtract = None, visible = true))]
    #[allow(clippy::too_many_arguments)]
    fn add_box(
        &mut self,
        name: &str,
        size: [f32; 3],
        pos: [f32; 3],
        material: &str,
        bevel: f32,
        subtract: Option<&str>,
        visible: bool,
    ) {
        let mut extra = String::new();
        if bevel > 0.0 {
            extra.push_str(&format!(" bevel {bevel:.5};"));
        }
        if let Some(sub) = subtract {
            extra.push_str(&format!(" subtract \"{sub}\";"));
        }
        if !visible {
            extra.push_str(" visible false;");
        }
        let mat_line = if material == "default" {
            String::new()
        } else {
            format!(" material \"{material}\";")
        };
        self.lines.push(format!(
            "part \"{name}\" {{ mesh box {:.5} {:.5} {:.5}; pos [{:.5}, {:.5}, {:.5}];{mat_line}{extra} }}",
            size[0], size[1], size[2], pos[0], pos[1], pos[2]
        ));
    }

    #[pyo3(signature = (name, radius = 0.5, pos = [0.0, 0.0, 0.0], material = "default"))]
    fn add_sphere(&mut self, name: &str, radius: f32, pos: [f32; 3], material: &str) {
        let mat_line = if material == "default" {
            String::new()
        } else {
            format!(" material \"{material}\";")
        };
        self.lines.push(format!(
            "part \"{name}\" {{ mesh sphere {radius:.5}; pos [{:.5}, {:.5}, {:.5}];{mat_line} }}",
            pos[0], pos[1], pos[2]
        ));
    }

    #[pyo3(signature = (name, direction = [-0.4, -1.0, -0.3], color = [1.0, 1.0, 1.0], power = 3.0))]
    fn add_directional_light(
        &mut self,
        name: &str,
        direction: [f32; 3],
        color: [f32; 3],
        power: f32,
    ) {
        self.lines.push(format!(
            "light \"{name}\" {{ type directional; direction [{:.5}, {:.5}, {:.5}]; color [{:.5}, {:.5}, {:.5}]; power {:.4}; }}",
            direction[0], direction[1], direction[2], color[0], color[1], color[2], power
        ));
    }

    fn add_raw(&mut self, statement: &str) {
        self.lines.push(statement.to_string());
    }

    fn to_dsl(&self) -> String {
        let mut s = format!("scene \"{}\" {{\n", self.title);
        for line in &self.lines {
            s.push_str("    ");
            s.push_str(line);
            s.push('\n');
        }
        s.push_str("}\n");
        s
    }

    #[pyo3(signature = (out_path, width = 320, height = 240, samples = 16, seed = 42, backend = "cpu"))]
    fn render(
        &self,
        out_path: &str,
        width: u32,
        height: u32,
        samples: u32,
        seed: u64,
        backend: &str,
    ) -> PyResult<String> {
        let dsl = self.to_dsl();
        render_to_png(&dsl, out_path, width, height, samples, seed, backend)
    }

    fn export(&self, format: &str, out_path: &str) -> PyResult<String> {
        let dsl = self.to_dsl();
        export_dsl_asset(&dsl, format, out_path)
    }
}

fn compile_dsl(source: &str) -> PyResult<umbra_scene::CompiledScene> {
    let doc = umbra_dsl::parse(source).map_err(|diags| {
        let msg = diags
            .iter()
            .map(|d| format!("[{}] {}", d.code, d.message))
            .collect::<Vec<_>>()
            .join("; ");
        PyRuntimeError::new_err(msg)
    })?;
    let (graph, mut diags) = build_from_document(&doc);
    diags.extend(validate(&graph));
    if let Some(err) = diags.iter().find(|d| d.severity == Severity::Error) {
        return Err(PyRuntimeError::new_err(format!(
            "[{}] {}",
            err.code, err.message
        )));
    }
    compile(&graph).map_err(|errs| {
        let msg = errs
            .iter()
            .map(|d| format!("[{}] {}", d.code, d.message))
            .collect::<Vec<_>>()
            .join("; ");
        PyRuntimeError::new_err(msg)
    })
}

fn render_to_png(
    source: &str,
    out_path: &str,
    width: u32,
    height: u32,
    samples: u32,
    seed: u64,
    backend: &str,
) -> PyResult<String> {
    let mut scene = compile_dsl(source)?;
    scene.render.width = width;
    scene.render.height = height;
    scene.render.samples = samples;
    scene.render.seed = seed;
    let be: &dyn RenderBackend = match backend {
        "cpu" => &CpuPathTracer,
        "gpu" => &GpuPathTracer,
        "gpu-raster" => &GpuRasterPreview,
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unknown backend '{other}'"
            )));
        }
    };
    let fb = be
        .render(&scene, &scene.render)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    umbra_io::write_png_rgb(out_path, fb.width, fb.height, &fb.rgb)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let bytes = std::fs::read(out_path).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(umbra_io::sha256_hex(&bytes))
}

fn export_dsl_asset(source: &str, format: &str, out_path: &str) -> PyResult<String> {
    let scene = compile_dsl(source)?;
    let res = match format.to_ascii_lowercase().as_str() {
        "glb" => umbra_io::export_glb(&scene, out_path),
        "obj" => umbra_io::export_obj(&scene, out_path),
        "stl" => umbra_io::export_stl(&scene, out_path),
        "3mf" => umbra_io::export_3mf(&scene, out_path),
        "usda" | "usd" => umbra_io::export_usda(&scene, out_path),
        "usdc" => umbra_io::export_usdc(&scene, out_path),
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unsupported format '{other}'"
            )))
        }
    };
    res.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let bytes = std::fs::read(out_path).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(umbra_io::sha256_hex(&bytes))
}

#[pyfunction]
#[pyo3(signature = (source, width = 320, height = 240, samples = 16, seed = 42, backend = "cpu"))]
fn render_script<'py>(
    py: Python<'py>,
    source: &str,
    width: u32,
    height: u32,
    samples: u32,
    seed: u64,
    backend: &str,
) -> PyResult<(u32, u32, Bound<'py, PyBytes>, String)> {
    let mut scene = compile_dsl(source)?;
    scene.render.width = width;
    scene.render.height = height;
    scene.render.samples = samples;
    scene.render.seed = seed;
    let be: &dyn RenderBackend = match backend {
        "cpu" => &CpuPathTracer,
        "gpu" => &GpuPathTracer,
        "gpu-raster" => &GpuRasterPreview,
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unknown backend '{other}'"
            )));
        }
    };
    let fb = be
        .render(&scene, &scene.render)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let sha = umbra_io::sha256_hex(&fb.rgb);
    Ok((fb.width, fb.height, PyBytes::new(py, &fb.rgb), sha))
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn umbra(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScene>()?;
    m.add_function(wrap_pyfunction!(render_script, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
