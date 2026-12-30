use std::path::{Path, PathBuf};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use umbra_core::{Backend, ExportFormat, RenderOptions, SceneOptions, UmbraError};

fn escape_dsl(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn to_py_err(err: UmbraError) -> PyErr {
    PyRuntimeError::new_err(err.message())
}

fn parse_backend(backend: &str) -> PyResult<Backend> {
    Backend::from_name(backend)
        .ok_or_else(|| PyRuntimeError::new_err(format!("unknown backend '{backend}'")))
}

/// Stateful Python scene builder over the `umbra` facade crate.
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

    #[pyo3(signature = (pos, target, fov = 45.0, up = [0.0, 1.0, 0.0], exposure = 0.0))]
    fn set_camera(
        &mut self,
        pos: [f32; 3],
        target: [f32; 3],
        fov: f32,
        up: [f32; 3],
        exposure: f32,
    ) {
        self.lines.push(format!(
            "camera main {{ pos [{:.5}, {:.5}, {:.5}]; target [{:.5}, {:.5}, {:.5}]; up [{:.5}, {:.5}, {:.5}]; fov {:.4}; exposure {:.4}; }}",
            pos[0], pos[1], pos[2], target[0], target[1], target[2], up[0], up[1], up[2], fov, exposure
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
        let n = escape_dsl(name);
        self.lines.push(format!(
            "material \"{n}\" {{ base [{:.5}, {:.5}, {:.5}]; roughness {:.5}; metallic {:.5}; emission [{:.5}, {:.5}, {:.5}]; }}",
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
            extra.push_str(&format!(" subtract \"{}\";", escape_dsl(sub)));
        }
        if !visible {
            extra.push_str(" visible false;");
        }
        let mat_line = if material == "default" {
            String::new()
        } else {
            format!(" material \"{}\";", escape_dsl(material))
        };
        let n = escape_dsl(name);
        self.lines.push(format!(
            "part \"{n}\" {{ mesh box {:.5} {:.5} {:.5}; pos [{:.5}, {:.5}, {:.5}];{mat_line}{extra} }}",
            size[0], size[1], size[2], pos[0], pos[1], pos[2]
        ));
    }

    #[pyo3(signature = (name, radius = 0.5, pos = [0.0, 0.0, 0.0], material = "default"))]
    fn add_sphere(&mut self, name: &str, radius: f32, pos: [f32; 3], material: &str) {
        let mat_line = if material == "default" {
            String::new()
        } else {
            format!(" material \"{}\";", escape_dsl(material))
        };
        let n = escape_dsl(name);
        self.lines.push(format!(
            "part \"{n}\" {{ mesh sphere {radius:.5}; pos [{:.5}, {:.5}, {:.5}];{mat_line} }}",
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
        let n = escape_dsl(name);
        self.lines.push(format!(
            "light \"{n}\" {{ type directional; direction [{:.5}, {:.5}, {:.5}]; color [{:.5}, {:.5}, {:.5}]; power {:.4}; }}",
            direction[0], direction[1], direction[2], color[0], color[1], color[2], power
        ));
    }

    fn add_raw(&mut self, statement: &str) {
        self.lines.push(statement.to_string());
    }

    fn to_dsl(&self) -> String {
        let mut s = format!("scene \"{}\" {{\n", escape_dsl(&self.title));
        for line in &self.lines {
            s.push_str("    ");
            s.push_str(line);
            s.push('\n');
        }
        s.push_str("}\n");
        s
    }

    #[pyo3(signature = (out_path, width = 320, height = 240, samples = 16, seed = 42, backend = "cpu", base_dir = None, exposure = None, denoise = false))]
    #[allow(clippy::too_many_arguments)]
    fn render(
        &self,
        out_path: &str,
        width: u32,
        height: u32,
        samples: u32,
        seed: u64,
        backend: &str,
        base_dir: Option<&str>,
        exposure: Option<f32>,
        denoise: bool,
    ) -> PyResult<String> {
        let dsl = self.to_dsl();
        let opts = SceneOptions {
            base_dir: base_dir.map(PathBuf::from),
            ..Default::default()
        };
        let ropts = RenderOptions {
            width: Some(width),
            height: Some(height),
            samples: Some(samples),
            seed: Some(seed),
            backend: Some(parse_backend(backend)?),
            exposure,
            denoise,
            ..Default::default()
        };
        let (_out, sha) = umbra_core::render_to_png(&dsl, &opts, &ropts, Path::new(out_path))
            .map_err(to_py_err)?;
        Ok(sha)
    }

    #[pyo3(signature = (format, out_path, base_dir = None))]
    fn export(&self, format: &str, out_path: &str, base_dir: Option<&str>) -> PyResult<String> {
        let dsl = self.to_dsl();
        let fmt = ExportFormat::from_name(format)
            .ok_or_else(|| PyRuntimeError::new_err(format!("unsupported format '{format}'")))?;
        let opts = SceneOptions {
            base_dir: base_dir.map(PathBuf::from),
            ..Default::default()
        };
        let res = umbra_core::export(&dsl, &opts, fmt, Path::new(out_path)).map_err(to_py_err)?;
        Ok(res.sha256)
    }
}

#[pyfunction]
#[pyo3(signature = (source, width = 320, height = 240, samples = 16, seed = 42, backend = "cpu", base_dir = None, exposure = None, denoise = false))]
#[allow(clippy::too_many_arguments)]
fn render_script<'py>(
    py: Python<'py>,
    source: &str,
    width: u32,
    height: u32,
    samples: u32,
    seed: u64,
    backend: &str,
    base_dir: Option<&str>,
    exposure: Option<f32>,
    denoise: bool,
) -> PyResult<(u32, u32, Bound<'py, PyBytes>, String)> {
    let opts = SceneOptions {
        base_dir: base_dir.map(PathBuf::from),
        ..Default::default()
    };
    let ropts = RenderOptions {
        width: Some(width),
        height: Some(height),
        samples: Some(samples),
        seed: Some(seed),
        backend: Some(parse_backend(backend)?),
        exposure,
        denoise,
        ..Default::default()
    };
    let out = umbra_core::render(source, &opts, &ropts).map_err(to_py_err)?;
    let sha = umbra_core::sha256_hex(&out.framebuffer.rgb);
    Ok((
        out.framebuffer.width,
        out.framebuffer.height,
        PyBytes::new(py, &out.framebuffer.rgb),
        sha,
    ))
}

#[pyfunction]
#[pyo3(signature = (source, base_dir = None, strict = false))]
fn check_script(
    source: &str,
    base_dir: Option<&str>,
    strict: bool,
) -> PyResult<(usize, usize, bool)> {
    let opts = SceneOptions {
        base_dir: base_dir.map(PathBuf::from),
        strict,
        ..Default::default()
    };
    let rep = umbra_core::check(source, &opts).map_err(to_py_err)?;
    Ok((
        rep.compiled.stats.triangles,
        rep.compiled.stats.lights,
        rep.audit.issues.is_empty(),
    ))
}

#[pyfunction]
fn spec() -> String {
    umbra_core::spec()
}

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn umbra(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScene>()?;
    m.add_function(wrap_pyfunction!(render_script, m)?)?;
    m.add_function(wrap_pyfunction!(check_script, m)?)?;
    m.add_function(wrap_pyfunction!(spec, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
