#![forbid(unsafe_code)]

use serde_json::{json, Value};
use umbra_scene::SceneGraph;

/// Pure-safe headless plugin capability descriptor (Gate G3: trait + deterministic JSON-IPC ABI, zero unsafe).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PluginCapability {
    SceneGenerator,
    AssetImporter,
    PostRenderPass,
}

#[derive(Clone, Debug)]
pub struct PluginMetadata {
    pub name: &'static str,
    pub version: &'static str,
    pub capabilities: &'static [PluginCapability],
}

pub trait UmbraPlugin: Send + Sync {
    fn metadata(&self) -> PluginMetadata;

    fn apply_scene_hook(&self, _graph: &mut SceneGraph) -> Result<(), String> {
        Ok(())
    }

    fn apply_post_pass(&self, _rgb: &mut [u8], _width: u32, _height: u32) -> Result<(), String> {
        Ok(())
    }
}

/// Deterministic separable box-bloom post-process plugin.
#[derive(Clone, Copy, Debug, Default)]
pub struct BloomPassPlugin {
    pub threshold: u8,
    pub strength: f32,
}

impl BloomPassPlugin {
    pub fn default_subtle() -> Self {
        Self {
            threshold: 205,
            strength: 0.35,
        }
    }
}

impl UmbraPlugin for BloomPassPlugin {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "bloom",
            version: "0.1.0",
            capabilities: &[PluginCapability::PostRenderPass],
        }
    }

    fn apply_post_pass(&self, rgb: &mut [u8], width: u32, height: u32) -> Result<(), String> {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || rgb.len() != w * h * 3 {
            return Err("invalid framebuffer size for bloom pass".into());
        }
        let thr = f32::from(self.threshold);
        let mut bright = vec![[0.0f32; 3]; w * h];
        for i in 0..(w * h) {
            let r = f32::from(rgb[i * 3]);
            let g = f32::from(rgb[i * 3 + 1]);
            let b = f32::from(rgb[i * 3 + 2]);
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if lum > thr {
                let scale = ((lum - thr) / (255.0 - thr).max(1.0)).clamp(0.0, 1.0);
                bright[i] = [r * scale, g * scale, b * scale];
            }
        }
        // Horizontal + vertical 5-tap blur
        let mut tmp = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                for dx in -2..=2isize {
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let src = bright[y * w + nx];
                    acc[0] += src[0];
                    acc[1] += src[1];
                    acc[2] += src[2];
                }
                tmp[y * w + x] = [acc[0] * 0.2, acc[1] * 0.2, acc[2] * 0.2];
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0f32; 3];
                for dy in -2..=2isize {
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let src = tmp[ny * w + x];
                    acc[0] += src[0];
                    acc[1] += src[1];
                    acc[2] += src[2];
                }
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    let added = f32::from(rgb[idx + c]) + acc[c] * 0.2 * self.strength;
                    rgb[idx + c] = added.clamp(0.0, 255.0).round() as u8;
                }
            }
        }
        Ok(())
    }
}

/// Deterministic optical vignette post-process plugin.
#[derive(Clone, Copy, Debug)]
pub struct VignettePassPlugin {
    pub strength: f32,
}

impl Default for VignettePassPlugin {
    fn default() -> Self {
        Self { strength: 0.35 }
    }
}

impl UmbraPlugin for VignettePassPlugin {
    fn metadata(&self) -> PluginMetadata {
        PluginMetadata {
            name: "vignette",
            version: "0.1.0",
            capabilities: &[PluginCapability::PostRenderPass],
        }
    }

    fn apply_post_pass(&self, rgb: &mut [u8], width: u32, height: u32) -> Result<(), String> {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || rgb.len() != w * h * 3 {
            return Err("invalid framebuffer size for vignette pass".into());
        }
        for y in 0..h {
            let ny = (y as f32 + 0.5) / h as f32 * 2.0 - 1.0;
            for x in 0..w {
                let nx = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                let r2 = (nx * nx + ny * ny).min(2.0);
                let atten = (1.0 - self.strength * 0.5 * r2).clamp(0.15, 1.0);
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    rgb[idx + c] = (f32::from(rgb[idx + c]) * atten).round() as u8;
                }
            }
        }
        Ok(())
    }
}

/// Registry holding built-in and caller-registered pure-safe headless plugins.
pub struct PluginRegistry {
    plugins: Vec<Box<dyn UmbraPlugin>>,
}

impl Default for PluginRegistry {
    fn default() -> Self {
        let mut reg = Self {
            plugins: Vec::new(),
        };
        reg.register(Box::new(BloomPassPlugin::default_subtle()));
        reg.register(Box::new(VignettePassPlugin::default()));
        reg
    }
}

impl PluginRegistry {
    pub fn register(&mut self, plugin: Box<dyn UmbraPlugin>) {
        self.plugins.push(plugin);
    }

    pub fn list(&self) -> Vec<PluginMetadata> {
        self.plugins.iter().map(|p| p.metadata()).collect()
    }

    pub fn manifest_json(&self) -> Value {
        let items: Vec<Value> = self
            .plugins
            .iter()
            .map(|p| {
                let m = p.metadata();
                json!({
                    "name": m.name,
                    "version": m.version,
                })
            })
            .collect();
        json!({ "abi": "umbra/plugin/v1", "plugins": items })
    }

    pub fn apply_post_pass(
        &self,
        name: &str,
        rgb: &mut [u8],
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let Some(p) = self.plugins.iter().find(|p| p.metadata().name == name) else {
            return Err(format!("unknown post-process plugin '{name}'"));
        };
        p.apply_post_pass(rgb, width, height)
    }

    pub fn apply_scene_hook(&self, name: &str, graph: &mut SceneGraph) -> Result<(), String> {
        let Some(p) = self.plugins.iter().find(|p| p.metadata().name == name) else {
            return Err(format!("unknown scene plugin '{name}'"));
        };
        p.apply_scene_hook(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_plugins_run_deterministically() {
        let reg = PluginRegistry::default();
        assert_eq!(reg.list().len(), 2);
        let mut img_a = vec![240u8; 8 * 8 * 3];
        let mut img_b = img_a.clone();
        reg.apply_post_pass("bloom", &mut img_a, 8, 8).unwrap();
        reg.apply_post_pass("vignette", &mut img_a, 8, 8).unwrap();
        reg.apply_post_pass("bloom", &mut img_b, 8, 8).unwrap();
        reg.apply_post_pass("vignette", &mut img_b, 8, 8).unwrap();
        assert_eq!(img_a, img_b);
        assert!(reg.apply_post_pass("missing", &mut img_a, 8, 8).is_err());
    }
}
