//! Rust adapter for stable-diffusion.cpp. Every run owns a private working
//! directory and is committed only after the output has been decoded.
pub mod anima;
mod character;
pub use character::Character;
mod detail;
mod detail_masks;
mod detection;
mod effects;
pub use detail::{DetailPass, DetailSlot};
mod preview;
pub(crate) use effects::render_with_previews;
pub use preview::StepPreviews;
mod installer;
pub use effects::{CONTROL_TYPES, Effects, PromptRegion, UPSCALERS, render};
pub mod persistent;
pub use detection::{Detection, detect_targets, detector};

use anyhow::{Context, Result, ensure};
use image::{ImageFormat, ImageReader};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::{TempDir, TempPath};

pub use installer::{
    Engine, Starter, anima_weights, canny_weight, character_weight, engines, esrgan_weight,
    install_engine, install_weight, lcm_weight, lcm_weights, starter_weights,
};
pub const RELEASE: &str = "master-1352-400a530";
pub const SAMPLERS: &[&str] = &[
    "auto",
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2m_sde",
    "lcm",
    "ddim_trailing",
    "tcd",
    "ipndm",
    "res_multistep",
    "er_sde",
    "lms",
];
pub const SCHEDULERS: &[&str] = &[
    "auto",
    "discrete",
    "karras",
    "exponential",
    "ays",
    "sgm_uniform",
    "simple",
    "lcm",
    "flux",
    "flux2",
    "beta",
    "kl_optimal",
];
pub const BACKENDS: &[&str] = &["auto", "cpu", "cuda0", "vulkan0", "metal"];
pub const CACHES: &[&str] = &["off", "ucache", "easycache", "spectrum", "cache-dit"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Lora {
    pub path: PathBuf,
    pub weight: f32,
}

impl Default for Lora {
    fn default() -> Self {
        Self {
            path: PathBuf::new(),
            weight: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Generation {
    pub model: PathBuf,
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub seed: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: String,
    pub scheduler: String,
    pub loras: Vec<Lora>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character: Option<Character>,
    pub init: Option<PathBuf>,
    pub mask: Option<PathBuf>,
    pub strength: f32,
    pub low_memory: bool,
    pub vram_gb: u32,
    pub backend: String,
    pub threads: u32,
    pub vae: Option<PathBuf>,
    pub clip_l: Option<PathBuf>,
    pub clip_g: Option<PathBuf>,
    pub t5xxl: Option<PathBuf>,
    pub llm: Option<PathBuf>,
    pub split_model: bool,
    pub cache: String,
    pub effects: Effects,
}

impl Default for Generation {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            prompt: String::new(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            seed: 42,
            steps: 24,
            cfg: 6.0,
            sampler: "auto".into(),
            scheduler: "auto".into(),
            loras: vec![],
            character: None,
            init: None,
            mask: None,
            strength: 0.5,
            low_memory: false,
            vram_gb: 0,
            backend: "auto".into(),
            threads: 0,
            vae: None,
            clip_l: None,
            clip_g: None,
            t5xxl: None,
            llm: None,
            split_model: false,
            cache: "off".into(),
            effects: Effects::default(),
        }
    }
}

pub struct Prepared {
    pub command: Command,
    work: TempDir,
    output: PathBuf,
    dimensions: (u32, u32),
    region: Option<(PathBuf, PathBuf)>,
}

impl Prepared {
    /// Invoke only on a successful exit. Reject partial files and unrelated
    /// output, even when the engine exits with a success code.
    pub fn finish(self) -> Result<()> {
        let image = self.work.path().join("result.png");
        ensure!(
            image.symlink_metadata().is_ok_and(|m| m.is_file()),
            "Engine produced no image"
        );
        let reader = ImageReader::open(&image)?.with_guessed_format()?;
        ensure!(
            reader.format() == Some(ImageFormat::Png),
            "Engine output is not a PNG"
        );
        ensure!(
            reader.into_dimensions()? == self.dimensions,
            "Engine returned unexpected dimensions"
        );
        let pixels = ImageReader::open(&image)?
            .decode()
            .context("Engine returned an incomplete PNG")?;
        if let Some((source, mask)) = self.region {
            // A VAE round trip can modify even the unpainted area. Restore
            // those pixels exactly and feather only where the mask is gray.
            use image::imageops::FilterType::Triangle;
            let (w, h) = self.dimensions;
            let original = image::open(source)?
                .resize_exact(w, h, Triangle)
                .into_rgba8();
            let opacity = image::open(mask)?.resize_exact(w, h, Triangle).into_luma8();
            let mut result = pixels.into_rgba8();
            for ((after, before), opacity) in result
                .pixels_mut()
                .zip(original.pixels())
                .zip(opacity.pixels())
            {
                let alpha = u32::from(opacity[0]);
                for channel in 0..3 {
                    after[channel] = ((u32::from(after[channel]) * alpha
                        + u32::from(before[channel]) * (255 - alpha)
                        + 127)
                        / 255) as u8;
                }
                after[3] = before[3];
            }
            result.save(&image)?;
        }
        TempPath::try_from_path(image)?
            .persist_noclobber(&self.output)
            .context(
                "Could not save the finished image. Check the output folder and available space.",
            )?;
        Ok(())
    }
}

fn weight(path: &Path) -> Result<PathBuf> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    ensure!(
        ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf"),
        "Select a local SafeTensors or GGUF model"
    );
    ensure!(path.is_file(), "Could not locate {}", path.display());
    Ok(std::path::absolute(path)?)
}

fn image_size(path: &Path) -> Result<(u32, u32)> {
    let reader = ImageReader::open(path)?.with_guessed_format()?;
    ensure!(
        matches!(
            reader.format(),
            Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP)
        ),
        "Choose a PNG, JPEG or WebP image"
    );
    let dims = reader.into_dimensions()?;
    ensure!(
        (1..=16384).contains(&dims.0)
            && (1..=16384).contains(&dims.1)
            && u64::from(dims.0) * u64::from(dims.1) <= 64_000_000,
        "Resize the source image to at most 64 megapixels"
    );
    Ok(dims)
}

impl Generation {
    /// Apply when the user selects the one-step SDXS checkpoint. Preserve
    /// the current prompt, source image, seed, and device preferences.
    pub fn sdxs_defaults(&mut self) {
        self.steps = 1;
        self.cfg = 1.0;
        self.width = 512;
        self.height = 512;
        self.sampler = "auto".into();
        self.scheduler = "auto".into();
        self.cache = "off".into();
        self.split_model = false;
        self.vae = None;
        self.clip_l = None;
        self.clip_g = None;
        self.t5xxl = None;
        self.llm = None;
        self.loras.clear();
        self.character = None;
        self.effects = Effects::default();
    }

    /// Validate recipe values separately from the file checks in prepare().
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.prompt.trim().is_empty(), "Describe the image first");
        self.effects.validate(self)?;
        if let Some(character) = &self.character {
            character.validate(self)?;
        }
        for text in [&self.prompt, &self.negative]
            .into_iter()
            .chain(
                self.effects
                    .passes
                    .iter()
                    .filter(|p| self.effects.detail && p.enabled)
                    .flat_map(|p| [&p.prompt, &p.negative]),
            )
            .chain(self.effects.regions.iter().map(|r| &r.prompt))
        {
            ensure!(
                text.len() <= 65_536 && !text.contains('\0'),
                "Invalid or excessively long prompt"
            );
            // CLI tags can access arbitrary files, including in imported recipes.
            let lower = text.to_ascii_lowercase();
            ensure!(
                !["<lora:", "<image:", "<embedding:"]
                    .iter()
                    .any(|tag| lower.contains(tag)),
                "Remove inline file tags and add LoRAs or a source image with the controls"
            );
        }
        for n in [self.width, self.height] {
            ensure!(
                (64..=4096).contains(&n) && n.is_multiple_of(8),
                "Width and height must be multiples of 8 from 64 to 4096"
            );
        }
        ensure!(
            (1..=250).contains(&self.steps),
            "Choose 1 to 250 sampling steps"
        );
        ensure!(
            (0.0..=100.0).contains(&self.cfg),
            "CFG must be between 0 and 100"
        );
        ensure!(
            self.vram_gb <= 1024 && self.threads <= 512,
            "Invalid device limits"
        );
        ensure!(
            SAMPLERS.contains(&self.sampler.as_str())
                && SCHEDULERS.contains(&self.scheduler.as_str()),
            "Choose a supported sampler and scheduler"
        );
        ensure!(
            BACKENDS.contains(&self.backend.as_str()) && CACHES.contains(&self.cache.as_str()),
            "Choose a supported backend and cache mode"
        );
        ensure!(
            self.mask.is_none() || self.init.is_some(),
            "A mask needs a source image"
        );
        ensure!(
            self.strength > 0.0 && self.strength <= 1.0,
            "Strength must be above 0 and at most 1"
        );
        ensure!(self.loras.len() <= 32, "Use at most 32 LoRAs");
        for (i, lora) in self.loras.iter().enumerate() {
            ensure!(
                (-10.0..=10.0).contains(&lora.weight),
                "LoRA strength must be between -10 and 10"
            );
            ensure!(
                !self.loras[..i].iter().any(|a| a.path == lora.path),
                "A LoRA can only appear once"
            );
        }
        Ok(())
    }

    /// Call from the worker. No shell, user fragments in flags, network access
    /// or model folder mutations. Prompts are kept out of process listings.
    pub fn prepare(&self, executable: &Path, output: &Path) -> Result<Prepared> {
        self.validate()?;
        ensure!(executable.is_file(), "Choose or install an sd-cli engine");
        let output = std::path::absolute(output)?;
        ensure!(
            !output.try_exists()?,
            "Choose a new image name to preserve the previous result"
        );
        let folder = output.parent().context("No output folder")?;
        fs::create_dir_all(folder)?;
        let work = tempfile::Builder::new()
            .prefix(".render-")
            .tempdir_in(folder)?;
        if let Some(character) = &self.character {
            return character.prepare(self, executable, work, output);
        }
        let mut command = Command::new(std::path::absolute(executable)?);
        command
            .current_dir(work.path())
            .arg(if self.split_model {
                "--diffusion-model"
            } else {
                "--model"
            })
            .arg(weight(&self.model)?)
            .args([
                "--output",
                "result.png",
                "--disable-image-metadata",
                "--mmap",
            ])
            .arg("--width")
            .arg(self.width.to_string())
            .arg("--height")
            .arg(self.height.to_string())
            .arg("--steps")
            .arg(self.steps.to_string())
            .arg("--cfg-scale")
            .arg(self.cfg.to_string())
            .arg("--seed")
            .arg(self.seed.to_string());

        for (flag, value, default) in [
            ("--sampling-method", &self.sampler, "auto"),
            ("--scheduler", &self.scheduler, "auto"),
            ("--backend", &self.backend, "auto"),
            ("--cache-mode", &self.cache, "off"),
        ] {
            if value != default {
                command.arg(flag).arg(value);
            }
        }
        // Normal mode keeps the engine's auto-fit planner, automatic attention
        // and conditional batching. Keep precision unchanged even under pressure.
        if self.low_memory {
            command.args(["--vae-tiling", "--batched-cfg", "off"]);
        }
        if self.vram_gb > 0 {
            command.arg("--max-vram").arg(self.vram_gb.to_string());
        }
        if self.threads > 0 {
            command.arg("--threads").arg(self.threads.to_string());
        }
        for (flag, slot) in [
            ("--vae", &self.vae),
            ("--clip_l", &self.clip_l),
            ("--clip_g", &self.clip_g),
            ("--t5xxl", &self.t5xxl),
            ("--llm", &self.llm),
        ] {
            if let Some(path) = slot {
                command.arg(flag).arg(weight(path)?);
            }
        }

        self.effects.add_args(&mut command, self)?;
        let mut prompt = self.prompt.clone();
        if self.loras.iter().any(|l| l.weight != 0.0) {
            let anima = self
                .split_model
                .then(|| anima::base_header(&self.model))
                .flatten();
            command.args(["--lora-model-dir", "."]);
            for (i, lora) in self
                .loras
                .iter()
                .enumerate()
                .filter(|(_, l)| l.weight != 0.0)
            {
                // A flat alias avoids collisions, Windows drive colons, and
                // paths containing literal prompt syntax. Hard links cost no
                // extra model storage. Cross-volume sources need a temporary copy.
                let source = weight(&lora.path)?;
                let ext = source
                    .extension()
                    .and_then(|s| s.to_str())
                    .context("Missing LoRA extension")?;
                let alias = format!("adapter-{i}.{ext}");
                let dest = work.path().join(&alias);
                let staged = if let Some(base) = &anima {
                    anima::stage_lora(base, &source, &dest)
                        .context("Could not prepare the Anima LoRA. Check available space.")?
                } else {
                    false
                };
                if !staged && fs::hard_link(&source, &dest).is_err() {
                    fs::copy(&source, &dest)
                        .context("Could not stage the LoRA. Check available space.")?;
                }
                prompt.push_str(&format!("<lora:{alias}:{}>", lora.weight));
            }
        }
        fs::write(work.path().join("prompt.txt"), prompt)?;
        command.args(["--prompt-file", "prompt.txt"]);
        if !self.negative.is_empty() {
            fs::write(work.path().join("negative.txt"), &self.negative)?;
            command.args(["--negative-prompt-file", "negative.txt"]);
        }

        if let Some(path) = &self.init {
            let size = image_size(path)?;
            command
                .arg("--init-img")
                .arg(std::path::absolute(path)?)
                .arg("--strength")
                .arg(self.strength.to_string());
            if let Some(mask) = &self.mask {
                let mask_size = image_size(mask)?;
                let mask_path = if mask_size == size {
                    std::path::absolute(mask)?
                } else {
                    ensure!(
                        mask_size == (self.width, self.height),
                        "Mask dimensions must match the source image or the output canvas"
                    );
                    // The GUI draws in output space. Have the engine read
                    // a source-sized copy but blend using the original mask.
                    let adjusted = work.path().join("mask.png");
                    image::open(mask)?
                        .resize_exact(size.0, size.1, image::imageops::FilterType::Triangle)
                        .into_luma8()
                        .save(&adjusted)?;
                    adjusted
                };
                command.arg("--mask").arg(mask_path);
            }
        }
        Ok(Prepared {
            command,
            work,
            output,
            dimensions: self.effects.render_size(self),
            region: self.init.clone().zip(self.mask.clone()),
        })
    }
}

/// Restrict progress to the numerical counter after an engine progress bar.
pub fn progress(line: &str) -> Option<(u32, u32)> {
    let (bar, suffix) = line.rsplit_once('|')?;
    if !bar.contains('=') {
        return None;
    }
    let (done, total) = suffix.split_whitespace().next()?.split_once('/')?;
    let (done, total) = (done.parse().ok()?, total.parse().ok()?);
    (total > 0 && done <= total).then_some((done, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, RgbImage};

    fn fixture(root: &Path) -> Result<Generation> {
        let file = root.join("test model.safetensors");
        fs::write(&file, b"unused")?;
        Ok(Generation {
            model: file,
            prompt: "a snowy hill in Iceland".into(),
            negative: "grain".into(),
            width: 64,
            height: 64,
            ..Generation::default()
        })
    }

    #[test]
    fn model_loading_and_denoising_are_distinct() {
        assert_eq!(progress("  |####   | 15/45 - 3.1 MB/s"), None);
        assert_eq!(progress("\r  |===  |   3/20 -  1.4s/it"), Some((3, 20)));
        assert_eq!(progress("  |===  |   3/0"), None);
        assert_eq!(progress("  |===  |   30/20"), None);
        assert_eq!(progress("  |===  |   2/no"), None);
    }

    #[test]
    fn recipe_validation_prevents_unselected_files_and_bad_values() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = fixture(dir.path())?;
        let normal = g.prompt.clone();
        for bad in [
            " ",
            "a <image:private.png>",
            "<lora:bad:1>",
            "<embedding:etc>",
            "NUL\0",
        ] {
            g.prompt = bad.to_string();
            assert!(g.validate().is_err());
        }
        g.prompt = normal;
        g.cfg = f32::NAN;
        assert!(g.validate().is_err());
        g.cfg = 5.5;
        g.width = 129;
        assert!(g.validate().is_err());
        g.width = 128;
        g.mask = Some("mask.png".into());
        assert!(g.validate().is_err());
        g.mask = None;
        g.backend = "rpc".into();
        assert!(g.validate().is_err());
        Ok(())
    }

    #[test]
    fn command_is_private_and_selects_each_adapter_by_path() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = fixture(dir.path())?;
        for i in 0..2u8 {
            let folder = dir.path().join(i.to_string());
            fs::create_dir(&folder)?;
            let path = folder.join("duplicate (name).safetensors");
            fs::write(&path, [i])?;
            g.loras.push(Lora {
                path,
                weight: f32::from(i) - 0.5,
            });
        }
        g.vram_gb = 4;
        g.low_memory = true;
        g.cache = "ucache".into();
        let p = g.prepare(&g.model, &dir.path().join("render.png"))?;
        let args: Vec<_> = p.command.get_args().collect();
        assert!(!args.iter().any(|a| a.to_string_lossy().contains("Iceland")));
        for arg in [
            "--vae-tiling",
            "--max-vram",
            "4",
            "--batched-cfg",
            "off",
            "--cache-mode",
            "ucache",
            "--disable-image-metadata",
        ] {
            assert!(args.iter().any(|v| *v == arg));
        }
        let work = p.work.path().to_owned();
        assert_eq!(
            fs::read_to_string(work.join("prompt.txt"))?,
            "a snowy hill in Iceland<lora:adapter-0.safetensors:-0.5><lora:adapter-1.safetensors:0.5>"
        );
        for i in 0..2u8 {
            assert_eq!(
                fs::read(work.join(format!("adapter-{i}.safetensors")))?,
                [i]
            );
        }
        drop(p);
        assert!(!work.exists());
        for l in g.loras {
            assert!(l.path.exists());
        }
        Ok(())
    }

    #[test]
    fn render_never_overwrites_or_accepts_partial_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let g = fixture(dir.path())?;
        let path = dir.path().join("100% done.png");
        let prepare = || g.prepare(&g.model, &path);
        let p = prepare()?;
        fs::write(p.work.path().join("result.png"), b"invalid")?;
        assert!(p.finish().is_err());
        assert!(!path.exists());
        let p = prepare()?;
        RgbImage::new(10, 10).save(p.work.path().join("result.png"))?;
        assert!(p.finish().is_err());
        let p = prepare()?;
        RgbImage::new(64, 64).save(p.work.path().join("result.png"))?;
        fs::write(&path, b"earlier job")?;
        assert!(p.finish().is_err());
        assert_eq!(fs::read(path)?, b"earlier job");
        Ok(())
    }

    #[test]
    fn masked_edit_accepts_source_or_canvas_dimensions() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = fixture(dir.path())?;
        let source = dir.path().join("source.png");
        let mask = dir.path().join("mask.png");
        RgbImage::new(96, 128).save(&source)?;
        GrayImage::new(128, 96).save(&mask)?;
        g.init = Some(source);
        g.mask = Some(mask.clone());
        let output = dir.path().join("out.png");
        assert!(g.prepare(&g.model, &output).is_err());
        GrayImage::new(64, 64).save(&mask)?;
        let adjusted = g.prepare(&g.model, &output)?;
        assert_eq!(
            image::image_dimensions(adjusted.work.path().join("mask.png"))?,
            (96, 128)
        );
        assert_eq!(image::image_dimensions(&mask)?, (64, 64));
        GrayImage::from_fn(96, 128, |x, _| image::Luma([if x < 48 { 0 } else { 255 }]))
            .save(&mask)?;
        let p = g.prepare(&g.model, &output)?;
        assert!(p.command.get_args().any(|a| a == "--mask"));
        RgbImage::from_pixel(64, 64, image::Rgb([255, 255, 255]))
            .save(p.work.path().join("result.png"))?;
        p.finish()?;
        let rendered = image::open(output)?.into_rgb8();
        assert_eq!(rendered.dimensions(), (64, 64));
        assert_eq!(rendered.get_pixel(5, 5)[0], 0);
        assert_eq!(rendered.get_pixel(45, 5)[0], 255);
        Ok(())
    }

    #[test]
    fn sdxs_preserves_the_prompt_and_device_settings() {
        let mut g = Generation {
            prompt: "landscape".into(),
            backend: "vulkan0".into(),
            loras: vec![Lora::default()],
            split_model: true,
            clip_l: Some("test".into()),
            cache: "ucache".into(),
            ..Default::default()
        };
        g.sdxs_defaults();
        assert_eq!((g.width, g.height, g.steps, g.cfg), (512, 512, 1, 1.0));
        assert_eq!(g.prompt, "landscape");
        assert_eq!(g.backend, "vulkan0");
        assert!(g.loras.is_empty() && g.clip_l.is_none() && !g.split_model);
        assert_eq!(g.cache, "off");
    }

    #[test]
    #[ignore = "Needs BOP_SD_CLI, BOP_SD15 and BOP_LORA for local CPU inference"]
    fn apply_lora_and_edit() -> Result<()> {
        let cli = PathBuf::from(std::env::var("BOP_SD_CLI")?);
        let dir = tempfile::tempdir()?;
        let render = |g: &Generation, name: &str| -> Result<PathBuf> {
            let path = dir.path().join(name);
            let mut p = g.prepare(&cli, &path)?;
            ensure!(p.command.status()?.success(), "Render failed");
            p.finish()?;
            Ok(path)
        };
        let mut g = Generation {
            model: std::env::var("BOP_SD15")?.into(),
            prompt: "sunrise above the mountains".into(),
            width: 128,
            height: 128,
            steps: 2,
            cfg: 4.0,
            threads: 2,
            backend: "cpu".into(),
            ..Generation::default()
        };
        let baseline = render(&g, "base.png")?;
        g.loras.push(Lora {
            path: std::env::var("BOP_LORA")?.into(),
            weight: 1.0,
        });
        let modified = render(&g, "lora.png")?;
        let before = image::open(&modified)?.into_rgb8();
        assert!(image::open(baseline)?.into_rgb8() != before);
        let mask = dir.path().join("mask.png");
        GrayImage::from_fn(128, 128, |x, _| image::Luma([if x < 64 { 0 } else { 255 }]))
            .save(&mask)?;
        g.mask = Some(mask);
        g.init = Some(modified);
        g.loras.clear();
        g.prompt = "sunset above the ocean".into();
        let after = image::open(render(&g, "edit.png")?)?.into_rgb8();
        assert!(
            before
                .enumerate_pixels()
                .all(|(x, y, p)| x >= 64 || p == after.get_pixel(x, y))
        );
        assert!(
            before
                .enumerate_pixels()
                .any(|(x, y, p)| x >= 64 && p != after.get_pixel(x, y))
        );
        Ok(())
    }

    #[test]
    #[ignore = "Needs BOP_SD_CLI and BOP_SDXS, performs local CPU inference"]
    fn render_sdxs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let g = Generation {
            model: std::env::var("BOP_SDXS")?.into(),
            prompt: "misty mountains at sunrise".into(),
            width: 256,
            height: 256,
            steps: 1,
            cfg: 1.0,
            threads: 2,
            backend: "cpu".into(),
            ..Generation::default()
        };
        let output = dir.path().join("out.png");
        let mut p = g.prepare(Path::new(&std::env::var("BOP_SD_CLI")?), &output)?;
        ensure!(p.command.status()?.success(), "Render failed");
        p.finish()?;
        let image = image::open(output)?.to_rgb8();
        assert!(image.pixels().any(|p| p != image.get_pixel(0, 0)));
        Ok(())
    }
}
